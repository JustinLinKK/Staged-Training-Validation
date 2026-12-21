"""Opt-in full-data refit observation for pinned, indexed SETI CPU programs."""

from __future__ import annotations

import ast
import base64
import csv
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import sys
from abc import ABCMeta
from dataclasses import replace
from pathlib import Path
from types import CodeType, FrameType, FunctionType
from typing import Any

from model_preflight.execution.call_positions import call_position
from model_preflight.execution.native_workflow import (
    NativeProgramObserver,
    _at,
    _instruction,
    _position,
    _rows,
    _site,
)
from model_preflight.execution.pinned_workflow import (
    _array_binding,
    _code_sha256,
    _compiled,
    _constant,
    capture_native_batch,
    verify_native_batch,
)


def _expression(text: str) -> ast.expr:
    node = ast.parse(text, mode='eval').body
    if not (isinstance(node, ast.Name) or isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Name)):
        raise ValueError('refit binding requires a name or name[index-name]')
    return node


def _codes(code: CodeType) -> list[CodeType]:
    return [code, *(child for value in code.co_consts if isinstance(value, CodeType)
                    for child in _codes(value))]


def _has_qualname(code: CodeType, expected: str) -> bool:
    name = getattr(code, 'co_qualname', None)
    if name is not None:
        return bool(name == expected)
    # Python 3.10 stores the method inside its owner's compiled constants.
    # Never trust the mutable function.__qualname__ for an installed export.
    path = Path(code.co_filename)
    parent = compile(path.read_bytes(), str(path), 'exec', dont_inherit=True, optimize=0)
    for part in expected.split('.'):
        matches = [child for child in parent.co_consts
                   if isinstance(child, CodeType) and child.co_name == part]
        if len(matches) != 1:
            return False
        parent = matches[0]
    return _code_sha256(parent) == _code_sha256(code)


def _owned_function(function: Any, seen: set[int] | None = None) -> Any:
    """Bind installed sklearn code/defaults and its decorator function closures."""
    if not isinstance(function, FunctionType):
        raise ValueError('refit dependency callable must be a Python function')
    seen = set() if seen is None else seen
    if id(function) in seen:
        return ('seen', id(function))
    seen.add(id(function))
    owner = function.__globals__.get('__name__', '')
    module = sys.modules.get(owner)
    if (module is None or not owner.startswith('sklearn.')
            or function.__globals__ is not vars(module)):
        raise ValueError('refit callable is not an owned sklearn function')
    path = Path(function.__code__.co_filename).resolve(strict=True)
    if Path(function.__globals__['__file__']).resolve() != path:
        raise ValueError('refit callable globals do not own its source file')
    distribution = importlib.metadata.distribution('scikit-learn')
    owned = [item for item in distribution.files or []
             if Path(str(distribution.locate_file(item))).resolve() == path]
    if len(owned) != 1 or owned[0].hash is None or owned[0].hash.mode != 'sha256':
        raise ValueError('refit callable source lacks an installed RECORD hash')
    digest = hashlib.sha256(path.read_bytes()).digest()
    if base64.urlsafe_b64encode(digest).rstrip(b'=').decode() != owned[0].hash.value:
        raise ValueError('refit dependency source differs from installed RECORD')
    code, _ = _compiled(path, digest.hex())
    matches = [item for item in _codes(code)
               if getattr(item, 'co_qualname', None) ==
               getattr(function.__code__, 'co_qualname', None)
               and _code_sha256(item) == _code_sha256(function.__code__)]
    if len(matches) != 1:
        raise ValueError('refit callable code differs from its owned source')
    tree = ast.parse(path.read_bytes())
    definitions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                   and node.name == function.__code__.co_name
                   and node.end_lineno is not None
                   and node.lineno <= function.__code__.co_firstlineno <= node.end_lineno]
    # Decorators move co_firstlineno to their first line.
    definitions += [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                    and node.name == function.__code__.co_name and node.decorator_list
                    and node.decorator_list[0].lineno == function.__code__.co_firstlineno
                    and node not in definitions]
    if len(definitions) != 1:
        raise ValueError('refit dependency function definition is ambiguous')
    definition = definitions[0]
    try:
        defaults = tuple(ast.literal_eval(value) for value in definition.args.defaults) or None
        keywords = {arg.arg: ast.literal_eval(value)
                    for arg, value in zip(definition.args.kwonlyargs,
                                          definition.args.kw_defaults, strict=True)
                    if value is not None} or None
    except (ValueError, TypeError) as exc:
        raise ValueError('refit dependency defaults are not literal') from exc
    if function.__defaults__ != defaults or function.__kwdefaults__ != keywords:
        raise ValueError('refit dependency defaults were changed')
    closures = []
    for cell in function.__closure__ or ():
        value = cell.cell_contents
        closures.append(_owned_function(value, seen) if isinstance(value, FunctionType)
                        else (id(value), repr(value)))
    return (id(function), _code_sha256(function.__code__), _constant(defaults),
            repr(keywords), tuple(closures))


def _leaf(function: FunctionType) -> FunctionType:
    seen: set[int] = set()
    while hasattr(function, '__wrapped__'):
        if id(function) in seen:
            raise ValueError('cyclic refit dependency decorator')
        seen.add(id(function))
        wrapped = function.__wrapped__
        closures = [cell.cell_contents for cell in function.__closure__ or ()
                    if isinstance(cell.cell_contents, FunctionType)]
        if not isinstance(wrapped, FunctionType) or closures != [wrapped]:
            raise ValueError('refit dependency decorator does not bind its exact wrapped function')
        function = wrapped
    return function


def _arguments(frame: FrameType, *, output: bool = False) -> list[Any]:
    args = inspect.getargvalues(frame)
    values = [args.locals[name] for name in args.args]
    if args.varargs:
        values.extend(args.locals[args.varargs])
    if (args.keywords and args.locals[args.keywords]
            and (not output or args.locals[args.keywords] != {'index': False})):
        raise ValueError('refit observed unexpected keyword arguments')
    return values


def _parent(parents: dict[ast.AST, ast.AST], node: ast.AST | None) -> ast.AST | None:
    return parents.get(node) if node is not None else None


def _replacement_factory(spec: dict[str, Any], tree: ast.Module,
                         scope: ast.Module | ast.FunctionDef) -> ast.FunctionDef | None:
    binding = spec.get('replacement_estimator')
    if binding is None:
        return None
    name = binding['factory']
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == name]
    empty = ast.parse('def f(): pass').body[0]
    assert isinstance(empty, ast.FunctionDef)
    if (len(definitions) != 1 or definitions[0].decorator_list
            or ast.dump(definitions[0].args) != ast.dump(empty.args)
            or len(definitions[0].body) != 1
            or not isinstance(definitions[0].body[0], ast.Return)):
        raise ValueError('replacement factory must be one pinned zero-argument return')
    factory = definitions[0]
    returned = factory.body[0]
    assert isinstance(returned, ast.Return)
    call = returned.value
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
            or call.func.id != spec['estimator'] or call.args
            or any(keyword.arg is None for keyword in call.keywords)
            or len({keyword.arg for keyword in call.keywords}) != len(call.keywords)):
        raise ValueError('replacement factory must return the declared keyword-only estimator')
    for keyword in call.keywords:
        value = keyword.value
        if isinstance(value, ast.Name):
            stores = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
                      and node.id == value.id and isinstance(node.ctx, ast.Store)]
            assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                           and len(node.targets) == 1 and node.targets[0] in stores]
            if len(stores) != 1 or len(assignments) != 1:
                raise ValueError('replacement constructor global must be a unique literal')
            value = assignments[0].value
        try:
            literal = ast.literal_eval(value)
        except (ValueError, TypeError) as exc:
            raise ValueError('replacement constructor parameter is not literal') from exc
        if type(literal) not in {str, int, float, bool, type(None)}:
            raise ValueError('replacement constructor parameter requires an immutable scalar')
    replacements = [node for node in scope.body if isinstance(node, ast.Assign)
                    and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == spec['variables']['model']
                    and isinstance(node.value, ast.Call)
                    and _position(node.value) == _site(binding['call_site'])]
    if (len(replacements) != 1 or ast.unparse(replacements[0].value) != name + '()'):
        raise ValueError('replacement must assign the exact source factory return to the model')
    index = scope.body.index(replacements[0])
    following = scope.body[index + 1] if index + 1 < len(scope.body) else None
    if (not isinstance(following, ast.Expr) or not isinstance(following.value, ast.Call)
            or _position(following.value) != _site(spec['call_sites']['refit'])):
        raise ValueError('replacement constructor must immediately precede the full refit')
    return factory


def _constructor_closure(function: FunctionType, estimator: type) -> bool:
    cells = function.__closure__ or ()
    if not cells:
        return not function.__code__.co_freevars
    return (function.__code__.co_freevars == ('__class__',) and len(cells) == 1
            and cells[0].cell_contents is estimator)


def _split_site(spec: dict[str, Any], tree: ast.Module, scope: ast.AST,
                parents: dict[ast.AST, ast.AST]) -> ast.Call:
    split, variables = spec['split'], spec['variables']
    if split['kind'] != 'sklearn_train_test_split' or any(
            name in variables for name in ('train_indices', 'validation_indices')):
        raise ValueError('array split indices must come from the observed native split')
    calls = [node for node in ast.walk(scope) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == split['symbol']]
    if len(calls) != 1 or _position(calls[0]) != _site(split['call_site']):
        raise ValueError('native array split call is absent or ambiguous')
    call = calls[0]
    assignment = parents.get(call)
    names = [variables[name] for name in ('train_features', 'validation_features',
                                          'train_target', 'validation_target')]
    expected = ast.parse(', '.join(names) + ' = split()').body[0]
    assert isinstance(expected, ast.Assign)
    if (any(not isinstance(_expression(name), ast.Name) for name in names)
            or len(set(names)) != 4 or not isinstance(assignment, ast.Assign)
            or parents.get(assignment) is not scope
            or ast.dump(ast.Tuple(elts=assignment.targets, ctx=ast.Store())) !=
            ast.dump(ast.Tuple(elts=expected.targets, ctx=ast.Store()))
            or [ast.unparse(arg) for arg in call.args] !=
            [variables['all_features'], variables['all_target']]):
        raise ValueError('native array split must assign its four exact array aliases')
    keywords = {item.arg: item.value for item in call.keywords}
    if (len(keywords) != len(call.keywords)
            or set(keywords) != {'test_size', 'random_state', 'stratify'}
            or ast.unparse(keywords['stratify']) != variables['all_target']
            or not isinstance(keywords['test_size'], ast.Constant)
            or type(keywords['test_size'].value) is not float
            or not 0 < keywords['test_size'].value < 1
            or not isinstance(keywords['random_state'], (ast.Name, ast.Constant))):
        raise ValueError('unsupported native array split arguments')
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    if not any(node.module == 'sklearn.model_selection' and any(
            item.name == 'train_test_split' and (item.asname or item.name) == split['symbol']
            for item in node.names) for node in imports):
        raise ValueError('native array split requires its exact installed import')
    return call


def _population_site(spec: dict[str, Any], tree: ast.Module,
                     scope: ast.Module | ast.FunctionDef) -> dict[str, Any] | None:
    binding = spec.get('population_selection')
    if binding is None:
        return None
    if binding['kind'] != 'sklearn_stratified_index_cap' or 'split' in spec:
        raise ValueError('native cap requires the indexed full-selected-population profile')
    calls = [node for node in ast.walk(scope) if isinstance(node, ast.Call)
             and _position(node) == _site(binding['call_site'])]
    if len(calls) != 1 or ast.unparse(calls[0].func) != binding['symbol']:
        raise ValueError('native capped split call is absent or ambiguous')
    keywords = {item.arg: item.value for item in calls[0].keywords}
    if (set(keywords) != {'train_size', 'random_state', 'stratify'}
            or len(calls[0].keywords) != 3):
        raise ValueError('native cap split arguments changed')
    constants = {}
    for key in ('train_size', 'random_state'):
        value = keywords[key]
        if not isinstance(value, ast.Name):
            raise ValueError('native cap settings require pinned integer globals')
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == value.id]
        stores = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
                  and node.id == value.id and isinstance(node.ctx, ast.Store)]
        if (len(assignments) != 1 or len(stores) != 1
                or not isinstance(assignments[0].value, ast.Constant)
                or type(assignments[0].value.value) is not int
                or assignments[0].value.value < (1 if key == 'train_size' else 0)):
            raise ValueError('native cap settings must be unique immutable integer assignments')
        constants[key] = (value.id, assignments[0].value.value)
    frame, selected = binding['frame'], binding['selected_indices']
    limit, seed = constants['train_size'][0], constants['random_state'][0]
    expected = ast.parse(
        f'if len({frame}) > {limit}:\n'
        f'    {selected}, _ = {binding["symbol"]}(np.arange(len({frame})), '
        f'train_size={limit}, random_state={seed}, '
        f'stratify={frame}[{spec["target_column"]!r}].to_numpy())\n'
        f'    {frame} = {frame}.iloc[np.sort({selected})].reset_index(drop=True)\n').body[0]
    matches = [node for node in scope.body if ast.dump(node) == ast.dump(expected)]
    if len(matches) != 1 or calls[0] not in ast.walk(matches[0]):
        raise ValueError('native cap must retain the exact conditional split/sort/iloc/reset')
    if not any(isinstance(node, ast.ImportFrom) and node.module == 'sklearn.model_selection'
               and any(item.name == 'train_test_split'
                       and (item.asname or item.name) == binding['symbol'] for item in node.names)
               for node in tree.body):
        raise ValueError('native cap requires the original installed train_test_split import')
    return {'constants': constants, 'frame': frame, 'selected_indices': selected}


def validate_refit_sites(spec: dict[str, Any]) -> dict[str, ast.Call]:
    tree = ast.parse(Path(spec['program']['path']).read_bytes())
    if spec['scope'] == '<module>':
        scope: ast.Module | ast.FunctionDef = tree
    else:
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name == spec['scope']]
        empty = ast.parse('def f(): pass').body[0]
        assert isinstance(empty, ast.FunctionDef)
        if (len(functions) != 1 or functions[0].decorator_list
                or ast.dump(functions[0].args) != ast.dump(empty.args)):
            raise ValueError('refit scope must be one undecorated zero-argument function')
        scope = functions[0]
    _replacement_factory(spec, tree, scope)
    _population_site(spec, tree, scope)
    parents = {child: node for node in ast.walk(scope) for child in ast.iter_child_nodes(node)}
    calls = [node for node in ast.walk(scope) if isinstance(node, ast.Call)]
    sites = {}
    for role, position in spec['call_sites'].items():
        found = [node for node in calls if _position(node) == _site(position)]
        if len(found) != 1:
            raise ValueError('refit call site is absent or ambiguous: ' + role)
        ancestor: ast.AST = found[0]
        while ancestor in parents:
            ancestor = parents[ancestor]
            if (isinstance(ancestor, (ast.FunctionDef, ast.Lambda, ast.ClassDef))
                    and ancestor is not scope):
                raise ValueError('refit site belongs to another lexical scope')
        sites[role] = found[0]
    variables = spec['variables']
    for expression_value in variables.values():
        _expression(expression_value)
    if 'split' in spec:
        _split_site(spec, tree, scope, parents)
    else:
        for split, index in [('train', 'train_indices'), ('validation', 'validation_indices')]:
            for field, base in [('features', 'all_features'), ('target', 'all_target')]:
                expected = variables[base] + '[' + variables[index] + ']'
                actual = _expression(variables[split + '_' + field])
                if ast.dump(actual) != ast.dump(_expression(expected)):
                    raise ValueError('fit/held-out bindings must index the same full population')
    expected = {
        'preparation_capture': '_contract_capture(globals(), locals())',
        'fit': "_shared_fit({model}, {{'features': {{{key!r}: {train_features}}}, "
               "'target': {train_target}}}, _contract)",
        'heldout_predict': "_shared_predict({model}, {{'features': {{{key!r}: "
                           "{validation_features}}}, 'target': {validation_target}}}, _contract)",
        'refit': '{model}.fit({all_features}, {all_target})',
        'metric': '{metric_symbol}({validation_target}, {validation_prediction})',
        'test_predict': '{model}.predict_proba({test_features})',
    }
    for role, expression in expected.items():
        expression = expression.format(**variables, key=spec['feature_key'],
                                       metric_symbol=spec['metric_symbol'])
        if ast.dump(sites[role]) != ast.dump(ast.parse(expression, mode='eval').body):
            raise ValueError('unsupported exact refit call binding: ' + role)
    for role in ('fit', 'refit', 'heldout_predict', 'test_predict'):
        if _parent(parents, _parent(parents, sites[role])) is not scope:
            # test predict has a probability-column subscript between call and assignment.
            prediction_parent = parents.get(sites[role])
            if (role != 'test_predict' or not isinstance(prediction_parent, ast.Subscript)
                    or _parent(parents, _parent(parents, prediction_parent)) is not scope):
                raise ValueError('refit role must execute once in the bound scope: ' + role)
    metric_parent = parents.get(sites['metric'])
    if isinstance(metric_parent, ast.Assign):
        if (len(metric_parent.targets) != 1 or not isinstance(metric_parent.targets[0], ast.Name)
                or metric_parent.targets[0].id != variables.get('metric')):
            raise ValueError('assigned native metric binding differs')
    elif isinstance(metric_parent, ast.FormattedValue):
        joined = _parent(parents, metric_parent)
        printing = _parent(parents, joined)
        if ('metric' in variables or not isinstance(joined, ast.JoinedStr)
                or not isinstance(printing, ast.Call) or not isinstance(printing.func, ast.Name)
                or printing.func.id != 'print' or metric_parent.value is not sites['metric']
                or _parent(parents, _parent(parents, printing)) is not scope):
            raise ValueError('inline metric must be the original direct print f-string call')
    else:
        raise ValueError('unsupported native metric consumer')
    for role, variable in [('heldout_predict', 'validation_prediction'),
                           ('test_predict', 'test_prediction')]:
        value: ast.AST = sites[role]
        if role == 'test_predict':
            value = parents[value]
            expected_slice = ast.parse('p[:, 1]', mode='eval').body
            if (not isinstance(value, ast.Subscript)
                    or not isinstance(expected_slice, ast.Subscript)
                    or ast.dump(value.slice) != ast.dump(expected_slice.slice)):
                raise ValueError('test prediction must retain the native probability column')
        assignment = parents.get(value)
        if (not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1
                or not isinstance(assignment.targets[0], ast.Name)
                or assignment.targets[0].id != variables[variable]):
            raise ValueError('native prediction assignment changed')
    for role in ('output', 'output_copy'):
        call = sites[role]
        if (ast.unparse(call.func) != variables['output_frame'] + '.to_csv'
                or len(call.args) != 1 or len(call.keywords) != 1
                or call.keywords[0].arg != 'index'
                or not isinstance(call.keywords[0].value, ast.Constant)
                or call.keywords[0].value.value is not False):
            raise ValueError('refit output must use the bound dataframe and index=False')
    expected_calls = {'_shared_fit': {'fit'}, '_shared_predict': {'heldout_predict'},
                      spec['metric_symbol']: {'metric'}, variables['model'] + '.fit': {'refit'},
                      variables['model'] + '.predict_proba': {'test_predict'},
                      variables['output_frame'] + '.to_csv': {'output', 'output_copy'}}
    for name, roles in expected_calls.items():
        if {id(node) for node in calls if ast.unparse(node.func) == name} != {
                id(sites[role]) for role in roles}:
            raise ValueError('additional unbound native call: ' + name)
    for attribute, roles in [('fit', {'refit'}), ('predict_proba', {'test_predict'}),
                             ('to_csv', {'output', 'output_copy'})]:
        if {id(node) for node in calls if isinstance(node.func, ast.Attribute)
                and node.func.attr == attribute} != {id(sites[role]) for role in roles}:
            raise ValueError('additional estimator/output site is outside the refit profile')
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    required_imports = [('sklearn.metrics', 'roc_auc_score', spec['metric_symbol']),
                        ('sklearn.ensemble', spec['estimator'], spec['estimator'])]
    for module, name, alias in required_imports:
        if not any(node.module == module and any(item.name == name and
                   (item.asname or item.name) == alias for item in node.names) for node in imports):
            raise ValueError('refit dependency must have an exact declared library import')
    return sites


class RefitProgramObserver(NativeProgramObserver):
    """Observe one original split, same-model full refit and exactly two CSV writes."""

    validate = staticmethod(validate_refit_sites)

    def __init__(self, submission: dict[str, Any], context: dict[str, Any], rng: Any) -> None:
        super().__init__(submission, context, rng)
        if not any(item['name'] == 'scikit-learn' for item in submission['dependencies']):
            raise ValueError('refit requires a declared installed scikit-learn dependency')
        self.estimator = getattr(importlib.import_module('sklearn.ensemble'),
                                 self.spec['estimator'])
        self.fit_function = self.estimator.fit
        self.predict_function = self.estimator.predict_proba
        self.metric_function = importlib.import_module('sklearn.metrics').roc_auc_score
        if (self.estimator.__name__ != self.spec['estimator']
                or not self.estimator.__module__.startswith('sklearn.')):
            raise ValueError('declared estimator export was rebound')
        for name in ('fit', 'predict_proba'):
            owner = next(cls for cls in self.estimator.__mro__ if name in vars(cls))
            function = getattr(self.estimator, name)
            if not _has_qualname(_leaf(function).__code__, owner.__qualname__ + '.' + name):
                raise ValueError('estimator method does not match its owned class definition')
        if not _has_qualname(_leaf(self.metric_function).__code__, 'roc_auc_score'):
            raise ValueError('native AUC export was rebound to another dependency function')
        self.functions = {'refit': self.fit_function, 'test_predict': self.predict_function,
                          'metric': self.metric_function}
        self.auth = {name: _owned_function(function) for name, function in self.functions.items()}
        self.scope_code: CodeType | None = None
        self.output_paths = [(Path(context['paths'][root]) / self.spec[field]).resolve()
                             for root, field in [('output_dir', 'output_csv'),
                                                 ('scratch_dir', 'secondary_output_csv')]]
        if len(set(self.output_paths)) != 2:
            raise ValueError('refit requires two distinct private output destinations')
        self.output_receipts: list[dict[str, Any]] = []
        self.test_input: dict[str, Any] | None = None
        self.split_frames: dict[int, dict[str, Any]] = {}
        self.split_records: dict[str, dict[str, Any]] = {}
        self.split_phase: str | None = None
        self.population_profile: dict[str, Any] | None = None
        if 'population_selection' in self.spec:
            tree = ast.parse(self.pin.program_path.read_bytes())
            scope = (tree if self.spec['scope'] == '<module>' else next(
                node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == self.spec['scope']))
            self.population_profile = _population_site(self.spec, tree, scope)
        self.population_frames: dict[int, dict[str, Any]] = {}
        self.population_records: dict[str, dict[str, Any]] = {}
        self.replacement: dict[str, Any] | None = None
        self.replacement_model: Any = None
        self.replacement_init: FunctionType | None = None
        self.replacement_auth: Any = None
        if self.spec.get('replacement_estimator'):
            constructor = self.estimator.__init__
            if (type(self.estimator) not in {type, ABCMeta}
                    or type(self.estimator).__call__ is not type.__call__
                    or self.estimator.__new__ is not object.__new__
                    or not isinstance(constructor, FunctionType)
                    or not _constructor_closure(constructor, self.estimator)
                    or hasattr(constructor, '__wrapped__')
                    or hasattr(constructor, '__signature__')
                    or not _has_qualname(constructor.__code__,
                                         self.estimator.__qualname__ + '.__init__')):
                raise ValueError('replacement requires the exact ordinary installed constructor')
            self.replacement_init = constructor
            self.replacement_auth = _owned_function(constructor)

    def _begin_replacement(self, frame: FrameType, parent: FrameType,
                           values: dict[str, Any]) -> None:
        binding = self.spec['replacement_estimator']
        factory = values[binding['factory']]
        compiled, _ = _compiled(self.pin.program_path, self.pin.program_sha256)
        codes = [code for code in compiled.co_consts if isinstance(code, CodeType)
                 and code.co_name == binding['factory']]
        if (self.replacement is not None or self.replacement_model is not None
                or len(codes) != 1 or not isinstance(factory, FunctionType)
                or frame.f_code is not factory.__code__
                or _code_sha256(frame.f_code) != _code_sha256(codes[0])
                or factory.__globals__ is not parent.f_globals or factory.__closure__
                or factory.__defaults__ is not None or factory.__kwdefaults__ is not None
                or values[self.spec['estimator']] is not self.estimator
                or frame.f_globals[self.spec['estimator']] is not self.estimator):
            raise ValueError('replacement factory/caller/class binding changed')
        tree = ast.parse(self.pin.program_path.read_bytes())
        definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                          and node.name == binding['factory'])
        returned = definition.body[0]
        assert isinstance(returned, ast.Return) and isinstance(returned.value, ast.Call)
        kwargs = {}
        for keyword in returned.value.keywords:
            assert keyword.arg is not None
            value = keyword.value
            if isinstance(value, ast.Name):
                global_name = value.id
                assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                                  and any(isinstance(target, ast.Name) and target.id == global_name
                                          for target in node.targets))
                literal = ast.literal_eval(assignment.value)
                if _constant(frame.f_globals[global_name]) != _constant(literal):
                    raise ValueError('replacement constructor global changed from pinned literal')
            else:
                literal = ast.literal_eval(value)
            kwargs[keyword.arg] = literal
        self.replacement = {'frame': id(frame), 'caller': id(parent), 'failed': False,
                            'constructor_site': _position(returned.value), 'kwargs': kwargs,
                            'constructor_returned': False, 'model': None,
                            'factory_code_sha256': _code_sha256(frame.f_code),
                            'rng_before': self.rng()}

    def _observe_replacement(self, frame: FrameType, event: str, arg: Any) -> bool:
        record = self.replacement
        if record is None:
            return False
        parent = frame.f_back
        constructor = self.replacement_init
        assert constructor is not None
        if event == 'call' and parent is not None and id(parent) == record['frame']:
            instruction = _instruction(parent)
            position = call_position(parent.f_code, instruction) if instruction else None
            if (record['model'] is not None or frame.f_code is not constructor.__code__
                    or position is None
                    or (position[0], position[2], position[1], position[3])
                    != record['constructor_site']
                    or type(self.estimator) not in {type, ABCMeta}
                    or type(self.estimator).__call__ is not type.__call__
                    or self.estimator.__new__ is not object.__new__
                    or self.estimator.__init__ is not constructor
                    or not _constructor_closure(constructor, self.estimator)
                    or hasattr(constructor, '__signature__')
                    or _owned_function(constructor) != self.replacement_auth):
                raise ValueError('replacement did not enter its exact installed constructor')
            model = frame.f_locals.get('self')
            if type(model) is not self.estimator or model is self.state.model:
                raise ValueError('replacement constructor must create a fresh exact estimator')
            expected = inspect.signature(constructor).bind(model, **record['kwargs'])
            expected.apply_defaults()
            if any(name != 'self' and _constant(frame.f_locals.get(name)) != _constant(value)
                   for name, value in expected.arguments.items()):
                raise ValueError('replacement constructor actual arguments differ')
            record['constructor_frame'], record['model'] = id(frame), model
            return True
        if id(frame) not in {record['frame'], record.get('constructor_frame')}:
            return False
        if event == 'exception':
            record['failed'] = True
        if event == 'return':
            instruction = _instruction(frame)
            normal = (not record['failed'] and instruction
                      and instruction.opname in {'RETURN_VALUE', 'RETURN_CONST'})
            if id(frame) == record.get('constructor_frame'):
                record['constructor_returned'] = bool(normal and arg is None)
            else:
                if (not normal or not record['constructor_returned'] or arg is not record['model']
                        or parent is None or id(parent) != record['caller']):
                    raise ValueError('replacement constructor/factory did not return a fresh model')
                values = {**parent.f_globals, **parent.f_locals}
                verify_native_batch(self.bindings['refit'], self._full_batch(values),
                                    self.state.model, _rows(self._value(values, 'row_ids')))
                self.bindings['refit'] = replace(self.bindings['refit'], model=arg)
                self.replacement_model = arg
                self.evidence['replacement'] = {
                    'factory_code_sha256': record['factory_code_sha256'],
                    'constructor_code_sha256': _code_sha256(constructor.__code__),
                    'constructor_kwargs': record['kwargs'], 'fresh_instance': True,
                    'returned': True, 'rng_before': record['rng_before'], 'rng_after': self.rng()}
                self.completed.append('replacement')
                self.replacement = None
        return True

    def _population_csv(self) -> Path:
        resource = next(item for item in self.submission['resources']
                        if item['name'] == self.spec['resource'])
        return Path(resource['path'], self.spec['train_csv']).resolve()

    def _verify_population(self, values: dict[str, Any], phase: str) -> None:
        import numpy as np

        record = self.population_records.get(phase)
        if record is None:
            raise ValueError('native capped split was not observed in this phase')
        selected = values[self.spec['population_selection']['selected_indices']]
        if _array_binding(selected, len(record['selected'])) != record['selected_binding']:
            raise ValueError('native cap indices changed after their authenticated return')
        indices = record['ordered']
        rows = record['csv_rows']
        ids = tuple(rows[index][self.spec['id_column']] for index in indices)
        target = np.asarray([float(rows[index][self.spec['target_column']]) for index in indices])
        if (_rows(self._value(values, 'row_ids')) != ids
                or not np.array_equal(self._value(values, 'all_target'), target)):
            raise ValueError('native capped IDs/targets do not follow actual sorted selection')
        if hashlib.sha256(self._population_csv().read_bytes()).hexdigest() != record['csv_sha256']:
            raise ValueError('full source CSV changed after native population selection')
        self.evidence['native_population'][phase].update(
            selected_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            selected_target_sha256=_array_binding(
                self._value(values, 'all_target'), len(ids)).sha256)

    def _observe_population(self, frame: FrameType, event: str, arg: Any) -> bool:
        key, parent = id(frame), frame.f_back
        binding = self.spec['population_selection']
        if key not in self.population_frames and not (
                event == 'call' and parent is not None and (
                    id(parent) in self.population_frames or id(parent) in self.active
                    and _at(parent, binding['call_site']))):
            return False
        import numpy as np

        pd = importlib.import_module('pandas')

        if event == 'call' and parent is not None and id(parent) in self.active:
            phase = self.active[id(parent)]['phase']
            if phase in self.population_records or self.population_frames:
                raise ValueError('native capped split repeated or nested')
            values = {**parent.f_globals, **parent.f_locals}
            function = values[binding['symbol']]
            module = sys.modules.get('sklearn.model_selection')
            if (module is None or getattr(module, 'train_test_split', None) is not function
                    or not isinstance(function, FunctionType)
                    or not _has_qualname(_leaf(function).__code__, 'train_test_split')
                    or frame.f_code is not function.__code__):
                raise ValueError('native capped split callable was replaced')
            assert self.population_profile is not None
            settings = self.population_profile['constants']
            if any(type(values[name]) is not int or values[name] != expected
                   for name, expected in settings.values()):
                raise ValueError('native cap/seed changed from pinned source literals')
            labels = values[binding['frame']]
            rows = super()._csv(self._population_csv())
            ids = tuple(row[self.spec['id_column']] for row in rows)
            if (type(labels) is not pd.DataFrame or labels.attrs
                    or list(labels.columns) != [self.spec['id_column'], self.spec['target_column']]
                    or type(labels.index) is not pd.RangeIndex
                    or (labels.index.start, labels.index.stop, labels.index.step) !=
                    (0, len(rows), 1)
                    or len(set(ids)) != len(ids) or len(rows) <= settings['train_size'][1]
                    or tuple(labels[self.spec['id_column']]) != ids
                    or not np.array_equal(labels[self.spec['target_column']].to_numpy(),
                        [float(row[self.spec['target_column']]) for row in rows])):
                raise ValueError('native cap input is not the complete original CSV population')
            functions = [function]
            while hasattr(functions[-1], '__wrapped__'):
                functions.append(functions[-1].__wrapped__)
            record = {'phase': phase, 'functions': functions, 'auth': _owned_function(function),
                      'csv_rows': rows, 'csv_sha256': hashlib.sha256(
                          self._population_csv().read_bytes()).hexdigest(),
                      'target_binding': _array_binding(
                          labels[self.spec['target_column']].to_numpy(), len(rows)),
                      'count': len(rows), 'cap': settings['train_size'][1],
                      'seed': settings['random_state'][1], 'returned': None, 'failed': False,
                      'rng_before': self.rng()}
            self.population_frames[key] = {'record': record, 'level': 0}
            return True
        if event == 'call' and parent is not None and id(parent) in self.population_frames:
            ancestor = self.population_frames[id(parent)]
            record, level = ancestor['record'], ancestor['level'] + 1
            if (level < len(record['functions'])
                    and frame.f_code is record['functions'][level].__code__):
                self.population_frames[key] = {'record': record, 'level': level}
                return True
        current = self.population_frames.get(key)
        if current is None:
            return False
        record, level = current['record'], current['level']
        if event == 'exception':
            record['failed'] = True
        if event != 'return':
            return True
        instruction = _instruction(frame)
        if (record['failed'] or instruction is None
                or instruction.opname not in {'RETURN_VALUE', 'RETURN_CONST'}):
            raise ValueError('native capped split did not return normally')
        if level == len(record['functions']) - 1:
            values = frame.f_locals
            arrays = values.get('arrays')
            train: Any = values.get('train')
            other: Any = values.get('test')
            if (not isinstance(arrays, (tuple, list)) or len(arrays) != 1
                    or type(arrays[0]) is not np.ndarray or arrays[0].ndim != 1
                    or arrays[0].dtype.kind not in 'iu'
                    or arrays[0].tolist() != list(range(record['count']))
                    or any(type(index) is not np.ndarray or index.ndim != 1
                           or index.dtype.kind not in 'iu' for index in (train, other))
                    or sorted(np.concatenate((train, other)).tolist()) !=
                    list(range(record['count'])) or len(train) != record['cap']
                    or type(arg) is not list or len(arg) != 2
                    or type(values.get('train_size')) is not int
                    or values.get('train_size') != record['cap']
                    or values.get('test_size') is not None
                    or type(values.get('random_state')) is not int
                    or values.get('random_state') != record['seed']
                    or values.get('shuffle') is not True
                    or _array_binding(values.get('stratify'), record['count']) !=
                    record['target_binding']):
                raise ValueError('native cap lacks exact full-population index/settings provenance')
            for returned, index in zip(arg, (train, other), strict=True):
                if (_array_binding(returned, len(index)) !=
                        _array_binding(arrays[0][index], len(index))):
                    raise ValueError('native cap result differs from its actual selected indices')
            record.update(returned=arg, selected=train.copy(),
                          ordered=tuple(sorted(train.tolist())),
                          selected_binding=_array_binding(arg[0], len(train)))
            record['selected'].setflags(write=False)
        elif arg is not record['returned']:
            raise ValueError('native capped split decorator replaced its return')
        self.population_frames.pop(key)
        if level == 0:
            if _owned_function(record['functions'][0]) != record['auth']:
                raise ValueError('native capped split callable changed during execution')
            record['rng_after'] = self.rng()
            if any(record[name]['errors'] for name in ('rng_before', 'rng_after')):
                raise ValueError('native capped split RNG boundary is unavailable')
            phase = record['phase']
            if phase == 'entrypoint':
                before = self.population_records.get('preparation')
                fields = ('csv_sha256', 'target_binding', 'cap', 'seed',
                          'selected_binding', 'ordered')
                if before is None or any(record[name] != before[name] for name in fields):
                    raise ValueError('native capped population changed between actual phases')
                if any(record[name]['state_sha256'] != before[name]['state_sha256']
                       for name in ('rng_before', 'rng_after')):
                    raise ValueError('native capped split RNG chronology differs between phases')
            self.population_records[phase] = record
            self.evidence.setdefault('native_population', {})[phase] = {
                'scope': 'actual authenticated native capped indices; full candidate CSV untouched',
                'full_csv_sha256': record['csv_sha256'], 'full_csv_rows': record['count'],
                'selected_rows': record['cap'],
                'selected_indices_b64': base64.b64encode(record['selected'].tobytes()).decode(),
                'selected_indices_dtype': str(record['selected'].dtype),
                'sorted_indices_sha256': hashlib.sha256(
                    json.dumps(record['ordered']).encode()).hexdigest(),
                'selected_indices_sha256': record['selected_binding'].sha256,
                'target_sha256': record['target_binding'].sha256,
                'rng_before': record['rng_before'], 'rng_after': record['rng_after']}
        return True

    def _csv(self, path: Path) -> list[dict[str, str]]:
        rows = super()._csv(path)
        if ('population_selection' not in self.spec
                or path.resolve() != self._population_csv()):
            return rows
        record = self.population_records.get('entrypoint')
        if (record is None
                or hashlib.sha256(path.read_bytes()).hexdigest() != record['csv_sha256']):
            raise ValueError('selected CSV evidence requires the unchanged authenticated full CSV')
        # This is checker-owned comparison data; candidate reads always receive the complete CSV.
        return [rows[index] for index in record['ordered']]

    def _value(self, values: dict[str, Any], name: str) -> Any:
        import numpy as np

        if 'split' in self.spec and name in ('train_indices', 'validation_indices'):
            if self.split_phase is None or self.split_phase not in self.split_records:
                raise ValueError('native array split indices have not been observed')
            return self.split_records[self.split_phase][name]
        node = _expression(self.spec['variables'][name])
        if isinstance(node, ast.Name):
            return values[node.id]
        assert isinstance(node, ast.Subscript)
        assert isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Name)
        matrix, index = values[node.value.id], values[node.slice.id]
        if (type(matrix) is not np.ndarray or type(index) is not np.ndarray
                or index.ndim != 1 or index.dtype.kind not in 'iu'):
            raise ValueError('indexed refit binding requires actual ndarray/integer indices')
        return matrix[index]

    def _capture(self, values: dict[str, Any]) -> None:
        if 'population_selection' in self.spec:
            self._verify_population(values, 'preparation')
        if 'split' in self.spec:
            self._verify_split_values(values)
        super()._capture(values)
        model = self._value(values, 'model')
        if (type(model) is not self.estimator or 'fit' in vars(model)
                or 'predict_proba' in vars(model)):
            raise ValueError('native estimator differs from the declared dependency class')
        self.bindings['refit'] = capture_native_batch('fit', self._full_batch(values),
                                                     model, self.prepared['ids'])

    def _full_batch(self, values: dict[str, Any]) -> dict[str, Any]:
        return {'features': {self.spec['feature_key']: self._value(values, 'all_features')},
                'target': self._value(values, 'all_target')}

    def _metric_matches(self, values: dict[str, Any]) -> bool:
        return 'metric' not in self.spec['variables'] or super()._metric_matches(values)

    def _verify_split_values(self, values: dict[str, Any]) -> None:
        if self.split_phase is None or self.split_phase not in self.split_records:
            raise ValueError('native array split did not complete')
        record = self.split_records[self.split_phase]
        if _rows(self._value(values, 'row_ids')) != record['ids']:
            raise ValueError('native array split row IDs changed')
        for name, bound in record['full_bindings'].items():
            if _array_binding(self._value(values, name), len(record['ids'])) != bound:
                raise ValueError('native array split full population changed')
        names = ('train_features', 'validation_features', 'train_target', 'validation_target')
        for name, original, bound in zip(
                names, record['returned'], record['bindings'], strict=True):
            value = self._value(values, name)
            if value is not original or _array_binding(value, bound.shape[0]) != bound:
                raise ValueError('native array split aliases changed after return')

    def _observe_split(self, frame: FrameType, event: str, arg: Any) -> bool:
        key, parent = id(frame), frame.f_back
        if key not in self.split_frames and not (
                event == 'call' and parent is not None and (
                    id(parent) in self.split_frames or id(parent) in self.active
                    and _at(parent, self.spec['split']['call_site']))):
            return False
        import numpy as np

        if event == 'call' and parent is not None and id(parent) in self.active:
            active = self.active[id(parent)]
            if not _at(parent, self.spec['split']['call_site']):
                return False
            phase = active['phase']
            if phase in self.split_records or self.split_frames:
                raise ValueError('native array split repeated or nested')
            values = {**parent.f_globals, **parent.f_locals}
            function = values[self.spec['split']['symbol']]
            module = sys.modules.get('sklearn.model_selection')
            if (module is None or getattr(module, 'train_test_split', None) is not function
                    or not isinstance(function, FunctionType)
                    or not _has_qualname(_leaf(function).__code__, 'train_test_split')
                    or frame.f_code is not function.__code__):
                raise ValueError('native array split callable was replaced')
            functions = [function]
            while hasattr(functions[-1], '__wrapped__'):
                functions.append(functions[-1].__wrapped__)
            ids = _rows(self._value(values, 'row_ids'))
            arrays = [self._value(values, name) for name in ('all_features', 'all_target')]
            if any(type(value) is not np.ndarray for value in arrays):
                raise ValueError('native split array profile requires exact NumPy arrays')
            record = {'phase': phase, 'functions': functions, 'auth': _owned_function(function),
                      'ids': ids, 'arrays': arrays, 'returned': None, 'failed': False,
                      'rng_before': self.rng(), 'full_bindings': {
                          name: _array_binding(value, len(ids)) for name, value in
                          zip(('all_features', 'all_target'), arrays, strict=True)}}
            self.split_frames[key] = {'record': record, 'level': 0}
            return True
        if event == 'call' and parent is not None and id(parent) in self.split_frames:
            ancestor = self.split_frames[id(parent)]
            record, level = ancestor['record'], ancestor['level'] + 1
            if (level < len(record['functions'])
                    and frame.f_code is record['functions'][level].__code__):
                self.split_frames[key] = {'record': record, 'level': level}
                return True
        current = self.split_frames.get(key)
        if current is None:
            return False
        record, level = current['record'], current['level']
        if event == 'exception':
            record['failed'] = True
        if event != 'return':
            return True
        instruction = _instruction(frame)
        if (record['failed'] or instruction is None
                or instruction.opname not in {'RETURN_VALUE', 'RETURN_CONST'}):
            raise ValueError('native array split did not return normally')
        if level == len(record['functions']) - 1:
            values = frame.f_locals
            returned_arrays = values.get('arrays')
            train: Any = values.get('train')
            valid: Any = values.get('test')
            if (not isinstance(returned_arrays, (list, tuple)) or len(returned_arrays) != 2
                    or any(a is not b for a, b in zip(
                        returned_arrays, record['arrays'], strict=True))
                    or any(type(index) is not np.ndarray or index.ndim != 1
                           or index.dtype.kind not in 'iu' for index in (train, valid))
                    or sorted(np.concatenate((train, valid)).tolist()) !=
                    list(range(len(record['ids'])))
                    or type(arg) is not list or len(arg) != 4):
                raise ValueError('native array split lacks exact full-population index provenance')
            if (values.get('stratify') is not returned_arrays[1]
                    or type(values.get('random_state')) is not int
                    or values.get('shuffle') is not True or values.get('train_size') is not None):
                raise ValueError('native array split runtime settings differ from its profile')
            bindings = []
            for value, full, index in zip(
                    arg, (returned_arrays[0], returned_arrays[0],
                          returned_arrays[1], returned_arrays[1]),
                    (train, valid, train, valid), strict=True):
                bound = _array_binding(value, len(index))
                if full is None or bound != _array_binding(full[index], len(index)):
                    raise ValueError('native split result differs from actual selected indices')
                bindings.append(bound)
            record.update(returned=arg, bindings=bindings, train_indices=train.copy(),
                          validation_indices=valid.copy(), test_size=values['test_size'],
                          random_state=values['random_state'])
            record['train_indices'].setflags(write=False)
            record['validation_indices'].setflags(write=False)
        elif arg is not record['returned']:
            raise ValueError('native split decorator replaced its returned arrays')
        self.split_frames.pop(key)
        if level == 0:
            if _owned_function(record['functions'][0]) != record['auth']:
                raise ValueError('native split callable changed during execution')
            record['rng_after'] = self.rng()
            if any(record[name]['errors'] for name in ('rng_before', 'rng_after')):
                raise ValueError('native split RNG boundary is unavailable')
            phase = record['phase']
            if phase == 'entrypoint':
                before = self.split_records.get('preparation')
                if before is None or any(record[name] != before[name] for name in (
                        'ids', 'full_bindings', 'bindings', 'test_size', 'random_state')):
                    raise ValueError('native split populations/settings changed between phases')
                for name in ('train_indices', 'validation_indices'):
                    if _array_binding(record[name], len(record[name])) != _array_binding(
                            before[name], len(before[name])):
                        raise ValueError('native split selected a different ordered partition')
                if any(record[name]['state_sha256'] != before[name]['state_sha256']
                       for name in ('rng_before', 'rng_after')):
                    raise ValueError('native split RNG chronology differs between phases')
            self.split_records[phase] = record
            self.split_phase = phase
            self.evidence.setdefault('native_split', {})[phase] = {
                'scope': 'authenticated installed split return with actual selected indices',
                'source': record['functions'][-1].__code__.co_filename,
                'source_sha256': hashlib.sha256(Path(
                    record['functions'][-1].__code__.co_filename).read_bytes()).hexdigest(),
                'train_indices_sha256': _array_binding(
                    record['train_indices'], len(record['train_indices'])).sha256,
                'validation_indices_sha256': _array_binding(
                    record['validation_indices'], len(record['validation_indices'])).sha256,
                'train_rows': len(record['train_indices']),
                'validation_rows': len(record['validation_indices']),
                'rng_before': record['rng_before'], 'rng_after': record['rng_after']}
        return True

    def observe(self, frame: FrameType, event: str, arg: Any) -> bool:
        if 'population_selection' in self.spec and self._observe_population(frame, event, arg):
            return True
        if self._observe_replacement(frame, event, arg):
            return True
        if 'split' in self.spec and self._observe_split(frame, event, arg):
            return True
        key, parent = id(frame), frame.f_back
        if (event == 'call' and frame.f_code.co_name == '<module>'
                and parent is not None and parent.f_code.co_filename == str(self.pin.loader_path)
                and parent.f_code.co_name == self.pin.loader_function):
            result = super().observe(frame, event, arg)
            self.active[key]['module'] = True
            if self.spec['scope'] != '<module>':
                codes = [code for code in frame.f_code.co_consts
                         if isinstance(code, CodeType) and code.co_name == self.spec['scope']]
                if len(codes) != 1:
                    raise ValueError('native scope recursive code is ambiguous')
                self.scope_code = codes[0]
            return result
        if (event == 'call' and parent is not None and id(parent) in self.active
                and self.scope_code is not None and frame.f_code.co_name == self.spec['scope']):
            record = self.active[id(parent)]
            if (not record.get('module') or _code_sha256(frame.f_code) !=
                    _code_sha256(self.scope_code) or frame.f_globals is not parent.f_globals
                    or getattr(parent.f_globals.get(self.spec['scope']), '__code__', None)
                    is not frame.f_code):
                raise ValueError('native main scope/caller identity changed')
            self.active[key] = {'phase': record['phase'], 'module': False}
            frame.f_trace_opcodes = record['phase'] == 'preparation'
            return True
        if key in self.active:
            record = self.active[key]
            selected = self.spec['scope'] == '<module>' or not record.get('module')
            if (selected and event == 'opcode' and record['phase'] == 'preparation'
                    and _at(frame, self.spec['call_sites']['preparation_capture'])):
                self._capture({**frame.f_globals, **frame.f_locals})
            if event == 'exception':
                record['failed'] = True
            if event == 'return':
                instruction = _instruction(frame)
                if record['phase'] == 'entrypoint':
                    if (record.get('failed') or not instruction
                            or instruction.opname not in {'RETURN_VALUE', 'RETURN_CONST'}):
                        self.errors.append('native scope did not return normally')
                    elif selected:
                        self.full_values = {**frame.f_globals, **frame.f_locals}
                        self.completed.append('scope_return')
                    if record.get('module') and not record.get('failed') and instruction \
                            and instruction.opname in {'RETURN_VALUE', 'RETURN_CONST'}:
                        self.completed.append('program_return')
                self.active.pop(key)
            return True
        if event == 'call' and parent is not None and id(parent) in self.active:
            record = self.active[id(parent)]
            if record['phase'] != 'entrypoint':
                return False
            roles = ['fit', 'heldout_predict', 'metric',
                     *(['replacement'] if self.spec.get('replacement_estimator') else []),
                     'refit', 'test_predict',
                     'output', 'output_copy']
            matching = [role for role in roles if _at(parent,
                        self.spec['replacement_estimator']['call_site'] if role == 'replacement'
                        else self.spec['call_sites'][role])]
            if not matching:
                return False
            values = {**parent.f_globals, **parent.f_locals}
            pending = [role for role in roles if role not in self.completed]
            if not pending or pending[0] not in matching:
                raise ValueError('native refit roles were repeated, skipped or reordered')
            role = pending[0]
            if role == 'replacement':
                self._begin_replacement(frame, parent, values)
                return True
            if role in {'fit', 'heldout_predict'}:
                function = self.state.functions['fit' if role == 'fit' else 'predict']
            elif role in self.functions:
                function = self.functions[role]
                if _owned_function(function) != self.auth[role]:
                    raise ValueError('native dependency callable changed')
                if role == 'metric' and values[self.spec['metric_symbol']] is not function:
                    raise ValueError('native metric alias was replaced')
                if role in {'refit', 'test_predict'}:
                    method = getattr(self._value(values, 'model'),
                                     'fit' if role == 'refit' else 'predict_proba')
                    if getattr(method, '__func__', None) is not function:
                        raise ValueError('native estimator method was replaced')
            else:
                function = self._value(values, 'output_frame').to_csv
            if frame.f_code is not getattr(function, '__code__', None):
                raise ValueError('native refit call did not enter its authenticated callee')
            arguments = _arguments(frame, output=role in {'output', 'output_copy'})
            if role in {'fit', 'heldout_predict'}:
                if 'population_selection' in self.spec:
                    self._verify_population(values, 'entrypoint')
                if 'split' in self.spec:
                    self._verify_split_values(values)
                if len(arguments) != 3 or arguments[2] is not self.context:
                    raise ValueError('native shared call changed context/signature')
                split = 'fit' if role == 'fit' else 'heldout'
                indices = self._value(values, 'train_indices' if role == 'fit'
                                      else 'validation_indices')
                ids = _rows(self._value(values, 'row_ids'))
                selected_ids = tuple(ids[int(index)] for index in indices)
                self.evidence[role] = verify_native_batch(
                    self.bindings[split], arguments[1], arguments[0], selected_ids)
                if role == 'fit':
                    current = self.rng()
                    if (current['errors'] or self.prepared['rng']['errors']
                            or current['state_sha256'] != self.prepared['rng']['state_sha256']):
                        raise ValueError('native first-fit RNG differs from preparation')
                    self.evidence['native_first_fit_rng'] = current
            elif role == 'metric':
                if (self._value(values, 'validation_prediction') is not self.prediction
                        or self._prediction_digest(self.prediction) != self.prediction_digest):
                    raise ValueError('native metric bypassed its observed prediction')
                if len(arguments) < 2 or arguments[1] is not self.prediction:
                    raise ValueError('native metric consumed another prediction')
                verify_native_batch(self.bindings['heldout'],
                    {'features': self._batch(values, 'validation')['features'],
                     'target': arguments[0]}, self.state.model, self.prepared['heldout_ids'])
            elif role == 'refit':
                if 'population_selection' in self.spec:
                    self._verify_population(values, 'entrypoint')
                refit_model = (self.replacement_model if self.spec.get('replacement_estimator')
                               else self.state.model)
                if len(arguments) < 3 or refit_model is None or arguments[0] is not refit_model:
                    raise ValueError('native refit changed model/signature')
                self.evidence['refit'] = verify_native_batch(self.bindings['refit'],
                    {'features': {self.spec['feature_key']: arguments[1]},
                     'target': arguments[2]}, arguments[0], _rows(self._value(values, 'row_ids')))
            elif role == 'test_predict':
                refit_model = (self.replacement_model if self.spec.get('replacement_estimator')
                               else self.state.model)
                if (len(arguments) != 2 or refit_model is None or arguments[0] is not refit_model
                        or self._value(values, 'model') is not refit_model):
                    raise ValueError('native test prediction changed refitted model')
                if arguments[1] is not self._value(values, 'test_features'):
                    raise ValueError('native test prediction consumed another feature argument')
                ids = _rows(self._value(values, 'test_ids'))
                binding = _array_binding(arguments[1], len(ids))
                self.test_input = {'ids': ids, 'features': binding}
                self.evidence['test_input'] = {
                    'scope': 'actual full test argument at authenticated predict_proba entry',
                    'rows': len(ids), 'features_sha256': binding.sha256,
                    'shape': list(binding.shape), 'format': binding.format,
                    'strides': list(binding.strides), 'model_identity_matches': True}
            else:
                index = 0 if role == 'output' else 1
                if (len(arguments) < 2 or arguments[0] is not self._value(values, 'output_frame')
                        or not isinstance(arguments[1], (str, Path))
                        or Path(arguments[1]).resolve() != self.output_paths[index]):
                    raise ValueError('native output destination differs from the exact pair')
            self.calls[key] = {'role': role, 'failed': False, 'values': values}
            return True
        call = self.calls.get(key)
        if call is not None:
            if (event == 'return' and not call['failed']
                    and call['role'] in {'output', 'output_copy'}):
                index = 0 if call['role'] == 'output' else 1
                path = self.output_paths[index]
                if str(path) not in self.writes:
                    raise ValueError('native output call returned without its observed write')
                self.output_receipts.append({'path': str(path),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            return super().observe(frame, event, arg)
        return False

    def _suffix(self) -> dict[str, Any]:
        if self.full_values is None or self.test_input is None:
            raise ValueError('native test input call binding is missing')
        if 'population_selection' in self.spec:
            self._verify_population(self.full_values, 'entrypoint')
        ids = _rows(self._value(self.full_values, 'test_ids'))
        if (ids != self.test_input['ids'] or _array_binding(
                self._value(self.full_values, 'test_features'), len(ids)) !=
                self.test_input['features']):
            raise ValueError('native final test features/IDs differ from the actual call input')
        result = super()._suffix()
        if len(self.output_receipts) != 2:
            raise ValueError('both original CSV writes must complete')
        rows = []
        for path, receipt in zip(self.output_paths, self.output_receipts, strict=True):
            if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['sha256']:
                raise ValueError('native CSV changed after its completed write')
            with path.open(newline='') as stream:
                rows.append(list(csv.DictReader(stream)))
        if rows[0] != rows[1]:
            raise ValueError('native CSV outputs differ in full contents or row order')
        result['outputs'] = self.output_receipts
        result['full_refit'] = self.evidence['refit']
        if 'population_selection' in self.spec:
            result['native_population_selection'] = self.evidence['native_population']
        return result

    def result(self) -> dict[str, Any]:
        for role in ('refit', 'output_copy', 'scope_return'):
            if role not in self.completed:
                self.errors.append('required native refit role did not complete: ' + role)
        return super().result()
