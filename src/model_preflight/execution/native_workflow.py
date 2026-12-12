"""Observe an explicitly pinned CPU program; metadata never attests completion."""

from __future__ import annotations

import ast
import csv
import dis
import hashlib
import inspect
import math
import os
import sys
from bisect import bisect_right
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

from model_preflight.execution.pinned_workflow import (
    PinnedProgram,
    capture_native_batch,
    verify_native_batch,
    verify_pinned_execution,
)


def _position(node: Any) -> tuple[int, int, int, int]:
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset


def _site(value: dict[str, int]) -> tuple[int, int, int, int]:
    return value['line'], value['column'], value['end_line'], value['end_column']


@lru_cache(maxsize=128)
def _instructions(code: CodeType) -> tuple[tuple[int, ...], tuple[dis.Instruction, ...]]:
    instructions = tuple(dis.get_instructions(code))
    return tuple(item.offset for item in instructions), instructions


def _instruction(frame: FrameType) -> dis.Instruction | None:
    # f_lasti can name an inline CACHE while a called Python frame is active.
    offsets, instructions = _instructions(frame.f_code)
    index = bisect_right(offsets, frame.f_lasti) - 1
    return instructions[index] if index >= 0 else None


def _at(frame: FrameType, site: dict[str, int]) -> bool:
    instruction = _instruction(frame)
    if instruction is None or instruction.opname != 'CALL':
        return False
    position = getattr(instruction, 'positions', None)
    if position is None:
        return False
    return (position.lineno, position.col_offset, position.end_lineno,
            position.end_col_offset) == _site(site)


def _names(call: ast.Call) -> list[str]:
    return [node.id if isinstance(node, ast.Name) else '' for node in call.args]


def _rows(value: Any) -> tuple[str | int, ...]:
    values = value.tolist() if hasattr(value, 'tolist') else list(value)
    if not values or any(type(item) not in {str, int} for item in values):
        raise ValueError('row identities must be nonempty strings or integers')
    if len(set(values)) != len(values):
        raise ValueError('row identities must be unique')
    return tuple(values)


def _digest(value: Any, *, allow_nonfinite: bool = False) -> dict[str, Any]:
    import numpy as np

    array = np.asarray(value)
    if (array.dtype.kind not in 'biuf' or not array.size
            or (not allow_nonfinite and not np.isfinite(array).all())):
        raise ValueError('native numeric result must be nonempty and finite')
    return {'shape': list(array.shape), 'dtype': str(array.dtype),
            'sha256': hashlib.sha256(array.tobytes(order='C')).hexdigest()}


def validate_native_sites(spec: dict[str, Any]) -> dict[str, ast.Call]:
    """Check exact AST sites and direct names without importing candidate modules."""
    tree = ast.parse(Path(spec['program']['path']).read_bytes())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    sites = {}
    for role, site in spec['call_sites'].items():
        found = [node for node in calls if _position(node) == _site(site)]
        if len(found) != 1:
            raise ValueError('native call site is absent or ambiguous: ' + role)
        sites[role] = found[0]
    variables = spec['variables']
    capture = sites['preparation_capture']
    if (not isinstance(capture.func, ast.Name) or capture.func.id != '_contract_capture'
            or ast.dump(capture) != ast.dump(ast.parse(
                '_contract_capture(globals(), locals())', mode='eval').body)):
        raise ValueError('unsupported native preparation capture boundary')
    for role, function in [('fit', '_shared_fit'), ('heldout_predict', '_shared_predict')]:
        call = sites[role]
        split = 'train' if role == 'fit' else 'validation'
        expected = ast.parse(
            function + '(' + variables['model'] + ', {\'features\': {'
            + repr(spec['feature_key']) + ': ' + variables[split + '_features']
            + '}, \'target\': ' + variables[split + '_target'] + '}, _contract)', mode='eval'
        ).body
        if ast.dump(call) != ast.dump(expected):
            raise ValueError('unsupported native shared call binding: ' + role)
    metric = sites['metric']
    if (not isinstance(metric.func, ast.Name) or metric.func.id != spec['metric_symbol']
            or _names(metric) != [variables['validation_target'],
                                  variables['validation_prediction']] or metric.keywords):
        raise ValueError('metric must consume the exact native held-out target and prediction')
    test = sites['test_predict']
    if (not isinstance(test.func, ast.Attribute) or test.func.attr != 'predict_proba'
            or not isinstance(test.func.value, ast.Name)
            or test.func.value.id != variables['model']
            or _names(test) != [variables['test_features']] or test.keywords):
        raise ValueError('unsupported native test prediction binding')
    output = sites['output']
    if (not isinstance(output.func, ast.Attribute) or output.func.attr != 'to_csv'
            or not isinstance(output.func.value, ast.Name)
            or output.func.value.id != variables['output_frame']):
        raise ValueError('output must call the bound native dataframe to_csv')
    # The prediction variable must be the actual returned probability column.
    assignments = [(node.targets[0].id, node.value) for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name)]
    for role, variable in [('heldout_predict', 'validation_prediction'), ('metric', 'metric')]:
        if not any(name == variables[variable] and value is sites[role]
                   for name, value in assignments):
            raise ValueError('native result is not assigned directly: ' + role)
    expected_test = ast.parse('model.predict_proba(matrix)[:, 1]', mode='eval').body
    assert isinstance(expected_test, ast.Subscript)
    matching = [value for name, value in assignments
                if name == variables['test_prediction'] and isinstance(value, ast.Subscript)
                and value.value is test]
    if len(matching) != 1 or ast.dump(matching[0].slice) != ast.dump(expected_test.slice):
        raise ValueError('test prediction must retain the native probability column')
    return sites


class NativeProgramObserver:
    """Private full-buffer bindings are captured from verified execution frames."""

    validate = staticmethod(validate_native_sites)

    def __init__(self, submission: dict[str, Any], context: dict[str, Any],
                 rng: Callable[[], dict[str, Any]]) -> None:
        self.submission, self.context, self.rng = submission, context, rng
        self.spec = submission['workflow']['native_program']
        files = {item['path']: item['sha256'] for item in submission['code_files']}
        self.pin = PinnedProgram(
            Path(self.spec['loader']['path']), files[self.spec['loader']['path']],
            self.spec['loader']['symbol'], Path(self.spec['program']['path']),
            files[self.spec['program']['path']])
        self.sites = self.validate(self.spec)
        self.state: Any = None
        self.active: dict[int, dict[str, Any]] = {}
        self.calls: dict[int, dict[str, Any]] = {}
        self.prepared: dict[str, Any] = {}
        self.bindings: dict[str, Any] = {}
        self.evidence: dict[str, Any] = {}
        self.errors: list[str] = []
        self.executions: list[dict[str, Any]] = []
        self.completed: list[str] = []
        self.metric_failure = False
        self.prediction_failure = False
        self.metric_value: float | None = None
        self.prediction: Any = None
        self.prediction_digest: dict[str, Any] | None = None
        self.test_prediction_digest: dict[str, Any] | None = None
        self.test_probability: Any = None
        self.full_values: dict[str, Any] | None = None
        self.reads: dict[str, set[str]] = {'preparation': set(), 'entrypoint': set()}
        self.writes: set[str] = set()
        self.observing = False

    def start(self) -> None:
        self.observing = True

        def audit(event: str, args: tuple[Any, ...]) -> None:
            if not self.observing or not self.active or event != 'open':
                return
            filename, _mode, flags = args
            if not isinstance(filename, (str, bytes, os.PathLike)) or not isinstance(flags, int):
                return
            path = str(Path(os.fsdecode(filename)).resolve())
            if flags & (os.O_WRONLY | os.O_RDWR):
                self.writes.add(path)
            else:
                for record in self.active.values():
                    self.reads[record['phase']].add(path)

        sys.addaudithook(audit)

    def stop(self) -> None:
        self.observing = False

    def bind(self, state: Any) -> None:
        self.state = state
        if not self.bindings:
            self.errors.append('verified native preparation capture was not observed')
            return
        self.evidence['prepared_fit'] = verify_native_batch(
            self.bindings['fit'], state.batch, state.model, self.prepared['fit_ids'])

    def _value(self, values: dict[str, Any], name: str) -> Any:
        return values[self.spec['variables'][name]]

    def _batch(self, values: dict[str, Any], split: str) -> dict[str, Any]:
        return {'features': {self.spec['feature_key']: self._value(values, split + '_features')},
                'target': self._value(values, split + '_target')}

    def _capture(self, values: dict[str, Any]) -> None:
        if self.prepared:
            raise ValueError('multiple native preparation captures require separate bindings')
        import numpy as np

        ids = _rows(self._value(values, 'row_ids'))
        indices = [np.asarray(self._value(values, name))
                   for name in ('train_indices', 'validation_indices')]
        if (any(value.ndim != 1 or value.dtype.kind not in 'iu' for value in indices)
                or sorted(np.concatenate(indices).tolist()) != list(range(len(ids)))):
            raise ValueError('native fit/held-out indices do not partition the full population')
        fit_ids, heldout_ids = [tuple(ids[int(index)] for index in value) for value in indices]
        model = self._value(values, 'model')
        self.bindings = {
            'fit': capture_native_batch('fit', self._batch(values, 'train'), model, fit_ids),
            'heldout': capture_native_batch(
                'heldout', self._batch(values, 'validation'), model, heldout_ids)}
        self.prepared = {'ids': ids, 'fit_ids': fit_ids, 'heldout_ids': heldout_ids,
                         'target': _digest(self._value(values, 'all_target')), 'rng': self.rng()}
        self.evidence['preparation_rng'] = self.prepared['rng']

    def observe(self, frame: FrameType, event: str, arg: Any) -> bool:
        """Return true only for external frames whose exact return is being observed."""
        key = id(frame)
        parent = frame.f_back
        if (event == 'call' and frame.f_code.co_name == '<module>' and parent is not None
                and parent.f_code.co_filename == str(self.pin.loader_path)
                and parent.f_code.co_name == self.pin.loader_function):
            receipt = verify_pinned_execution(self.pin, frame)
            values = frame.f_globals
            if values.get('_contract') is not self.context:
                raise ValueError('native module used another execution context')
            collect = values.get('_contract_collect')
            if type(collect) is not bool:
                raise ValueError('native module has no exact preparation/execution phase')
            phase = 'preparation' if collect else 'entrypoint'
            if not collect and (self.state is None
                                or values.get('_contract_state') is not self.state):
                raise ValueError('native entrypoint used another prepared state')
            if not collect and any(item['phase'] == phase for item in self.executions):
                raise ValueError('multiple native entrypoints require separate bindings')
            self.active[key] = {'phase': phase}
            self.executions.append({**receipt, 'phase': phase})
            frame.f_trace_opcodes = phase == 'preparation'
        if key in self.active:
            phase = self.active[key]['phase']
            if event == 'opcode' and phase == 'preparation' and _at(
                    frame, self.spec['call_sites']['preparation_capture']):
                self._capture(frame.f_globals)
            if event == 'return':
                instruction = _instruction(frame)
                if phase == 'entrypoint' and instruction and instruction.opname == 'RETURN_VALUE':
                    self.full_values = dict(frame.f_globals)
                    self.completed.append('program_return')
                self.active.pop(key)
            return True
        if event == 'call' and parent is not None and id(parent) in self.active:
            record = self.active[id(parent)]
            if record['phase'] != 'entrypoint':
                return False
            values = parent.f_globals
            for role in ('fit', 'heldout_predict', 'metric', 'test_predict', 'output'):
                if not _at(parent, self.spec['call_sites'][role]):
                    continue
                if role in self.completed:
                    raise ValueError('native call was repeated: ' + role)
                if role in {'fit', 'heldout_predict'}:
                    function = self.state.functions['fit' if role == 'fit' else 'predict']
                elif role == 'metric':
                    function = values[self.spec['metric_symbol']]
                elif role == 'test_predict':
                    function = self._value(values, 'model').predict_proba
                else:
                    function = self._value(values, 'output_frame').to_csv
                if frame.f_code is not getattr(function, '__code__', None):
                    raise ValueError('native call did not enter its bound Python function: ' + role)
                self.calls[key] = {'role': role, 'failed': False, 'values': values}
                if role in {'fit', 'heldout_predict'}:
                    arguments = [frame.f_locals[name]
                                 for name in inspect.signature(function).parameters]
                    if len(arguments) != 3 or arguments[2] is not self.context:
                        raise ValueError('native shared call changed context/signature')
                    split = 'fit' if role == 'fit' else 'heldout'
                    ids = _rows(self._value(values, 'row_ids'))
                    index = self._value(values, 'train_indices' if role == 'fit'
                                        else 'validation_indices')
                    selected = tuple(ids[int(item)] for item in index)
                    self.evidence[role] = verify_native_batch(
                        self.bindings[split], arguments[1], arguments[0], selected)
                    if role == 'fit':
                        current = self.rng()
                        self.evidence['native_first_fit_rng'] = current
                        if (current['errors'] or self.prepared['rng']['errors']
                                or current['state_sha256'] != self.prepared['rng']['state_sha256']):
                            raise ValueError(
                                'native first-fit RNG differs from verified preparation')
                    elif 'fit' not in self.completed:
                        raise ValueError('native held-out prediction preceded completed fit')
                elif role == 'metric':
                    if ('heldout_predict' not in self.completed
                            or self._value(values, 'validation_prediction') is not self.prediction
                            or self._prediction_digest(self.prediction) != self.prediction_digest):
                        raise ValueError('native metric bypassed the observed held-out prediction')
                    verify_native_batch(self.bindings['heldout'], self._batch(values, 'validation'),
                                        self.state.model, self.prepared['heldout_ids'])
                elif role == 'test_predict':
                    if ('metric' not in self.completed
                            or self._value(values, 'model') is not self.state.model):
                        raise ValueError('native test prediction has no validated fitted model')
                elif 'test_predict' not in self.completed:
                    raise ValueError('native output preceded test prediction')
                return True
        call = self.calls.get(key)
        if call is not None:
            if event == 'exception':
                call['failed'] = True
            elif event == 'return':
                if call['failed']:
                    self.errors.append('native role raised before return: ' + call['role'])
                else:
                    role = call['role']
                    if role == 'heldout_predict':
                        if (self._prediction_digest(arg)['shape'] !=
                                [len(self.prepared['heldout_ids'])]):
                            raise ValueError('native held-out predictions have wrong full length')
                        self.prediction = arg
                        self.prediction_digest = self._prediction_digest(arg)
                    elif role == 'metric':
                        try:
                            self.metric_value = float(arg)
                            self.metric_failure = (getattr(arg, 'ndim', 0) != 0
                                                   or not math.isfinite(self.metric_value))
                        except (TypeError, ValueError, OverflowError):
                            self.metric_failure = True
                        if not self.metric_failure:
                            import numpy as np

                            if not np.isfinite(np.asarray(self.prediction)).all():
                                self.errors.append(
                                    'native metric consumed nonfinite intermediate predictions; '
                                    'postprocessing equivalence remains unproven')
                    elif role == 'test_predict':
                        self.test_probability = arg
                        self.test_prediction_digest = self._prediction_digest(arg[:, 1])
                    self.evidence.setdefault('observed_calls', []).append({
                        'role': role, 'program_path': str(self.pin.program_path),
                        'call_site': self.spec['call_sites'][role],
                        'callee_file': frame.f_code.co_filename,
                        'callee_qualname': getattr(
                            frame.f_code, 'co_qualname', frame.f_code.co_name),
                        'returned': True,
                        **({'actual_return_repr': repr(arg)} if role == 'metric' else {})})
                    self.completed.append(role)
                self.calls.pop(key)
            return True
        return False

    def _prediction_digest(self, value: Any) -> dict[str, Any]:
        # A returned intermediate may be sanitized by native code before consumption.
        # Its exact bytes remain bound; unsupported postprocessing stays unresolved.
        return _digest(value, allow_nonfinite=True)

    def _csv(self, path: Path) -> list[dict[str, str]]:
        with path.open(newline='') as handle:
            return list(csv.DictReader(handle))

    def _suffix(self) -> dict[str, Any]:
        import numpy as np

        if self.full_values is None:
            raise ValueError('native program did not return normally')
        values = self.full_values
        resource = next(item for item in self.submission['resources']
                        if item['name'] == self.spec['resource'])
        root = Path(resource['path']).resolve()
        train_path, sample_path = root / self.spec['train_csv'], root / self.spec['sample_csv']
        output_root = Path(self.context['paths']['output_dir']).resolve()
        output_path = (output_root / self.spec['output_csv']).resolve()
        if not output_path.is_relative_to(output_root):
            raise ValueError('native output escaped the private output directory')
        train, sample = self._csv(train_path), self._csv(sample_path)
        output = self._csv(output_path)
        id_column, target_column = self.spec['id_column'], self.spec['target_column']
        native_ids = _rows(self._value(values, 'row_ids'))
        native_test_ids = _rows(self._value(values, 'test_ids'))
        if (tuple(row[id_column] for row in train) != tuple(map(str, self.prepared['ids']))
                or native_ids != self.prepared['ids']
                or tuple(row[id_column] for row in sample) != tuple(map(str, native_test_ids))
                or tuple(row[id_column] for row in output) != tuple(map(str, native_test_ids))):
            raise ValueError('native train/test/output identities differ from full CSV order')
        if (_digest(self._value(values, 'all_target')) != self.prepared['target']
                or not np.array_equal(np.asarray([float(row[target_column]) for row in train]),
                                      self._value(values, 'all_target'))):
            raise ValueError('native full training labels differ from the real CSV')
        required_reads = {str(train_path.resolve()), str(sample_path.resolve())}
        if not required_reads <= self.reads['entrypoint'] or str(output_path) not in self.writes:
            raise ValueError('native CSV reads/output write were not observed')
        try:
            output_prediction = np.asarray([float(row[target_column]) for row in output])
        except ValueError:
            self.prediction_failure = True
            raise ValueError('native final CSV targets must be finite real values') from None
        if not np.isfinite(output_prediction).all():
            self.prediction_failure = True
            raise ValueError('native final CSV targets must be finite real values')
        # Estimators may handle missing features; predictions and labels must stay finite.
        test_features = _digest(self._value(values, 'test_features'), allow_nonfinite=True)
        prediction = self._value(values, 'test_prediction')
        test_prediction = self._prediction_digest(prediction)
        if (test_features['shape'][0] != len(sample)
                or test_prediction['shape'] != [len(sample)]
                or test_prediction != self.test_prediction_digest
                or not np.array_equal(prediction, np.asarray(self.test_probability)[:, 1])
                or not np.array_equal(prediction, output_prediction)):
            raise ValueError('native test features/prediction/output do not cover '
                             'the same full rows')
        if self.metric_failure or not self._metric_matches(values):
            raise ValueError('native assigned metric differs from its actual finite return')
        # This narrow profile uses one real npy file per SETI row, in either flat or nested layout.
        for phase, split, ids in [('preparation', 'train', native_ids),
                                  ('entrypoint', 'train', native_ids),
                                  ('entrypoint', 'test', native_test_ids)]:
            observed = {Path(path).stem for path in self.reads[phase]
                        if Path(path).suffix == '.npy' and Path(path).is_relative_to(root / split)}
            if observed != set(map(str, ids)):
                raise ValueError(
                    'native input reads do not cover exactly all ' + phase + ' ' + split)
        return {'train_rows': len(train), 'fit_rows': len(self.prepared['fit_ids']),
                'heldout_rows': len(self.prepared['heldout_ids']), 'test_rows': len(sample),
                'actual_native_metric': self.metric_value, 'test_features': test_features,
                'test_prediction': test_prediction, 'output_path': str(output_path),
                'output_sha256': hashlib.sha256(output_path.read_bytes()).hexdigest(),
                'data_read_scope': 'all native train/test npy names plus CSVs; not content hashing',
                'original_candidate_fidelity': 'SEPARATE_EVIDENCE_REQUIRED'}

    def _metric_matches(self, values: dict[str, Any]) -> bool:
        return float(self._value(values, 'metric')) == self.metric_value

    def result(self) -> dict[str, Any]:
        required = {'fit', 'heldout_predict', 'metric', 'test_predict', 'output', 'program_return'}
        missing = sorted(required - set(self.completed))
        if (not missing and not self.errors and not self.metric_failure
                and not self.prediction_failure):
            try:
                self.evidence['suffix'] = self._suffix()
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                self.errors.append(str(exc))
        return {'status': 'PASS' if not missing and not self.errors and not self.metric_failure
                and not self.prediction_failure
                else 'INCONCLUSIVE',
                'scope': 'exact pinned CPU fit/held-out/native metric/test/output',
                'executions': self.executions, 'completed_roles': self.completed,
                'missing_roles': missing, 'unresolved': self.errors, 'evidence': self.evidence,
                'metric_failure': self.metric_failure,
                'prediction_failure': self.prediction_failure}


def resolved_dynamic_calls(spec: dict[str, Any], source: dict[str, Any],
                           native: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve only literal name selection and the actually verified loader boundary."""
    if native['status'] != 'PASS':
        return []
    loader = spec['loader']['path']
    program = spec['program']['path']
    trees = {path: ast.parse(Path(path).read_bytes()) for path in (loader, program)}
    if spec['kind'] == 'cpu_refit':
        from model_preflight.execution.refit_workflow import validate_refit_sites

        capture = validate_refit_sites(spec)['preparation_capture']
    else:
        capture = validate_native_sites(spec)['preparation_capture']
    capture_children = {_position(node) for node in ast.walk(capture)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id in {'globals', 'locals'}}
    resolved = []
    for evidence in source['unsupported_dynamic_calls']:
        path = evidence['path']
        if path not in trees:
            continue
        calls = [node for node in ast.walk(trees[path]) if isinstance(node, ast.Call)
                 and _position(node) == _site(evidence)]
        if len(calls) != 1:
            continue
        call = calls[0]
        if not isinstance(call.func, ast.Name):
            continue
        name = call.func.id
        # A local rebinding of these builtins invalidates this narrow bridge proof.
        if any((isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == name)
               or (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
               or (isinstance(node, ast.alias) and (node.asname or node.name) == name)
               for node in ast.walk(trees[path])):
            continue
        allowed = False
        if path == loader and evidence['owner'] == spec['loader']['symbol']:
            # The recursive code proof binds every actual module execution from this loader.
            allowed = name in {'exec', 'compile'}
        elif path == program:
            allowed = name in {'globals', 'locals'} and _position(call) in capture_children
        elif name == 'eval':
            allowed = (len(call.args) == 2 and not call.keywords
                       and isinstance(call.args[0], ast.Constant)
                       and call.args[0].value in spec['variables'].values()
                       and isinstance(call.args[1], ast.Name) and call.args[1].id == 'values')
        if allowed:
            resolved.append(evidence)
    return resolved
