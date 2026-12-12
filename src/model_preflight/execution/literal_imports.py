"""Observe literal imports of declared installed Python dependency functions."""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib.metadata
import sys
from builtins import __import__ as _BUILTIN_IMPORT
from pathlib import Path
from sys import getprofile as _GET_PROFILE
from sys import setprofile as _SET_PROFILE
from types import CodeType, FrameType, FunctionType, ModuleType
from typing import Any

from model_preflight.execution.installed_hooks import SixImporterRegistration, _same
from model_preflight.execution.native_workflow import _instruction
from model_preflight.execution.pinned_workflow import _code_sha256, _compiled, _constant
from model_preflight.execution.split_workflow import _codes


def _literal(node: ast.Call) -> tuple[str, tuple[str, ...]] | None:
    if (not isinstance(node.func, ast.Name) or node.func.id != '__import__'
            or len(node.args) != 1 or len(node.keywords) != 1
            or node.keywords[0].arg != 'fromlist'
            or not isinstance(node.args[0], ast.Constant)
            or type(node.args[0].value) is not str):
        return None
    module = node.args[0].value
    names = node.keywords[0].value
    if (not all(part.isidentifier() for part in module.split('.'))
            or not isinstance(names, (ast.List, ast.Tuple)) or not names.elts
            or any(not isinstance(item, ast.Constant) or type(item.value) is not str
                   or not item.value.isidentifier() for item in names.elts)):
        return None
    return module, tuple(item.value for item in names.elts
                         if isinstance(item, ast.Constant) and isinstance(item.value, str))


class LiteralImportObserver:
    """Discharge exact observed import sites, never other source/workflow obligations."""

    def __init__(self, source: dict[str, Any], dependencies: list[dict[str, Any]]) -> None:
        self.dependencies = dependencies
        self.sites: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
        self.allowed: dict[str, set[str]] = {}
        self.pending: dict[int, dict[str, Any]] = {}
        self.observed: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.failed: set[tuple[Any, ...]] = set()
        self.errors: list[str] = []
        self.previous: Any = None
        self.callback = self._profile
        self.active = False
        self.stopping = False
        self.integrity = True
        self.hooks: tuple[Any, ...] = ()
        self.six_registration: SixImporterRegistration | None = None
        dynamic = source['unsupported_dynamic_calls']
        for item in source['files']:
            filename = item['path']
            candidates = [call for call in dynamic
                          if call['path'] == filename and call['call'] == '__import__']
            if not candidates:
                continue
            try:
                code, _ = _compiled(Path(filename), item['sha256'])
                tree = ast.parse(Path(filename).read_bytes(), filename=filename)
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Call):
                        continue
                    literal = _literal(node)
                    position = (node.lineno, node.end_lineno, node.col_offset, node.end_col_offset)
                    matching = [call for call in candidates if self._position(call) == position]
                    if literal is not None and len(matching) == 1:
                        self.sites.setdefault(filename, {})[position] = {
                            'call': matching[0], 'module': literal[0], 'fromlist': literal[1],
                            'source_sha256': item['sha256']}
                self.allowed[filename] = _codes(code)
            except (OSError, ValueError, SyntaxError) as exc:
                self.errors.append(str(exc))

    @staticmethod
    def _position(call: dict[str, Any]) -> tuple[Any, ...]:
        return call['line'], call['end_line'], call['column'], call['end_column']

    def _key(self, site: dict[str, Any]) -> tuple[Any, ...]:
        return (site['call']['path'], *self._position(site['call']))

    def start(self) -> None:
        if not self.sites:
            return
        self.previous = _GET_PROFILE()
        if self.previous is not None:
            self.integrity = False
            self.errors.append('an existing profile prevents exclusive import observation')
            return
        self.hooks = (tuple(sys.meta_path), tuple(sys.path_hooks))
        self.six_registration = SixImporterRegistration(self.hooks)
        self.stopping = False
        self.active = True
        _SET_PROFILE(self.callback)

    def stop(self) -> None:
        if not self.active:
            return
        if _GET_PROFILE() is not self.callback:
            self.integrity = False
            self.errors.append('literal import observation profile was changed')
        self.stopping = True
        _SET_PROFILE(self.previous)
        self.active = False
        if not self._hooks_match():
            self.integrity = False
            self.errors.append('dependency import hooks changed during workflow')
        if self.pending:
            self.integrity = False
            self.errors.append('literal import did not return normally')

    def _site(self, frame: FrameType) -> dict[str, Any] | None:
        filename = frame.f_code.co_filename
        if filename not in self.sites:
            return None
        instruction = _instruction(frame)
        position = getattr(instruction, 'positions', None)
        if (instruction is None
                or instruction.opname not in {'CALL', 'CALL_FUNCTION', 'CALL_METHOD'}
                or position is None):
            return None
        return self.sites[filename].get((position.lineno, position.end_lineno,
                                        position.col_offset, position.end_col_offset))

    def _profile(self, frame: FrameType, event: str, arg: Any) -> None:
        if self.active and self.six_registration is not None:
            self.six_registration.observe(frame, event, arg)
        if event == 'c_call' and arg is _SET_PROFILE and not self.stopping:
            self.integrity = False
            self.errors.append('workflow replaced the literal import observation profile')
        caller = frame.f_back if event == 'call' else frame
        if (not self.active or event not in {'call', 'c_call', 'c_return', 'c_exception'}
                or caller is None or caller.f_code.co_filename not in self.sites):
            return
        site = self._site(caller)
        if site is None:
            return
        if event == 'call' and self.pending.get(id(caller)) is site:
            # The trusted builtin may itself enter Python import machinery.
            return
        key = self._key(site)
        try:
            if event == 'call' or arg is not _BUILTIN_IMPORT:
                raise ValueError('literal import callable is not the trusted builtin')
            if event == 'c_call':
                if (_code_sha256(caller.f_code) not in self.allowed[caller.f_code.co_filename]
                        or '__import__' in caller.f_locals or '__import__' in caller.f_globals
                        or caller.f_builtins.get('__import__') is not _BUILTIN_IMPORT):
                    raise ValueError('literal import caller code or builtin binding differs')
                content = Path(caller.f_code.co_filename).read_bytes()
                if hashlib.sha256(content).hexdigest() != site['source_sha256'].removeprefix(
                        'sha256:'):
                    raise ValueError('literal import source changed after inventory')
                if not self._hooks_match(site['module']):
                    raise ValueError('dependency import hooks changed during workflow')
                self.pending[id(caller)] = site
            elif event == 'c_exception':
                self.pending.pop(id(caller), None)
                raise ValueError('literal dependency import raised an exception')
            elif self.pending.pop(id(caller), None) is not site:
                raise ValueError('literal import lacks a matching builtin call')
            else:
                self.observed[key] = {**site, 'dependency': self._dependency(site)}
        except Exception as exc:
            self.failed.add(key)
            reason = type(exc).__name__ + ': ' + str(exc)
            if reason not in self.errors:
                self.errors.append(reason)

    def _dependency(self, site: dict[str, Any]) -> dict[str, Any]:
        module_name = site['module']
        declared = [item for item in self.dependencies
                    if item.get('required', True)
                    and item.get('import_name', item['name']).split('.', 1)[0]
                    == module_name.split('.', 1)[0]]
        if len(declared) != 1:
            raise ValueError('literal module lacks one declared required dependency')
        declaration = declared[0]
        distribution = importlib.metadata.distribution(declaration['name'])
        if distribution.version != declaration['version']:
            raise ValueError('installed dependency version differs from the contract')
        owned = {str(Path(str(distribution.locate_file(item))).resolve()): item
                 for item in distribution.files or []}

        def verified_file(filename: str) -> tuple[Path, str]:
            path = Path(filename)
            entry = owned.get(str(path))
            if (not path.is_absolute() or path != path.resolve(strict=True)
                    or path.suffix != '.py' or entry is None or entry.hash is None
                    or entry.hash.mode != 'sha256'):
                raise ValueError('imported source is not a recorded installed dependency file')
            content = path.read_bytes()
            digest = hashlib.sha256(content)
            if base64.urlsafe_b64encode(digest.digest()).decode().rstrip('=') != entry.hash.value:
                raise ValueError('installed dependency source differs from its RECORD hash')
            return path, digest.hexdigest()

        module = sys.modules.get(module_name)
        if type(module) is not ModuleType:
            raise ValueError('literal import did not produce an ordinary installed module')
        values = vars(module)
        filename = values.get('__file__')
        if not isinstance(filename, str):
            raise ValueError('literal dependency module has no source file')
        path, digest = verified_file(filename)
        relative = str(owned[str(path)])
        expected = module_name.replace('.', '/')
        if relative not in {expected + '.py', expected + '/__init__.py'}:
            raise ValueError('imported module path differs from the literal module name')
        functions = []
        for name in site['fromlist']:
            function = values.get(name)
            if type(function) is not FunctionType:
                raise ValueError('fromlist requires an installed ordinary Python function')
            function_path, function_sha = verified_file(function.__code__.co_filename)
            function_code, _ = _compiled(function_path, function_sha)
            definitions = [node for node in ast.parse(function_path.read_bytes()).body
                           if isinstance(node, ast.FunctionDef) and node.name == name]
            matching = [code for code in function_code.co_consts
                        if isinstance(code, CodeType) and code.co_name == name]
            if (len(definitions) != 1 or definitions[0].decorator_list or len(matching) != 1
                    or function.__closure__ is not None or function.__name__ != name
                    or function.__qualname__ != name):
                raise ValueError('fromlist requires the exact undecorated top-level function')
            definition = definitions[0]
            defaults = tuple(ast.literal_eval(value) for value in definition.args.defaults)
            expected_defaults = defaults if defaults else None
            expected_kw = {key.arg: ast.literal_eval(value)
                           for key, value in zip(definition.args.kwonlyargs,
                                                 definition.args.kw_defaults, strict=True)
                           if value is not None}
            actual_kw = function.__kwdefaults__
            if _constant(function.__defaults__) != _constant(expected_defaults):
                raise ValueError('imported function defaults differ from source literals')
            if expected_kw:
                if actual_kw is None or set(actual_kw) != set(expected_kw):
                    raise ValueError('imported keyword defaults differ from source literals')
                for key, value in expected_kw.items():
                    if _constant(actual_kw[key]) != _constant(value):
                        raise ValueError('imported keyword defaults differ from source literals')
            elif actual_kw is not None:
                raise ValueError('imported keyword defaults differ from source literals')
            identity = _code_sha256(function.__code__)
            owner = sys.modules.get(function.__module__)
            if (identity != _code_sha256(matching[0]) or type(owner) is not ModuleType
                    or function.__globals__ is not vars(owner)
                    or vars(owner).get('__file__') != str(function_path)):
                raise ValueError('imported function differs from its installed source/code binding')
            functions.append({'name': name, 'path': str(function_path),
                              'source_sha256': function_sha, 'recursive_code_sha256': identity,
                              'literal_defaults_verified': True})
        if not self._hooks_match(module_name):
            raise ValueError('dependency import hooks changed during workflow')
        return {'name': declaration['name'], 'version': distribution.version,
                'module_path': str(path), 'module_sha256': digest, 'functions': functions}

    def _hooks_match(self, module_name: str | None = None) -> bool:
        return (bool(self.hooks)
                and ((_same(tuple(sys.meta_path), self.hooks[0])
                      and _same(tuple(sys.path_hooks), self.hooks[1]))
                     or (module_name is None or module_name.split('.', 1)[0] != 'six')
                     and self.six_registration is not None and self.six_registration.valid()))

    def result(self) -> dict[str, Any]:
        observations = [item for key, item in self.observed.items()
                        if self.integrity and not self.active and key not in self.failed]
        return {'scope': 'observed literal builtin imports of declared installed Python functions',
                'observations': observations, 'errors': self.errors,
                'hook_registrations': (self.six_registration.evidence()
                                       if self.six_registration is not None else []),
                'resolved_dynamic_calls': [item['call'] for item in observations],
                'full_workflow_certified': False}
