"""Authenticate six's observed late importer registration without refreshing hooks."""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib.metadata
import sys
from pathlib import Path
from types import BuiltinMethodType, CodeType, FrameType, FunctionType, ModuleType
from typing import Any

from model_preflight.execution.native_workflow import _instruction
from model_preflight.execution.pinned_workflow import _code_sha256, _compiled, _constant


def _same(left: tuple[Any, ...], right: tuple[Any, ...]) -> bool:
    return len(left) == len(right) and all(a is b for a, b in zip(left, right, strict=True))


class SixImporterRegistration:
    """Recognize one installed module's normal append; never accept arbitrary hooks."""

    def __init__(self, hooks: tuple[Any, ...]) -> None:
        self.hooks = hooks
        self.pending: dict[str, Any] | None = None
        self.record: dict[str, Any] | None = None
        self.failed = False

    def observe(self, frame: FrameType, event: str, argument: Any) -> None:
        if (event not in {'c_call', 'c_return', 'c_exception'}
                or type(argument) is not BuiltinMethodType
                or argument.__self__ is not sys.meta_path or argument.__name__ != 'append'):
            return
        try:
            if event == 'c_call':
                if (self.record is not None or self.pending is not None
                        or not _same(tuple(sys.meta_path), self.hooks[0])
                        or not _same(tuple(sys.path_hooks), self.hooks[1])):
                    raise ValueError('registration did not preserve the original hooks')
                self.pending = self._authenticate(frame)
            elif (event != 'c_return' or self.pending is None
                  or self.pending['frame'] is not frame):
                raise ValueError('registration lacks its authenticated normal return')
            else:
                self.record, self.pending = self.pending, None
                if not self.valid():
                    raise ValueError('installed registration changed its bound state')
        except (AttributeError, KeyError, OSError, TypeError, ValueError, SyntaxError,
                importlib.metadata.PackageNotFoundError):
            self.failed = True
            self.pending = None

    def _authenticate(self, frame: FrameType) -> dict[str, Any]:
        module = sys.modules.get('six')
        if (type(module) is not ModuleType or vars(module) is not frame.f_globals
                or frame.f_locals is not frame.f_globals or frame.f_code.co_name != '<module>'
                or frame.f_globals.get('__name__') != 'six'
                or frame.f_globals.get('sys') is not sys):
            raise ValueError('registration is not the actual six module execution')
        distribution = importlib.metadata.distribution('six')
        entries = [item for item in distribution.files or [] if str(item) == 'six.py']
        if (len(entries) != 1 or entries[0].hash is None
                or entries[0].hash.mode != 'sha256'):
            raise ValueError('six source lacks its installed RECORD identity')
        path = Path(str(distribution.locate_file(entries[0]))).resolve(strict=True)
        content = path.read_bytes()
        digest = hashlib.sha256(content)
        if (base64.urlsafe_b64encode(digest.digest()).decode().rstrip('=')
                != entries[0].hash.value or frame.f_code.co_filename != str(path)
                or frame.f_globals.get('__file__') != str(path)):
            raise ValueError('six source or observed filename differs from installed RECORD')
        code, _ = _compiled(path, digest.hexdigest())
        if _code_sha256(frame.f_code) != _code_sha256(code):
            raise ValueError('six module execution differs from its recursive source code')
        tree = ast.parse(content)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and ast.unparse(node) == 'sys.meta_path.append(_importer)']
        instruction = _instruction(frame)
        position = getattr(instruction, 'positions', None)
        if (len(calls) != 1 or instruction is None or instruction.opname != 'CALL'
                or position is None or (position.lineno, position.end_lineno,
                    position.col_offset, position.end_col_offset) != (
                        calls[0].lineno, calls[0].end_lineno,
                        calls[0].col_offset, calls[0].end_col_offset)):
            raise ValueError('registration did not execute the exact installed append call')
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == '_SixMetaPathImporter']
        codes = [item for item in code.co_consts if isinstance(item, CodeType)
                 and item.co_name == '_SixMetaPathImporter']
        if (len(classes) != 1 or len(codes) != 1 or classes[0].decorator_list
                or classes[0].keywords or [ast.unparse(x) for x in classes[0].bases] != ['object']):
            raise ValueError('unsupported six importer class definition')
        cls = frame.f_globals.get('_SixMetaPathImporter')
        importer = frame.f_globals.get('_importer')
        if (type(cls) is not type or cls.__bases__ != (object,)
                or cls.__module__ != 'six' or cls.__qualname__ != '_SixMetaPathImporter'
                or type(importer) is not cls or set(vars(importer)) != {'name', 'known_modules'}
                or type(vars(importer)['name']) is not str or vars(importer)['name'] != 'six'
                or type(vars(importer)['known_modules']) is not dict
                or not vars(importer)['known_modules']
                or any(type(name) is not str or not name.startswith('six.')
                       for name in vars(importer)['known_modules'])):
            raise ValueError('registration is not the original six importer instance')
        definitions = [node for node in classes[0].body if isinstance(node, ast.FunctionDef)]
        functions = {item.co_name: item for item in codes[0].co_consts
                     if isinstance(item, CodeType)}
        if len(functions) != len(definitions):
            raise ValueError('duplicate or unsupported importer methods')
        methods = []
        names = {'__module__', '__doc__', '__dict__', '__weakref__'}
        for node in definitions:
            name = ('_SixMetaPathImporter' + node.name if node.name.startswith('__')
                    and not node.name.endswith('__') else node.name)
            function = vars(cls).get(name)
            if (node.decorator_list or type(function) is not FunctionType
                    or function.__closure__ is not None or function.__globals__ is not vars(module)
                    or function.__module__ != 'six' or function.__name__ != node.name
                    or function.__qualname__ != '_SixMetaPathImporter.' + node.name
                    or _code_sha256(function.__code__) != _code_sha256(functions[node.name])):
                raise ValueError('six importer method differs from its exact source binding')
            defaults = tuple(ast.literal_eval(value) for value in node.args.defaults) or None
            if (node.args.kwonlyargs or function.__kwdefaults__ is not None
                    or _constant(function.__defaults__) != _constant(defaults)):
                raise ValueError('six importer defaults differ from literal source')
            methods.append((function, function.__code__, _constant(defaults)))
            names.add(name)
        aliases = [node for node in classes[0].body if isinstance(node, ast.Assign)]
        if (len(aliases) != 1 or ast.unparse(aliases[0]) != 'get_source = get_code'
                or vars(cls).get('get_source') is not vars(cls).get('get_code')):
            raise ValueError('six importer method aliases differ from source')
        names.add('get_source')
        if set(vars(cls)) != names:
            raise ValueError('six importer has unsupported class overrides')
        globals_used = {name: frame.f_globals[name] for function, _, _ in methods
                        for name in function.__code__.co_names if name in frame.f_globals}
        return {'frame': frame, 'module': module, 'class': cls, 'importer': importer,
                'class_values': dict(vars(cls)), 'methods': methods,
                'known_modules': vars(importer)['known_modules'],
                'known_values': dict(vars(importer)['known_modules']), 'globals': globals_used,
                'path': path, 'source_sha256': digest.hexdigest(),
                'module_code_sha256': _code_sha256(code), 'version': distribution.version,
                'line': calls[0].lineno, 'column': calls[0].col_offset}

    def valid(self) -> bool:
        record = self.record
        if self.failed or self.pending is not None or record is None:
            return False
        try:
            module, cls, importer = record['module'], record['class'], record['importer']
            return (type(sys.meta_path) is list and type(sys.path_hooks) is list
                    and _same(tuple(sys.meta_path), (*self.hooks[0], importer))
                    and _same(tuple(sys.path_hooks), self.hooks[1])
                    and sys.modules.get('six') is module
                    and vars(module).get('_SixMetaPathImporter') is cls
                    and vars(module).get('_importer') is importer and type(importer) is cls
                    and cls.__bases__ == (object,)
                    and cls.__module__ == 'six' and cls.__qualname__ == '_SixMetaPathImporter'
                    and set(vars(cls)) == set(record['class_values'])
                    and all(vars(cls)[name] is value
                            for name, value in record['class_values'].items())
                    and all(function.__code__ is code and function.__kwdefaults__ is None
                            and _constant(function.__defaults__) == defaults
                            for function, code, defaults in record['methods'])
                    and all(vars(module).get(name) is value
                            for name, value in record['globals'].items())
                    and set(vars(importer)) == {'name', 'known_modules'}
                    and type(vars(importer)['name']) is str and vars(importer)['name'] == 'six'
                    and vars(importer)['known_modules'] is record['known_modules']
                    and set(vars(importer)['known_modules']) == set(record['known_values'])
                    and all(vars(importer)['known_modules'][name] is value
                            for name, value in record['known_values'].items())
                    and hashlib.sha256(record['path'].read_bytes()).hexdigest()
                        == record['source_sha256'])
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            return False

    def evidence(self) -> list[dict[str, Any]]:
        if not self.valid() or self.record is None:
            return []
        return [{'distribution': 'six', 'version': self.record['version'],
                 'path': str(self.record['path']),
                 'source_sha256': self.record['source_sha256'],
                 'module_code_sha256': self.record['module_code_sha256'],
                 'line': self.record['line'], 'column': self.record['column'],
                 'registration': 'observed exact installed append and normal return',
                 'scope': 'one appended installed six importer; original hook prefix and '
                          'path_hooks remain unchanged; not a workflow certificate'}]
