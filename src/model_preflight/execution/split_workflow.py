"""Authenticate one narrow file-loader shape; never certify workflow completion."""

from __future__ import annotations

import ast
import builtins
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

from model_preflight.execution.native_workflow import _at
from model_preflight.execution.pinned_workflow import (
    PinnedProgram,
    _code_sha256,
    _compiled,
    verify_pinned_execution,
)


def _codes(code: CodeType) -> set[str]:
    result = {_code_sha256(code)}
    for value in code.co_consts:
        if isinstance(value, CodeType):
            result.update(_codes(value))
    return result


class SplitProgramObserver:
    """Resolve only observed exec/compile sites in an exact, hash-pinned _stage loader."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files
        self.loaders: dict[str, dict[str, Any]] = {}
        self.allowed_codes: dict[str, set[str]] = {}
        self.calls: dict[int, dict[str, Any]] = {}
        self.modules: dict[int, dict[str, Any]] = {}
        self.executions: list[dict[str, Any]] = []
        self.errors: list[str] = []
        for filename, digest in files.items():
            tree = ast.parse(Path(filename).read_bytes())
            loaders = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name == '_stage']
            if len(loaders) != 1:
                continue
            loader = loaders[0]
            supported = False
            for variable in ['source', 'path']:
                expected = ast.parse(
                    'def _stage(name, values):\n'
                    f'    {variable} = Path(__file__).with_name(name)\n'
                    f"    exec(compile({variable}.read_text(), str({variable}), 'exec'), values)"
                ).body[0]
                supported = supported or ast.dump(loader) == ast.dump(expected)
            if not supported:
                continue
            code, _ = _compiled(Path(filename), digest)
            matching = [value for value in code.co_consts if isinstance(value, CodeType)
                        and value.co_name == '_stage']
            if len(matching) != 1:
                continue
            targets = []
            for node in ast.walk(tree):
                if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
                        or node.func.id != '_stage'):
                    continue
                if (len(node.args) != 2 or node.keywords
                        or not isinstance(node.args[0], ast.Constant)
                        or type(node.args[0].value) is not str
                        or Path(node.args[0].value).name != node.args[0].value):
                    continue
                path = str(Path(filename).with_name(node.args[0].value))
                if path not in files:
                    continue
                targets.append({'path': path, 'line': node.lineno, 'column': node.col_offset,
                                'end_line': node.end_lineno, 'end_column': node.end_col_offset})
            self.loaders[filename] = {'code': _code_sha256(matching[0]), 'targets': targets,
                                     'sites': [(node.lineno, node.col_offset,
                                                node.end_lineno, node.end_col_offset)
                                               for node in ast.walk(loader)
                                               if isinstance(node, ast.Call)
                                               and isinstance(node.func, ast.Name)
                                               and node.func.id in {'exec', 'compile'}]}
            self.allowed_codes[filename] = _codes(code)

    def _failure(self, message: str) -> ValueError:
        self.errors.append(message)
        return ValueError(message)

    def observe(self, frame: FrameType, event: str, _arg: Any) -> bool:
        filename = frame.f_code.co_filename
        key = id(frame)
        if event == 'call' and filename in self.loaders and frame.f_code.co_name == '_stage':
            loader = self.loaders[filename]
            caller = frame.f_back
            if (_code_sha256(frame.f_code) != loader['code'] or caller is None
                    or caller.f_code.co_filename != filename
                    or _code_sha256(caller.f_code) not in self.allowed_codes[filename]):
                raise self._failure('split loader/caller code differs from pinned source')
            if (frame.f_globals.get('Path') is not Path
                    or frame.f_globals.get('__file__') != filename
                    or type(frame.f_locals.get('values')) is not dict
                    or any(frame.f_globals.get(name, frame.f_builtins.get(name)) is not value
                           for name, value in [('exec', builtins.exec),
                                               ('compile', builtins.compile),
                                               ('str', builtins.str)])):
                raise self._failure('split loader global bindings differ from the exact loader')
            targets = [site for site in loader['targets'] if _at(caller, site)]
            if len(targets) != 1 or frame.f_locals.get('name') != Path(targets[0]['path']).name:
                raise self._failure('split loader call is not an exact declared literal site')
            self.calls[key] = {'loader': filename, 'target': targets[0]['path'],
                               'modules': 0, 'completed': False, 'failed': False}
        elif event == 'call' and frame.f_back is not None and id(frame.f_back) in self.calls:
            record = self.calls[id(frame.f_back)]
            if frame.f_code.co_name == '<module>':
                record['modules'] += 1
                if record['modules'] != 1:
                    raise ValueError('split loader executed an additional module')
                pin = PinnedProgram(Path(record['loader']), self.files[record['loader']],
                                    '_stage', Path(record['target']), self.files[record['target']])
                record['identity'] = verify_pinned_execution(pin, frame)
                if frame.f_globals is not frame.f_back.f_locals.get('values'):
                    raise ValueError('split module did not execute in its original namespace')
                self.modules[key] = record
        if key in self.modules:
            if event == 'return':
                self.modules.pop(key)['completed'] = True
            return True
        if key in self.calls:
            if event == 'exception':
                self.calls[key]['failed'] = True
            elif event == 'return':
                record = self.calls.pop(key)
                if record['failed'] or record['modules'] != 1 or not record['completed']:
                    self.errors.append('split loader did not complete exactly one pinned module')
                else:
                    self.executions.append(record)
            return True
        return False

    def result(self, source: dict[str, Any]) -> dict[str, Any]:
        complete = bool(self.executions) and not self.calls and not self.modules and not self.errors
        resolved = []
        if complete:
            used = {record['loader'] for record in self.executions}
            for item in source['unsupported_dynamic_calls']:
                position = (item['line'], item['column'], item['end_line'], item['end_column'])
                if (item['path'] in used and item['owner'] == '_stage'
                        and item['call'] in {'exec', 'compile'}
                        and position in self.loaders[item['path']]['sites']):
                    resolved.append(item)
        return {'status': 'PASS' if complete else 'INCONCLUSIVE',
                'scope': 'exact observed split-loader payload identities and normal returns only',
                'executions': self.executions, 'unresolved': self.errors,
                'resolved_dynamic_calls': resolved,
                'full_workflow_certified': False}
