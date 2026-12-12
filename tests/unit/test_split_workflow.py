import ast
import hashlib
import sys

import pytest

from model_preflight.execution.split_workflow import SplitProgramObserver

LOADER = """from pathlib import Path
def _stage(name, values):
    source = Path(__file__).with_name(name)
    exec(compile(source.read_text(), str(source), 'exec'), values)
def entry(values):
    _stage('payload.py', values)
"""


def fixture(tmp_path, payload='result = 7\n', loader=LOADER):
    paths = [tmp_path / 'loader.py', tmp_path / 'payload.py']
    for path, source in zip(paths, [loader, payload], strict=True):
        path.write_text(source)
    files = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    observer = SplitProgramObserver(files)
    namespace = {'__file__': str(paths[0])}
    exec(compile(loader, str(paths[0]), 'exec'), namespace)
    dynamic = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
                    'exec', 'compile'}:
                dynamic.append({'path': str(path), 'line': node.lineno,
                                'end_line': node.end_lineno, 'column': node.col_offset,
                                'end_column': node.end_col_offset, 'call': node.func.id,
                                'owner': '_stage' if path == paths[0] else '<module>'})
    return observer, namespace, {'unsupported_dynamic_calls': dynamic}


def execute(observer, namespace):
    def trace(frame, event, arg):
        return trace if observer.observe(frame, event, arg) else None
    previous = sys.gettrace()
    values = {}
    try:
        sys.settrace(trace)
        namespace['entry'](values)
    finally:
        sys.settrace(previous)
    return values


def test_exact_loader_binds_code_namespace_and_normal_completion(tmp_path):
    observer, namespace, source = fixture(tmp_path)
    assert execute(observer, namespace)['result'] == 7
    result = observer.result(source)
    assert result['status'] == 'PASS'
    assert result['resolved_dynamic_calls'] == source['unsupported_dynamic_calls']
    assert result['full_workflow_certified'] is False
    assert len(result['executions']) == 1


@pytest.mark.parametrize('change', ['bytes', 'compile', 'path', 'caller', 'nonliteral'])
def test_changed_execution_boundary_is_not_resolved(tmp_path, change):
    loader = LOADER if change != 'nonliteral' else LOADER.replace(
        "_stage('payload.py', values)", "name = 'payload.py'\n    _stage(name, values)")
    observer, namespace, source = fixture(tmp_path, loader=loader)
    if change == 'bytes':
        (tmp_path / 'payload.py').write_text('result = 9\n')
    elif change == 'compile':
        namespace['compile'] = lambda *args: compile(*args)
    elif change == 'path':
        namespace['__file__'] = str(tmp_path / 'other.py')
    elif change == 'caller':
        exec(compile("def entry(values):\n    _stage('payload.py', values)\n",
                     str(tmp_path / 'other.py'), 'exec'), namespace)
    with pytest.raises(ValueError):
        execute(observer, namespace)
    assert observer.result(source)['resolved_dynamic_calls'] == []


def test_unexecuted_and_failed_payloads_do_not_resolve_loader(tmp_path):
    observer, namespace, source = fixture(tmp_path, "raise ValueError('native failure')\n")
    assert observer.result(source)['status'] == 'INCONCLUSIVE'
    with pytest.raises(ValueError, match='native failure'):
        execute(observer, namespace)
    assert observer.result(source)['resolved_dynamic_calls'] == []


def test_later_invalid_boundary_cannot_reuse_earlier_success(tmp_path):
    observer, namespace, source = fixture(tmp_path)
    execute(observer, namespace)
    namespace['compile'] = lambda *args: compile(*args)
    with pytest.raises(ValueError):
        execute(observer, namespace)
    assert observer.result(source)['resolved_dynamic_calls'] == []


def test_nested_dynamic_payload_call_remains_unresolved(tmp_path):
    observer, namespace, source = fixture(tmp_path, "exec('result = 7')\n")
    execute(observer, namespace)
    result = observer.result(source)
    unresolved = [item for item in source['unsupported_dynamic_calls']
                  if item not in result['resolved_dynamic_calls']]
    assert len(unresolved) == 1
    assert unresolved[0]['owner'] == '<module>'


def test_noncanonical_loader_cannot_waive_dynamic_code(tmp_path):
    observer, namespace, source = fixture(tmp_path, loader=LOADER.replace(
        "    exec(compile", "    values['extra'] = True\n    exec(compile"))
    execute(observer, namespace)
    assert observer.result(source)['resolved_dynamic_calls'] == []
