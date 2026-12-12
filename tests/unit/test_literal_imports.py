import builtins
import hashlib
import importlib.metadata
import sys
from types import FunctionType, ModuleType

import pytest
from test_direct_workflow import SOURCE as DIRECT_SOURCE
from test_direct_workflow import direct_contract
from test_workflow_execution import obligation, run_full_workflow

from model_preflight.core.enums import StageStatus
from model_preflight.execution.literal_imports import LiteralImportObserver
from model_preflight.execution.workflow import inspect_workflow_sources
from model_preflight.manifest.submission import validate_submission

SOURCE = """def entry(rows):
    return __import__('scipy.sparse', fromlist=['vstack']).vstack(rows).tocsr()
"""


def prepare(tmp_path, source=SOURCE, dependencies=None, compiled_source=None, filename=None):
    path = tmp_path / 'candidate.py'
    path.write_text(source)
    if dependencies is None:
        dependencies = [{'name': 'scipy', 'version': importlib.metadata.version('scipy')}]
    submission = {'code_files': [{'path': str(path),
                                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}],
                  'entrypoint': 'candidate:entry', 'pipeline': {},
                  'callable_files': {'candidate:entry': str(path)}, 'dependencies': dependencies}
    inventory = inspect_workflow_sources(submission)
    observer = LiteralImportObserver(inventory, dependencies)
    namespace = {'real_import': builtins.__import__, 'sys': sys, 'module_name': 'scipy.sparse',
                 'names': ['vstack']}
    exec(compile(compiled_source or source, filename or str(path), 'exec', dont_inherit=True),
         namespace)
    return observer, namespace, inventory


def execute(observer, namespace):
    from scipy.sparse import csr_matrix

    observer.start()
    try:
        return namespace['entry']([csr_matrix([[1.0]]), csr_matrix([[2.0]])])
    finally:
        observer.stop()


def test_literal_builtin_import_binds_installed_function_without_erasing_inventory(tmp_path):
    observer, namespace, inventory = prepare(tmp_path)
    original_calls = list(inventory['unsupported_dynamic_calls'])
    assert execute(observer, namespace).shape == (2, 1)
    evidence = observer.result()
    assert evidence['resolved_dynamic_calls'] == original_calls
    assert inventory['unsupported_dynamic_calls'] == original_calls
    assert evidence['errors'] == []
    assert not evidence['full_workflow_certified']
    dependency = evidence['observations'][0]['dependency']
    assert dependency['name'] == 'scipy'
    assert dependency['functions'][0]['name'] == 'vstack'
    assert len(dependency['functions'][0]['recursive_code_sha256']) == 64
    assert sys.getprofile() is None


@pytest.mark.parametrize('change', ['module', 'fromlist', 'global_shadow', 'local_shadow', 'level'])
def test_variable_or_shadowed_or_extended_import_is_not_resolved(tmp_path, change):
    source = {
        'module': SOURCE.replace("'scipy.sparse'", 'module_name'),
        'fromlist': SOURCE.replace("['vstack']", 'names'),
        'global_shadow': '__import__ = lambda *a, **kw: real_import(*a, **kw)\n' + SOURCE,
        'local_shadow': SOURCE.replace('entry(rows)', 'entry(rows, __import__=real_import)'),
        'level': SOURCE.replace("fromlist=['vstack']", "fromlist=['vstack'], level=0"),
    }[change]
    observer, namespace, _ = prepare(tmp_path, source)
    assert execute(observer, namespace).shape == (2, 1)
    assert observer.result()['resolved_dynamic_calls'] == []


@pytest.mark.parametrize('dependencies', [[], [{'name': 'scipy', 'version': '0'}]])
def test_undeclared_or_wrong_version_dependency_remains_unresolved(tmp_path, dependencies):
    observer, namespace, _ = prepare(tmp_path, dependencies=dependencies)
    execute(observer, namespace)
    assert observer.result()['resolved_dynamic_calls'] == []
    assert observer.result()['errors']


@pytest.mark.parametrize('change', ['local_module', 'rebound_function', 'rebound_code',
                                  'other_installed', 'defaults', 'kwdefaults'])
def test_local_or_rebound_fromlist_code_cannot_use_an_installed_package_name(
        tmp_path, monkeypatch, change):
    import scipy.sparse

    observer, namespace, _ = prepare(tmp_path)
    if change == 'local_module':
        local = tmp_path / 'sparse.py'
        local.write_text('def vstack(rows): return rows\n')
        module = ModuleType('scipy.sparse')
        module.__file__ = str(local)
        module.vstack = scipy.sparse.vstack
        # Preserve csr_matrix for the test's preparation import.
        module.csr_matrix = scipy.sparse.csr_matrix
        monkeypatch.setitem(sys.modules, 'scipy.sparse', module)
    elif change == 'rebound_function':
        original = scipy.sparse.vstack
        monkeypatch.setattr(scipy.sparse, 'vstack', lambda rows: original(rows))
    elif change == 'rebound_code':
        original = scipy.sparse.vstack
        changed = original.__code__.replace(co_consts=(*original.__code__.co_consts, 'changed'))
        replacement = FunctionType(changed, original.__globals__, original.__name__,
                                   original.__defaults__)
        monkeypatch.setattr(scipy.sparse, 'vstack', replacement)
    elif change == 'other_installed':
        monkeypatch.setattr(scipy.sparse, 'vstack', scipy.sparse.hstack)
    elif change == 'defaults':
        monkeypatch.setattr(scipy.sparse.vstack, '__defaults__', ('csc', None))
    else:
        monkeypatch.setattr(scipy.sparse.vstack, '__kwdefaults__', {'unused': None})
    execute(observer, namespace)
    assert observer.result()['resolved_dynamic_calls'] == []
    assert observer.result()['errors']


@pytest.mark.parametrize('change', ['source', 'code', 'filename'])
def test_source_code_and_filename_are_bound_independently(tmp_path, change):
    observer, namespace, _ = prepare(
        tmp_path,
        compiled_source=SOURCE.replace('vstack(rows)', 'vstack(rows[::-1])')
        if change == 'code' else None,
        filename=str(tmp_path / 'spoof.py') if change == 'filename' else None)
    if change == 'source':
        (tmp_path / 'candidate.py').write_text(SOURCE + '# changed after inventory\n')
    execute(observer, namespace)
    assert observer.result()['resolved_dynamic_calls'] == []


def test_later_shadowed_invocation_invalidates_an_earlier_success(tmp_path):
    from scipy.sparse import csr_matrix

    observer, namespace, _ = prepare(tmp_path)
    observer.start()
    try:
        namespace['entry']([csr_matrix([[1.0]])])
        namespace['__import__'] = lambda *args, **kwargs: builtins.__import__(*args, **kwargs)
        namespace['entry']([csr_matrix([[2.0]])])
    finally:
        observer.stop()
    assert observer.result()['resolved_dynamic_calls'] == []


@pytest.mark.parametrize('restore', [False, True])
def test_candidate_profile_replacement_never_silently_certifies_import(tmp_path, restore):
    source = SOURCE.replace('    return ', '    value = ')
    source += ('    previous = sys.getprofile()\n    sys.setprofile(None)\n'
               + ('    sys.setprofile(previous)\n' if restore else '')
               + '    return value\n')
    observer, namespace, _ = prepare(tmp_path, source)
    execute(observer, namespace)
    assert observer.result()['resolved_dynamic_calls'] == []
    assert any('profile' in reason for reason in observer.result()['errors'])
    assert sys.getprofile() is None


def test_existing_profile_is_preserved(tmp_path):
    observer, namespace, _ = prepare(tmp_path)

    def previous(_frame, _event, _arg):
        pass

    sys.setprofile(previous)
    try:
        execute(observer, namespace)
        assert sys.getprofile() is previous
        assert observer.result()['resolved_dynamic_calls'] == []
    finally:
        sys.setprofile(None)


def test_unvisited_literal_import_has_no_resolution(tmp_path):
    observer, _, _ = prepare(tmp_path)
    observer.start()
    observer.stop()
    assert observer.result()['resolved_dynamic_calls'] == []


def test_failed_dependency_import_is_not_a_completed_resolution(tmp_path):
    observer, namespace, _ = prepare(
        tmp_path, SOURCE.replace('scipy.sparse', 'scipy.not_installed'))
    with pytest.raises(ModuleNotFoundError):
        execute(observer, namespace)
    assert observer.result()['resolved_dynamic_calls'] == []
    assert any('exception' in reason for reason in observer.result()['errors'])


@pytest.mark.parametrize('declared', [True, False])
def test_real_full_workflow_only_discharges_the_observed_declared_dependency(tmp_path, declared):
    source = DIRECT_SOURCE.replace(
        'import numpy as np',
        'import numpy as np\nfrom scipy.sparse import csr_matrix').replace(
        "        state.model.fit(batch['features']['x'], batch['target'])",
        "        matrix = __import__('scipy.sparse', fromlist=['vstack']).vstack(\n"
        "            [csr_matrix(batch['features']['x'])]).tocsr()\n"
        "        state.model.fit(matrix.toarray(), batch['target'])")
    manifest = direct_contract(tmp_path, source)
    if not declared:
        manifest['submission']['dependencies'] = [item for item in
            manifest['submission']['dependencies'] if item['name'] != 'scipy']
        checked = validate_submission(manifest)
        assert checked.status == 'PASS', checked.issues
        manifest.update(resolved_submission=checked.resolved,
                        submission_contract_sha256=checked.contract_sha256)
    result = run_full_workflow(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    full = obligation(result, 'full_workflow')
    assert full['status'] == ('PASS' if declared else 'INCONCLUSIVE'), result.to_dict()
    imports = full['evidence']['literal_dependency_imports']
    assert bool(imports['resolved_dynamic_calls']) is declared
    expected = 'PASS' if declared else 'INCONCLUSIVE'
    assert obligation(result, 'full_fit_data')['status'] == expected
    assert obligation(result, 'full_validation_data')['status'] == expected
