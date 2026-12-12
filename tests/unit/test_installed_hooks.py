import importlib
import sys
from types import ModuleType

import pytest
from test_literal_imports import prepare


@pytest.fixture
def fresh_six():
    from scipy.sparse import csr_matrix

    original_modules = {name: value for name, value in sys.modules.items()
                        if name == 'six' or name.startswith('six.')}
    meta, paths = list(sys.meta_path), list(sys.path_hooks)
    for name in original_modules:
        del sys.modules[name]
    sys.meta_path[:] = [value for value in meta if not (
        type(value).__name__ == '_SixMetaPathImporter' and vars(value).get('name') == 'six')]
    try:
        yield [csr_matrix([[1.0]]), csr_matrix([[2.0]])]
    finally:
        for name in list(sys.modules):
            if name == 'six' or name.startswith('six.'):
                del sys.modules[name]
        sys.modules.update(original_modules)
        sys.meta_path[:] = meta
        sys.path_hooks[:] = paths


def test_real_installed_registration_preserves_baseline_and_resolves_literal(tmp_path, fresh_six):
    observer, namespace, inventory = prepare(tmp_path)
    observer.start()
    baseline = observer.hooks
    try:
        six = importlib.import_module('six')
        assert observer.hooks is baseline
        assert tuple(sys.meta_path) == (*baseline[0], six._importer)
        result = namespace['entry'](fresh_six)
    finally:
        observer.stop()
    assert result.toarray().tolist() == [[1.0], [2.0]]
    evidence = observer.result()
    assert evidence['errors'] == []
    assert evidence['resolved_dynamic_calls'] == inventory['unsupported_dynamic_calls']
    assert not evidence['full_workflow_certified']
    assert len(evidence['hook_registrations']) == 1
    registration = evidence['hook_registrations'][0]
    assert registration['distribution'] == 'six'
    assert registration['path'].endswith('/six.py')
    assert len(registration['module_code_sha256']) == 64
    assert sys.getprofile() is None


@pytest.mark.parametrize('change', [
    'extra_hook', 'prefix_reorder', 'prefix_replacement', 'path_hook', 'instance_replacement',
    'instance_override', 'instance_name', 'mapping_replacement', 'mapping_key', 'mapping_value',
    'method_replacement', 'method_code', 'defaults', 'kwdefaults', 'module_replacement',
])
def test_mutated_hook_or_importer_cannot_resolve_literal(tmp_path, fresh_six, monkeypatch, change):
    observer, namespace, _ = prepare(tmp_path)
    observer.start()
    try:
        six = importlib.import_module('six')
        assert observer.six_registration.valid()
        importer = six._importer
        cls = six._SixMetaPathImporter
        if change == 'extra_hook':
            sys.meta_path.append(object())
        elif change == 'prefix_reorder':
            sys.meta_path[0], sys.meta_path[1] = sys.meta_path[1], sys.meta_path[0]
        elif change == 'prefix_replacement':
            sys.meta_path[0] = object()
        elif change == 'path_hook':
            sys.path_hooks.append(object())
        elif change == 'instance_replacement':
            sys.meta_path[-1] = cls('six')
        elif change == 'instance_override':
            importer.find_spec = lambda *args: None
        elif change == 'instance_name':
            importer.name = 'scipy'
        elif change == 'mapping_replacement':
            importer.known_modules = dict(importer.known_modules)
        elif change == 'mapping_key':
            importer.known_modules['scipy.sparse'] = ModuleType('scipy.sparse')
        elif change == 'mapping_value':
            importer.known_modules[next(iter(importer.known_modules))] = object()
        elif change == 'method_replacement':
            monkeypatch.setattr(cls, 'find_spec', lambda *args: None)
        elif change == 'method_code':
            code = cls.find_spec.__code__
            monkeypatch.setattr(cls.find_spec, '__code__',
                                code.replace(co_consts=(*code.co_consts, 'changed')))
        elif change == 'defaults':
            monkeypatch.setattr(cls.find_spec, '__defaults__', ('changed',))
        elif change == 'kwdefaults':
            monkeypatch.setattr(cls.find_spec, '__kwdefaults__', {'target': None})
        else:
            monkeypatch.setitem(sys.modules, 'six', ModuleType('six'))
        assert not observer.six_registration.valid()
        assert namespace['entry'](fresh_six).shape == (2, 1)
    finally:
        observer.stop()
    assert observer.result()['resolved_dynamic_calls'] == []
    assert observer.result()['hook_registrations'] == []
    assert observer.result()['errors']


def test_valid_instance_appended_outside_installed_module_is_not_registration(tmp_path, fresh_six):
    six = importlib.import_module('six')
    sys.meta_path.remove(six._importer)
    observer, namespace, _ = prepare(tmp_path)
    observer.start()
    try:
        sys.meta_path.append(six._importer)
        namespace['entry'](fresh_six)
    finally:
        observer.stop()
    assert observer.result()['resolved_dynamic_calls'] == []
    assert observer.result()['hook_registrations'] == []


def test_reload_removing_a_baseline_importer_is_not_recognized(tmp_path, fresh_six):
    six = importlib.import_module('six')
    observer, namespace, _ = prepare(tmp_path)
    observer.start()
    try:
        importlib.reload(six)
        namespace['entry'](fresh_six)
    finally:
        observer.stop()
    assert observer.result()['resolved_dynamic_calls'] == []
    assert observer.result()['hook_registrations'] == []


def test_mutation_after_literal_invalidates_earlier_resolution(tmp_path, fresh_six):
    observer, namespace, _ = prepare(tmp_path)
    observer.start()
    try:
        six = importlib.import_module('six')
        namespace['entry'](fresh_six)
        six._importer.known_modules['scipy'] = object()
    finally:
        observer.stop()
    assert observer.result()['resolved_dynamic_calls'] == []


def test_unobserved_literal_cannot_be_certified_by_six_registration(tmp_path, fresh_six):
    observer, _, _ = prepare(tmp_path)
    observer.start()
    try:
        importlib.import_module('six')
        assert observer._hooks_match('scipy.sparse')
        assert not observer._hooks_match('six.moves')
    finally:
        observer.stop()
    assert observer.result()['resolved_dynamic_calls'] == []
    assert not observer.result()['full_workflow_certified']
