"""Fresh constructor proof without replacing the original model-instance guards."""
import ast
import hashlib
import json
from pathlib import Path

import jsonschema
import pytest
from test_refit_workflow import fixture, observe, position

from model_preflight.execution.refit_workflow import RefitProgramObserver, validate_refit_sites

FACTORY = '''REPLACEMENT_SEED = 42

def fresh_model():
    return HistGradientBoostingClassifier(max_iter=3, max_leaf_nodes=3, min_samples_leaf=1,
                                         early_stopping=False, random_state=REPLACEMENT_SEED)

'''


def replacement_fixture(tmp_path, *, main=False, factory=FACTORY, mutate=None,
                        factory_name='fresh_model'):
    submission, context, namespace = fixture(tmp_path, main=main)
    spec = submission['workflow']['native_program']
    path = Path(spec['program']['path'])
    source = path.read_text()
    start = source.index('def main():') if main else source.index('random.seed(42)')
    source = source[:start] + factory + source[start:]
    indent = '    ' if main else ''
    source = source.replace('clf.fit(X, y)', 'clf = fresh_model()\n' + indent + 'clf.fit(X, y)')
    if mutate:
        source = mutate(source)
    source = source.replace('fresh_model', factory_name)
    path.write_text(source)
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    selectors = {'preparation_capture': '_contract_capture', 'fit': '_shared_fit',
                 'heldout_predict': '_shared_predict', 'metric': 'roc_auc_score',
                 'refit': 'clf.fit', 'test_predict': 'clf.predict_proba',
                 'output': 'sub.to_csv', 'output_copy': 'sub.to_csv'}
    spec['call_sites'] = {role: position(next(node for node in calls
                                           if ast.unparse(node.func) == name))
                          for role, name in selectors.items()}
    replacement = next(node for node in calls if ast.unparse(node.func) == factory_name)
    spec['replacement_estimator'] = {'factory': factory_name,
                                     'call_site': position(replacement)}
    for item in submission['code_files']:
        if item['path'] == str(path):
            item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return submission, context, namespace


@pytest.mark.parametrize('main', [False, True])
def test_fresh_original_constructor_full_refit_and_outputs(tmp_path, main):
    result, failure = observe(*replacement_fixture(tmp_path, main=main))
    assert failure is None
    assert result['status'] == 'PASS', result
    native = result['native_program']
    assert native['completed_roles'].count('replacement') == 1
    assert native['evidence']['replacement']['fresh_instance']
    assert native['evidence']['replacement']['constructor_kwargs']['max_iter'] == 3
    assert native['evidence']['refit']['full_content_order_targets_match']
    assert native['evidence']['suffix']['train_rows'] == 4
    assert len(native['evidence']['suffix']['outputs']) == 2


def test_source_authored_new_parameter_literal_is_preserved(tmp_path):
    args = replacement_fixture(tmp_path, factory=FACTORY.replace('max_iter=3', 'max_iter=4'),
                               factory_name='another_classifier')
    result, failure = observe(*args)
    assert failure is None and result['status'] == 'PASS'
    evidence = result['native_program']['evidence']['replacement']
    assert evidence['constructor_kwargs']['max_iter'] == 4


def test_original_same_instance_guard_remains_without_opt_in(tmp_path):
    args = replacement_fixture(tmp_path)
    del args[0]['workflow']['native_program']['replacement_estimator']
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('factory', [
    FACTORY.replace('def fresh_model():', 'def fresh_model(value=3):'),
    FACTORY.replace('return HistGradientBoostingClassifier(',
                    'return HistGradientBoostingClassifier(1, '),
    FACTORY.replace('max_iter=3', 'max_iter=int(3)'),
    FACTORY.replace('    return ', '    if True:\n        return '),
    FACTORY.replace('max_iter=3', 'max_iter=[3]'),
    FACTORY.replace('return HistGradientBoostingClassifier(',
                    'raise HistGradientBoostingClassifier('),
    'def fresh_model():\n    return existing_model\n',
])
def test_unproven_factory_forms_rejected(tmp_path, factory):
    submission, _, _ = replacement_fixture(tmp_path, factory=factory)
    with pytest.raises(ValueError, match='replacement'):
        validate_refit_sites(submission['workflow']['native_program'])


@pytest.mark.parametrize('mutation', [
    lambda source: source.replace('clf = fresh_model()',
                                  'fresh_model = lambda: clf\nclf = fresh_model()'),
    lambda source: source.replace('clf = fresh_model()',
                                  "globals()['REPLACEMENT_SEED'] = 7\nclf = fresh_model()"),
    lambda source: source.replace('clf = fresh_model()',
                                  "globals()['REPLACEMENT_SEED'] = 42.0\nclf = fresh_model()"),
    lambda source: source.replace('clf = fresh_model()',
                                  'HistGradientBoostingClassifier = lambda **kw: clf\n'
                                  'clf = fresh_model()'),
    lambda source: source.replace('clf = fresh_model()', 'old = clf\nclf = fresh_model()').replace(
        'test_pred = clf.predict_proba', 'clf = old\ntest_pred = clf.predict_proba'),
    lambda source: source.replace('clf = fresh_model()', 'X = X[::-1].copy()\nclf = fresh_model()'),
    lambda source: source.replace('clf = fresh_model()', 'y = y[::-1].copy()\nclf = fresh_model()'),
    lambda source: source.replace(
        "print(f'AUC: {roc_auc_score(y[val_idx], val_pred):.6f}')\n", '').replace(
        'clf.fit(X, y)', "clf.fit(X, y)\nprint(f'AUC: {roc_auc_score(y[val_idx], val_pred):.6f}')"),
])
def test_runtime_rebinding_or_changed_full_population_cannot_pass(tmp_path, mutation):
    result, _ = observe(*replacement_fixture(tmp_path, mutate=mutation))
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('mutation', [
    lambda source: source.replace('clf.fit(X, y)', 'clf.fit(X[:2], y[:2])'),
    lambda source: source.replace('clf.fit(X, y)', 'if False:\n    clf.fit(X, y)'),
    lambda source: source.replace('clf = fresh_model()', 'if False:\n    clf = fresh_model()'),
])
def test_skipped_or_changed_refit_cannot_satisfy_bound_call_sites(tmp_path, mutation):
    submission, _, _ = replacement_fixture(tmp_path, mutate=mutation)
    with pytest.raises(ValueError):
        validate_refit_sites(submission['workflow']['native_program'])


def test_failed_refit_does_not_certify_complete_replacement_workflow(tmp_path):
    args = replacement_fixture(tmp_path, factory=FACTORY.replace('max_iter=3', 'max_iter=-1'))
    result, failure = observe(*args)
    assert failure is not None
    assert result['status'] != 'PASS'
    assert 'refit' not in result['native_program']['completed_roles']


def test_constructor_exception_is_not_normal_fresh_instance_evidence(tmp_path):
    args = replacement_fixture(tmp_path, factory=FACTORY.replace('max_iter=3', 'unknown_keyword=3'))
    result, failure = observe(*args)
    assert failure is not None
    assert result['status'] != 'PASS'
    assert 'replacement' not in result['native_program']['completed_roles']


def test_installed_constructor_default_mutation_remains_rejected(tmp_path, monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier

    args = replacement_fixture(tmp_path)
    constructor = HistGradientBoostingClassifier.__init__
    monkeypatch.setattr(constructor, '__defaults__', ('another_loss',))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert result['native_program'] is None
    assert any('dependency defaults were changed' in value for value in result['unresolved'])


@pytest.mark.parametrize('after_capture', [False, True])
def test_installed_constructor_class_cell_mutation_remains_rejected(
        tmp_path, monkeypatch, after_capture):
    from sklearn.ensemble import HistGradientBoostingClassifier

    constructor = HistGradientBoostingClassifier.__init__
    assert constructor.__code__.co_freevars == ('__class__',)
    cell = constructor.__closure__[0]
    monkeypatch.setattr(cell, 'cell_contents', cell.cell_contents)

    def mutation(source):
        return source.replace(
            'clf = fresh_model()',
            'HistGradientBoostingClassifier.__init__.__closure__[0].cell_contents = object\n'
            'clf = fresh_model()')

    args = replacement_fixture(tmp_path, mutate=mutation if after_capture else None)
    if not after_capture:
        cell.cell_contents = object
        with pytest.raises(ValueError, match='exact ordinary installed constructor'):
            RefitProgramObserver(args[0], args[1], lambda: {})
        return
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert 'replacement' not in result['native_program']['completed_roles']


def test_installed_refit_method_is_reauthenticated_after_replacement(tmp_path):
    from sklearn.ensemble import HistGradientBoostingClassifier

    # Keep the inherited method owned by its original base until the native mutation.
    assert 'fit' not in vars(HistGradientBoostingClassifier)
    args = replacement_fixture(tmp_path, mutate=lambda source: source.replace(
        'clf = fresh_model()', 'HistGradientBoostingClassifier.fit = lambda self, X, y: self\n'
        'clf = fresh_model()'))
    try:
        result, _ = observe(*args)
    finally:
        if 'fit' in vars(HistGradientBoostingClassifier):
            delattr(HistGradientBoostingClassifier, 'fit')
    assert result['status'] == 'INCONCLUSIVE'
    native = result['native_program']
    assert native is not None, result
    assert native['completed_roles'] == ['fit', 'heldout_predict', 'metric', 'replacement']
    assert native['evidence']['replacement']['fresh_instance']
    assert ('workflow observer error: ValueError: native estimator method was replaced'
            in result['unresolved'])
    assert 'refit' not in native['completed_roles']


def test_replacement_field_is_optional_and_strict(tmp_path):
    submission, _, _ = replacement_fixture(tmp_path)
    schema_path = (Path(validate_refit_sites.__code__.co_filename).parents[1]
                   / 'manifest/schema_v1.json')
    schema = json.loads(schema_path.read_text())
    selected = {'$ref': '#/$defs/native_refit_workflow', '$defs': schema['$defs']}
    jsonschema.validate(submission['workflow'], selected)
    submission['workflow']['native_program']['replacement_estimator']['trust_me'] = True
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(submission['workflow'], selected)
