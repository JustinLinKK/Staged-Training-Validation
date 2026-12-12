"""Synthetic refit coverage; no archived source is executed by these tests."""
import ast
import hashlib
import importlib.metadata
import json
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest

from model_preflight.execution.refit_workflow import _owned_function, validate_refit_sites
from model_preflight.execution.workflow import WorkflowObserver, inspect_workflow_sources

LOADER = '''from pathlib import Path

def _program(values):
    path = Path(PROGRAM)
    exec(compile(path.read_text(), str(path), 'exec'), values)

def fit(model, batch, context):
    return model.fit(batch['features']['matrix'], batch['target'])

def predict(model, batch, context):
    return model.predict_proba(batch['features']['matrix'])[:, 1]

def train(state, context):
    _program({'_contract': context, '_contract_collect': False,
              '_contract_state': state, '_shared_fit': fit, '_shared_predict': predict})
'''
IMPORTS = '''from pathlib import Path
import random
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
'''
BODY = '''random.seed(42)
np.random.seed(42)
root = Path(_contract['resources']['input'])
labels = pd.read_csv(root / 'train_labels.csv')
ids = labels['id'].values
y = labels['target'].values.astype(np.int32)
X = np.stack([np.load(root / 'train' / (sid + '.npy')) for sid in ids])
tr_idx, val_idx = np.array([0, 1]), np.array([2, 3])
clf = HistGradientBoostingClassifier(max_iter=2, max_leaf_nodes=3, min_samples_leaf=1,
                                    early_stopping=False, random_state=42)
if _contract_collect:
    _contract_capture(globals(), locals())
else:
    clf = _contract_state.model
_shared_fit(clf, {'features': {'matrix': X[tr_idx]}, 'target': y[tr_idx]}, _contract)
val_pred = _shared_predict(clf,
    {'features': {'matrix': X[val_idx]}, 'target': y[val_idx]}, _contract)
print(f'AUC: {roc_auc_score(y[val_idx], val_pred):.6f}')
clf.fit(X, y)
sub = pd.read_csv(root / 'sample_submission.csv')
test_ids = sub['id'].values
X_test = np.stack([np.load(root / 'test' / (sid + '.npy')) for sid in test_ids])
test_pred = clf.predict_proba(X_test)[:, 1]
sub['target'] = test_pred
for destination in (Path(_contract['paths']['output_dir']),
                    Path(_contract['paths']['scratch_dir'])):
    sub.to_csv(destination / 'submission.csv', index=False)
'''


def position(node):
    return dict(line=node.lineno, column=node.col_offset,
                end_line=node.end_lineno, end_column=node.end_col_offset)


def fixture(tmp_path, *, main=False, assigned=False, mutation=None):
    body = BODY
    if assigned:
        body = body.replace("print(f'AUC: {roc_auc_score(y[val_idx], val_pred):.6f}')",
                            "auc = roc_auc_score(y[val_idx], val_pred)\nprint(auc)")
    if mutation:
        body = mutation(body)
    source = IMPORTS + ('\ndef main():\n' + ''.join('    ' + line + '\n'
                         for line in body.splitlines()) + '\nmain()\n' if main else body)
    loader, program = tmp_path / 'pipeline.py', tmp_path / 'program.py'
    loader.write_text(LOADER)
    program.write_text(source)
    for split, ids in [('train', 'abcd'), ('test', 'ef')]:
        (tmp_path / split).mkdir()
        for index, name in enumerate(ids):
            np.save(tmp_path / split / (name + '.npy'),
                    np.array([index / 4, index / 8], np.float32))
    (tmp_path / 'train_labels.csv').write_text('id,target\na,0\nb,1\nc,0\nd,1\n')
    (tmp_path / 'sample_submission.csv').write_text('id,target\ne,0\nf,0\n')
    for name in ('output', 'scratch'):
        (tmp_path / name).mkdir()
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    selectors = {'preparation_capture': '_contract_capture', 'fit': '_shared_fit',
                 'heldout_predict': '_shared_predict', 'metric': 'roc_auc_score',
                 'refit': 'clf.fit', 'test_predict': 'clf.predict_proba', 'output': 'sub.to_csv',
                 'output_copy': 'sub.to_csv'}
    selected = {role: next(node for node in calls if ast.unparse(node.func) == name)
                for role, name in selectors.items()}
    variables = {'model': 'clf', 'row_ids': 'ids', 'all_target': 'y', 'all_features': 'X',
                 'train_indices': 'tr_idx', 'validation_indices': 'val_idx',
                 'train_features': 'X[tr_idx]', 'train_target': 'y[tr_idx]',
                 'validation_features': 'X[val_idx]', 'validation_target': 'y[val_idx]',
                 'validation_prediction': 'val_pred', 'test_ids': 'test_ids',
                 'test_features': 'X_test', 'test_prediction': 'test_pred', 'output_frame': 'sub'}
    if assigned:
        variables['metric'] = 'auc'
    spec = {'kind': 'cpu_refit', 'data_layout': 'seti_npy', 'scope': 'main' if main else '<module>',
            'loader': {'path': str(loader), 'symbol': '_program'},
            'program': {'path': str(program)},
            'call_sites': {role: position(node) for role, node in selected.items()},
            'variables': variables, 'resource': 'input', 'train_csv': 'train_labels.csv',
            'sample_csv': 'sample_submission.csv', 'output_csv': 'submission.csv',
            'secondary_output_csv': 'submission.csv', 'id_column': 'id', 'target_column': 'target',
            'feature_key': 'matrix', 'metric_symbol': 'roc_auc_score',
            'estimator': 'HistGradientBoostingClassifier'}
    refs = {name: 'pipeline:' + name for name in ('fit', 'predict')}
    submission = {'kind': 'cpu', 'entrypoint': 'pipeline:train', 'pipeline': refs,
                  'dependencies': [{'name': 'scikit-learn',
                                    'version': importlib.metadata.version('scikit-learn')}],
                  'callable_files': {value: str(loader)
                                     for value in [*refs.values(), 'pipeline:train']},
                  'code_files': [{'path': str(path),
                                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                                 for path in (loader, program)],
                  'workflow': {'native_program': spec},
                  'resources': [{'name': 'input', 'path': str(tmp_path), 'kind': 'dataset'}]}
    context = {'resources': {'input': str(tmp_path)}, 'parameters': {}, 'settings': {},
               'paths': {name + '_dir': str(tmp_path / name) for name in ('output', 'scratch')},
               'mode': 'train'}
    namespace = {'PROGRAM': str(program)}
    exec(compile(loader.read_bytes(), str(loader), 'exec'), namespace)
    return submission, context, namespace


def observe(submission, context, namespace):
    captured = {}

    class Ready(BaseException):
        pass

    def capture(global_values, local_values):
        captured.update(global_values)
        captured.update(local_values)
        raise Ready()

    source = inspect_workflow_sources(submission)
    failure = None
    with WorkflowObserver(None, context, source, submission) as observer:
        with suppress(Ready):
            namespace['_program']({'_contract': context, '_contract_collect': True,
                                   '_contract_capture': capture})
        state = SimpleNamespace(model=captured['clf'], batch={
            'features': {'matrix': captured['X'][captured['tr_idx']]},
            'target': captured['y'][captured['tr_idx']]},
            evidence={'dataset_length': 2, 'sample_indices': [0, 1]},
            functions={'entrypoint': namespace['train'], 'fit': namespace['fit'],
                       'predict': namespace['predict']})
        observer.bind(state)
        try:
            namespace['train'](state, context)
        except Exception as exc:
            failure = type(exc).__name__ + ': ' + str(exc)
    return observer.result('exact-contract'), failure


@pytest.mark.parametrize('main', [False, True])
@pytest.mark.parametrize('assigned', [False, True])
def test_complete_native_refit_metric_and_two_outputs(tmp_path, main, assigned):
    result, failure = observe(*fixture(tmp_path, main=main, assigned=assigned))
    assert failure is None
    assert result['status'] == 'PASS', result
    native = result['native_program']
    assert native['completed_roles'].count('metric') == 1
    assert native['completed_roles'].count('refit') == 1
    assert native['evidence']['refit']['full_content_order_targets_match']
    assert len(native['evidence']['suffix']['outputs']) == 2
    assert native['evidence']['suffix']['train_rows'] == 4
    assert native['evidence']['suffix']['heldout_rows'] == 2
    assert native['evidence']['test_input']['rows'] == 2


@pytest.mark.parametrize('changed', ['X_test[::-1].copy()', 'X_test[:1].copy()',
                                     'np.asfortranarray(X_test)'])
def test_post_call_restoration_cannot_replace_actual_test_input_evidence(tmp_path, changed):
    call = 'test_pred = clf.predict_proba(X_test)[:, 1]'
    replacement = 'saved_test = X_test\nX_test = ' + changed + '\n' + call
    replacement += '\nX_test = saved_test'
    args = fixture(tmp_path, mutation=lambda body: body.replace(call, replacement))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert not result['native_program'].get('evidence', {}).get('suffix')


def test_value_equivalent_test_copy_and_native_parameter_change_remain_supported(tmp_path):
    def mutation(body):
        return body.replace('clf.fit(X, y)', 'clf.set_params(max_iter=3)\nclf.fit(X, y)').replace(
            "sub['target'] = test_pred", "X_test = X_test.copy()\nsub['target'] = test_pred")

    result, failure = observe(*fixture(tmp_path, mutation=mutation))
    assert failure is None
    assert result['status'] == 'PASS', result


@pytest.mark.parametrize('field,value', [
    ('train_features', 'X[val_idx]'), ('validation_target', 'y[tr_idx]'),
    ('train_features', 'X[:2]'), ('all_features', 'other'),
    ('validation_features', "eval('X')"),
])
def test_refit_binding_rejects_expression_or_population_changes(tmp_path, field, value):
    submission, _, _ = fixture(tmp_path)
    spec = submission['workflow']['native_program']
    spec['variables'][field] = value
    with pytest.raises(ValueError):
        validate_refit_sites(spec)


@pytest.mark.parametrize('replacement', [
    "X = X[::-1].copy()\nclf.fit(X, y)",
    "y = y[::-1].copy()\nclf.fit(X, y)",
    "X = X[:2]\ny = y[:2]\nclf.fit(X, y)",
    "clf = HistGradientBoostingClassifier(max_iter=2)\nclf.fit(X, y)",
    "clf.set_params(max_iter=0)\nclf.fit(X, y)",
])
def test_changed_refit_arguments_model_or_native_exception_never_complete(tmp_path, replacement):
    args = fixture(tmp_path, main=True,
                   mutation=lambda body: body.replace('clf.fit(X, y)', replacement))
    result, failure = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert 'refit' not in result['native_program']['completed_roles']
    assert failure is not None or result['unresolved']


def test_skipped_refit_is_missing_even_when_main_returns_normally(tmp_path):
    args = fixture(tmp_path, main=True,
                   mutation=lambda body: body.replace('clf.fit(X, y)', 'return\nclf.fit(X, y)'))
    result, failure = observe(*args)
    assert failure is None
    assert result['status'] == 'INCONCLUSIVE'
    assert 'refit' not in result['native_program']['completed_roles']


@pytest.mark.parametrize('mutation', [
    lambda body: body.replace("Path(_contract['paths']['scratch_dir'])",
                              "Path(_contract['paths']['output_dir'])"),
    lambda body: body.replace("Path(_contract['paths']['scratch_dir'])",
                              "Path(_contract['paths']['scratch_dir']) / 'absent'"),
    lambda body: body.replace("Path(_contract['paths']['scratch_dir'])):",
                              "Path(_contract['paths']['scratch_dir']), "
                              "Path(_contract['paths']['scratch_dir'])):"),
])
def test_duplicate_failed_or_third_output_does_not_certify(tmp_path, mutation):
    result, _ = observe(*fixture(tmp_path, mutation=mutation))
    assert result['status'] == 'INCONCLUSIVE'


def test_metric_alias_rebinding_is_not_observed_as_the_dependency(tmp_path):
    args = fixture(tmp_path, mutation=lambda body: body.replace(
        "print(f'AUC:", "roc_auc_score = lambda a, b: 0.5\nprint(f'AUC:"))
    result, failure = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert 'metric' not in result['native_program']['completed_roles']
    assert failure is not None or result['unresolved']


def test_actual_library_one_class_nan_metric_is_not_sanitized(tmp_path):
    args = fixture(tmp_path)
    (tmp_path / 'train_labels.csv').write_text('id,target\na,0\nb,1\nc,0\nd,0\n')
    result, failure = observe(*args)
    assert failure is None
    assert result['metric_failure'] is True
    assert result['native_program']['metric_failure'] is True
    assert result['status'] == 'INCONCLUSIVE'


def test_dependency_default_mutation_is_rejected(monkeypatch):
    from sklearn.metrics import roc_auc_score

    original = roc_auc_score.__wrapped__
    changed = dict(original.__kwdefaults__)
    changed['average'] = 'weighted'
    monkeypatch.setattr(original, '__kwdefaults__', changed)
    with pytest.raises(ValueError, match='defaults'):
        _owned_function(roc_auc_score)


def test_extra_estimator_or_output_call_requires_another_profile(tmp_path):
    args = fixture(tmp_path, mutation=lambda body: body + "sub.to_csv('third.csv', index=False)\n")
    with pytest.raises(ValueError, match='additional'):
        validate_refit_sites(args[0]['workflow']['native_program'])


def test_main_scope_cannot_be_a_decorated_or_argument_function(tmp_path):
    submission, _, _ = fixture(tmp_path, main=True)
    path = next(item['path'] for item in submission['code_files']
                if item['path'].endswith('program.py'))
    source = Path(path).read_text().replace('def main():', 'def main(unbound):')
    Path(path).write_text(source)
    with pytest.raises(ValueError, match='zero-argument'):
        validate_refit_sites(submission['workflow']['native_program'])


def test_formal_refit_schema_rejects_unrestricted_expression_metadata(tmp_path):
    submission, _, _ = fixture(tmp_path)
    path = Path(__file__).parents[2] / 'src/model_preflight/manifest/schema_v1.json'
    definitions = json.loads(path.read_text())['$defs']
    validator = jsonschema.Draft202012Validator(
        {'$ref': '#/$defs/native_workflow', '$defs': definitions})
    validator.validate(submission['workflow'])
    submission['workflow']['native_program']['variables']['train_features'] = 'X[:2]'
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(submission['workflow'])


def test_another_installed_metric_cannot_replace_the_auc_export(tmp_path, monkeypatch):
    import sklearn.metrics

    from model_preflight.execution.refit_workflow import RefitProgramObserver

    submission, context, _ = fixture(tmp_path)
    monkeypatch.setattr(sklearn.metrics, 'roc_auc_score', sklearn.metrics.average_precision_score)
    with pytest.raises(ValueError, match='rebound'):
        RefitProgramObserver(submission, context, lambda: {})


def test_another_installed_fit_cannot_replace_the_estimator_method(tmp_path, monkeypatch):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

    from model_preflight.execution.refit_workflow import RefitProgramObserver

    submission, context, _ = fixture(tmp_path)
    monkeypatch.setattr(HistGradientBoostingClassifier, 'fit', ExtraTreesClassifier.fit)
    with pytest.raises(ValueError, match='owned class'):
        RefitProgramObserver(submission, context, lambda: {})
