"""Actual split-array provenance, without archived preparation or model execution."""

import ast
import copy
import hashlib
import json
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
import test_refit_workflow as indexed

from model_preflight.execution.refit_workflow import validate_refit_sites
from model_preflight.execution.workflow import WorkflowObserver, inspect_workflow_sources


def fixture(tmp_path, monkeypatch, mutation=None, main=False):
    monkeypatch.setattr(indexed, 'IMPORTS', indexed.IMPORTS
                        + 'from sklearn.model_selection import train_test_split\n')

    def arrays(body):
        body = body.replace('tr_idx, val_idx = np.array([0, 1]), np.array([2, 3])',
            'X_tr, X_val, y_tr, y_val = train_test_split(\n'
            '    X, y, test_size=0.5, random_state=42, stratify=y)')
        for old, new in [('X[tr_idx]', 'X_tr'), ('y[tr_idx]', 'y_tr'),
                         ('X[val_idx]', 'X_val'), ('y[val_idx]', 'y_val')]:
            body = body.replace(old, new)
        return mutation(body) if mutation else body

    submission, context, namespace = indexed.fixture(tmp_path, main=main, mutation=arrays)
    spec = submission['workflow']['native_program']
    for name in ('train_indices', 'validation_indices'):
        spec['variables'].pop(name)
    spec['variables'].update(train_features='X_tr', train_target='y_tr',
                              validation_features='X_val', validation_target='y_val')
    tree = ast.parse(Path(spec['program']['path']).read_bytes())
    split = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and ast.unparse(node.func) == 'train_test_split')
    spec['split'] = {'kind': 'sklearn_train_test_split', 'symbol': 'train_test_split',
                     'call_site': indexed.position(split)}
    return submission, context, namespace


def observe(submission, context, namespace, mutate_binding=None):
    captured = {}

    class Ready(BaseException):
        pass

    def capture(global_values, local_values):
        captured.update(global_values)
        captured.update(local_values)
        raise Ready()

    failure = None
    with WorkflowObserver(None, context, inspect_workflow_sources(submission), submission) as seen:
        with suppress(Ready):
            namespace['_program']({'_contract': context, '_contract_collect': True,
                                   '_contract_capture': capture})
        state = SimpleNamespace(model=captured['clf'], batch={
            'features': {'matrix': captured['X_tr']}, 'target': captured['y_tr']},
            evidence={'dataset_length': 2, 'sample_indices': [0, 1]},
            functions={'entrypoint': namespace['train'], 'fit': namespace['fit'],
                       'predict': namespace['predict']})
        if mutate_binding:
            mutate_binding(seen, captured)
        seen.bind(state)
        try:
            namespace['train'](state, context)
        except Exception as exc:
            failure = type(exc).__name__ + ': ' + str(exc)
    return seen.result('exact-contract'), failure


@pytest.mark.parametrize('main', [False, True])
def test_actual_array_split_both_fits_metric_and_outputs(tmp_path, monkeypatch, main):
    submission, context, namespace = fixture(tmp_path, monkeypatch, main=main)
    schema = json.loads((Path(__file__).parents[2]
                         / 'src/model_preflight/manifest/schema_v1.json').read_text())
    jsonschema.Draft202012Validator({'$defs': schema['$defs'],
        '$ref': '#/$defs/native_refit_workflow'}).validate(submission['workflow'])
    result, failure = observe(submission, context, namespace)
    assert failure is None and result['status'] == 'PASS', result
    native = result['native_program']
    assert native['completed_roles'].count('refit') == 1
    split = native['evidence']['native_split']
    assert set(split) == {'preparation', 'entrypoint'}
    assert (split['preparation']['train_indices_sha256'] ==
            split['entrypoint']['train_indices_sha256'])
    assert split['preparation']['train_rows'] == split['preparation']['validation_rows'] == 2
    assert len(native['evidence']['suffix']['outputs']) == 2


def test_duplicate_feature_values_do_not_supply_row_identity(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    for path in (tmp_path / 'train').glob('*.npy'):
        np.save(path, np.zeros(2, np.float32))
    result, failure = observe(*args)
    assert failure is None and result['status'] == 'PASS', result
    split = result['native_program']['evidence']['native_split']['preparation']
    assert split['train_indices_sha256'] != split['validation_indices_sha256']


def test_duplicate_values_cannot_hide_changed_actual_indices(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    for path in (tmp_path / 'train').glob('*.npy'):
        np.save(path, np.zeros(2, np.float32))

    def change(seen, _captured):
        record = seen.native.split_records['preparation']
        record['train_indices'] = record['train_indices'][::-1].copy()

    result, _ = observe(*args, mutate_binding=change)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('change', [
    'X_tr = X_tr[::-1].copy()', 'y_tr = y_tr[::-1].copy()',
    'X_val = X_val[:1]', 'y_val = y_val[:1]',
    'X_tr = np.asfortranarray(X_tr)', 'X = X[::-1].copy()',
    'X_tr[:] = X_tr[::-1]', 'y_tr[:] = y_tr[::-1]', 'y[:] = y[::-1]',
])
def test_changed_native_split_alias_or_population_never_passes(tmp_path, monkeypatch, change):
    args = fixture(tmp_path, monkeypatch, mutation=lambda body: body.replace(
        'clf = HistGradientBoostingClassifier', change + '\nclf = HistGradientBoostingClassifier'))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('field', ['train_indices', 'validation_indices', 'rng_before'])
def test_changed_captured_index_or_rng_binding_is_unresolved(tmp_path, monkeypatch, field):
    def change(seen, _captured):
        record = seen.native.split_records['preparation']
        if field == 'rng_before':
            record[field] = {**record[field], 'state_sha256': 'changed'}
        else:
            record[field] = record[field][::-1].copy()

    result, _ = observe(*fixture(tmp_path, monkeypatch), mutate_binding=change)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('change', [
    'clf = HistGradientBoostingClassifier(max_iter=2)\nclf.fit(X, y)',
    'raise RuntimeError("stop before second fit")\nclf.fit(X, y)',
])
def test_missing_refit_or_substituted_model_remains_unresolved(tmp_path, monkeypatch, change):
    result, _ = observe(*fixture(tmp_path, monkeypatch, mutation=lambda body: body.replace(
        'clf.fit(X, y)', change)))
    assert result['status'] == 'INCONCLUSIVE'
    assert 'refit' not in result['native_program']['completed_roles']


def test_missing_second_output_remains_unresolved(tmp_path, monkeypatch):
    result, _ = observe(*fixture(tmp_path, monkeypatch, mutation=lambda body: body.replace(
        "sub.to_csv(destination / 'submission.csv', index=False)",
        "sub.to_csv(destination / 'submission.csv', index=False)\n    break")))
    assert result['status'] == 'INCONCLUSIVE'
    assert 'output_copy' not in result['native_program']['completed_roles']


def test_split_export_replacement_is_not_installed_provenance(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch, mutation=lambda body: body.replace(
        'X_tr, X_val, y_tr, y_val = train_test_split(',
        'original_split = train_test_split\n'
        'train_test_split = lambda *args, **kwargs: original_split(*args, **kwargs)\n'
        'X_tr, X_val, y_tr, y_val = train_test_split('))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('change', ['wrapped', 'defaults'])
def test_mutated_installed_split_decorator_is_unresolved(tmp_path, monkeypatch, change):
    from sklearn.model_selection import train_test_split

    leaf = train_test_split.__wrapped__
    if change == 'wrapped':
        monkeypatch.setattr(train_test_split, '__wrapped__', leaf)
        statement = 'train_test_split.__wrapped__ = lambda *args, **kwargs: None'
    else:
        monkeypatch.setattr(leaf, '__kwdefaults__', dict(leaf.__kwdefaults__))
        statement = "train_test_split.__wrapped__.__kwdefaults__['random_state'] = 99"
    args = fixture(tmp_path, monkeypatch, mutation=lambda body: body.replace(
        'X_tr, X_val, y_tr, y_val = train_test_split(',
        statement + '\nX_tr, X_val, y_tr, y_val = train_test_split('))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'


def test_missing_preparation_split_observation_is_unresolved(tmp_path, monkeypatch):
    def change(seen, _captured):
        seen.native.split_records.pop('preparation')

    result, _ = observe(*fixture(tmp_path, monkeypatch), mutate_binding=change)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('mutation', ['missing_split', 'invented_indices'])
def test_schema_does_not_allow_aliases_without_observed_index_binding(
        tmp_path, monkeypatch, mutation):
    submission, _, _ = fixture(tmp_path, monkeypatch)
    spec = submission['workflow']['native_program']
    if mutation == 'missing_split':
        spec.pop('split')
    else:
        spec['variables']['train_indices'] = 'invented'
    schema = json.loads((Path(__file__).parents[2]
                         / 'src/model_preflight/manifest/schema_v1.json').read_text())
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator({'$defs': schema['$defs'],
            '$ref': '#/$defs/native_refit_workflow'}).validate(submission['workflow'])


@pytest.mark.parametrize('mutation', ['field_order', 'call_site', 'literal_indices', 'import'])
def test_static_split_proof_rejects_changed_binding(tmp_path, monkeypatch, mutation):
    submission, _, _ = fixture(tmp_path, monkeypatch)
    spec = copy.deepcopy(submission['workflow']['native_program'])
    if mutation == 'field_order':
        spec['variables']['train_features'], spec['variables']['validation_features'] = (
            spec['variables']['validation_features'], spec['variables']['train_features'])
    elif mutation == 'call_site':
        spec['split']['call_site']['line'] += 1
    elif mutation == 'literal_indices':
        spec['variables']['train_indices'] = 'unobserved'
    else:
        program = Path(spec['program']['path'])
        program.write_text(program.read_text().replace('from sklearn.model_selection import',
                                                       'from another_package import'))
        submission['code_files'][1]['sha256'] = hashlib.sha256(program.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        validate_refit_sites(spec)
