"""Native capped-index provenance without changing candidate inputs or refit behavior."""

import ast
import hashlib
import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from test_refit_workflow import fixture, observe, position
from test_replacement_workflow import replacement_fixture

from model_preflight.execution.refit_workflow import validate_refit_sites

CAP = '''if len(labels) > MAX_TRAIN:
    keep, _ = train_test_split(np.arange(len(labels)), train_size=MAX_TRAIN,
        random_state=SEED, stratify=labels['target'].to_numpy())
    labels = labels.iloc[np.sort(keep)].reset_index(drop=True)
'''


def capped_fixture(tmp_path, *, main=False, mutation=None, replacement=True,
                   separate_outputs=False):
    build = replacement_fixture if replacement else fixture
    submission, context, namespace = build(tmp_path, main=main)
    spec = submission['workflow']['native_program']
    path = Path(spec['program']['path'])
    source = path.read_text()
    source = ('from sklearn.model_selection import train_test_split\n'
              'MAX_TRAIN = 6\nSEED = 42\n' + source)
    indent = '    ' if main else ''
    cap = ''.join(indent + line + '\n' for line in CAP.splitlines())
    source = source.replace(indent + "ids = labels['id'].values", cap + indent
                            + "ids = labels['id'].values")
    source = source.replace('tr_idx, val_idx = np.array([0, 1]), np.array([2, 3])',
                            'tr_idx, val_idx = train_test_split(np.arange(len(y)), '
                            'test_size=1/3, random_state=42, stratify=y)')
    source = source.replace('clf.fit(X, y)\n', 'clf.fit(X, y)\n' + indent + 'del X\n')
    if separate_outputs:
        start = source.index(indent + 'for destination in ')
        source = source[:start] + ''.join(
            indent + "sub.to_csv(Path(_contract['paths']['" + name
            + "_dir']) / 'submission.csv', index=False)\n" for name in ('output', 'scratch'))
    if mutation:
        source = mutation(source)
    path.write_text(source)
    for index, name in enumerate('ghij', 4):
        np.save(tmp_path / 'train' / (name + '.npy'),
                np.array([index / 4, index / 8], np.float32))
    (tmp_path / 'train_labels.csv').write_text(
        'id,target\na,0\nb,1\nc,0\nd,1\ng,0\nh,1\ni,0\nj,1\n')
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    selectors = {'preparation_capture': '_contract_capture', 'fit': '_shared_fit',
                 'heldout_predict': '_shared_predict', 'metric': 'roc_auc_score',
                 'refit': 'clf.fit', 'test_predict': 'clf.predict_proba',
                 'output': 'sub.to_csv', 'output_copy': 'sub.to_csv'}
    spec['call_sites'] = {role: position(next(node for node in calls
                                           if ast.unparse(node.func) == name))
                          for role, name in selectors.items()}
    if separate_outputs:
        outputs = sorted((node for node in calls if ast.unparse(node.func) == 'sub.to_csv'),
                         key=lambda node: node.lineno)
        assert len(outputs) == 2
        spec['call_sites']['output_copy'] = position(outputs[1])
    if replacement:
        spec['replacement_estimator']['call_site'] = position(next(
            node for node in calls if ast.unparse(node.func) == 'fresh_model'))
    cap_call = next(node for node in calls if ast.unparse(node.func) == 'train_test_split'
                    and any(item.arg == 'train_size' for item in node.keywords))
    spec['population_selection'] = {'kind': 'sklearn_stratified_index_cap',
        'symbol': 'train_test_split', 'call_site': position(cap_call),
        'frame': 'labels', 'selected_indices': 'keep'}
    for item in submission['code_files']:
        if item['path'] == str(path):
            item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return submission, context, namespace


@pytest.mark.parametrize('main', [False, True])
def test_exact_native_cap_refit_before_delete_and_both_outputs(tmp_path, main):
    args = capped_fixture(tmp_path, main=main)
    before = (tmp_path / 'train_labels.csv').read_bytes()
    result, failure = observe(*args)
    assert failure is None and result['status'] == 'PASS', result
    evidence = result['native_program']['evidence']
    assert evidence['suffix']['train_rows'] == 6
    assert evidence['suffix']['test_rows'] == 2
    assert evidence['refit']['full_content_order_targets_match']
    for phase in ('preparation', 'entrypoint'):
        selected = evidence['native_population'][phase]
        assert selected['full_csv_rows'] == 8 and selected['selected_rows'] == 6
        assert selected['full_csv_sha256'] == hashlib.sha256(before).hexdigest()
        assert selected['selected_indices_b64']
        assert selected['selected_ids_sha256'] and selected['selected_target_sha256']
    assert (tmp_path / 'train_labels.csv').read_bytes() == before
    assert len(evidence['suffix']['outputs']) == 2


def test_same_instance_refit_delete_and_distinct_output_sites(tmp_path):
    result, failure = observe(*capped_fixture(tmp_path, replacement=False,
                                              separate_outputs=True))
    assert failure is None and result['status'] == 'PASS', result
    native = result['native_program']
    assert 'replacement' not in native['completed_roles']
    assert native['evidence']['refit']['full_content_order_targets_match']
    assert len(native['evidence']['suffix']['outputs']) == 2


def test_existing_contract_without_population_opt_in_stays_unresolved(tmp_path):
    args = capped_fixture(tmp_path)
    del args[0]['workflow']['native_program']['population_selection']
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('old,new', [
    ('np.sort(keep)', 'keep[::-1]'),
    ('train_size=MAX_TRAIN', 'train_size=MAX_TRAIN - 1'),
    ('stratify=labels[\'target\'].to_numpy()', 'stratify=None'),
    ('MAX_TRAIN = 6', 'MAX_TRAIN = 6\nMAX_TRAIN = 6'),
    ('reset_index(drop=True)', 'reset_index(drop=False)'),
])
def test_unsupported_population_grammar_stays_unresolved(tmp_path, old, new):
    args = capped_fixture(tmp_path, mutation=lambda source: source.replace(old, new))
    with pytest.raises(ValueError, match='cap'):
        validate_refit_sites(args[0]['workflow']['native_program'])


@pytest.mark.parametrize('statement', [
    'keep = keep[::-1].copy()',
    'labels = labels.iloc[::-1].reset_index(drop=True)',
    "labels['target'] = 1 - labels['target']",
])
def test_selected_indices_ids_or_targets_cannot_change_after_native_return(tmp_path, statement):
    args = capped_fixture(tmp_path, mutation=lambda source: source.replace(
        "ids = labels['id'].values", statement + "\nids = labels['id'].values"))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('statement', [
    "globals()['MAX_TRAIN'] = 5",
    "globals()['MAX_TRAIN'] = 9",
    "globals()['SEED'] = 7",
    'train_test_split = lambda *args, **kwargs: (np.arange(6), np.arange(6, 8))',
])
def test_missing_or_replaced_native_split_and_changed_literal_settings_fail_closed(
    tmp_path, statement,
):
    args = capped_fixture(tmp_path, mutation=lambda source: source.replace(
        'if len(labels) > MAX_TRAIN:', statement + '\nif len(labels) > MAX_TRAIN:'))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'


def test_entrypoint_cap_rng_must_match_real_preparation_boundary(tmp_path):
    args = capped_fixture(tmp_path, mutation=lambda source: source.replace(
        'if len(labels) > MAX_TRAIN:',
        "if not _contract_collect:\n    random.random()\nif len(labels) > MAX_TRAIN:"))
    result, _ = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert any('RNG chronology' in item for item in result['unresolved'])


def test_population_opt_in_schema_is_local_to_refit(tmp_path):
    args = capped_fixture(tmp_path)
    schema = json.loads((Path(__file__).parents[2]
                         / 'src/model_preflight/manifest/schema_v1.json').read_text())
    native = args[0]['workflow']['native_program']
    jsonschema.validate({'native_program': native},
                        {'$defs': schema['$defs'], '$ref': '#/$defs/native_refit_workflow'})
    native['population_selection']['untrusted_complete'] = True
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({'native_program': native},
                        {'$defs': schema['$defs'], '$ref': '#/$defs/native_refit_workflow'})
