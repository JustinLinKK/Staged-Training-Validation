import ast
import hashlib
import importlib.metadata

import numpy as np
import pandas as pd
import pytest
from test_direct_workflow import SOURCE, direct_contract
from test_workflow_execution import obligation, run_full_workflow

from model_preflight.core.enums import StageStatus
from model_preflight.execution.pinned_workflow import capture_native_batch, verify_native_batch
from model_preflight.manifest.submission import validate_submission


def batch():
    index = pd.Index([17, 9, 23], name='row')
    features = pd.DataFrame(np.asfortranarray([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
                            columns=['a', 'b'], index=index)
    target = pd.Series([1, 3, 5], dtype=np.float32, index=index, name='target')
    return {'features': {'x': features}, 'target': target}


def test_native_dataframe_and_series_copies_preserve_every_label_and_dtype():
    value, model, ids = batch(), object(), (0, 1, 2)
    original = value['features']['x'].copy(), value['target'].copy()
    expected = capture_native_batch('fit', value, model, ids)
    copied = {'features': {'x': original[0]}, 'target': original[1]}
    assert verify_native_batch(expected, copied, model, ids)['rows'] == 3
    pd.testing.assert_frame_equal(value['features']['x'], original[0], check_exact=True)
    pd.testing.assert_series_equal(value['target'], original[1], check_exact=True)


@pytest.mark.parametrize('change', ['columns', 'index', 'rows', 'dtype', 'target_index',
                                   'target_name', 'model', 'mixed', 'extension'])
def test_tabular_changes_cannot_reuse_captured_population(change):
    value, model, ids = batch(), object(), (0, 1, 2)
    expected = capture_native_batch('fit', value, model, ids)
    frame = value['features']['x']
    if change == 'columns':
        value['features']['x'] = frame[['b', 'a']]
    elif change == 'index':
        frame.index = pd.Index([0, 1, 2], name='row')
    elif change == 'rows':
        value['features']['x'] = frame.iloc[::-1]
    elif change == 'dtype':
        value['features']['x'] = frame.astype(np.float64)
    elif change == 'target_index':
        value['target'].index = pd.Index([23, 9, 17], name='row')
    elif change == 'target_name':
        value['target'].name = 'changed'
    elif change == 'model':
        model = object()
    elif change == 'mixed':
        value['features']['x'] = frame.astype({'b': np.float64})
    elif change == 'extension':
        value['features']['x'] = frame.astype('Float32')
    with pytest.raises(ValueError):
        verify_native_batch(expected, value, model, ids)


def test_numeric_feature_nan_is_bound_without_changing_native_values():
    value, model = batch(), object()
    value['features']['x'].iloc[1, 0] = np.nan
    expected = capture_native_batch('fit', value, model, (0, 1, 2))
    assert verify_native_batch(expected, value, model, (0, 1, 2))['rows'] == 3
    assert np.isnan(value['features']['x'].iloc[1, 0])


def test_equal_range_labels_do_not_hide_different_range_metadata():
    value, model = batch(), object()
    value['features']['x'] = value['features']['x'].iloc[:1].copy()
    value['target'] = value['target'].iloc[:1].copy()
    value['features']['x'].index = pd.RangeIndex(0, 1, 1)
    expected = capture_native_batch('fit', value, model, (0,))
    value['features']['x'].index = pd.RangeIndex(0, 2, 2)
    with pytest.raises(ValueError):
        verify_native_batch(expected, value, model, (0,))


def dataframe_contract(tmp_path, change=None):
    replacements = ast.parse('''
def read_rows(path):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    index = pd.Index([17, 9, 23][:len(rows)], name='row')
    matrix = pd.DataFrame(np.asfortranarray([[float(r['x']), float(r['z'])]
        for r in rows], dtype=np.float32), columns=['a', 'b'], index=index)
    target = pd.Series([float(r['y']) for r in rows], dtype=np.float32,
                       index=index, name='target')
    return Rows(matrix, target)

def collate(samples, context):
    rows = samples[0][0]
    assert all(sample[0] is rows for sample in samples)
    indices = [sample[1] for sample in samples]
    if indices == list(range(len(rows))):
        matrix, target = rows.matrix, rows.target
    else:
        matrix, target = rows.matrix.iloc[indices], rows.target.iloc[indices]
    return {'features': {'x': matrix}, 'target': target}
''')
    functions = {node.name: node for node in replacements.body}
    source = SOURCE.replace('import numpy as np', 'import numpy as np\nimport pandas as pd')
    source = source.replace('return self.matrix[index], self.target[index]', 'return self, index')
    source = source.replace('np.full((x.shape[0], 1),', 'np.full((x.shape[0],),')
    source = source.replace('        self.mean = float(y.mean())',
                            '        assert type(x) is pd.DataFrame and type(y) is pd.Series\n'
                            '        self.mean = float(y.mean())')
    if change == 'candidate_error':
        source = source.replace('        self.mean = float(y.mean())',
                                "        raise ValueError('native fit failure')")
    if change in {'columns', 'index', 'target_index'}:
        injection = {
            'columns': "batch['features']['x'] = batch['features']['x'][['b', 'a']]",
            'index': "batch['features']['x'].index = pd.Index([0, 1, 2], name='row')",
            'target_index': "batch['target'].index = pd.Index([23, 9, 17], name='row')",
        }[change]
        source = source.replace('    fit(state.model, batch, context)',
                                '    ' + injection + '\n    fit(state.model, batch, context)')
    if change == 'heldout':
        source = source.replace('    prediction = validation_predict',
            "    heldout['features']['x'] = heldout['features']['x'].iloc[:1]\n"
            "    heldout['target'] = heldout['target'].iloc[:1]\n"
            '    prediction = validation_predict')
    tree = ast.parse(source)
    tree.body = [functions.get(node.name, node) if isinstance(node, ast.FunctionDef)
                 else node for node in tree.body]
    if change == 'mixed':
        function = functions['read_rows']
        function.body.insert(-1, ast.parse("matrix = matrix.astype({'b': np.float64})").body[0])
    source = ast.unparse(ast.fix_missing_locations(tree)) + '\n'
    manifest = direct_contract(tmp_path, source)
    manifest['submission']['inputs']['target']['shape'] = ['batch']
    manifest['submission']['dependencies'].append({
        'name': 'pandas', 'version': importlib.metadata.version('pandas')})
    path = tmp_path / 'candidate.py'
    assert manifest['submission']['code_files'][0]['sha256'] == hashlib.sha256(
        path.read_bytes()).hexdigest()
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


def test_full_dataframe_workflow_preserves_native_objects_and_nonzero_indices(tmp_path):
    result = run_full_workflow(dataframe_contract(tmp_path))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    full = obligation(result, 'full_workflow')['evidence']
    assert full['population_bindings']['heldout']['source_binding']['rows'] == 3


@pytest.mark.parametrize('change', ['columns', 'index', 'target_index', 'heldout'])
def test_dataframe_population_change_stays_unresolved(tmp_path, change):
    result = run_full_workflow(dataframe_contract(tmp_path, change))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'


def test_unsupported_mixed_dataframe_is_coverage_gap_not_candidate_failure(tmp_path):
    result = run_full_workflow(dataframe_contract(tmp_path, 'mixed'))
    assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
    assert result.diagnostics[0].code == 'RUN002'


def test_native_estimator_failure_is_retained(tmp_path):
    result = run_full_workflow(dataframe_contract(tmp_path, 'candidate_error'))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
