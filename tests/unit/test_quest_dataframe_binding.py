import ast
import hashlib
import importlib.metadata
import json
import struct

import numpy as np
import pandas as pd
import pytest
from test_dataframe_binding import dataframe_contract
from test_direct_workflow import SOURCE, direct_contract
from test_startup_pipeline import contract
from test_workflow_execution import obligation, run_full_workflow

from model_preflight.core.enums import StageStatus
from model_preflight.execution.pinned_workflow import capture_native_batch, verify_native_batch
from model_preflight.execution.startup_pipeline import StartupFailure, _batch_metadata
from model_preflight.manifest.submission import validate_submission


def mixed_batch(storage='string'):
    index = pd.Index([11, 4, 19], name='original_row')
    dtype = pd.StringDtype(storage='python', na_value=np.nan) if storage == 'string' else object
    frame = pd.DataFrame({'text': pd.Series(['alpha', None, 'beta'], index=index, dtype=dtype),
                          'number': pd.Series([1.25, np.nan, 3.0], index=index, dtype=np.float64)},
                         index=index)
    return {'features': {'matrix': frame}, 'target': np.zeros((3, 2), dtype=np.float64)}


@pytest.mark.parametrize('storage', ['string', 'object'])
def test_complete_mixed_frame_copy_is_bound_without_coercion(storage):
    value, model = mixed_batch(storage), object()
    expected = capture_native_batch('fit', value, model, (0, 1, 2))
    frame = value['features']['matrix']
    actual = {'features': {'matrix': frame.copy()}, 'target': value['target'].copy()}
    assert verify_native_batch(expected, actual, model, (0, 1, 2))['rows'] == 3
    assert expected.features[0][1].dtype == 'dataframe'
    assert expected.features[0][1].buffer is None
    assert frame['text'].dtype == actual['features']['matrix']['text'].dtype
    pd.testing.assert_frame_equal(frame, actual['features']['matrix'], check_exact=True)


@pytest.mark.parametrize('change', ['string', 'missing', 'column_order', 'index', 'rows',
    'numeric_dtype', 'numeric_value', 'storage', 'attrs', 'subclass', 'nullable_numeric',
    'object_value', 'row_ids', 'model'])
def test_mixed_frame_changes_do_not_reuse_a_captured_population(change):
    value, model, ids = mixed_batch(), object(), (0, 1, 2)
    expected = capture_native_batch('heldout', value, model, ids)
    frame = value['features']['matrix']
    if change == 'string':
        frame.loc[11, 'text'] = 'altered'
    elif change == 'missing':
        frame.loc[4, 'text'] = ''
    elif change == 'column_order':
        value['features']['matrix'] = frame[['number', 'text']]
    elif change == 'index':
        frame.index = pd.Index([0, 1, 2], name='original_row')
    elif change == 'rows':
        value['features']['matrix'] = frame.iloc[::-1]
    elif change == 'numeric_dtype':
        frame['number'] = frame['number'].astype(np.float32)
    elif change == 'numeric_value':
        frame.loc[11, 'number'] = 8.0
    elif change == 'storage':
        frame['text'] = frame['text'].astype(object)
    elif change == 'attrs':
        frame.attrs['candidate'] = 'changed'
    elif change == 'subclass':
        class Derived(pd.DataFrame):
            pass
        value['features']['matrix'] = Derived(frame)
    elif change == 'nullable_numeric':
        frame['number'] = frame['number'].astype('Float64')
    elif change == 'object_value':
        frame['text'] = frame['text'].astype(object)
        frame.loc[11, 'text'] = object()
    elif change == 'row_ids':
        ids = (2, 1, 0)
    else:
        model = object()
    with pytest.raises(ValueError):
        verify_native_batch(expected, value, model, ids)


def test_object_missing_sentinels_are_distinct_and_not_stringified():
    value, model = mixed_batch('object'), object()
    frame = value['features']['matrix']
    results = []
    for item in [None, pd.NA, float('nan'), 'nan', '']:
        frame.loc[4, 'text'] = item
        results.append(capture_native_batch('fit', value, model, (0, 1, 2)).features)
    assert len({str(result) for result in results}) == 5


def test_numeric_dataframe_target_preserves_full_two_dimensional_buffer():
    value, model = mixed_batch(), object()
    target = pd.DataFrame(np.asfortranarray([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
                          index=[11, 4, 19], columns=['q', 'a'])
    value['target'] = target
    expected = capture_native_batch('fit', value, model, (0, 1, 2))
    assert expected.target.dtype == 'float32' and expected.target.container == 'DataFrame'
    value['target'] = target.copy()
    assert verify_native_batch(expected, value, model, (0, 1, 2))['rows'] == 3


@pytest.mark.parametrize('change', ['columns', 'index', 'dtype', 'value', 'layout',
                                   'array', 'mixed', 'attrs', 'subclass'])
def test_dataframe_target_changes_remain_unresolved(change):
    value, model = mixed_batch(), object()
    target = pd.DataFrame(np.asfortranarray([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
                          index=[11, 4, 19], columns=['q', 'a'])
    value['target'] = target
    expected = capture_native_batch('fit', value, model, (0, 1, 2))
    if change == 'columns':
        target.columns = ['a', 'q']
    elif change == 'index':
        target.index = [19, 4, 11]
    elif change == 'dtype':
        value['target'] = target.astype(np.float64)
    elif change == 'value':
        target.iloc[0, 0] = 7
    elif change == 'layout':
        value['target'] = pd.DataFrame(np.array(target.to_numpy(), order='C'),
                                       index=target.index, columns=target.columns, copy=False)
        assert value['target'].to_numpy(copy=False).strides != target.to_numpy(copy=False).strides
    elif change == 'array':
        value['target'] = target.to_numpy(copy=False)
    elif change == 'attrs':
        target.attrs['changed'] = True
    elif change == 'subclass':
        class Derived(pd.DataFrame):
            pass
        value['target'] = Derived(target)
    else:
        value['target'] = value['features']['matrix']
    with pytest.raises(ValueError):
        verify_native_batch(expected, value, model, (0, 1, 2))


def test_dataframe_feature_schema_and_checker_owned_metadata(tmp_path):
    raw = dataframe_contract(tmp_path)
    sub = raw['submission']
    sub['inputs']['features'] = {'matrix': {'shape': ['batch', 2], 'dtype': 'dataframe'}}
    sub['inputs']['target'].update(shape=['batch', 2], dtype='float64')
    checked = validate_submission(raw)
    assert checked.status == 'PASS', checked.issues
    result = _batch_metadata(mixed_batch(), checked.resolved, 3, 'cpu')
    evidence = result['matrix']['native_dataframe_binding']
    assert len(evidence['metadata']['column_bindings']) == 2
    assert len(evidence['sha256']) == 64
    json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize('change', ['neural', 'target'])
def test_dataframe_schema_is_feature_only_and_cpu_only(tmp_path, change):
    raw = contract(tmp_path) if change == 'neural' else dataframe_contract(tmp_path)
    if change == 'target':
        raw['submission']['inputs']['target']['dtype'] = 'dataframe'
    else:
        raw['submission']['inputs']['features']['x']['dtype'] = 'dataframe'
    checked = validate_submission(raw)
    assert checked.status == 'FAIL'
    assert any('dataframe' in issue.message.lower() for issue in checked.issues)


def test_non_dataframe_object_cannot_claim_verified_dataframe_dtype():
    class Pretender:
        shape = (3, 2)
        dtype = 'dataframe'

    submission = {'kind': 'cpu', 'inputs': {
        'features': {'matrix': {'shape': ['batch', 2], 'dtype': 'dataframe'}}, 'target': None}}
    with pytest.raises(StartupFailure, match='exact native DataFrame'):
        _batch_metadata({'features': {'matrix': Pretender()}, 'target': None}, submission, 3, 'cpu')


@pytest.mark.parametrize('axis', ['index', 'columns'])
@pytest.mark.parametrize('change', ['na_value', 'object_storage', 'object_stride'])
def test_numeric_target_binds_exact_string_axis_metadata(axis, change):
    value, model = mixed_batch(), object()
    labels = ['r0', 'r1', 'r2'] if axis == 'index' else ['q', 'a']
    target = pd.DataFrame(np.asfortranarray([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
                          index=['r0', 'r1', 'r2'], columns=['q', 'a'])
    dtype = object if change == 'object_stride' else pd.StringDtype(
        storage='python', na_value=pd.NA)
    setattr(target, axis, pd.Index(labels, dtype=dtype))
    value['target'] = target
    expected = capture_native_batch('heldout', value, model, (0, 1, 2))
    if change == 'na_value':
        replacement = pd.Index(labels, dtype=pd.StringDtype(storage='python', na_value=np.nan))
    elif change == 'object_storage':
        replacement = pd.Index(labels, dtype=object)
    else:
        buffer = np.empty(len(labels) * 2, dtype=object)
        buffer[::2], buffer[1::2] = labels, 'unused'
        replacement = pd.Index(buffer[::2], dtype=object, copy=False)
        assert replacement.to_numpy(copy=False).strides != (buffer.itemsize,)
    setattr(target, axis, replacement)
    assert list(getattr(target, axis)) == labels
    with pytest.raises(ValueError):
        verify_native_batch(expected, value, model, (0, 1, 2))


@pytest.mark.parametrize('change', ['duplicate_flag', 'nan_payload', 'string_stride',
                                   'python_string_stride'])
def test_mixed_frame_flags_and_object_bits_are_part_of_the_binding(change):
    value, model = mixed_batch('object'), object()
    frame = value['features']['matrix']
    if change == 'python_string_stride':
        frame['text'] = frame['text'].astype(pd.StringDtype(storage='python'))
    if change == 'nan_payload':
        frame.loc[4, 'text'] = struct.unpack('!d', bytes.fromhex('7ff8000000000001'))[0]
    expected = capture_native_batch('fit', value, model, (0, 1, 2))
    if change == 'duplicate_flag':
        frame.flags.allows_duplicate_labels = False
    elif change == 'nan_payload':
        frame.loc[4, 'text'] = struct.unpack('!d', bytes.fromhex('7ff8000000000002'))[0]
    else:
        original = frame['text'].to_numpy(copy=False)
        buffer = np.empty(6, dtype=object)
        buffer[::2], buffer[1::2] = original, 'unused'
        values = pd.arrays.StringArray(buffer[::2], dtype=pd.StringDtype(storage='python')) \
            if change == 'python_string_stride' else buffer[::2]
        value['features']['matrix'] = pd.DataFrame({
            'text': pd.Series(values, index=frame.index, dtype=frame['text'].dtype, copy=False),
            'number': frame['number']}, index=frame.index, copy=False)
        assert value['features']['matrix']['text'].to_numpy(copy=False).strides != original.strides
    with pytest.raises(ValueError):
        verify_native_batch(expected, value, model, (0, 1, 2))


@pytest.mark.parametrize('axis', ['index', 'columns'])
def test_numeric_target_rejects_unsupported_axis_extensions(axis):
    value = mixed_batch()
    target = pd.DataFrame(np.zeros((3, 2), dtype=np.float32), columns=['q', 'a'])
    labels = ['r0', 'r1', 'r2'] if axis == 'index' else ['q', 'a']
    setattr(target, axis, pd.CategoricalIndex(labels))
    value['target'] = target
    with pytest.raises(ValueError):
        capture_native_batch('fit', value, object(), (0, 1, 2))


def mixed_target_contract(tmp_path, changed=False):
    replacements = ast.parse("""
def read_rows(path):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    index = pd.Index([17, 9, 23][:len(rows)], name='native_row')
    matrix = pd.DataFrame({
        'text': pd.Series([r['x'] for r in rows], index=index,
                         dtype=pd.StringDtype(storage='python', na_value=pd.NA)),
        'number': pd.Series([float(r['z']) for r in rows], index=index, dtype=np.float64)},
        index=index)
    target = pd.DataFrame(np.asfortranarray([[float(r['y']), float(r['y']) + 1]
        for r in rows], dtype=np.float32), columns=['q', 'a'], index=index)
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

def validation_metric(prediction, batch, context):
    assert type(batch['target']) is pd.DataFrame
    return float(np.mean((prediction - batch['target'].to_numpy(copy=False)) ** 2))
""")
    functions = {node.name: node for node in replacements.body}
    source = SOURCE.replace('import numpy as np', 'import numpy as np\nimport pandas as pd')
    source = source.replace('return self.matrix[index], self.target[index]', 'return self, index')
    source = source.replace('        self.mean = float(y.mean())',
        "        assert type(x) is pd.DataFrame and type(y) is pd.DataFrame\n"
        "        assert list(x.columns) == ['text', 'number'] and list(y.columns) == ['q', 'a']\n"
        "        assert x.index.equals(y.index) and x.index.name == 'native_row'\n"
        "        assert type(x['text'].dtype) is pd.StringDtype\n"
        "        assert x['text'].dtype.storage == 'python' and x['text'].dtype.na_value is pd.NA\n"
        "        assert x['number'].dtype == np.dtype('float64')\n"
        "        assert all(dtype == np.dtype('float32') for dtype in y.dtypes)\n"
        "        self.mean = float(y.to_numpy(copy=False).mean())")
    source = source.replace('        self.predictions += 1',
        "        assert type(x) is pd.DataFrame and list(x.columns) == ['text', 'number']\n"
        '        self.predictions += 1')
    source = source.replace('np.full((x.shape[0], 1),', 'np.full((x.shape[0], 2),')
    if changed:
        source = source.replace('    prediction = validation_predict',
            "    heldout['target'] = heldout['target'][['a', 'q']]\n"
            '    prediction = validation_predict')
    tree = ast.parse(source)
    tree.body = [functions.get(node.name, node) if isinstance(node, ast.FunctionDef)
                 else node for node in tree.body]
    manifest = direct_contract(tmp_path, ast.unparse(ast.fix_missing_locations(tree)) + '\n')
    manifest['submission']['inputs']['features']['x']['dtype'] = 'dataframe'
    manifest['submission']['inputs']['target']['shape'] = ['batch', 2]
    manifest['submission']['dependencies'].append({
        'name': 'pandas', 'version': importlib.metadata.version('pandas')})
    assert manifest['submission']['code_files'][0]['sha256'] == hashlib.sha256(
        (tmp_path / 'candidate.py').read_bytes()).hexdigest()
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


@pytest.mark.parametrize('changed', [False, True])
def test_full_mixed_dataframe_workflow_keeps_numeric_dataframe_target(tmp_path, changed):
    result = run_full_workflow(mixed_target_contract(tmp_path, changed))
    assert result.status is StageStatus.PASS, result.to_dict()
    full = obligation(result, 'full_workflow')
    assert full['status'] == ('INCONCLUSIVE' if changed else 'PASS'), result.to_dict()
    if not changed:
        assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
        assert full['evidence']['population_bindings']['heldout']['source_binding']['rows'] == 3
        assert obligation(result, 'full_fit_data')['status'] == 'PASS'
        assert obligation(result, 'full_validation_data')['status'] == 'PASS'
        assert obligation(result, 'validation_metric')['status'] == 'PASS'
        assert obligation(result, 'output')['status'] == 'PASS'


@pytest.mark.parametrize('series', [False, True])
def test_dataframe_feature_tag_accepts_bound_numeric_frame_but_not_series(series):
    value = pd.DataFrame(np.asfortranarray([[1, 2], [3, 4]], dtype=np.float32),
                         columns=['q', 'a'], index=[7, 9])
    shape = ['batch', 2]
    if series:
        value = value['q']
        shape = ['batch']
    submission = {'kind': 'cpu', 'inputs': {
        'features': {'x': {'shape': shape, 'dtype': 'dataframe'}}, 'target': None}}
    batch = {'features': {'x': value}, 'target': None}
    if series:
        with pytest.raises(StartupFailure, match='exact native DataFrame'):
            _batch_metadata(batch, submission, 2, 'cpu')
    else:
        result = _batch_metadata(batch, submission, 2, 'cpu')['x']
        assert result['dtype'] == 'dataframe'
        evidence = result['native_dataframe_binding']
        assert evidence['native_dtype'] == 'float32' and evidence['container'] == 'DataFrame'
        assert evidence['metadata']['column_dtypes'] == ['float32', 'float32']
        assert evidence['buffer']['f_contiguous'] is True
        assert len(evidence['buffer']['sha256']) == 64
