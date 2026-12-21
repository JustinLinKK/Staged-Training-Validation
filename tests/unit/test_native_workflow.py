import ast
import dis
import hashlib
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from model_preflight.execution.call_positions import call_position
from model_preflight.execution.native_workflow import validate_native_sites
from model_preflight.execution.workflow import WorkflowObserver, inspect_workflow_sources
from model_preflight.manifest.submission import current_worker_identity, validate_submission

LOADER = '''from pathlib import Path

def _program(values):
    path = Path(PROGRAM)
    exec(compile(path.read_text(), str(path), 'exec'), values)

def fit(model, batch, context):
    model.fitted = True

def predict(model, batch, context):
    assert model.fitted
    return model.predict_proba(batch['features']['matrix'])[:, 1]

def train(state, context):
    _program({'_contract': context, '_contract_collect': False,
              '_contract_state': state, '_shared_fit': fit, '_shared_predict': predict})
'''
PROGRAM = '''import random
from pathlib import Path
import numpy as np
import pandas as pd
random.seed(42)
np.random.seed(42)
root = Path(_contract['resources']['input'])
labels = pd.read_csv(root / 'train_labels.csv')
ids = labels['id'].values
y = labels['target'].values.astype(np.float32)
X = np.stack([np.load(root / 'train' / (sid + '.npy')) for sid in ids])
tr_idx, val_idx = np.array([0, 1]), np.array([2, 3])
X_tr, X_val = X[tr_idx], X[val_idx]
y_tr, y_val = y[tr_idx], y[val_idx]
class Model:
    def predict_proba(self, matrix):
        p = matrix[:, 0].astype(np.float64)
        return np.stack([1 - p, p], axis=1)
def score(target, prediction):
    return float(np.mean((target - prediction) ** 2))
clf = Model()
if _contract_collect:
    _contract_capture(globals(), locals())
else:
    clf = _contract_state.model
_shared_fit(clf, {'features': {'matrix': X_tr}, 'target': y_tr}, _contract)
val_pred = _shared_predict(clf, {'features': {'matrix': X_val}, 'target': y_val}, _contract)
auc = score(y_val, val_pred)
sub = pd.read_csv(root / 'sample_submission.csv')
test_ids = sub['id'].values
X_test = np.stack([np.load(root / 'test' / (sid + '.npy')) for sid in test_ids])
test_pred = clf.predict_proba(X_test)[:, 1]
sub['target'] = test_pred
sub.to_csv(Path(_contract['paths']['output_dir']) / 'submission.csv', index=False)
'''


def site(node):
    return dict(line=node.lineno, column=node.col_offset,
                end_line=node.end_lineno, end_column=node.end_col_offset)


def specification(loader, program):
    tree = ast.parse(program.read_text())
    selectors = {'preparation_capture': '_contract_capture', 'fit': '_shared_fit',
                 'heldout_predict': '_shared_predict', 'metric': 'score'}
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    selected = {role: next(node for node in calls if isinstance(node.func, ast.Name)
                           and node.func.id == name) for role, name in selectors.items()}
    selected['test_predict'] = next(node for node in calls if isinstance(node.func, ast.Attribute)
                                    and node.func.attr == 'predict_proba')
    selected['output'] = next(node for node in calls if isinstance(node.func, ast.Attribute)
                              and node.func.attr == 'to_csv')
    return {'kind': 'cpu_fit', 'data_layout': 'seti_npy',
            'loader': {'path': str(loader), 'symbol': '_program'},
            'program': {'path': str(program)},
            'call_sites': {role: site(node) for role, node in selected.items()},
            'variables': {'model': 'clf', 'row_ids': 'ids', 'all_target': 'y',
                          'train_indices': 'tr_idx', 'validation_indices': 'val_idx',
                          'train_features': 'X_tr', 'train_target': 'y_tr',
                          'validation_features': 'X_val', 'validation_target': 'y_val',
                          'validation_prediction': 'val_pred', 'metric': 'auc',
                          'test_ids': 'test_ids', 'test_features': 'X_test',
                          'test_prediction': 'test_pred', 'output_frame': 'sub'},
            'resource': 'input', 'train_csv': 'train_labels.csv',
            'sample_csv': 'sample_submission.csv', 'output_csv': 'submission.csv',
            'id_column': 'id', 'target_column': 'target', 'feature_key': 'matrix',
            'metric_symbol': 'score'}


def fixture(tmp_path, program_source=PROGRAM, loader_source=LOADER):
    loader, program = tmp_path / 'pipeline.py', tmp_path / 'program.py'
    loader.write_text(loader_source)
    program.write_text(program_source)
    for split, ids in [('train', 'abcd'), ('test', 'ef')]:
        (tmp_path / split).mkdir()
        for index, name in enumerate(ids):
            np.save(tmp_path / split / (name + '.npy'), np.array([index / 4], np.float32))
    (tmp_path / 'train_labels.csv').write_text('id,target\na,0\nb,1\nc,0\nd,1\n')
    (tmp_path / 'sample_submission.csv').write_text('id,target\ne,0\nf,0\n')
    (tmp_path / 'output').mkdir()
    spec = specification(loader, program)
    references = {name: 'pipeline:' + name for name in ['fit', 'predict']}
    submission = {'kind': 'cpu', 'entrypoint': 'pipeline:train', 'pipeline': references,
                  'callable_files': {ref: str(loader)
                                     for ref in [*references.values(), 'pipeline:train']},
                  'code_files': [{'path': str(path),
                                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                                 for path in [loader, program]],
                  'workflow': {'native_program': spec},
                  'resources': [{'name': 'input', 'path': str(tmp_path), 'kind': 'dataset'}]}
    context = {'resources': {'input': str(tmp_path)}, 'parameters': {}, 'settings': {},
               'paths': {'output_dir': str(tmp_path / 'output')}, 'mode': 'train'}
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
    with WorkflowObserver(None, context, source, submission) as observer:
        with suppress(Ready):
            namespace['_program']({'_contract': context, '_contract_collect': True,
                                   '_contract_capture': capture})
        state = SimpleNamespace(model=captured['clf'], batch={
            'features': {'matrix': captured['X_tr']}, 'target': captured['y_tr']},
            evidence={'dataset_length': 2, 'sample_indices': [0, 1]},
            functions={'entrypoint': namespace['train'], 'fit': namespace['fit'],
                       'predict': namespace['predict']})
        observer.bind(state)
        namespace['train'](state, context)
    return observer.result('exact-contract')


def test_nested_calls_on_one_line_keep_distinct_source_spans(tmp_path):
    source = "result = obj.fit(step(x), step(y))\n"
    path = tmp_path / "calls.py"
    path.write_text(source)
    code = compile(source, str(path), "exec")
    spans = [call_position(code, item) for item in dis.get_instructions(code)
             if item.opname.startswith("CALL")]
    assert spans == [(1, 1, 17, 24), (1, 1, 26, 33), (1, 1, 9, 34)]


def test_full_native_metric_suffix_and_value_equal_shared_batches(tmp_path):
    result = observe(*fixture(tmp_path))
    assert result['status'] == 'PASS', result
    native = result['native_program']
    assert native['status'] == 'PASS', native
    assert native['evidence']['suffix']['test_rows'] == 2
    assert native['evidence']['suffix']['actual_native_metric'] == 0.15625
    assert native['evidence']['fit']['full_content_order_targets_match']
    assert [item['phase'] for item in native['executions']] == ['preparation', 'entrypoint']


def test_actual_native_nan_metric_is_preserved_as_failure(tmp_path):
    source = PROGRAM.replace('return float(np.mean((target - prediction) ** 2))',
                              "return float('nan')")
    result = observe(*fixture(tmp_path, source))
    assert result['metric_failure'] is True
    assert result['status'] == 'INCONCLUSIVE'
    assert result['native_program']['metric_failure'] is True


def test_native_estimator_can_consume_missing_features_with_finite_predictions(tmp_path):
    args = fixture(tmp_path)
    for split in ('train', 'test'):
        for path in (tmp_path / split).glob('*.npy'):
            original = np.load(path)
            np.save(path, np.array([original[0], np.nan], dtype=np.float32))
    result = observe(*args)
    assert result['status'] == 'PASS', result
    suffix = result['native_program']['evidence']['suffix']
    assert suffix['test_features']['shape'] == [2, 2]
    assert suffix['actual_native_metric'] == 0.15625


@pytest.mark.parametrize('split,name', [('train', 'c'), ('test', 'e')])
def test_missing_feature_support_preserves_nonfinite_prediction_failure(tmp_path, split, name):
    args = fixture(tmp_path)
    np.save(tmp_path / split / (name + '.npy'), np.array([np.nan], dtype=np.float32))
    result = observe(*args)
    assert result['prediction_failure'] is (split == 'test')
    assert result['native_program']['prediction_failure'] is (split == 'test')
    assert result['metric_failure'] is (split == 'train')
    # Only the actual metric return or written final output establishes VAL001/FAIL.
    assert result['status'] == 'INCONCLUSIVE'
    if split == 'test':
        assert 'native final CSV targets' in str(result['native_program']['unresolved'])


@pytest.mark.parametrize('split,name,variable,boundary', [
    ('train', 'c', 'val_pred', 'auc = score(y_val, val_pred)'),
    ('test', 'e', 'test_pred', "sub['target'] = test_pred"),
])
@pytest.mark.parametrize('in_place', [False, True])
def test_native_sanitization_is_unresolved_without_false_failure(
        tmp_path, split, name, variable, boundary, in_place):
    assignment = variable + ('[:]' if in_place else '')
    source = PROGRAM.replace(boundary, assignment + ' = np.nan_to_num(' + variable + ')\n'
                             + boundary)
    args = fixture(tmp_path, source)
    np.save(tmp_path / split / (name + '.npy'), np.array([np.nan], dtype=np.float32))
    result = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert result['prediction_failure'] is False
    assert result['metric_failure'] is False
    # The original program continues to its own finite output after observer uncertainty.
    import csv

    with (tmp_path / 'output/submission.csv').open() as handle:
        assert all(np.isfinite(float(row['target'])) for row in csv.DictReader(handle))


def test_native_metric_sanitization_is_not_a_nonfinite_metric_failure(tmp_path):
    source = PROGRAM.replace('(target - prediction) ** 2',
                             '(target - np.nan_to_num(prediction)) ** 2')
    args = fixture(tmp_path, source)
    np.save(tmp_path / 'train/c.npy', np.array([np.nan], dtype=np.float32))
    result = observe(*args)
    assert result['status'] == 'INCONCLUSIVE'
    assert result['metric_failure'] is False
    assert result['prediction_failure'] is False
    assert 'postprocessing equivalence remains unproven' in str(
        result['native_program']['unresolved'])


@pytest.mark.parametrize('invalid', ['np.nan', 'np.inf'])
def test_actual_final_csv_nonfinite_target_is_a_proven_failure(tmp_path, invalid):
    source = PROGRAM.replace("sub['target'] = test_pred", "sub['target'] = " + invalid)
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert result['metric_failure'] is False
    assert result['prediction_failure'] is True
    assert 'native final CSV targets' in str(result['native_program']['unresolved'])


@pytest.mark.parametrize('mutation', ['features', 'ids', 'rng', 'model'])
def test_full_native_first_fit_mismatch_stays_unresolved(tmp_path, mutation):
    statement = {'features': '    X_tr[0, 0] += 1\n',
                 'ids': '    ids = ids[::-1]\n', 'rng': '    random.random()\n',
                 'model': '    clf = Model()\n'}[mutation]
    source = PROGRAM.replace('    clf = _contract_state.model\n',
                              '    clf = _contract_state.model\n' + statement)
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert any('observer error' in item for item in result['unresolved'])


def test_real_output_values_cannot_be_replaced_by_finite_fallback(tmp_path):
    source = PROGRAM.replace("sub['target'] = test_pred", "sub['target'] = 0.5")
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert 'same full rows' in str(result['native_program']['unresolved'])


def test_native_metric_assignment_cannot_replace_actual_return(tmp_path):
    source = PROGRAM.replace('auc = score(y_val, val_pred)',
                              'auc = score(y_val, val_pred)\nauc = 0.5')
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert 'actual finite return' in str(result['native_program']['unresolved'])


def test_partial_test_csv_cannot_pass_full_suffix_binding(tmp_path):
    source = PROGRAM.replace("test_ids = sub['id'].values",
                              "sub = sub.iloc[:1].copy()\ntest_ids = sub['id'].values")
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert 'full CSV order' in str(result['native_program']['unresolved'])


def test_unobserved_native_array_reads_cannot_pass(tmp_path):
    source = PROGRAM.replace("np.load(root / 'train' / (sid + '.npy'))",
                              "np.zeros(1, dtype=np.float32)")
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert 'input reads' in str(result['native_program']['unresolved'])


def test_additional_dynamic_target_is_not_covered_by_one_pin(tmp_path):
    loader = LOADER.replace("    exec(compile(path.read_text(), str(path), 'exec'), values)",
                            "    exec(compile('pass', '<extra>', 'exec'), {})\n"
                            "    exec(compile(path.read_text(), str(path), 'exec'), values)")
    result = observe(*fixture(tmp_path, loader_source=loader))
    assert result['status'] == 'INCONCLUSIVE'
    assert any('pinned program module' in item for item in result['unresolved'])


def test_changed_exact_metric_callsite_is_not_executed_as_metadata(tmp_path):
    submission, _context, _namespace = fixture(tmp_path)
    spec = submission['workflow']['native_program']
    spec['call_sites']['metric']['column'] += 1
    with pytest.raises(ValueError, match='absent or ambiguous'):
        validate_native_sites(spec)


def test_freeform_metric_expression_is_not_a_supported_native_binding(tmp_path):
    submission, _context, _namespace = fixture(tmp_path)
    spec = submission['workflow']['native_program']
    path = Path(spec['program']['path'])
    path.write_text(PROGRAM.replace('score(y_val, val_pred)', 'score(y_val, val_pred + 1)'))
    spec['call_sites']['metric'] = site(next(node for node in ast.walk(ast.parse(path.read_text()))
                                           if isinstance(node, ast.Call)
                                           and isinstance(node.func, ast.Name)
                                           and node.func.id == 'score'))
    with pytest.raises(ValueError, match='exact native held-out'):
        validate_native_sites(spec)


def test_schema_accepts_exact_native_binding_and_rejects_expression_metadata(tmp_path):
    import copy
    import json

    import jsonschema

    submission, _context, _namespace = fixture(tmp_path)
    schema_path = Path(__file__).parents[2] / 'src/model_preflight/manifest/schema_v1.json'
    schema = json.loads(schema_path.read_text())
    validator = jsonschema.Draft202012Validator({
        '$defs': schema['$defs'], '$ref': '#/$defs/native_workflow'})
    declared = submission['workflow']
    assert not list(validator.iter_errors(declared))
    for key, value in [('model', 'state.model'), ('metric', 'float(score(...))')]:
        changed = copy.deepcopy(declared)
        changed['native_program']['variables'][key] = value
        assert list(validator.iter_errors(changed))
    changed = copy.deepcopy(declared)
    changed['native_program']['complete'] = True
    assert list(validator.iter_errors(changed))


def test_mutated_prediction_after_native_return_is_not_the_returned_value(tmp_path):
    source = PROGRAM.replace('auc = score(y_val, val_pred)',
                              'val_pred[:] = 0.5\nauc = score(y_val, val_pred)')
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert any('observed held-out prediction' in item for item in result['unresolved'])


def formal_contract(tmp_path):
    submission, _context, _namespace = fixture(tmp_path)
    submission.pop('callable_files')
    submission.update(
        version=1, worker=current_worker_identity(), dependencies=[],
        paths={'workdir': '.', 'output_dir': 'output', 'scratch_dir': 'output'},
        inputs={'source': 'files',
                'features': {'matrix': {'shape': ['batch', 1], 'dtype': 'float32'}},
                'target': {'shape': ['batch'], 'dtype': 'float32', 'convention': 'regression'}},
        settings={'device': 'cpu', 'seed': 42, 'train_batch_size': 2, 'cpu_batch_size': 2,
                  'precision': 'fp32', 'parameters': {}, 'cpu_execute_full_workflow': True})
    submission['pipeline'].update({name: 'pipeline:' + name
                                   for name in ['dataset', 'transform', 'collate', 'model']})
    for item in submission['code_files']:
        item['path'] = Path(item['path']).name
    native = submission['workflow']['native_program']
    for role in ['loader', 'program']:
        native[role]['path'] = Path(native[role]['path']).name
    submission['resources'][0].update(path='.', required=True)
    return {'candidate': {'root': str(tmp_path), 'kind': 'cpu'}, 'submission': submission}


def test_formal_native_contract_resolves_and_hashes_declared_paths(tmp_path):
    manifest = formal_contract(tmp_path)
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    native = checked.resolved['workflow']['native_program']
    assert native['loader']['path'] == str(tmp_path / 'pipeline.py')
    assert native['program']['path'] == str(tmp_path / 'program.py')
    assert checked.resolved['resources'][0]['path'] == str(tmp_path)
    validate_native_sites(native)
    repeated = validate_submission({**manifest, 'submission': checked.resolved})
    assert repeated.contract_sha256 == checked.contract_sha256


@pytest.mark.parametrize('mutation, expected', [
    ('undeclared_program', 'pinned in code_files'),
    ('path_escape', 'nonescaping relative paths'),
    ('missing_resource', 'file inputs require a required startup_read dataset resource'),
    ('optional_resource', 'file inputs require a required startup_read dataset resource'),
])
def test_formal_native_contract_rejects_unbound_paths_and_resources(tmp_path, mutation, expected):
    manifest = formal_contract(tmp_path)
    submission = manifest['submission']
    if mutation == 'undeclared_program':
        submission['code_files'] = submission['code_files'][:1]
    elif mutation == 'path_escape':
        submission['workflow']['native_program']['output_csv'] = '../outside.csv'
    elif mutation == 'missing_resource':
        submission['resources'] = []
    else:
        submission['resources'][0]['required'] = False
    checked = validate_submission(manifest)
    assert (checked.status, checked.category) == ('FAIL', 'contract')
    assert any(expected in issue.message for issue in checked.issues)


def test_irrelevant_helper_skips_local_events_but_nested_required_calls_remain(
        tmp_path, monkeypatch):
    helper = '''
def nested_output(root):
    np.save(root / 'checkpoint.npy', np.array([1]))
    (root / 'note.txt').write_text('observed')
def feature_loop(root):
    value = 0
    for index in range(100):
        value += index
    nested_output(root)
    return value
feature_loop(Path(_contract['paths']['output_dir']))
'''
    source = PROGRAM.replace("sub.to_csv(Path(_contract", helper + "sub.to_csv(Path(_contract")
    events = []
    original = WorkflowObserver._observe

    def record(self, frame, event, arg):
        if frame.f_code.co_name in {'feature_loop', 'nested_output'}:
            events.append((frame.f_code.co_name, event))
        return original(self, frame, event, arg)

    monkeypatch.setattr(WorkflowObserver, '_observe', record)
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'PASS', result
    assert [(name, event) for name, event in events if name == 'feature_loop'] == [
        ('feature_loop', 'call')]
    assert not any(event == 'line' for _name, event in events)
    calls = {item['call'] for item in result['observed_calls']}
    assert {'np.save', '.write_text', 'sub.to_csv'} <= calls


def test_failed_nested_required_write_is_not_counted_as_completed(tmp_path):
    helper = '''
def nested_output(root):
    try:
        (root / 'missing' / 'note.txt').write_text('unobserved')
    except FileNotFoundError:
        pass
def ordinary_helper(root):
    nested_output(root)
ordinary_helper(Path(_contract['paths']['output_dir']))
'''
    source = PROGRAM.replace("sub.to_csv(Path(_contract", helper + "sub.to_csv(Path(_contract")
    result = observe(*fixture(tmp_path, source))
    assert result['status'] == 'INCONCLUSIVE'
    assert any('call sites were not exercised' in item for item in result['unresolved'])
    assert not any(item['call'] == '.write_text' for item in result['observed_calls'])
