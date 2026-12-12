"""Native split provenance and a fresh refit estimator must compose faithfully."""
import ast
from pathlib import Path

import pytest
from test_refit_split_arrays import observe
from test_refit_workflow import position
from test_replacement_workflow import replacement_fixture


@pytest.mark.parametrize('main', [False, True])
def test_native_split_and_fresh_refit_keep_full_workflow_binding(tmp_path, main):
    def aliases(source):
        source = 'from sklearn.model_selection import train_test_split\n' + source
        source = source.replace(
            'tr_idx, val_idx = np.array([0, 1]), np.array([2, 3])',
            'X_tr, X_val, y_tr, y_val = train_test_split('
            'X, y, test_size=0.5, random_state=42, stratify=y)')
        for old, new in [('X[tr_idx]', 'X_tr'), ('y[tr_idx]', 'y_tr'),
                         ('X[val_idx]', 'X_val'), ('y[val_idx]', 'y_val')]:
            source = source.replace(old, new)
        return source

    submission, context, namespace = replacement_fixture(tmp_path, main=main, mutate=aliases)
    spec = submission['workflow']['native_program']
    for name in ('train_indices', 'validation_indices'):
        spec['variables'].pop(name)
    spec['variables'].update(train_features='X_tr', train_target='y_tr',
                             validation_features='X_val', validation_target='y_val')
    tree = ast.parse(Path(spec['program']['path']).read_bytes())
    split = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and ast.unparse(node.func) == 'train_test_split')
    spec['split'] = {'kind': 'sklearn_train_test_split', 'symbol': 'train_test_split',
                     'call_site': position(split)}
    result, failure = observe(submission, context, namespace)
    assert failure is None and result['status'] == 'PASS', result
    native = result['native_program']
    assert native['completed_roles'].count('replacement') == 1
    assert native['completed_roles'].count('refit') == 1
    assert set(native['evidence']['native_split']) == {'preparation', 'entrypoint'}
    assert native['evidence']['replacement']['fresh_instance']
    assert native['evidence']['refit']['full_content_order_targets_match']
    assert native['evidence']['suffix']['train_rows'] == 4
    assert len(native['evidence']['suffix']['outputs']) == 2
