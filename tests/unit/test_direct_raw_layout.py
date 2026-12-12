"""Exact raw NumPy layout flags preserve complete held-out buffer bindings."""

import hashlib

import numpy as np
import pytest

from model_preflight.execution.direct_workflow import matrix_rows_binding
from model_preflight.execution.pinned_workflow import verify_native_batch

SOURCE = '''class Rows:
    def __init__(self, matrix, target):
        self.matrix, self.target = matrix, target
    def __len__(self):
        return self.matrix.shape[0]
    def __getitem__(self, index):
        return self.matrix[index], self.target[index], self.target.flags.f_contiguous
'''


def fixture(tmp_path, fortran):
    path = tmp_path / 'candidate.py'
    path.write_text(SOURCE)
    namespace = {}
    exec(compile(SOURCE, str(path), 'exec'), namespace)
    matrix = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    target = np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float32,
                      order='F' if fortran else 'C')
    dataset = namespace['Rows'](matrix, target)
    model = object()
    expected, evidence = matrix_rows_binding(
        dataset, 'matrix', model, {str(path): hashlib.sha256(path.read_bytes()).hexdigest()})
    return dataset, model, expected, evidence


@pytest.mark.parametrize('fortran', [False, True])
def test_raw_layout_flag_keeps_exact_c_or_fortran_target(tmp_path, fortran):
    dataset, model, expected, evidence = fixture(tmp_path, fortran)
    assert dataset[0][2] == fortran
    batch = {'features': {'matrix': dataset.matrix.copy()},
             'target': dataset.target.copy(order='K')}
    receipt = verify_native_batch(expected, batch, model, tuple(range(len(dataset))))
    assert receipt['full_content_order_targets_match'] is True
    assert receipt['rows'] == evidence['rows'] == 3
    assert batch['target'].strides == dataset.target.strides


@pytest.mark.parametrize('change', ['truncate', 'reorder', 'layout'])
def test_raw_layout_flag_does_not_allow_native_batch_mutation(tmp_path, change):
    dataset, model, expected, _ = fixture(tmp_path, True)
    matrix, target = dataset.matrix.copy(), dataset.target.copy(order='K')
    if change == 'truncate':
        matrix, target = matrix[:2], target[:2]
    elif change == 'reorder':
        matrix, target = matrix[::-1].copy(), target[::-1].copy(order='F')
    else:
        target = target.copy(order='C')
    with pytest.raises(ValueError):
        verify_native_batch(expected, {'features': {'matrix': matrix}, 'target': target},
                            model, tuple(range(len(dataset))))
