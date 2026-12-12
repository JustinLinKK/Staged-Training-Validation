import builtins
import importlib

import numpy as np
import pytest
from scipy import sparse
from test_pinned_workflow import pinned

CONTAINERS = [sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array]
IDS = ("a", "b", "c", "d")


def native_sparse(container=sparse.csr_matrix):
    # Deliberately retain unsorted duplicate entries, an explicit zero and an empty row.
    data = np.array([1, 2, 3, 4, 0], dtype=np.float32)
    indices = np.array([2, 0, 2, 1, 0], dtype=np.int32)
    is_csr = container in {sparse.csr_matrix, sparse.csr_array}
    indptr = np.array([0, 3, 4, 5, 5] if is_csr else [0, 3, 4, 5],
                      dtype=np.int32)
    return container((data, indices, indptr), shape=(4, 3))


def batch(matrix):
    return {"features": {"matrix": matrix}, "target": np.array([0, 1, 0, 1], np.int64)}


@pytest.mark.parametrize("container", CONTAINERS)
@pytest.mark.parametrize("empty", [False, True])
def test_sparse_copies_preserve_exact_storage_without_mutation(container, empty, monkeypatch):
    matrix = container((4, 3), dtype=np.float32) if empty else native_sparse(container)
    other = matrix.copy()
    before = dict(matrix.__dict__)
    buffers = [(id(value), value.tobytes(), value.dtype, value.strides)
               for value in (matrix.data, matrix.indices, matrix.indptr)]

    def forbidden(*args, **kwargs):
        pytest.fail("binding must not convert, densify, sort, prune or mutate sparse storage")

    for name in ["toarray", "todense", "tocsr", "tocsc", "sort_indices", "sum_duplicates",
                 "eliminate_zeros", "prune", "check_format"]:
        monkeypatch.setattr(container, name, forbidden)
    model = object()
    expected = pinned.capture_native_batch("fit", batch(matrix), model, IDS)
    result = pinned.verify_native_batch(expected, batch(other), model, IDS)
    assert result["full_content_order_targets_match"]
    assert "no fit completion claim" in result["scope"]
    assert expected.features[0][1].format == matrix.format
    assert set(matrix.__dict__) == set(before)
    assert buffers == [(id(value), value.tobytes(), value.dtype, value.strides)
                       for value in (matrix.data, matrix.indices, matrix.indptr)]


@pytest.mark.parametrize("container", CONTAINERS)
def test_zero_column_sparse_population_still_binds_all_rows(container):
    matrix, model = container((4, 0), dtype=np.float32), object()
    expected = pinned.capture_native_batch("heldout", batch(matrix), model, IDS)
    assert pinned.verify_native_batch(expected, batch(matrix.copy()), model, IDS)["rows"] == 4


@pytest.mark.parametrize("mutation", [
    "data", "index_order", "format", "container", "shape", "dtype", "index_dtype",
    "pointer_dtype", "row_ids", "model", "targets",
])
def test_changed_sparse_content_storage_or_binding_is_rejected(mutation):
    matrix, model, ids = native_sparse(), object(), IDS
    expected = pinned.capture_native_batch("fit", batch(matrix), model, ids)
    other = matrix.copy()
    values = batch(other)
    if mutation == "data":
        other.data[0] += 1
    elif mutation == "index_order":
        # Equal mathematical matrix, but its original storage/iteration order changed.
        other.indices[:2] = other.indices[1::-1]
        other.data[:2] = other.data[1::-1]
    elif mutation == "format":
        values["features"]["matrix"] = other.tocsc()
    elif mutation == "container":
        values["features"]["matrix"] = sparse.csr_array(other)
    elif mutation == "shape":
        other._shape = (4, 4)
    elif mutation == "dtype":
        other.data = other.data.astype(np.float64)
    elif mutation == "index_dtype":
        other.indices = other.indices.astype(np.int64)
    elif mutation == "pointer_dtype":
        other.indptr = other.indptr.astype(np.int64)
    elif mutation == "row_ids":
        ids = tuple(reversed(ids))
    elif mutation == "model":
        model = object()
    else:
        values["target"][0] = 1
    with pytest.raises(ValueError):
        pinned.verify_native_batch(expected, values, model, ids)


@pytest.mark.parametrize("container", [sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("mutation", [
    "pointer_length", "data_index_length", "pointer_start", "pointer_end", "decreasing",
    "negative_index", "out_of_bounds", "pointer_float", "index_float", "storage_rank",
])
def test_malformed_sparse_storage_is_rejected_without_repair(container, mutation):
    matrix = native_sparse(container)
    if mutation == "pointer_length":
        matrix.indptr = matrix.indptr[:-1]
    elif mutation == "data_index_length":
        matrix.indices = matrix.indices[:-1]
    elif mutation == "pointer_start":
        matrix.indptr[0] = 1
    elif mutation == "pointer_end":
        matrix.indptr[-1] -= 1
    elif mutation == "decreasing":
        matrix.indptr[2] = 2
    elif mutation == "negative_index":
        matrix.indices[0] = -1
    elif mutation == "out_of_bounds":
        matrix.indices[0] = matrix.shape[1 if matrix.format == "csr" else 0]
    elif mutation == "pointer_float":
        matrix.indptr = matrix.indptr.astype(np.float64)
    elif mutation == "index_float":
        matrix.indices = matrix.indices.astype(np.float64)
    else:
        matrix.indices = matrix.indices.reshape(1, -1)
    before = [value.tobytes() for value in (matrix.data, matrix.indices, matrix.indptr)]
    with pytest.raises(ValueError):
        pinned.capture_native_batch("fit", batch(matrix), object(), IDS)
    assert before == [value.tobytes() for value in (matrix.data, matrix.indices, matrix.indptr)]


def test_sparse_snapshot_is_immutable_and_unsupported_format_stays_unresolved():
    matrix, model = native_sparse(), object()
    expected = pinned.capture_native_batch("heldout", batch(matrix), model, IDS)
    matrix.data[0] = 99
    with pytest.raises(ValueError, match="content"):
        pinned.verify_native_batch(expected, batch(matrix), model, IDS)
    with pytest.raises(ValueError, match="exact SciPy CSR/CSC"):
        pinned.capture_native_batch("fit", batch(matrix.tocoo()), model, IDS)


def test_dense_buffers_do_not_import_optional_scipy(monkeypatch):
    original = builtins.__import__
    original_module = importlib.import_module

    def no_scipy(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            pytest.fail("dense binding must not import optional SciPy")
        return original(name, *args, **kwargs)

    def no_scipy_module(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            pytest.fail("dense binding must not import optional SciPy")
        return original_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    monkeypatch.setattr(importlib, "import_module", no_scipy_module)
    values, model = batch(np.arange(12, dtype=np.float32).reshape(4, 3)), object()
    expected = pinned.capture_native_batch("fit", values, model, IDS)
    assert pinned.verify_native_batch(expected, values, model, IDS)["rows"] == 4
    with pytest.raises(ValueError, match="numeric CPU buffers"):
        pinned.capture_native_batch("fit", batch([[1], [2], [3], [4]]), model, IDS)
