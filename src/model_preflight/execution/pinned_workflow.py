"""Identity and batch proofs for one explicitly pinned native program execution.

These helpers do not execute source, authorize dynamic code, or certify a workflow.
The checker must supply the observed module frame and keep expected batch bindings
outside candidate state. Metric, suffix, resource and RNG proofs remain separate.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import CodeType, FrameType
from typing import Any


@dataclass(frozen=True)
class PinnedProgram:
    loader_path: Path
    loader_sha256: str
    loader_function: str
    program_path: Path
    program_sha256: str


def _constant(value: Any) -> Any:
    if isinstance(value, CodeType):
        return ["code", _code_identity(value)]
    if value is None or value is Ellipsis:
        return [type(value).__name__]
    if type(value) in {bool, int, str}:
        return [type(value).__name__, value]
    if type(value) is bytes:
        return ["bytes", value.hex()]
    if type(value) is float:
        return ["float", struct.pack("!d", value).hex()]
    if type(value) is complex:
        return ["complex", struct.pack("!dd", value.real, value.imag).hex()]
    if type(value) in {tuple, frozenset}:
        items = [_constant(item) for item in value]
        return [type(value).__name__, sorted(items, key=_encoded)
                if type(value) is frozenset else items]
    raise ValueError("unsupported constant in observed code")


def _encoded(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _code_identity(code: CodeType) -> dict[str, Any]:
    # Include filenames and nested constants; CodeType equality alone is not this identity.
    names = (
        "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals",
        "co_stacksize", "co_flags", "co_code", "co_consts", "co_names", "co_varnames",
        "co_freevars", "co_cellvars", "co_filename", "co_name", "co_firstlineno",
        "co_qualname", "co_linetable", "co_exceptiontable",
    )
    return {name: _constant(getattr(code, name)) for name in names if hasattr(code, name)}


def _code_sha256(code: CodeType) -> str:
    return hashlib.sha256(_encoded(_code_identity(code)).encode()).hexdigest()


def _compiled(path: Path, expected_sha256: str) -> tuple[CodeType, str]:
    if not path.is_absolute() or path != path.resolve(strict=True) or not path.is_file():
        raise ValueError("pinned source requires its canonical absolute filename")
    expected = expected_sha256.removeprefix("sha256:")
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if len(expected) != 64 or digest != expected:
        raise ValueError(f"pinned source hash mismatch: {path}")
    # Compilation checks identity only; no source is imported or executed.
    return compile(content, str(path), "exec", dont_inherit=True, optimize=0), digest


def verify_pinned_execution(pin: PinnedProgram, frame: FrameType) -> dict[str, Any]:
    """Verify an actual module-call trace event and its immediate loader caller.

    Call for every dynamic module execution observed at this declared boundary.
    An additional target must be rejected, not silently omitted by the observer.
    """
    if not isinstance(frame, FrameType) or frame.f_back is None:
        raise ValueError("an observed program frame and immediate loader are required")
    loader, loader_sha = _compiled(pin.loader_path, pin.loader_sha256)
    program, program_sha = _compiled(pin.program_path, pin.program_sha256)
    loaders = [item for item in loader.co_consts
               if isinstance(item, CodeType) and item.co_name == pin.loader_function]
    if len(loaders) != 1:
        raise ValueError("pin must identify one top-level loader function")
    if frame.f_code.co_name != "<module>" or frame.f_code.co_filename != str(pin.program_path):
        raise ValueError("observed execution is not the pinned program module")
    observed_loader = frame.f_back.f_code
    if observed_loader.co_filename != str(pin.loader_path):
        raise ValueError("observed caller filename differs from the pinned loader")
    loader_identity = _code_sha256(loaders[0])
    program_identity = _code_sha256(program)
    if _code_sha256(observed_loader) != loader_identity:
        raise ValueError("observed loader code differs from pinned source")
    if _code_sha256(frame.f_code) != program_identity:
        raise ValueError("observed program code differs from pinned source")
    return {
        "scope": "observed pinned module identity; execution completion is not established",
        "compiler": {"implementation": sys.implementation.name,
                     "python_version": list(sys.version_info[:3]), "optimize": 0},
        "loader": {"path": str(pin.loader_path), "source_sha256": loader_sha,
                   "function": pin.loader_function, "recursive_code_sha256": loader_identity},
        "program": {"path": str(pin.program_path), "source_sha256": program_sha,
                    "recursive_code_sha256": program_identity},
    }


@dataclass(frozen=True)
class _ArrayBinding:
    shape: tuple[int, ...]
    format: str
    itemsize: int
    strides: tuple[int, ...]
    c_contiguous: bool
    f_contiguous: bool
    sha256: str
    tensor_dtype: str | None = None
    tensor_requires_grad: bool | None = None


def _array_binding(value: Any, count: int) -> _ArrayBinding:
    tensor_dtype: str | None = None
    tensor_requires_grad: bool | None = None
    if type(value).__module__ == "torch":
        import torch

        if (type(value) is not torch.Tensor or value.device.type != "cpu"
                or value.layout != torch.strided or value.is_quantized):
            raise ValueError("native tensor binding requires an exact strided CPU Tensor")
        tensor_dtype, tensor_requires_grad = str(value.dtype), bool(value.requires_grad)
        try:
            value = value.detach()
            if value.dtype == torch.bfloat16:
                # NumPy has no native BF16 dtype; retain its bits, layout and tensor dtype.
                value = value.view(torch.uint16)
            value = value.numpy()
        except (TypeError, RuntimeError) as exc:
            raise ValueError(
                "native CPU tensor dtype/layout cannot expose a numeric buffer") from exc
    try:
        view = memoryview(value)
    except TypeError as exc:
        raise ValueError("native batch requires numeric CPU buffers") from exc
    with view:
        if (not view.shape or view.shape[0] != count or not view.contiguous or view.strides is None
                or view.format not in {
                    "?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d",
                }):
            raise ValueError("native buffer has unsupported layout/type or incomplete rows")
        digest = hashlib.sha256()
        if count == 0:
            # Sparse storage can be empty while its native row population is nonempty.
            digest.update(b"")
        elif view.c_contiguous:
            digest.update(view.cast("B"))
        else:
            row_bytes = view.nbytes // count
            if row_bytes > 8 * 1024 * 1024:
                raise ValueError("non-C-contiguous row exceeds bounded comparison buffer")
            step = max(1, (1024 * 1024) // max(1, row_bytes))
            for start in range(0, count, step):
                digest.update(view[start:start + step].tobytes(order="C"))
        return _ArrayBinding(tuple(view.shape), view.format, view.itemsize, tuple(view.strides),
                             view.c_contiguous, view.f_contiguous, digest.hexdigest(),
                             tensor_dtype, tensor_requires_grad)


@dataclass(frozen=True)
class _SparseBinding:
    shape: tuple[int, int]
    format: str
    container: str
    dtype: str
    data: _ArrayBinding
    indices: _ArrayBinding
    indptr: _ArrayBinding
    sha256: str


def _sparse_binding(value: Any, count: int) -> _SparseBinding:
    # Worker-only optional imports. Do not call check_format: it can prune/cast buffers.
    from importlib import import_module

    import numpy as np

    sparse = import_module("scipy.sparse")
    formats = {sparse.csr_matrix: "csr", sparse.csc_matrix: "csc",
               sparse.csr_array: "csr", sparse.csc_array: "csc"}
    if type(value) not in formats or value.format != formats[type(value)]:
        raise ValueError("native sparse features require exact SciPy CSR/CSC containers")
    shape = value.shape
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(size) is not int or size < 0 for size in shape)
            or shape[0] != count):
        raise ValueError("native sparse features have unsupported shape or incomplete rows")
    data, indices, indptr = value.data, value.indices, value.indptr
    if any(type(array) is not np.ndarray or array.ndim != 1
           for array in (data, indices, indptr)):
        raise ValueError("native sparse storage requires one-dimensional NumPy buffers")
    if indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu":
        raise ValueError("native sparse indices and indptr must be integer buffers")
    major, minor = shape if value.format == "csr" else (shape[1], shape[0])
    nnz = len(data)
    if (len(indices) != nnz or len(indptr) != major + 1
            or indptr[0] != 0 or indptr[-1] != nnz):
        raise ValueError("native sparse buffer lengths or indptr endpoints are invalid")
    # Bound temporary comparisons; preserve unsorted indices, duplicates and explicit zeros.
    for start in range(0, major, 131072):
        stop = min(major, start + 131072)
        if np.any(indptr[start + 1:stop + 1] < indptr[start:stop]):
            raise ValueError("native sparse indptr must be nondecreasing")
    for start in range(0, nnz, 131072):
        chunk = indices[start:start + 131072]
        if chunk.min() < 0 or chunk.max() >= minor:
            raise ValueError("native sparse index is outside its declared shape")
    buffers = [_array_binding(array, len(array)) for array in (data, indices, indptr)]
    metadata = {"shape": tuple(shape), "format": value.format,
                "container": type(value).__name__, "dtype": data.dtype.str,
                **{name: asdict(binding) for name, binding in
                   zip(("data", "indices", "indptr"), buffers, strict=True)}}
    return _SparseBinding((shape[0], shape[1]), value.format, type(value).__name__, data.dtype.str,
                          buffers[0], buffers[1], buffers[2],
                          hashlib.sha256(_encoded(metadata).encode()).hexdigest())


@dataclass(frozen=True)
class _PandasBinding:
    shape: tuple[int, ...]
    dtype: str
    container: str
    metadata: str
    buffer: _ArrayBinding | None
    sha256: str


def _string_column_binding(series: Any) -> dict[str, Any]:
    from importlib import import_module

    import numpy as np

    pd = import_module("pandas")

    def scalar(value: Any) -> list[Any]:
        if type(value) is str:
            return ["str", value]
        if value is None:
            return ["None"]
        if value is pd.NA:
            return ["pd.NA"]
        if type(value) is float and np.isnan(value):
            return ["float_nan", struct.pack("!d", value).hex()]
        raise ValueError("native string column contains an unsupported object")

    dtype = series.dtype
    if type(dtype) is pd.StringDtype:
        array = series.array
        if dtype.storage != "python" or type(array) is not dtype.construct_array_type():
            raise ValueError("native string column storage is unsupported")
        buffer = array._ndarray
        storage: dict[str, Any] = {"storage": dtype.storage, "na_value": scalar(dtype.na_value),
                                  "array_type": type(array).__module__ + "."
                                  + type(array).__qualname__}
    elif isinstance(dtype, np.dtype) and dtype == np.dtype("object"):
        buffer = series.to_numpy(copy=False)
        storage = {"storage": "numpy_object"}
    else:
        raise ValueError("native string column dtype is unsupported")
    if (type(buffer) is not np.ndarray or buffer.dtype != np.dtype("object")
            or buffer.shape != series.shape):
        raise ValueError("native string column required a storage conversion")
    # Object pointer bytes are not value identity. Encode every permitted scalar with a type tag.
    values = [scalar(value) for value in buffer]
    return {"dtype": str(dtype), "dtype_type": type(dtype).__module__ + "."
            + type(dtype).__qualname__,
            **storage, "shape": list(buffer.shape), "strides": list(buffer.strides),
            "itemsize": buffer.itemsize, "c_contiguous": bool(buffer.flags.c_contiguous),
            "f_contiguous": bool(buffer.flags.f_contiguous),
            "values_sha256": hashlib.sha256(_encoded(values).encode()).hexdigest()}


def _pandas_axis_binding(axis: Any) -> dict[str, Any]:
    from importlib import import_module

    import numpy as np

    pd = import_module("pandas")

    if (type(axis) not in {pd.Index, pd.RangeIndex} or not axis.is_unique
            or type(axis.name) not in {type(None), str, int}
            or not all(type(label) in {str, int} for label in axis.tolist())):
        raise ValueError("native tabular axis class, labels or name are unsupported")
    dtype = axis.dtype
    metadata: dict[str, Any] = {
        "class": type(axis).__module__ + "." + type(axis).__qualname__,
        "name": _constant(axis.name), "dtype": str(dtype),
        "dtype_type": type(dtype).__module__ + "." + type(dtype).__qualname__,
    }
    if type(axis) is pd.RangeIndex:
        metadata["range"] = [axis.start, axis.stop, axis.step]
    if type(dtype) is pd.StringDtype:
        metadata["storage"] = _string_column_binding(axis)
    elif isinstance(dtype, np.dtype) and dtype.metadata is None and dtype.kind in "iuO":
        buffer = axis.to_numpy(copy=False)
        if type(buffer) is not np.ndarray or buffer.dtype != dtype or buffer.shape != axis.shape:
            raise ValueError("native axis buffer required a conversion")
        metadata["dtype_str"] = dtype.str
        if dtype.kind == "O":
            metadata["storage"] = {
                "storage": "numpy_object", "shape": list(buffer.shape),
                "strides": list(buffer.strides), "itemsize": buffer.itemsize,
                "c_contiguous": bool(buffer.flags.c_contiguous),
                "f_contiguous": bool(buffer.flags.f_contiguous),
                "values_sha256": hashlib.sha256(
                    _encoded([_constant(value) for value in buffer]).encode()).hexdigest(),
            }
        else:
            metadata["buffer"] = asdict(_array_binding(buffer, len(axis)))
    else:
        raise ValueError("native axis extension dtype or storage is unsupported")
    return metadata


def _pandas_binding(value: Any, count: int) -> _PandasBinding:
    # Worker-only optional imports; the original frame/series is never converted for its model.
    from importlib import import_module

    import numpy as np

    pd = import_module("pandas")
    if type(value) not in {pd.DataFrame, pd.Series} or value.attrs:
        raise ValueError("native tabular binding requires an exact plain DataFrame or Series")
    if (type(value.index) not in {pd.Index, pd.RangeIndex} or not value.index.is_unique
            or value.shape[0] != count):
        raise ValueError("native tabular index is unsupported or incomplete")
    labels = value.index.tolist()
    if (not all(type(label) in {str, int} for label in labels)
            or type(value.index.name) not in {type(None), str, int}):
        raise ValueError("native tabular index labels or name are unsupported")
    metadata: dict[str, Any] = {
        "index": labels, "index_dtype": str(value.index.dtype),
        "index_type": type(value.index).__name__, "index_name": value.index.name,
        "allows_duplicate_labels": value.flags.allows_duplicate_labels,
        "index_binding": _pandas_axis_binding(value.index),
    }
    if type(value.index) is pd.RangeIndex:
        metadata["index_range"] = [value.index.start, value.index.stop, value.index.step]
    if type(value) is pd.DataFrame:
        columns = value.columns.tolist()
        if (type(value.columns) is not pd.Index or not columns or not value.columns.is_unique
                or not all(type(name) is str for name in columns)
                or type(value.columns.name) not in {type(None), str, int}):
            raise ValueError("native DataFrame columns are unsupported")
        dtypes = value.dtypes.tolist()
        metadata.update(columns=columns, columns_dtype=str(value.columns.dtype),
                        columns_name=value.columns.name, column_dtypes=[str(d) for d in dtypes],
                        columns_binding=_pandas_axis_binding(value.columns))
        numeric = [isinstance(dtype, np.dtype) and dtype.kind in "biuf" for dtype in dtypes]
        if not all(numeric):
            column_bindings = []
            for name, dtype, is_numeric in zip(columns, dtypes, numeric, strict=True):
                series = value[name]
                if is_numeric:
                    array = series.to_numpy(copy=False)
                    if type(array) is not np.ndarray or array.dtype != dtype:
                        raise ValueError("native numeric column required a dtype conversion")
                    column_bindings.append({"name": name, "kind": "numeric", "dtype": dtype.str,
                                            "buffer": asdict(_array_binding(array, count))})
                else:
                    column_bindings.append({"name": name, "kind": "string",
                                            **_string_column_binding(series)})
            metadata["column_bindings"] = column_bindings
            encoded = _encoded(metadata)
            digest = hashlib.sha256(_encoded({"metadata": metadata, "container": "DataFrame",
                                              "dtype": "dataframe"}).encode()).hexdigest()
            return _PandasBinding(tuple(value.shape), "dataframe", "DataFrame", encoded,
                                  None, digest)
        if any(dtype != dtypes[0] for dtype in dtypes):
            raise ValueError("native DataFrame requires homogeneous NumPy numeric columns")
        dtype = dtypes[0]
    else:
        dtype = value.dtype
        if (not isinstance(dtype, np.dtype) or dtype.kind not in "biuf"
                or type(value.name) not in {type(None), str, int}):
            raise ValueError("native Series dtype or name is unsupported")
        metadata.update(series_name=value.name)
    array = value.to_numpy(copy=False)
    if type(array) is not np.ndarray or array.dtype != dtype or array.shape != value.shape:
        raise ValueError("native tabular buffer required a dtype or shape conversion")
    buffer = _array_binding(array, count)
    encoded = _encoded(metadata)
    digest = hashlib.sha256(_encoded({"metadata": metadata, "buffer": asdict(buffer),
                                     "container": type(value).__name__, "dtype": str(dtype)}
                                    ).encode()).hexdigest()
    return _PandasBinding(tuple(value.shape), str(dtype), type(value).__name__, encoded,
                          buffer, digest)


def _feature_binding(value: Any, count: int) -> _ArrayBinding | _SparseBinding | _PandasBinding:
    if any(cls.__module__.startswith("pandas.") for cls in type(value).__mro__):
        return _pandas_binding(value, count)
    if type(value).__module__ == "torch":
        return _array_binding(value, count)
    try:
        view = memoryview(value)
    except TypeError as exc:
        if not type(value).__module__.startswith("scipy.sparse."):
            raise ValueError("native batch requires numeric CPU buffers") from exc
        return _sparse_binding(value, count)
    view.release()
    return _array_binding(value, count)


@dataclass(frozen=True)
class NativeBatchBinding:
    role: str
    row_ids: tuple[str | int, ...]
    features: tuple[tuple[str, _ArrayBinding | _SparseBinding | _PandasBinding], ...]
    target: _ArrayBinding | _PandasBinding
    model: Any = field(repr=False, compare=False)


def capture_native_batch(
    role: str, batch: dict[str, Any], model: Any, row_ids: tuple[str | int, ...],
) -> NativeBatchBinding:
    """Snapshot checker-held full native rows before execution; never use candidate claims."""
    if role not in {"fit", "heldout"} or model is None:
        raise ValueError("native binding requires a fit/heldout role and model")
    if (type(row_ids) is not tuple or not row_ids
            or not all(type(value) in {str, int} for value in row_ids)
            or len(set(row_ids)) != len(row_ids)):
        raise ValueError("native binding requires unique ordered row identities")
    if (type(batch) is not dict or set(batch) != {"features", "target"}
            or type(batch["features"]) is not dict or not batch["features"]
            or not all(type(name) is str for name in batch["features"])):
        raise ValueError("native batch requires named features and targets")
    count = len(row_ids)
    features = tuple((name, _feature_binding(value, count))
                     for name, value in sorted(batch["features"].items()))
    target = batch["target"]
    target_binding: _ArrayBinding | _PandasBinding
    if any(cls.__module__.startswith("pandas.") for cls in type(target).__mro__):
        target_binding = _pandas_binding(target, count)
        if target_binding.dtype == "dataframe":
            raise ValueError("native tabular target requires exact homogeneous numeric values")
    else:
        target_binding = _array_binding(target, count)
    return NativeBatchBinding(role, row_ids, features, target_binding, model)


def verify_native_batch(
    expected: NativeBatchBinding, batch: dict[str, Any], model: Any,
    row_ids: tuple[str | int, ...],
) -> dict[str, Any]:
    """Accept value-equivalent dictionaries, with exact full data/order/model binding."""
    if model is not expected.model:
        raise ValueError("native call used a different model instance")
    actual = capture_native_batch(expected.role, batch, model, row_ids)
    if actual.row_ids != expected.row_ids:
        raise ValueError("native call changed row identities or order")
    if actual.features != expected.features or actual.target != expected.target:
        raise ValueError("native call changed full feature/target content, dtype or layout")
    return {
        "scope": "checker-held full native batch at observed call; no fit completion claim",
        "role": expected.role, "rows": len(expected.row_ids), "model_identity_matches": True,
        "row_ids_sha256": hashlib.sha256(_encoded(expected.row_ids).encode()).hexdigest(),
        "features_sha256": {name: value.sha256 for name, value in expected.features},
        "target_sha256": expected.target.sha256,
        "full_content_order_targets_match": True,
    }
