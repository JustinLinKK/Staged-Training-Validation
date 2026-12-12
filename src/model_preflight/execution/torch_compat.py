"""Compatibility wrappers for version-sensitive PyTorch internals."""

from __future__ import annotations

from typing import Any


def create_fake_tensor_mode() -> Any | None:
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except (ImportError, AttributeError):
        return None
    return FakeTensorMode(allow_non_fake_inputs=True, allow_fallback_kernels=False)


def fixture_value_guards(batch: Any) -> list[dict[str, Any]]:
    """Identify the exact CPU integer values available to fixture contracts."""
    from hashlib import sha256

    import torch
    from torch.utils._pytree import keystr, tree_flatten_with_path

    result = []
    leaves, _ = tree_flatten_with_path(batch)
    for path, tensor in leaves:
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.layout == torch.sparse_coo:
            values, component = tensor._indices(), "coo_indices"
        elif tensor.layout == torch.strided and not (
            tensor.dtype.is_floating_point or tensor.dtype.is_complex
        ):
            values, component = tensor, "integer_values"
        else:
            continue
        result.append({"path": keystr(path), "component": component,
                       "shape": list(tensor.shape), "dtype": str(values.dtype),
                       "sha256": sha256(values.contiguous().numpy().tobytes()).hexdigest()})
    return result


def fake_fixture_batch(batch: Any, mode: Any, device: str) -> Any:
    """Transfer a declared CPU fixture's metadata, including its actual COO nnz."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor, unset_fake_temporarily
    from torch.utils._pytree import tree_map

    def convert(value: Any) -> Any:
        if not isinstance(value, torch.Tensor):
            return value
        if isinstance(value, FakeTensor) or value.device.type != "cpu":
            raise NotImplementedError("CPU fixture initialization requires real CPU tensors")
        if value.layout == torch.strided:
            result = mode.from_tensor(value).to(device)
            if not value.dtype.is_floating_point and not value.dtype.is_complex:
                with unset_fake_temporarily():
                    result._preflight_cpu_value = value.detach().clone()
                result._preflight_value_readonly = True
            return result
        if value.layout != torch.sparse_coo:
            raise NotImplementedError("CPU fixture metadata supports strided and COO tensors")
        with unset_fake_temporarily():
            # Validate actual indices before discarding values. Never invent nnz.
            torch.sparse_coo_tensor(value._indices(), value._values(), value.shape,
                                   is_coalesced=value.is_coalesced(), check_invariants=True,
                                   device="cpu")
            metadata = torch.sparse_coo_tensor(
                torch.empty(value._indices().shape, dtype=torch.int64, device="meta"),
                torch.empty(value._values().shape, dtype=value.dtype, device="meta"),
                value.shape, is_coalesced=value.is_coalesced(), check_invariants=False,
                requires_grad=value.requires_grad, device="meta",
            )
            result = FakeTensor(mode, metadata, torch.device(device))
            result._preflight_fixture_nnz = value._nnz()  # type: ignore[attr-defined]
            result._preflight_cpu_indices = value._indices().detach().clone()  # type: ignore[attr-defined]
            return result

    return tree_map(convert, batch)
