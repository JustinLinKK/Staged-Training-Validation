"""Collect observed contract metadata in the agent's isolated CPU fixture worker."""

from __future__ import annotations

from importlib.metadata import version
from typing import Any


def triton_dependency_pins() -> list[dict[str, Any]]:
    """Read installed package versions without importing tensor runtimes."""
    return [{"name": name, "version": version(name), "import_name": name, "required": True}
            for name in ("torch", "triton", "numpy")]


def describe_operator_inputs(*tensors: Any) -> list[dict[str, Any]]:
    """Describe actual CPU inputs; declarations are rechecked during active execution.

    Call this with fixtures already constructed in an isolated worker. It does not
    import candidate code, select launch configurations or invent dynamic layouts.
    """
    import torch

    descriptions = []
    storages: dict[int, int] = {}
    for index, tensor in enumerate(tensors):
        if (type(tensor) not in {torch.Tensor, torch.nn.Parameter}
                or tensor.device.type != "cpu" or tensor.layout != torch.strided
                or tensor.is_nested or torch.is_inference(tensor)):
            raise ValueError("operator metadata requires ordinary strided CPU tensors")
        storage = tensor.untyped_storage()
        if storage.nbytes() % tensor.element_size():
            raise ValueError("operator storage size is not a whole number of tensor elements")
        layout = {"stride": list(tensor.stride()), "storage_offset": tensor.storage_offset(),
                  "storage_size": storage.nbytes() // tensor.element_size()}
        # Empty, unrelated storages can all have data_ptr() == 0.
        identity = storage._cdata
        if identity in storages:
            previous = storages[identity]
            if tensors[previous].dtype != tensor.dtype:
                raise ValueError("shared operator storage requires a single declared dtype")
            layout["alias_of"] = previous
        else:
            storages[identity] = index
        descriptions.append({"shape": list(tensor.shape),
                             "dtype": str(tensor.dtype).removeprefix("torch."),
                             "layout": layout})
    if not descriptions:
        raise ValueError("operator metadata requires at least one tensor")
    return descriptions
