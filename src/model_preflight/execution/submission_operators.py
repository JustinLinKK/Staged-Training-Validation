"""Explicit, bounded operator references for the shared submission pipeline."""

from __future__ import annotations

from typing import Any


class OperatorCoverageIncomplete(NotImplementedError):
    """A declared operator or required backward path was not exercised."""


def _inputs(declaration: dict[str, Any], args: tuple[Any, ...], *, abstract: bool) -> None:
    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    if len(args) != len(declaration["inputs"]):
        raise ValueError("operator requires exactly the declared positional tensor inputs")
    for value, constraint in zip(args, declaration["inputs"], strict=True):
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or type(value) not in {torch.Tensor, torch.nn.Parameter, FakeTensor}):
            raise ValueError("operator inputs must be ordinary strided tensors")
        is_abstract = isinstance(value, FakeTensor) or value.device.type == "meta"
        if is_abstract != abstract or (not abstract and value.device.type != "cpu"):
            raise ValueError("CPU operator references require real CPU tensors")
        if (str(value.dtype).removeprefix("torch.") != constraint["dtype"]
                or len(value.shape) != len(constraint["shape"])
                or any(expected is not None and actual != expected
                       for actual, expected in zip(value.shape, constraint["shape"], strict=True))):
            raise ValueError("operator input shape or dtype violates its declared constraints")
        if layout := constraint.get("layout"):
            if (list(value.stride()) != layout["stride"]
                    or value.storage_offset() != layout["storage_offset"]
                    or value.untyped_storage().nbytes() != (
                        layout["storage_size"] * value.element_size())):
                raise ValueError("operator input layout violates its declared constraints")
            if "alias_of" in layout and value.untyped_storage() != (
                args[layout["alias_of"]].untyped_storage()
            ):
                raise ValueError("operator input storage alias violates its declared constraints")


def operator_metadata(declaration: dict[str, Any], *args: Any) -> Any:
    """Apply only the declared shape-preserving rule, without numerical execution."""
    import torch

    _inputs(declaration, args, abstract=True)
    if "metadata" not in declaration:
        raise OperatorCoverageIncomplete("operator has no declared metadata rule")
    return torch.empty_like(args[declaration["metadata"]["output_like"]])


def build_operators(
    declarations: dict[str, Any], selected_functions: dict[str, Any],
    evidence: dict[str, Any], *, mode: str,
) -> dict[str, Any]:
    """Bind only selected, already hash-verified operator functions."""
    if mode not in {"implementation", "cpu_reference"}:
        raise ValueError("unsupported operator execution mode")
    if mode == "implementation":
        return {name: selected_functions["operator:" + name] for name in declarations}
    receipts = evidence.setdefault("operators", [])

    def bind(name: str, declaration: dict[str, Any], function: Any) -> Any:
        def reference(*args: Any) -> Any:
            import torch
            from torch._subclasses.fake_tensor import FakeTensor

            _inputs(declaration, args, abstract=False)
            receipt: dict[str, Any] = {
                "name": name, "implementation": declaration["implementation"],
                "cpu_reference": declaration["cpu_reference"],
                "execution": "CPU_REFERENCE", "implementation_execution": "NOT_RUN",
                "cuda_execution": "NOT_RUN", "cuda_equivalence": "NOT_ESTABLISHED",
                "inputs": [{"shape": list(value.shape), "dtype": str(value.dtype),
                            "requires_grad": value.requires_grad} for value in args],
                "required_input_gradients": list(declaration["gradient_inputs"]),
                "observed_input_gradients": [], "numerical_execution": False,
                "grad_enabled": torch.is_grad_enabled(),
            }
            receipts.append(receipt)
            values = list(args)
            for index in declaration["gradient_inputs"] if receipt["grad_enabled"] else []:
                if not args[index].requires_grad:
                    continue
                # A distinct view isolates this reference's backward edge from
                # gradients through unrelated uses of the original input.
                values[index] = args[index].view_as(args[index])

                def observed(gradient: Any, _index: int = index) -> None:
                    if _index not in receipt["observed_input_gradients"]:
                        receipt["observed_input_gradients"].append(_index)

                values[index].register_hook(observed)
            versions = [value._version for value in args]
            result = function(*values)
            if [value._version for value in args] != versions:
                raise ValueError("CPU operator references must not mutate their inputs")
            if (type(result) not in {torch.Tensor, torch.nn.Parameter}
                    or isinstance(result, FakeTensor) or result.device.type != "cpu"
                    or result.layout != torch.strided):
                raise ValueError("CPU operator reference must return one real strided CPU tensor")
            if "metadata" in declaration:
                expected = args[declaration["metadata"]["output_like"]]
                if (result.shape != expected.shape or result.dtype != expected.dtype
                        or result.device != expected.device):
                    raise ValueError("CPU operator result violates its declared metadata rule")
            receipt["numerical_execution"] = True
            receipt["output"] = {"shape": list(result.shape), "dtype": str(result.dtype)}
            return result

        return reference

    operators = {}
    for name, declaration in declarations.items():
        if declaration.get("backend") == "triton":
            from model_preflight.execution.triton_runtime import build_triton_operator

            operators[name] = build_triton_operator(
                name, declaration, selected_functions["operator:" + name],
                selected_functions["reference:" + name], receipts)
        else:
            operators[name] = bind(name, declaration, selected_functions["operator:" + name])
    return operators


def finish_operator_checks(declarations: dict[str, Any], evidence: dict[str, Any]) -> None:
    """Called after real surrounding backward; metadata cannot fulfill this receipt."""
    receipts = evidence.get("operators", [])
    for name in declarations:
        calls = [item for item in receipts if item["name"] == name]
        if not calls or any(item.get("numerical_execution") is not True for item in calls):
            raise OperatorCoverageIncomplete(f"operator {name} CPU reference was not exercised")
        if declarations[name].get("backend") == "triton":
            observed = {invocation["kernel"] for item in calls for invocation in (
                *item["kernel_launches"], *item.get("device_function_calls", []))
                if invocation.get("completed")}
            missing = set(declarations[name]["triton"]["kernels"]) - observed
            if missing:
                raise OperatorCoverageIncomplete(
                    f"operator {name} Triton functions were not executed: {sorted(missing)}")
            compared = {index for item in calls for index in item["gradient_comparisons"]}
            if set(declarations[name]["gradient_inputs"]) - compared:
                raise OperatorCoverageIncomplete(
                    f"operator {name} Triton backward was not exercised")
            for item in calls:
                if (item["grad_enabled"] and set(item["required_input_gradients"])
                        - set(item["gradient_comparisons"])):
                    raise OperatorCoverageIncomplete(
                        f"operator {name} Triton backward was not exercised")
