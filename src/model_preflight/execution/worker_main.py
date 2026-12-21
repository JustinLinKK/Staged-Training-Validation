"""Disposable worker entry point.

This module intentionally imports no PyTorch or candidate modules until after the
controller request is parsed and stdout/stderr are redirected away from the JSON
protocol channel.
"""

from __future__ import annotations

import errno
import json
import math
import os
import socket
import sys
import tempfile
import traceback
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial
from numbers import Real
from pathlib import Path
from typing import Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageName, StageStatus
from model_preflight.execution.operator_contracts import (
    ContractViolation,
    abstract_contracts,
    cuda_environment_unavailable,
)
from model_preflight.execution.worker_protocol import PROTOCOL_VERSION, WorkerResponse
from model_preflight.reporting.stacktrace import compact_stacktrace


@dataclass
class ConfirmedFailure(Exception):
    code: str
    message: str
    evidence: dict[str, Any]


@dataclass
class CandidateRaised(Exception):
    area: str
    original: BaseException
    trace: str


@dataclass
class AbstractFallback(Exception):
    backend: str
    raised: CandidateRaised
    evidence: dict[str, Any]


def _candidate_call(area: str, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return function(*args, **kwargs)
    except BaseException as exc:
        raise CandidateRaised(area, exc, traceback.format_exc()) from exc


def _private_writes(event: str, args: tuple[Any, ...], *, root: Path) -> None:
    """Keep ordinary Python file mutations in the disposable process worker's tree."""
    if event != "open" and not event.startswith("os."):
        return

    def check(path: Any, directory: int | None = None) -> None:
        if isinstance(path, int):
            target = Path(f"/proc/self/fd/{path}")
        else:
            target = Path(os.fsdecode(path))
            if not target.is_absolute() and directory is not None and directory >= 0:
                target = Path(f"/proc/self/fd/{directory}") / target
        resolved = target.resolve()
        if resolved.is_relative_to(root):
            return
        if event == "open" and str(resolved) in {"/dev/null", "/dev/full"}:
            return
        raise OSError(errno.EROFS, os.strerror(errno.EROFS), path)

    if event == "open":
        if (isinstance(args[0], (str, bytes)) and
                args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)):
            check(args[0])
    elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.utime"}:
        check(args[0], args[-1])
    elif event in {"os.rename", "os.link"}:
        check(args[0], args[2])
        check(args[1], args[3])
    elif event == "os.symlink":
        check(args[1], args[2])
    elif event == "os.truncate":
        check(args[0])


def _block_network(
    event: str, args: tuple[Any, ...], *, ipc_root: Path | None = None,
) -> None:
    if event in {"socket.connect", "socket.bind"}:
        if (ipc_root is not None and len(args) >= 2
                and isinstance(args[0], socket.socket) and args[0].family == socket.AF_UNIX
                and isinstance(args[1], (str, bytes))):
            address = os.fsdecode(args[1])
            if address and "\0" not in address:
                path = Path(address)
                try:
                    if path.is_absolute() and path.resolve().is_relative_to(ipc_root):
                        return
                except (OSError, ValueError):
                    pass
        raise PermissionError("network access is disabled by Model Preflight")


def _context(manifest: dict[str, Any], scenario: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        **manifest.get("scenarios", {}).get("parameters", {}),
        "manifest": manifest,
        "scenario": scenario,
        "device": device,
        "fixture_root": manifest["task"].get("fixture_root"),
    }


def _load(manifest: dict[str, Any]) -> Any:
    from model_preflight.adapters.pytorch import load_adapter

    return _candidate_call(
        "import",
        load_adapter,
        Path(manifest["candidate"]["root"]),
        manifest["candidate"]["adapter"],
        manifest["candidate"].get("kind", "pytorch"),
    )


def _validate_model(model: Any) -> None:
    import torch

    if not isinstance(model, torch.nn.Module):
        raise ConfirmedFailure(
            "CON001",
            f"build_model returned {type(model).__name__}, expected torch.nn.Module",
            {"returned_type": type(model).__name__},
        )
    missing = [name for name in ("_parameters", "_buffers", "_modules")
               if name not in vars(model)]
    if missing:
        raise ConfirmedFailure(
            "CON001", "build_model returned an uninitialized torch.nn.Module; "
            "construct the model and call nn.Module.__init__ before returning it",
            {"missing_module_state": missing},
        )


def _construct(
    manifest: dict[str, Any],
    scenario: dict[str, Any],
    *,
    optimizer: bool,
    device: str = "cpu",
) -> tuple[Any, Any, Any | None, dict[str, Any]]:
    import torch

    adapter = _load(manifest)
    context = _context(manifest, scenario, device)
    model = _candidate_call("construction", adapter.build_model, context)
    _validate_model(model)
    if (device == "cpu" and manifest.get("execution", {}).get("cpu_model_initialization", False)
            and any(torch.nn.parameter.is_lazy(t)
                    for t in [*model.parameters(), *model.buffers()])):
        initial_scenario = {**scenario, "mode": "train",
                            "batch_size": manifest["scenarios"]["train_batch_sizes"][0]}
        initial_batch = _build_batch(adapter, manifest, initial_scenario, "cpu")
        _validate_batch(initial_batch, manifest)
        with torch.no_grad():
            _candidate_call("initialization", adapter.training_step, model, initial_batch,
                            _context(manifest, initial_scenario, "cpu"))
        if any(torch.nn.parameter.is_lazy(t) for t in [*model.parameters(), *model.buffers()]):
            raise CandidateRaised("initialization", NotImplementedError(
                "CPU fixture did not initialize every lazy parameter and buffer"), "")
    parameters = list(model.parameters())
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if not trainable:
        raise ConfirmedFailure(
            "OPT001",
            "model contains no trainable parameters",
            {"parameter_tensors": len(parameters)},
        )
    result_optimizer = None
    if optimizer:
        result_optimizer = _candidate_call(
            "optimizer", adapter.build_optimizer, model, context
        )
        if not isinstance(result_optimizer, torch.optim.Optimizer):
            raise ConfirmedFailure(
                "OPT001",
                "build_optimizer did not return torch.optim.Optimizer",
                {"returned_type": type(result_optimizer).__name__},
            )
        optimizer_parameters = [
            parameter
            for group in result_optimizer.param_groups
            for parameter in group.get("params", [])
        ]
        if not optimizer_parameters:
            raise ConfirmedFailure("OPT001", "optimizer contains no parameters", {})
        model_ids = {id(parameter) for parameter in parameters}
        foreign = sum(id(parameter) not in model_ids for parameter in optimizer_parameters)
        if foreign:
            raise ConfirmedFailure(
                "OPT002",
                "optimizer contains parameters that do not belong to the model",
                {"foreign_parameter_tensors": foreign},
            )
    evidence = {
        "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
        "parameter_tensors": len(parameters),
        "trainable_parameter_tensors": len(trainable),
    }
    uninitialized = sum(torch.nn.parameter.is_lazy(parameter) for parameter in parameters)
    if uninitialized:
        evidence["uninitialized_parameter_tensors"] = uninitialized
    else:
        evidence.update(
            {
                "parameter_count": sum(parameter.numel() for parameter in parameters),
                "trainable_parameter_count": sum(parameter.numel() for parameter in trainable),
                "parameter_bytes": sum(
                    parameter.numel() * parameter.element_size() for parameter in parameters
                ),
                "trainable_parameter_bytes": sum(
                    parameter.numel() * parameter.element_size() for parameter in trainable
                ),
            }
        )
    if result_optimizer is not None:
        evidence["optimizer_type"] = (
            f"{type(result_optimizer).__module__}.{type(result_optimizer).__qualname__}"
        )
    return adapter, model, result_optimizer, evidence


def _describe(value: Any, depth: int = 0) -> Any:
    import torch

    if depth > 5:
        return {"type": type(value).__name__, "truncated": True}
    if isinstance(value, torch.Tensor):
        return {
            "type": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype).removeprefix("torch."),
            "device": str(value.device),
            "requires_grad": value.requires_grad,
            **({"layout": "sparse_coo", "nnz": value._nnz(),
                "is_coalesced": value.is_coalesced()} if value.layout == torch.sparse_coo else {}),
        }
    if isinstance(value, dict):
        return {
            "type": "dict",
            "items": {
                str(key): _describe(item, depth + 1)
                for key, item in list(value.items())[:32]
            },
        }
    if isinstance(value, (tuple, list)):
        return {
            "type": type(value).__name__,
            "items": [_describe(item, depth + 1) for item in value[:32]],
        }
    return {"type": type(value).__name__, "repr": repr(value)[:200]}


def _find_inputs_and_target(batch: Any) -> tuple[Any | None, Any | None]:
    if isinstance(batch, (tuple, list)):
        return (
            batch[0] if batch else None,
            batch[1] if len(batch) > 1 else None,
        )
    if isinstance(batch, dict):
        inputs = next(
            (
                batch[key]
                for key in (
                    "inputs",
                    "input",
                    "x",
                    "images",
                    "image",
                    "pixel_values",
                    "input_ids",
                    "inputs_embeds",
                    "features",
                    "feats",
                )
                if key in batch
            ),
            None,
        )
        target = next(
            (
                batch[key]
                for key in ("targets", "target", "labels", "label", "y")
                if key in batch
            ),
            None,
        )
        if inputs is None:
            import torch

            fields = {key: value for key, value in batch.items()
                      if key not in {"targets", "target", "labels", "label", "y"}}
            if fields and all(isinstance(value, torch.Tensor) for value in fields.values()):
                inputs = fields
        return inputs, target
    import torch

    if isinstance(batch, torch.Tensor):
        return batch, None
    return None, None


def _output_tensor(value: Any) -> Any | None:
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        return next(
            (item for item in value if isinstance(item, torch.Tensor)),
            None,
        )
    if isinstance(value, dict):
        for key in ("logits", "output", "outputs", "prediction", "predictions"):
            if isinstance(value.get(key), torch.Tensor):
                return value[key]
    return None


def _validate_output_contract(output: Any, manifest: dict[str, Any]) -> None:
    task = manifest["task"]
    dimension = task.get("output_class_dimension")
    classes = task.get("num_classes")
    if dimension is None or classes is None:
        return
    tensor = _output_tensor(output)
    if tensor is None:
        return
    normalized_dimension = dimension if dimension >= 0 else tensor.ndim + dimension
    if normalized_dimension < 0 or normalized_dimension >= tensor.ndim:
        raise ConfirmedFailure(
            "OUT001",
            f"configured output class dimension {dimension} is invalid for rank {tensor.ndim}",
            {"output_shape": list(tensor.shape), "output_class_dimension": dimension},
        )
    actual = tensor.shape[normalized_dimension]
    if actual != classes:
        raise ConfirmedFailure(
            "OUT001",
            f"model output has {actual} classes on dimension {dimension}, expected {classes}",
            {
                "output_shape": list(tensor.shape),
                "output_class_dimension": dimension,
                "expected_num_classes": classes,
            },
        )


def _build_batch(
    adapter: Any,
    manifest: dict[str, Any],
    scenario: dict[str, Any],
    device: str,
    *,
    validation: bool = False,
) -> Any:
    method_name = "build_validation_batch" if validation else "build_train_batch"
    method = getattr(adapter, method_name, None)
    if not callable(method):
        raise ConfirmedFailure(
            "VAL001" if validation else "DAT001",
            f"adapter does not define {method_name}",
            {},
        )
    batch = _candidate_call("fixture", method, scenario, device)
    if manifest["candidate"].get("kind", "pytorch") == "pytorch":
        import torch

        inputs, target = _find_inputs_and_target(batch)
        for name, value in (("inputs", inputs), ("target", target)):
            shape = list(value.shape) if isinstance(value, torch.Tensor) else []
            if shape and shape[0] != scenario["batch_size"]:
                raise ConfirmedFailure(
                    "DAT001", f"{name} batch size differs from the requested scenario",
                    {"actual_shape": shape, "requested_batch_size": scenario["batch_size"]},
                )
    _validate_data_dependencies(batch, manifest, scenario)
    return batch


def _validate_data_dependencies(
    batch: Any, manifest: dict[str, Any], scenario: dict[str, Any]
) -> list[dict[str, Any]]:
    contracts = manifest.get("execution", {}).get("data_dependent_shapes", [])
    if not contracts:
        return []
    import torch

    evidence = []
    for contract in contracts:
        observed = []
        for dependency in contract["depends_on"]:
            value = batch
            for key in dependency["path"]:
                if ((isinstance(value, dict) and key in value)
                        or (isinstance(value, (list, tuple)) and isinstance(key, int)
                            and 0 <= key < len(value))):
                    value = value[key]
                else:
                    raise ConfirmedFailure(
                        "DAT003", "declared dependency path is absent from the batch",
                        {"path": dependency["path"]},
                    )
            shape = [scenario["batch_size"] if dim == "batch" else dim
                     for dim in dependency["shape"]]
            if (not isinstance(value, torch.Tensor) or list(value.shape) != shape
                    or str(value.dtype).removeprefix("torch.") != dependency["dtype"]):
                raise ConfirmedFailure(
                    "DAT003", "dependency tensor metadata differs from the contract",
                    {"declared": dependency, "observed": _describe(value)},
                )
            observed.append({"path": dependency["path"], "metadata": _describe(value)})
        evidence.append({"operation": contract["operation"], "declared_dependencies": observed})
    return evidence


def _validate_batch(batch: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    import torch

    inputs, target = _find_inputs_and_target(batch)
    task = manifest["task"]
    if inputs is None:
        raise ConfirmedFailure(
            "DAT001",
            "could not identify model inputs in the representative batch",
            {"batch_type": type(batch).__name__},
        )
    expected_rank = task.get("input_rank")
    if expected_rank is not None and isinstance(inputs, dict):
        raise CandidateRaised("fixture", NotImplementedError(
            "input_rank is ambiguous for a multi-input mapping; "
            "declare per-input metadata dependencies"
        ), "")
    if expected_rank is not None and isinstance(inputs, torch.Tensor):
        actual_rank = max(0, inputs.ndim - 1)
        if actual_rank != expected_rank:
            raise ConfirmedFailure(
                "SHP001",
                f"input rank excluding batch is {actual_rank}, expected {expected_rank}",
                {"actual_shape": list(inputs.shape), "expected_input_rank": expected_rank},
            )
    expected_dtype = task.get("target_dtype")
    if expected_dtype is not None:
        if not isinstance(target, torch.Tensor):
            raise ConfirmedFailure(
                "DAT002",
                "manifest declares target_dtype but no target tensor was found",
                {"expected_target_dtype": expected_dtype},
            )
        actual_dtype = str(target.dtype).removeprefix("torch.")
        if actual_dtype != expected_dtype:
            raise ConfirmedFailure(
                "DAT002",
                f"target dtype is {actual_dtype}, expected {expected_dtype}",
                {"actual_target_dtype": actual_dtype, "expected_target_dtype": expected_dtype},
            )
    return {"batch": _describe(batch)}


def _construct_stage(manifest: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    _, _, _, evidence = _construct(manifest, scenario, optimizer=True)
    return evidence


def _data_stage(manifest: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    adapter = _load(manifest)
    batch = _build_batch(adapter, manifest, scenario, "cpu")
    return _validate_batch(batch, manifest)


def _check_tensor_finite(value: Any, code: str, message: str) -> None:
    import torch

    if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all().item()):
        raise ConfirmedFailure(
            code,
            message,
            {"dtype": str(value.dtype), "shape": list(value.shape)},
        )


def _precision_cast_checks(values: list[Any], precisions: list[str]) -> list[dict[str, Any]]:
    """Probe representability of observed CPU values, not GPU arithmetic."""
    import torch

    results = []
    for precision in precisions:
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
        if dtype is None:
            continue
        overflow = underflow = 0
        for value in values:
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                continue
            detached = value.detach()
            converted = detached.to(dtype=dtype)
            overflow += int((torch.isfinite(detached) & ~torch.isfinite(converted)).sum().item())
            underflow += int(((detached != 0) & (converted == 0)).sum().item())
        results.append({"precision": precision, "overflow_values": overflow,
                        "underflow_to_zero_values": underflow,
                        "status": "RISK" if overflow or underflow else "PASS",
                        "scope": "casts of observed CPU output, loss and gradients only"})
    return results


def _cpu_training_stage(
    manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    import torch

    adapter, model, optimizer, evidence = _construct(
        manifest, scenario, optimizer=True
    )
    assert optimizer is not None
    batch = _build_batch(adapter, manifest, scenario, "cpu")
    _validate_batch(batch, manifest)
    _candidate_call("training", model.train)
    steps = 2 if manifest["scenarios"].get("stateful_two_steps", False) else 1
    final_loss = None
    precision_checks: list[dict[str, Any]] = []
    captured_outputs: list[Any] = []
    output_handle = model.register_forward_hook(
        lambda _module, _inputs, output: captured_outputs.append(output)
    )
    try:
        for _ in range(steps):
            captured_outputs.clear()
            optimizer.zero_grad(set_to_none=True)
            with torch.autograd.detect_anomaly(check_nan=True):
                loss = _candidate_call(
                    "training",
                    adapter.training_step,
                    model,
                    batch,
                    _context(manifest, scenario, "cpu"),
                )
                if captured_outputs:
                    _validate_output_contract(captured_outputs[-1], manifest)
                if not isinstance(loss, torch.Tensor):
                    raise ConfirmedFailure(
                        "LOS001",
                        "training_step must return a torch.Tensor loss",
                        {"returned_type": type(loss).__name__},
                    )
                if loss.numel() != 1:
                    raise ConfirmedFailure(
                        "LOS001",
                        "training_step must return a scalar loss tensor",
                        {"loss_shape": list(loss.shape)},
                    )
                _check_tensor_finite(loss, "NUM001", "training loss is non-finite")
                if not loss.requires_grad:
                    raise ConfirmedFailure(
                        "AUT001", "training loss does not require gradients", {}
                    )
                _candidate_call("backward", loss.backward)
            trainable = {
                name: parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            }
            with_grad = {
                name: parameter
                for name, parameter in trainable.items()
                if parameter.grad is not None
            }
            if not with_grad:
                raise ConfirmedFailure(
                    "AUT003",
                    "no trainable model parameter received a gradient",
                    {"trainable_parameters": sorted(trainable)},
                )
            required_method = getattr(adapter, "required_gradient_names", None)
            if callable(required_method):
                required = set(_candidate_call("training", required_method, model))
                missing = sorted(required - set(with_grad))
                if missing:
                    raise ConfirmedFailure(
                        "AUT003",
                        "required trainable parameters did not receive gradients",
                        {"missing_parameters": missing},
                    )
            for name, parameter in with_grad.items():
                assert parameter.grad is not None
                if not bool(torch.isfinite(parameter.grad).all().item()):
                    raise ConfirmedFailure(
                        "NUM002",
                        f"gradient for {name} is non-finite",
                        {"parameter": name, "shape": list(parameter.shape)},
                    )
            precision_checks.extend(_precision_cast_checks(
                [loss, *(_output_tensor(output) for output in captured_outputs),
                 *(parameter.grad for parameter in with_grad.values())],
                manifest["scenarios"].get("precision", ["fp32"]),
            ))
            _candidate_call("optimizer_step", optimizer.step)
            for name, parameter in model.named_parameters():
                _check_tensor_finite(
                    parameter, "NUM003", f"parameter {name} is non-finite after step"
                )
            final_loss = float(loss.detach().cpu().item())
    finally:
        output_handle.remove()
    evidence.update(
        {
            "loss": final_loss,
            "steps": steps,
            "batch": _describe(batch),
            "parameters_with_gradients": len(with_grad),
            "precision": {
                "scenario_precision": scenario.get("precision", "fp32"),
                "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                "loss_dtype": str(loss.dtype),
                "cast_checks": precision_checks,
                "target_numerics": "NOT_RUN",
            },
        }
    )
    return evidence


def _validation_stage(
    manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    import torch

    adapter, model, _, evidence = _construct(manifest, scenario, optimizer=False)
    validation_step = getattr(adapter, "validation_step", None)
    if not callable(validation_step):
        raise ConfirmedFailure("VAL001", "adapter does not define validation_step", {})
    batch = _build_batch(adapter, manifest, scenario, "cpu", validation=True)
    _validate_batch(batch, manifest)
    _candidate_call("validation", model.eval)
    with torch.no_grad():
        output = _candidate_call(
            "validation",
            validation_step,
            model,
            batch,
            _context(manifest, scenario, "cpu"),
        )
    if isinstance(output, torch.Tensor):
        _check_tensor_finite(output, "NUM001", "validation output is non-finite")
    _validate_output_contract(output, manifest)
    evidence["batch"] = _describe(batch)
    evidence["validation_output"] = _describe(output)
    return evidence


def _shape(value: Any) -> list[int]:
    if hasattr(value, "shape"):
        return list(value.shape)
    if isinstance(value, (list, tuple)):
        item_shape = _shape(value[0]) if value else []
        if any(_shape(item) != item_shape for item in value):
            return [len(value)]
        return [len(value), *item_shape]
    return []


def _batch_contract(
    batch: Any, manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    inputs, target = (
        _find_inputs_and_target(batch) if isinstance(batch, (tuple, list, dict)) else (batch, None)
    )
    shape = _shape(inputs)
    if not shape or shape[0] != scenario["batch_size"]:
        raise ConfirmedFailure(
            "DAT001", "CPU inputs must contain the requested number of samples",
            {"input_shape": shape, "batch_size": scenario["batch_size"]},
        )
    if target is not None and _shape(target)[:1] != shape[:1]:
        raise ConfirmedFailure("DAT002", "CPU input and target sample counts differ", {})
    task = manifest["task"]
    if task.get("input_rank") is not None and len(shape) - 1 != task["input_rank"]:
        raise ConfirmedFailure("SHP001", "CPU input rank does not match the contract", {})
    if task.get("target_dtype") is not None:
        dtype = str(getattr(target, "dtype", "")).removeprefix("torch.")
        if dtype != task["target_dtype"]:
            raise ConfirmedFailure("DAT002", "CPU target dtype does not match the contract", {})
    return {"input_shape": shape, "target_shape": _shape(target)}


def _finite_output(value: Any) -> None:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if not value:
            raise ConfirmedFailure("OUT001", "CPU output is empty", {})
        if any(_shape(item) != _shape(value[0]) for item in value):
            raise ConfirmedFailure("SHP003", "CPU output rows have inconsistent shapes", {})
        for item in value:
            _finite_output(item)
    elif not isinstance(value, Real):
        raise ConfirmedFailure("OUT001", "CPU output must contain numeric values", {})
    elif not math.isfinite(value):
        raise ConfirmedFailure("NUM001", "CPU output is non-finite", {})


def _cpu_algorithm_stage(
    manifest: dict[str, Any], scenario: dict[str, Any], stage: str
) -> dict[str, Any]:
    adapter = _load(manifest)
    context = _context(manifest, scenario, "cpu")
    if stage == "data_contract":
        batch = _build_batch(adapter, manifest, scenario, "cpu")
        return {"batch": _batch_contract(batch, manifest, scenario)}

    model = _candidate_call("construction", adapter.build_model, context)
    if model is None:
        raise ConfirmedFailure("CON001", "build_model returned None for a CPU algorithm", {})
    evidence: dict[str, Any] = {
        "candidate_kind": "cpu",
        "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
    }
    if stage == "construction":
        return evidence

    # Validation workers are fresh: fit the normal fixture before predicting,
    # including when validating a partial final batch. Never fit on validation data.
    train_scenario = {**scenario, "mode": "train"}
    if stage == "validation":
        train_scenario["batch_size"] = manifest["scenarios"]["train_batch_sizes"][0]
        train_scenario["shape_name"] = next(
            iter(manifest["scenarios"].get("input_shapes", {})), "default"
        )
    batch = _build_batch(adapter, manifest, train_scenario, "cpu")
    evidence["batch"] = _batch_contract(batch, manifest, train_scenario)
    steps = 2 if manifest["scenarios"].get("stateful_two_steps", False) else 1
    for _ in range(steps):
        result = _candidate_call(
            "cpu_algorithm", adapter.training_step, model, batch,
            _context(manifest, train_scenario, "cpu"),
        )
        if result is not None:
            if _shape(result):
                raise ConfirmedFailure("LOS001", "CPU training metric must be scalar or None", {})
            _finite_output(result)
    evidence["steps"] = steps
    if stage == "validation":
        batch = _build_batch(adapter, manifest, scenario, "cpu", validation=True)
        evidence["validation_batch"] = _batch_contract(batch, manifest, scenario)
        output = _candidate_call("validation", adapter.validation_step, model, batch, context)
        shape = _shape(output)
        if not shape or shape[0] != scenario["batch_size"]:
            raise ConfirmedFailure(
                "OUT001", "CPU validation must return one prediction per sample",
                {"output_shape": shape, "batch_size": scenario["batch_size"]},
            )
        dimension = manifest["task"].get("output_class_dimension")
        classes = manifest["task"].get("num_classes")
        if (
            dimension is not None and classes is not None
            and (not -len(shape) <= dimension < len(shape) or shape[dimension] != classes)
        ):
            raise ConfirmedFailure("OUT001", "CPU output class dimension is incorrect", {})
        _finite_output(output)
        evidence["prediction_shape"] = shape
    return evidence


def _export_inputs(batch: Any) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    import torch

    if isinstance(batch, dict) and ("input_ids" in batch or "inputs_embeds" in batch):
        names = ("input_ids", "inputs_embeds", "attention_mask", "token_type_ids", "position_ids")
        return (), {key: batch[key] for key in names if key in batch}
    inputs, _ = _find_inputs_and_target(batch)
    if isinstance(inputs, torch.Tensor):
        return (inputs,), {}
    if isinstance(inputs, (tuple, list)) and all(
        isinstance(item, torch.Tensor) for item in inputs
    ):
        return tuple(inputs), {}
    return None


def _tensor_bytes(value: Any) -> int:
    import torch

    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(_tensor_bytes(item) for item in value.values())
    return 0


def _abstract_meta_stage(
    manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    import torch

    adapter = _load(manifest)
    context = _context(manifest, scenario, "meta")
    with torch.device("meta"):
        model = _candidate_call("construction", adapter.build_model, context)
    _validate_model(model)
    model = model.to("meta")
    batch = _build_batch(adapter, manifest, scenario, "meta")
    _validate_batch(batch, manifest)

    evidence: dict[str, Any] = {
        "backend": "meta",
        "batch": _describe(batch),
        "torch_export_attempted": False,
        "torch_export_succeeded": False,
    }
    export_inputs = _export_inputs(batch)
    if export_inputs is not None and hasattr(torch, "export"):
        evidence["torch_export_attempted"] = True
        try:
            torch.export.export(model, export_inputs[0], export_inputs[1])
            evidence["torch_export_succeeded"] = True
            evidence["backend"] = "torch.export+meta"
        except BaseException as exc:
            evidence["torch_export_error"] = f"{type(exc).__name__}: {exc}"[:1000]

    activation_bytes = 0
    captured_outputs: list[Any] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> None:
        nonlocal activation_bytes
        activation_bytes += _tensor_bytes(output)

    handles = [
        module.register_forward_hook(hook)
        for module in model.modules()
        if module is not model and not any(module.children())
    ]
    output_handle = model.register_forward_hook(
        lambda _module, _inputs, output: captured_outputs.append(output)
    )
    try:
        loss = _candidate_call(
            "abstract",
            adapter.training_step,
            model,
            batch,
            context,
        )
    finally:
        output_handle.remove()
        for handle in handles:
            handle.remove()
    if captured_outputs:
        _validate_output_contract(captured_outputs[-1], manifest)
    if not isinstance(loss, torch.Tensor):
        raise ConfirmedFailure(
            "LOS001",
            "training_step did not return a tensor during abstract execution",
            {"returned_type": type(loss).__name__},
        )
    if loss.numel() != 1:
        raise ConfirmedFailure(
            "LOS001",
            "abstract loss is not scalar",
            {"loss_shape": list(loss.shape)},
        )
    evidence.update(
        {
            "loss": _describe(loss),
            "estimated_forward_activation_bytes": activation_bytes,
        }
    )
    return evidence


def _unsupported_abstract(raised: CandidateRaised) -> bool:
    try:
        from torch._subclasses.fake_tensor import UnsupportedOperatorException
    except ImportError:
        pass
    else:
        if isinstance(raised.original, UnsupportedOperatorException):
            return True
    message = str(raised.original).lower()
    return (_dynamic_shape_operation(raised) is not None
            or isinstance(raised.original, NotImplementedError)) or any(
        term in message
        for term in (
            "no meta",
            "meta tensor",
            "fake tensor",
            "not implemented",
            "data-dependent",
            "couldn't swap",
        )
    )


def _dynamic_shape_operation(raised: CandidateRaised) -> str | None:
    if (isinstance(raised.original, RuntimeError)
            and str(raised.original) == ".numpy() is not supported for tensor subclasses."):
        return "torch.Tensor.numpy"
    try:
        from torch._subclasses.fake_tensor import (
            DataDependentOutputException,
            DynamicOutputShapeException,
        )
    except ImportError:
        return None
    if isinstance(raised.original, (DynamicOutputShapeException, DataDependentOutputException)):
        return str(raised.original.func)
    return None


def _abstract_real_cpu_stage(
    manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    import torch

    adapter, model, _, evidence = _construct(
        manifest, scenario, optimizer=False, device="cpu"
    )
    batch = _build_batch(adapter, manifest, scenario, "cpu")
    _validate_batch(batch, manifest)
    captured_outputs: list[Any] = []
    handle = model.register_forward_hook(
        lambda _module, _inputs, output: captured_outputs.append(output)
    )
    try:
        loss = _candidate_call(
            "abstract",
            adapter.training_step,
            model,
            batch,
            _context(manifest, scenario, "cpu"),
        )
    finally:
        handle.remove()
    if captured_outputs:
        _validate_output_contract(captured_outputs[-1], manifest)
    if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
        raise ConfirmedFailure(
            "LOS001",
            "real CPU abstract fallback did not produce a scalar loss tensor",
            {"loss": _describe(loss)},
        )
    _check_tensor_finite(loss, "NUM001", "real CPU fallback loss is non-finite")
    evidence.update(
        {
            "backend": "real_cpu_fallback",
            "batch": _describe(batch),
            "loss": _describe(loss),
            "estimated_forward_activation_bytes": 0,
            "torch_export_attempted": False,
            "torch_export_succeeded": False,
            "data_dependent_shapes": _validate_data_dependencies(batch, manifest, scenario),
            "scope": "actual CPU execution on configured fixtures; CUDA metadata unverified",
        }
    )
    return evidence


def _abstract_fake_stage(
    manifest: dict[str, Any], scenario: dict[str, Any], device: str = "cpu",
    contracts_used: list[str] | None = None,
) -> dict[str, Any]:
    import torch

    from model_preflight.execution.operator_evidence import operator_evidence
    from model_preflight.execution.torch_compat import (
        create_fake_tensor_mode,
        fake_fixture_batch,
        fixture_value_guards,
    )

    mode = create_fake_tensor_mode()
    if mode is None:
        raise CandidateRaised(
            "abstract",
            NotImplementedError("FakeTensorMode is unavailable in this PyTorch version"),
            "",
        )
    context = _context(manifest, scenario, device)
    activation_bytes = 0
    captured_outputs: list[Any] = []
    cpu_initialization = manifest.get("execution", {}).get("cpu_model_initialization", False)
    cpu_fixture = manifest.get("execution", {}).get("cpu_fixture_initialization", False)
    value_guards = []
    if cpu_initialization:
        with torch.device("cpu"):
            adapter, model, _, _ = _construct(manifest, scenario, optimizer=False)
    if cpu_fixture:
        with torch.device("cpu"):
            if not cpu_initialization:
                adapter = _load(manifest)
            real_batch = _build_batch(adapter, manifest, scenario, "cpu")
            _validate_batch(real_batch, manifest)
            value_guards = fixture_value_guards(real_batch)
    contract_context: AbstractContextManager[list[str]] = (
        abstract_contracts(contracts_used) if device == "cuda" else nullcontext([])
    )
    with mode, contract_context as contracts, torch.device(device), ExitStack() as evidence_stack:
        evidence_stack.enter_context(
            torch.jit.optimized_execution(False)  # type: ignore[attr-defined]
        )
        if cpu_initialization:
            evidence_stack.enter_context(operator_evidence(
                (manifest.get("execution", {}).get("operator_evidence")
                 if device == "cuda" else None),
                manifest.get("_target_profile", {}), contracts,
            ))
            model = _candidate_call("initialization", model._apply,
                                    lambda tensor: mode.from_tensor(tensor).to(device))
        else:
            if not cpu_fixture:
                adapter = _load(manifest)
            evidence_stack.enter_context(operator_evidence(
                (manifest.get("execution", {}).get("operator_evidence")
                 if device == "cuda" else None),
                manifest.get("_target_profile", {}), contracts,
            ))
            model = _candidate_call("construction", adapter.build_model, context)
        _validate_model(model)
        batch = (_candidate_call("fixture", fake_fixture_batch, real_batch, mode, device)
                 if cpu_fixture else _build_batch(adapter, manifest, scenario, device))
        _validate_batch(batch, manifest)

        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            nonlocal activation_bytes
            activation_bytes += _tensor_bytes(output)

        handles = [
            module.register_forward_hook(hook)
            for module in model.modules()
            if module is not model and not any(module.children())
        ]
        active_forwards = 0

        def before_forward(_module: Any, _inputs: Any) -> None:
            nonlocal active_forwards
            active_forwards += 1

        def after_forward(_module: Any, _inputs: Any, output: Any) -> None:
            nonlocal active_forwards
            active_forwards -= 1
            captured_outputs.append(output)

        input_handle = model.register_forward_pre_hook(before_forward)
        output_handle = model.register_forward_hook(after_forward)
        loss = None
        deferred_operation = None
        autocast = (device == "cuda" and manifest.get("execution", {}).get("target_autocast", False)
                    and scenario.get("precision") in {"fp16", "bf16"})
        if autocast:
            from unittest.mock import patch

            dtype = torch.float16 if scenario["precision"] == "fp16" else torch.bfloat16
            # Hardware eligibility is checked against the declared target profile.
            # Constructing this metadata-only context must not query the CPU host's GPU.
            with patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                autocast_context = torch.autocast("cuda", dtype=dtype)
            evidence_stack.enter_context(autocast_context)
        try:
            loss = _candidate_call(
                "abstract",
                adapter.training_step,
                model,
                batch,
                context,
            )
        except CandidateRaised as raised:
            operation = _dynamic_shape_operation(raised)
            if (device != "cuda" or active_forwards or not captured_outputs
                    or operation is None or not any(
                        contract["operation"] == operation
                        and contract.get("metadata_path") == "model.forward"
                        for contract in manifest["execution"].get("data_dependent_shapes", [])
                    )):
                raise
            deferred_operation = operation
        finally:
            input_handle.remove()
            output_handle.remove()
            for handle in handles:
                handle.remove()
        if captured_outputs:
            _validate_output_contract(captured_outputs[-1], manifest)
        if deferred_operation is None and (
            not isinstance(loss, torch.Tensor) or loss.numel() != 1
        ):
            raise ConfirmedFailure(
                "LOS001",
                "FakeTensor execution did not produce a scalar loss tensor",
                {"loss": _describe(loss)},
            )
    evidence = {
        "backend": "fake_tensor",
        "logical_device": device,
        "model_initialization": "real_cpu" if cpu_initialization else "abstract",
        "fixture_initialization": "real_cpu" if cpu_fixture else "abstract",
        "precision": {
            "requested": scenario.get("precision", "fp32"),
            "autocast_enabled": autocast,
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
            "output_dtypes": sorted({str(t.dtype) for output in captured_outputs
                                     if (t := _output_tensor(output)) is not None}),
            "target_numerics": "NOT_RUN",
        },
        "operator_contracts": sorted(set(contracts)),
        "scope": "metadata only; numerical values and CUDA kernels untested",
        "batch": _describe(batch),
        "loss": _describe(loss),
        "estimated_forward_activation_bytes": activation_bytes,
        "torch_export_attempted": False,
        "torch_export_succeeded": False,
    }
    if any(contract.startswith("fixture-values:") for contract in contracts):
        evidence["fixture_value_guards"] = value_guards
        evidence["fixture_value_scope"] = (
            "configured CPU fixture integer values only; alternate values and branches untested"
        )
    if deferred_operation is not None:
        evidence.update({
            "metadata_path": "model.forward",
            "scope": "completed model forward metadata; training-step tail requires CPU validation",
            "requires_cpu_training": deferred_operation,
            "loss": {"status": "REQUIRES_CPU_TRAINING"},
            "data_dependent_shapes": _validate_data_dependencies(batch, manifest, scenario),
        })
    return evidence


def _abstract_stage(
    manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    contracts_used: list[str] = []
    try:
        return _abstract_fake_stage(manifest, scenario, "cuda", contracts_used)
    except NotImplementedError as unsupported:
        target_raised = CandidateRaised("abstract", unsupported, traceback.format_exc())
        raise AbstractFallback("meta", target_raised, {
            "target_branch_status": "UNKNOWN", "target_branch_reason": str(unsupported)[:1000],
        }) from unsupported
    except CandidateRaised as target_raised:
        # Never let a metadata import leak into a numerical CPU fallback.
        if contracts_used:
            raise
        if not (_unsupported_abstract(target_raised)
                or cuda_environment_unavailable(target_raised.original)):
            raise
        target_reason = f"{type(target_raised.original).__name__}: {target_raised.original}"
        operation = _dynamic_shape_operation(target_raised)
        if operation is not None and any(
            contract["operation"] == operation and not contract.get("metadata_path")
            for contract in manifest["execution"].get("data_dependent_shapes", [])
        ):
            raise AbstractFallback("real_cpu", target_raised, {
                "fallback_operation": operation, "target_branch_status": "UNKNOWN",
                "target_branch_reason": target_reason[:1000],
            }) from target_raised
        raise AbstractFallback("meta", target_raised, {
            "target_branch_status": "UNKNOWN", "target_branch_reason": target_reason[:1000],
        }) from target_raised


def _abstract_cpu_stage(
    manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    try:
        return _abstract_meta_stage(manifest, scenario)
    except CandidateRaised as meta_raised:
        if not _unsupported_abstract(meta_raised):
            raise
        raise AbstractFallback("fake_cpu", meta_raised, {
            "fallback_reason": (
                f"meta={type(meta_raised.original).__name__}: {meta_raised.original}"
            )[:1000],
        }) from meta_raised


def _abstract_fake_cpu_stage(
    manifest: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    try:
        return _abstract_fake_stage(manifest, scenario)
    except CandidateRaised as fake_raised:
        allow_fallback = manifest["execution"].get(
            "allow_real_cpu_abstract_fallback", False
        )
        operation = _dynamic_shape_operation(fake_raised)
        allow_fallback = allow_fallback or any(
            contract["operation"] == operation and not contract.get("metadata_path")
            for contract in manifest["execution"].get("data_dependent_shapes", [])
        )
        if not allow_fallback or not _unsupported_abstract(fake_raised):
            raise
        evidence: dict[str, Any] = {}
        if operation is not None:
            evidence["fallback_operation"] = operation
        evidence["fallback_reason"] = (
            f"fake={type(fake_raised.original).__name__}: {fake_raised.original}"
        )[:1000]
        raise AbstractFallback("real_cpu", fake_raised, evidence) from fake_raised


def _failure_diagnostic(
    stage: str,
    failure: ConfirmedFailure,
    scenario: dict[str, Any],
) -> Diagnostic:
    return Diagnostic(
        code=failure.code,
        severity=Severity.ERROR,
        stage=stage,
        classification=Classification.CONFIRMED,
        message=failure.message,
        scenario=scenario,
        evidence=failure.evidence,
        reproduction=f"model-preflight check preflight.yaml --only {stage}",
    )


def _missing_local_hub_path(exception: BaseException) -> bool:
    if not isinstance(exception, OSError):
        return False
    for frame, _ in traceback.walk_tb(exception.__traceback__):
        module = frame.f_globals.get("__name__")
        if module != "transformers.utils.hub":
            continue
        value = frame.f_locals.get("path_or_repo_id")
        if type(value) is not str or "\0" in value:
            continue
        path = Path(value)
        try:
            if path.is_absolute() and not path.exists():
                return True
        except OSError:
            continue
    return False


def _raised_diagnostic(
    stage: str,
    raised: CandidateRaised,
    scenario: dict[str, Any],
) -> Diagnostic:
    exception = raised.original
    message = str(exception)
    lowered = message.lower()
    code = "CHK001"
    classification = Classification.CONFIRMED
    severity = Severity.ERROR
    if isinstance(exception, ContractViolation):
        code = "SHP005"
    elif cuda_environment_unavailable(exception):
        code = "GPU004"
        classification = Classification.INCONCLUSIVE
        severity = Severity.WARNING
    elif isinstance(exception, ModuleNotFoundError):
        code = "SRC002"
    elif isinstance(exception, FileNotFoundError) or _missing_local_hub_path(exception):
        code = "FIX001"
        classification = Classification.INCONCLUSIVE
        severity = Severity.WARNING
    elif isinstance(exception, MemoryError) or (
        isinstance(exception, RuntimeError)
        and "defaultcpuallocator" in lowered
        and ("allocate memory" in lowered or "out of memory" in lowered)
    ) or (
        isinstance(exception, RuntimeError) and "can't start new thread" in lowered
    ) or (
        type(exception).__name__ == "PanicException"
        and "threadpoolbuilderror" in lowered and "resource temporarily unavailable" in lowered
    ):
        code = "CHK001"
        classification = Classification.INCONCLUSIVE
        severity = Severity.WARNING
    elif isinstance(exception, PermissionError) and "network access is disabled" in lowered:
        code = "NET001"
    elif raised.area == "fixture" and isinstance(exception, KeyError):
        code = "FIX001"
        classification = Classification.INCONCLUSIVE
        severity = Severity.WARNING
    elif (raised.area == "fixture" and isinstance(exception, TypeError)
          and stage != StageName.ABSTRACT_FORWARD.value
          and "got an unexpected keyword argument" in message):
        code = "RUN001"
    elif raised.area == "initialization" and isinstance(exception, NotImplementedError):
        classification = Classification.INCONCLUSIVE
        severity = Severity.WARNING
    elif stage == StageName.ABSTRACT_FORWARD.value:
        patterns = [
            (
                (
                    "mat1 and mat2",
                    "matmul",
                    "shapes cannot be multiplied",
                    "same reduction dim",
                ),
                "SHP002",
            ),
            (("size of tensor", "must match", "broadcast"), "SHP003"),
            (("shape", "invalid for input", "view size"), "SHP004"),
            (("target", "expected long", "scalar type long"), "DAT002"),
            (("target size", "batch_size", "cross_entropy"), "LOS001"),
            (("channel", "channels"), "DAT001"),
        ]
        matched = next(
            (item_code for terms, item_code in patterns if any(term in lowered for term in terms)),
            None,
        )
        if matched is not None:
            code = matched
        else:
            code = "CHK001"
            classification = Classification.INCONCLUSIVE
            severity = Severity.WARNING
    elif raised.area == "import":
        code = "SRC002"
    elif raised.area == "construction":
        code = "CON001"
    elif raised.area == "optimizer":
        code = "OPT001"
    elif raised.area == "fixture":
        code = "FIX001"
        classification = Classification.INCONCLUSIVE
        severity = Severity.WARNING
    elif raised.area in {"training", "backward", "optimizer_step", "initialization"}:
        if any(term in lowered for term in ("target", "cross_entropy", "binary_cross_entropy")):
            code = "LOS001"
        elif any(term in lowered for term in ("mat1 and mat2", "matmul")):
            code = "SHP002"
        elif any(term in lowered for term in ("size of tensor", "must match")):
            code = "SHP003"
        else:
            code = "AUT002"
    elif raised.area == "validation":
        code = "VAL001"
    elif raised.area == "cpu_algorithm":
        code = "RUN001"
    return Diagnostic(
        code=code,
        severity=severity,
        stage=stage,
        classification=classification,
        message=f"{raised.area} raised {type(exception).__name__}: {message}",
        scenario=scenario,
        exception_type=type(exception).__name__,
        stack_trace=compact_stacktrace(raised.trace),
        reproduction=f"model-preflight check preflight.yaml --only {stage}",
    )


def _run(request: dict[str, Any]) -> WorkerResponse:
    if request.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("unsupported protocol version")
    stage = str(request["stage"])
    manifest = dict(request["manifest"])
    scenario = dict(request.get("scenario", {}))
    if stage == "startup":
        from model_preflight.execution.resource_limits import apply_resource_limits
        from model_preflight.execution.startup_pipeline import run_startup

        apply_resource_limits(**request["_startup_limits"])
        return run_startup(manifest, scenario)
    handlers: dict[str, Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]] = {
        StageName.CONSTRUCTION.value: _construct_stage,
        StageName.DATA_CONTRACT.value: _data_stage,
        StageName.CPU_TRAINING.value: _cpu_training_stage,
        StageName.VALIDATION.value: _validation_stage,
        StageName.ABSTRACT_FORWARD.value: _abstract_stage,
    }
    if stage not in handlers:
        raise ValueError(f"unknown worker stage: {stage}")
    backend = request.get("_abstract_backend")
    if backend is not None:
        if stage != StageName.ABSTRACT_FORWARD.value:
            raise ValueError("abstract backend requires the abstract_forward stage")
        backend_handlers = {
            "meta": _abstract_cpu_stage,
            "fake_cpu": _abstract_fake_cpu_stage,
            "real_cpu": _abstract_real_cpu_stage,
        }
        if backend not in backend_handlers:
            raise ValueError(f"unknown abstract backend: {backend}")
        if backend == "real_cpu" and not (
            manifest["execution"].get("allow_real_cpu_abstract_fallback", False)
            or any(contract["operation"] == request.get("_fallback_operation")
                   and not contract.get("metadata_path")
                   for contract in manifest["execution"].get("data_dependent_shapes", []))
        ):
            raise ValueError("real CPU abstract fallback is not authorized")
        handlers[stage] = backend_handlers[backend]
    try:
        if manifest["candidate"].get("kind", "pytorch") == "cpu":
            if stage == StageName.ABSTRACT_FORWARD.value:
                return WorkerResponse(
                    status=StageStatus.SKIPPED.value,
                    diagnostics=[],
                    evidence={"reason": "not applicable to a CPU algorithm"},
                )
            evidence = _cpu_algorithm_stage(manifest, scenario, stage)
        else:
            evidence = handlers[stage](manifest, scenario)
        precision_risks = [c for c in evidence.get("precision", {}).get("cast_checks", [])
                           if c["status"] == "RISK"]
        diagnostics = []
        if precision_risks:
            diagnostics.append(Diagnostic(
                code="NUM004", severity=Severity.WARNING, stage=stage,
                classification=Classification.RISK,
                message="CPU values overflow or underflow when cast to requested precision",
                scenario=scenario, evidence={"cast_checks": precision_risks,
                                             "target_numerics": "NOT_RUN"},
            ).to_dict())
        return WorkerResponse(status=StageStatus.PASS.value,
                              diagnostics=diagnostics, evidence=evidence)
    except AbstractFallback as fallback:
        diagnostic = _raised_diagnostic(stage, fallback.raised, scenario)
        return WorkerResponse(
            status=StageStatus.INCONCLUSIVE.value,
            diagnostics=[diagnostic.to_dict()],
            evidence={**fallback.evidence, "_abstract_fallback": fallback.backend},
        )
    except ConfirmedFailure as failure:
        diagnostic = _failure_diagnostic(stage, failure, scenario)
        return WorkerResponse(
            status=StageStatus.FAIL.value,
            diagnostics=[diagnostic.to_dict()],
            evidence={},
        )
    except CandidateRaised as raised:
        diagnostic = _raised_diagnostic(stage, raised, scenario)
        status = (
            StageStatus.INCONCLUSIVE
            if diagnostic.classification is Classification.INCONCLUSIVE
            else StageStatus.FAIL
        )
        return WorkerResponse(
            status=status.value,
            diagnostics=[diagnostic.to_dict()],
            evidence={},
        )


def _capture_protocol() -> tuple[int, Any, Any]:
    protocol_fd = os.dup(1)
    # These files intentionally outlive this helper and are closed at process exit.
    output = tempfile.TemporaryFile(mode="w+", encoding="utf-8")  # noqa: SIM115
    errors = tempfile.TemporaryFile(mode="w+", encoding="utf-8")  # noqa: SIM115
    os.dup2(output.fileno(), 1)
    os.dup2(errors.fileno(), 2)
    sys.stdout = os.fdopen(1, "w", encoding="utf-8", closefd=False)
    sys.stderr = os.fdopen(2, "w", encoding="utf-8", closefd=False)
    return protocol_fd, output, errors


def _captured(stream: Any, limit: int) -> str:
    stream.flush()
    stream.seek(0)
    value = str(stream.read(limit))
    if stream.read(1):
        value += "\n[output truncated]"
    return value


def main() -> None:
    request = json.loads(sys.stdin.read())
    protocol_fd, output, errors = _capture_protocol()
    maximum_output = int(
        request.get("manifest", {})
        .get("execution", {})
        .get("maximum_output_bytes", 1_000_000)
    )
    if os.environ.get("MODEL_PREFLIGHT_DISABLE_NETWORK") == "1":
        ipc_root = None
        if request.get("stage") == "startup":
            from model_preflight.execution.startup_pipeline import StartupFailure, _isolation

            try:
                isolation = _isolation()
            except StartupFailure:
                pass  # run_startup reports the failed isolation check.
            else:
                # Capture the private root before candidate code can change TMPDIR.
                ipc_root = Path(tempfile.gettempdir()).resolve()
                if isolation["backend"] == "process_sandbox":
                    ipc_root = Path(isolation["private_root"]).resolve()
                    sys.addaudithook(partial(_private_writes, root=ipc_root))
        sys.addaudithook(partial(_block_network, ipc_root=ipc_root))
    try:
        response = _run(request)
    except BaseException as exc:
        diagnostic = Diagnostic(
            code="CHK003",
            severity=Severity.ERROR,
            stage=str(request.get("stage", "worker")),
            classification=Classification.CHECKER_ERROR,
            message=f"internal worker failure: {type(exc).__name__}: {exc}",
            exception_type=type(exc).__name__,
            stack_trace=compact_stacktrace(traceback.format_exc()),
        )
        response = WorkerResponse(
            status=StageStatus.INTERNAL_ERROR.value,
            diagnostics=[diagnostic.to_dict()],
            evidence={},
        )
    response = WorkerResponse(
        status=response.status,
        diagnostics=response.diagnostics,
        evidence=response.evidence,
        captured_stdout=_captured(output, maximum_output // 2),
        captured_stderr=_captured(errors, maximum_output // 2),
    )
    payload = json.dumps(response.to_dict(), sort_keys=True).encode("utf-8")
    os.write(protocol_fd, payload)
    os.close(protocol_fd)


if __name__ == "__main__":
    main()
