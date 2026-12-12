"""Exact, versioned GPU observations used only as guarded metadata contracts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import platform
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch


def evidence_key(value: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor_metadata(value: Any) -> dict[str, Any]:
    import torch

    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise NotImplementedError("GPU evidence currently requires strided tensor inputs/outputs")
    return {"shape": list(value.shape), "stride": list(value.stride()),
            "dtype": str(value.dtype), "device": value.device.type,
            "requires_grad": value.requires_grad, "layout": str(value.layout),
            "storage_offset": value.storage_offset(),
            "conjugate": value.is_conj(), "negative": value.is_neg()}


def profile_key(operation: str, implementation_paths: list[Path], environment: dict[str, Any],
                args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    import torch

    namespace, name = operation.split("::")
    if namespace in {"aten", "prim", "prims"}:
        raise NotImplementedError("GPU evidence cannot replace built-in PyTorch operators")
    function = getattr(getattr(torch.ops, namespace), name).default
    from torch._library.custom_ops import _maybe_get_opdef

    definition = _maybe_get_opdef(operation)
    if definition is None or "cuda" not in definition._backend_fns:
        raise NotImplementedError(
            "GPU evidence requires an inspectable CUDA custom-op implementation")
    backend = inspect.unwrap(definition._backend_fns["cuda"])
    implementation = inspect.getclosurevars(backend).nonlocals.get("fn")
    if "cuda" in definition._disabled_kernel:
        implementation = definition._init_fn
    filename = inspect.getsourcefile(implementation) if inspect.isfunction(implementation) else None
    if (filename is None
            or Path(filename).resolve() not in {p.resolve() for p in implementation_paths}):
        raise NotImplementedError(
            "GPU evidence implementation files do not bind the loaded CUDA kernel")
    visited: set[int] = set()

    def configuration(value: Any, depth: int = 0) -> Any:
        if depth > 8:
            raise NotImplementedError("GPU evidence configuration exceeds inspection budget")
        if value is None or type(value) in {bool, int, float, str}:
            return value
        if isinstance(value, (torch.dtype, torch.device)):
            return {"type": type(value).__name__, "value": str(value)}
        if isinstance(value, ModuleType):
            package = value.__name__.split('.')[0]
            if package not in {"torch", "triton", "math"}:
                raise NotImplementedError("GPU evidence cannot bind external module state")
            version = (platform.python_version() if package == "math"
                       else importlib.metadata.version(package))
            return {"module": value.__name__, "version": version}
        if (type(value).__module__.startswith("triton.")
                and inspect.isfunction(getattr(value, "fn", None))):
            return {"triton_version": importlib.metadata.version("triton"),
                    "function": configuration(value.fn, depth + 1)}
        if inspect.isfunction(value):
            source = inspect.getsourcefile(value)
            if (source is None
                    or Path(source).resolve() not in {p.resolve() for p in implementation_paths}):
                raise NotImplementedError(
                    "GPU evidence requires every referenced implementation file")
            identity = {"function": value.__qualname__, "file": Path(source).name}
            if id(value) in visited:
                return identity
            visited.add(id(value))
            closure = inspect.getclosurevars(value)
            if value.__defaults__ is not None:
                identity["defaults"] = configuration(value.__defaults__, depth + 1)
            if value.__kwdefaults__ is not None:
                identity["keyword_defaults"] = configuration(value.__kwdefaults__, depth + 1)
            return {**identity, "bindings": {
                key: configuration(item, depth + 1)
                for key, item in {**closure.globals, **closure.nonlocals}.items()
            }}
        if isinstance(value, (tuple, list)) and len(value) <= 32:
            return [configuration(item, depth + 1) for item in value]
        if isinstance(value, dict) and len(value) <= 32 and all(type(key) is str for key in value):
            return {key: configuration(item, depth + 1) for key, item in value.items()}
        raise NotImplementedError("GPU evidence cannot bind mutable or opaque kernel state")

    implementation_configuration = configuration(implementation)
    schema = function._schema
    if (len(schema.returns) != 1 or str(schema.returns[0].type) != "Tensor"
            or any(item.alias_info is not None for item in [*schema.arguments, *schema.returns])):
        raise NotImplementedError(
            "GPU evidence requires one non-aliasing output and no input mutation")

    def describe(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return {"tensor": tensor_metadata(value)}
        if value is None or type(value) in {bool, int, float, str}:
            return value
        if isinstance(value, (list, tuple)) and len(value) <= 32:
            return [describe(item) for item in value]
        raise NotImplementedError("unsupported GPU evidence argument")

    return {"schema_version": 1, "operation": operation, "schema": str(schema),
            "implementations": [{"name": p.name,
                                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                                for p in implementation_paths],
            "environment": environment, "args": [describe(value) for value in args],
            "python": platform.python_version(), "configuration": implementation_configuration,
            "kwargs": {key: describe(value) for key, value in kwargs.items()}}


def record_profile(database: Path, key: dict[str, Any], observation: dict[str, Any]) -> None:
    """Store both positive and negative calibration receipts without promoting rules."""
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS operator_profiles "
                           "(id INTEGER PRIMARY KEY, key TEXT NOT NULL, "
                           "signature TEXT NOT NULL, observation TEXT NOT NULL)")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS operator_profile_key ON operator_profiles(key)")
        connection.execute(
            "INSERT INTO operator_profiles(key, signature, observation) VALUES (?, ?, ?)",
            (evidence_key(key), json.dumps(key, sort_keys=True),
             json.dumps(observation, sort_keys=True)))


def lookup_profile(database: Path, key: dict[str, Any]) -> dict[str, Any] | None:
    try:
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            rows = connection.execute(
                "SELECT signature, observation FROM operator_profiles WHERE key=?",
                (evidence_key(key),)).fetchall()
        if not rows or any(json.loads(row[0]) != key for row in rows):
            return None
        observations: list[dict[str, Any]] = [json.loads(row[1]) for row in rows]
        if any(not isinstance(item, dict) for item in observations):
            return None
        if any(item.get("status") != "PASS" or item.get("output") != observations[0].get("output")
               for item in observations):
            return None
        return observations[-1]
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def evidence_files(contract_path: Path) -> list[Path]:
    contract = json.loads(contract_path.read_text())
    return [contract_path, (contract_path.parent / contract["database"]).resolve(),
            *((contract_path.parent / name).resolve() for entry in contract["operators"]
              for name in entry["implementation_paths"])]


@contextmanager
def operator_evidence(contract_path: str | None, target_profile: dict[str, Any],
                      used: list[str]) -> Iterator[None]:
    if contract_path is None:
        yield
        return
    import torch
    from torch._library.custom_ops import _maybe_get_opdef
    from torch._subclasses.fake_tensor import FakeTensor

    path = Path(contract_path)
    patches = ExitStack()
    try:
        contract = json.loads(path.read_text())
        environment = contract["target_environment"]
        if (contract.get("schema_version") != 1 or environment.get("torch") != torch.__version__
                or environment.get("cuda_build") != torch.version.cuda
                or not environment.get("driver")
                or environment.get("compute_capability")
                    != target_profile.get("compute_capability")):
            raise NotImplementedError(
                "GPU evidence does not match the declared target/software environment")
        database = (path.parent / contract["database"]).resolve()
        for entry in contract["operators"]:
            operation = entry["operation"]
            paths = [(path.parent / name).resolve() for name in entry["implementation_paths"]]
            if not paths:
                raise NotImplementedError("GPU evidence requires implementation files")
            namespace, _ = operation.split("::")
            if namespace in {"aten", "prim", "prims"}:
                raise NotImplementedError("GPU evidence cannot replace built-in operators")
            definition = _maybe_get_opdef(operation)
            if definition is None:
                continue  # An unrelated archived operator does not constrain this candidate.
            if definition._abstract_fn is not None:
                continue

            def fake(*args: Any, _operation: str = operation,
                     _paths: list[Path] = paths, **kwargs: Any) -> Any:
                tensors = [value for value in args if isinstance(value, torch.Tensor)]
                if not tensors or not all(isinstance(t, FakeTensor) for t in tensors):
                    raise NotImplementedError("GPU evidence may only supply fake tensor metadata")
                key = profile_key(_operation, _paths, environment, args, kwargs)
                observation = lookup_profile(database, key)
                if (not observation or observation.get("status") != "PASS"
                        or observation.get("scope") != "metadata"
                        or observation.get("value_independent") is not True
                        or observation.get("schema_checked") is not True
                        or observation.get("fake_checked") is not True
                        or observation.get("negative_controls", 0) < 1):
                    raise NotImplementedError(
                        f"no validated GPU metadata evidence for {_operation}")
                output = observation.get("output")
                if (not isinstance(output, dict) or not isinstance(output.get("dtype"), str)
                        or not isinstance(output.get("shape"), list)
                        or not isinstance(output.get("stride"), list)
                        or len(output["shape"]) != len(output["stride"])
                        or any(type(n) is not int or n < 0
                               for n in [*output["shape"], *output["stride"]])):
                    raise NotImplementedError("invalid GPU output metadata")
                dtype = getattr(torch, output["dtype"].removeprefix("torch."), None)
                if (not isinstance(dtype, torch.dtype)
                        or output.get("device") != "cuda" or output.get("layout") != "torch.strided"
                        or output.get("storage_offset") != 0
                        or output.get("conjugate") or output.get("negative")):
                    raise NotImplementedError("GPU metadata profile requires a strided CUDA output")
                used.append(f"gpu_evidence:{_operation}:{evidence_key(key)}")
                return torch.empty_strided(output["shape"], output["stride"], dtype=dtype,
                                           device=tensors[0].device)

            patches.enter_context(patch.object(definition, "_abstract_fn", fake))
        yield
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error,
            importlib.metadata.PackageNotFoundError) as error:
        raise NotImplementedError(f"invalid or unavailable GPU evidence: {error}") from error
    finally:
        patches.close()
