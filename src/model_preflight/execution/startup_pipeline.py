"""Shared submission preparation and bounded, real CPU startup execution."""

from __future__ import annotations

import dis
import errno
import fcntl
import hashlib
import importlib
import inspect
import json
import os
import random
import resource as posix_resource
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from types import FunctionType
from typing import Any, Literal
from unittest.mock import patch

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity
from model_preflight.execution.file_resource import TorchFileLimitObserver
from model_preflight.execution.operator_contracts import cuda_environment_unavailable
from model_preflight.execution.pinned_workflow import _pandas_binding
from model_preflight.execution.worker_protocol import WorkerResponse
from model_preflight.execution.workflow import (
    WorkflowObserver,
    inspect_workflow_sources,
    workflow_evidence,
)
from model_preflight.reporting.stacktrace import compact_stacktrace

COMMON_CHECKS = ["data_provenance", "dataset", "transform", "collate", "model"]
VALIDATION_CHECKS = ["validation_data_provenance", "validation_dataset", "validation_transform",
                     "validation_collate", "validation_predict", "validation_metric"]


@dataclass
class StartupFailure(Exception):
    code: str
    message: str
    category: str = "software"
    status: str = "FAIL"


@dataclass
class PipelineRaised(Exception):
    area: str
    original: BaseException


def _invoke(area: str, function: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return function(*args, **kwargs)
    except BaseException as exc:
        raise PipelineRaised(area, exc) from exc


@dataclass
class PipelineState:
    submission: dict[str, Any]
    functions: dict[str, Any]
    dataset: Any = None
    samples: list[Any] = field(default_factory=list)
    batch: Any = None
    model: Any = None
    optimizer: Any = None
    evidence: dict[str, Any] = field(default_factory=dict)
    cached_csv_reads: Callable[[], tuple[str, ...]] | None = None


def required_checks(kind: str, pipeline: dict[str, Any] | None = None) -> list[str]:
    if kind == "triton":
        return ["imports", "inputs", "data_provenance", "entrypoint", "reference_comparison",
                "backward"]
    checks = COMMON_CHECKS + (["fit", "predict"] if kind == "cpu" else
                              ["forward", "loss", "backward", "optimizer_step"])
    if any(name.startswith("validation_") for name in pipeline or {}):
        checks += VALIDATION_CHECKS
    else:
        checks += ["validation_data_provenance", "validation_predict"]
        if kind != "cpu":
            checks += ["validation_loss"]
    return checks


def pipeline_context(
    submission: dict[str, Any], *, cpu_startup: bool, reduced_workload: bool = True,
) -> dict[str, Any]:
    settings = submission["settings"]
    bounded = settings["parameters"].get("bounded_startup", {}) if cpu_startup else {}
    paths = dict(submission["paths"])
    return {
        "submission": submission, "settings": settings, "parameters": settings["parameters"],
        "resources": {item["name"]: item["path"] for item in submission["resources"]},
        "paths": paths, "seed": settings["seed"], "mode": "train",
        "device": "cpu" if cpu_startup else settings["device"],
        "batch_size": (int(bounded.get("training_records", 1)) if reduced_workload else
                       settings["cpu_batch_size"]) if cpu_startup else settings["train_batch_size"],
        "accumulation_steps": 1 if cpu_startup else settings.get("train_accumulation_steps", 1),
        "precision": ("fp32" if cpu_startup and submission.get("kind") != "triton"
                      else settings["precision"]),
        "bounded_startup": cpu_startup,
        "reduced_workload": reduced_workload,
    }


def _functions(
    submission: dict[str, Any], operator_mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sys.path.insert(0, submission["code_root"])
    expected = {str(Path(item["path"]).resolve()): item["sha256"].removeprefix("sha256:")
                for item in submission["code_files"]}
    functions, identities = {}, {}
    references = {**submission["pipeline"], "entrypoint": submission["entrypoint"]}
    references.update({"operator:" + name: declaration[
        "implementation" if declaration.get("backend") == "triton" else operator_mode]
                       for name, declaration in submission.get("operators", {}).items()})
    for name, declaration in submission.get("operators", {}).items():
        if declaration.get("backend") == "triton":
            references["reference:" + name] = declaration["cpu_reference"]
            references.update({"kernel:" + ref: ref for ref in declaration["triton"]["kernels"]})
    for role, reference in references.items():
        module, name = reference.split(":", 1)
        value: Any = _invoke("import", importlib.import_module, module)
        try:
            for part in name.split("."):
                value = getattr(value, part)
        except AttributeError as exc:
            raise StartupFailure("SUB004", f"missing shared callable: {reference}",
                                 "contract") from exc
        source_function = value
        if role.startswith("kernel:"):
            seen: set[int] = set()
            while not inspect.isfunction(source_function) and hasattr(source_function, "fn"):
                if id(source_function) in seen:
                    break
                seen.add(id(source_function))
                source_function = source_function.fn
        filename = (inspect.getsourcefile(source_function)
                    if inspect.isfunction(source_function) else None)
        if filename is None:
            raise StartupFailure("SUB004", f"{role} must reference a declared Python function",
                                 "contract")
        if role == "entrypoint":
            if inspect.iscoroutinefunction(value) or inspect.isgeneratorfunction(value):
                raise StartupFailure("SUB004", "entrypoint must execute synchronously", "contract")
            signature_function = FunctionType(value.__code__, value.__globals__,
                                              argdefs=value.__defaults__, closure=value.__closure__)
            signature_function.__kwdefaults__ = value.__kwdefaults__
            try:
                inspect.signature(signature_function).bind(None, None)
            except TypeError as exc:
                raise StartupFailure("SUB004", "entrypoint must accept (state, context)",
                                     "contract") from exc
        path = str(Path(filename).resolve())
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if (path != submission["callable_files"].get(reference)
                or expected.get(path) != digest):
            raise StartupFailure("SUB004", f"{role} resolved outside its hash-pinned source",
                                 "contract")
        functions[role] = value
        identities[role] = {"reference": reference, "path": path, "sha256": digest,
                            "line": source_function.__code__.co_firstlineno}
    return functions, identities


@contextmanager
def _source_imports(submission: dict[str, Any]) -> Iterator[None]:
    root = Path(submission["code_root"])
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if isinstance(filename, str):
            path = Path(filename).resolve()
            if root in path.parents and path.is_file():
                raise StartupFailure("SUB004", f"shared pipeline requires a fresh import: {path}",
                                     "contract")
    old_prefix, old_write = sys.pycache_prefix, sys.dont_write_bytecode
    with tempfile.TemporaryDirectory(dir=submission["paths"]["scratch_dir"]) as cache:
        try:
            # Disabling writes alone still accepts stale timestamp-valid .pyc.
            # A fresh lookup prefix forces declared source through compilation.
            sys.pycache_prefix, sys.dont_write_bytecode = cache, True
            yield
        finally:
            sys.pycache_prefix, sys.dont_write_bytecode = old_prefix, old_write


def _save_progress(evidence: dict[str, Any]) -> None:
    path = evidence.get("_progress_path")
    if path:
        file_limit = posix_resource.getrlimit(posix_resource.RLIMIT_FSIZE)[0]
        limit = min(262144, file_limit) if file_limit != posix_resource.RLIM_INFINITY else 262144
        excerpt = max(16, min(2048, limit // 16))

        def encode(value: Any) -> bytes | None:
            result = bytearray()
            for part in json.JSONEncoder(default=str, separators=(",", ":")).iterencode(value):
                chunk = part.encode("utf-8")
                if len(result) + len(chunk) > limit:
                    return None
                result.extend(chunk)
            return bytes(result)

        def sample(value: Any, depth: int = 0) -> Any:
            if isinstance(value, str):
                return value[:excerpt]
            if depth >= 5 and isinstance(value, (dict, list, tuple)):
                return {"omitted_items": len(value)}
            if isinstance(value, dict):
                return {key: sample(item, depth + 1)
                        for key, item in islice(value.items(), 16)}
            if isinstance(value, (list, tuple)):
                return [sample(item, depth + 1) for item in value[:8]]
            return value

        payload = {key: value for key, value in evidence.items() if not key.startswith("_")}
        payload["current_operation"] = evidence.get("active_check")
        encoded = encode(payload)
        if encoded is None:
            keys = ("scope", "contract_sha256", "pipeline_complete", "required_checks",
                    "completed_checks", "current_operation", "category", "cuda_initialized")
            compact = {key: payload[key] for key in keys if key in payload}
            compact["progress_snapshot"] = {"truncated": True, "maximum_bytes": limit,
                                             "omitted_fields": []}
            compact["source_trace_complete"] = False
            if "failure" in payload:
                compact["failure"] = {
                    key: sample(payload["failure"][key])
                    for key in ("code", "classification", "message")
                    if key in payload["failure"]}
            for key in ("progress_error", "sample", "validation", "batch",
                        "resolved_feature_shapes", "resource_error", "data_reads"):
                if key in payload:
                    compact[key] = sample(payload[key])
                    if encode(compact) is None:
                        del compact[key]
                        compact["progress_snapshot"]["omitted_fields"].append(key)
            compact["progress_snapshot"]["omitted_fields"] += [
                key for key in payload if key not in compact
                and key not in compact["progress_snapshot"]["omitted_fields"]]
            compact["progress_snapshot"]["data_reads_count"] = len(payload.get("data_reads", []))
            encoded = encode(compact)
            if encoded is None or "failure" in payload and "failure" not in compact:
                compact = {key: payload[key] for key in (
                    "scope", "contract_sha256", "pipeline_complete", "current_operation")
                    if key in payload}
                compact["progress_snapshot"] = {
                    "truncated": True, "maximum_bytes": limit,
                    "required_checks_count": len(payload.get("required_checks", [])),
                    "completed_checks_count": len(payload.get("completed_checks", []))}
                if "failure" in payload:
                    compact["failure"] = {
                        key: str(payload["failure"][key])[:min(256, excerpt)]
                        for key in ("code", "classification", "message")
                        if key in payload["failure"]}
                encoded = encode(compact)
        temporary = Path(path).with_suffix(".tmp")
        try:
            if encoded is None:
                raise OSError(errno.EFBIG, "progress metadata exceeds the available file limit")
            temporary.write_bytes(encoded)
            os.replace(temporary, path)
        except OSError as exc:
            evidence["progress_error"] = {"errno": exc.errno, "message": str(exc),
                                           "maximum_bytes": limit}


def _operation(state: PipelineState, role: str, function: Any, *args: Any) -> Any:
    state.evidence["active_check"] = role
    _save_progress(state.evidence)
    started = time.monotonic()
    declared = {item["path"]: item["sha256"] for item in state.submission["code_files"]}
    lines: dict[str, set[int]] = {}
    previous = sys.gettrace()

    def trace(frame: Any, event: Literal["call", "line", "return", "exception", "opcode"],
              arg: Any) -> Any:
        filename = frame.f_code.co_filename
        observer = previous(frame, event, arg) if previous is not None else None

        def local(frame: Any, event: Literal["call", "line", "return", "exception", "opcode"],
                  arg: Any) -> Any:
            nonlocal observer
            if observer is not None:
                observer = observer(frame, event, arg)
            if filename in declared:
                if event == "line":
                    lines.setdefault(filename, set()).add(frame.f_lineno)
                frame.f_trace_lines = True
            return local if filename in declared or observer is not None else None

        if filename in declared:
            frame.f_trace_lines = True
        return local if filename in declared or observer is not None else None

    try:
        sys.settrace(trace)
        value = _invoke(role, function, *args)
    finally:
        state.evidence["source_trace_complete"] = (
            state.evidence.get("source_trace_complete", True) and sys.gettrace() is trace)
        sys.settrace(previous)
        state.evidence.setdefault("stage_durations_seconds", {}).setdefault(role, 0.0)
        state.evidence["stage_durations_seconds"][role] += time.monotonic() - started
    for filename, executed in lines.items():
        all_lines = state.evidence.setdefault("source_execution", {}).setdefault(filename, [])
        state.evidence["source_execution"][filename] = sorted(set(all_lines) | executed)
        state.evidence.setdefault("observed_operations", []).append({
            "role": role, "status": "PASS", "callable": {
                "file": filename, "first_line": min(executed), "last_line": max(executed),
                "sha256": declared[filename]}, "executed_lines": {filename: sorted(executed)}})
    return value


def _call(state: PipelineState, role: str, *args: Any) -> Any:
    value = _operation(state, role, state.functions[role], *args)
    state.evidence["completed_checks"].append(role)
    _save_progress(state.evidence)
    return value


@contextmanager
def _observe_dataset_reads(
    state: PipelineState, resources: list[Path], roles: set[str], reads: set[tuple[str, str]],
) -> Iterator[None]:
    """Retain parent reads and bounded first-read receipts from forked children."""
    if not resources:
        yield
        return
    owner = os.getpid()
    active = True
    recorded: set[str] = set()
    file_limit = posix_resource.getrlimit(posix_resource.RLIMIT_FSIZE)[0]
    limit = min(65536, file_limit) if file_limit != posix_resource.RLIM_INFINITY else 65536
    with tempfile.TemporaryFile(dir=state.submission["paths"]["scratch_dir"]) as journal:
        descriptor = journal.fileno()
        os.write(descriptor, b"0\n")

        def observe(event: str, args: tuple[Any, ...]) -> None:
            if active and event == "os.fork" and state.evidence.get("active_check") in roles:
                state.evidence["source_trace_complete"] = False
                state.evidence["source_trace_limitation"] = "child source lines were not collected"
            if (not active or event != "open" or not args
                    or not isinstance(args[0], (str, bytes))
                    or state.evidence.get("active_check") not in roles):
                return
            flags = args[2] if len(args) > 2 else 0
            if isinstance(flags, int) and flags & os.O_ACCMODE == os.O_WRONLY:
                return
            path = Path(os.fsdecode(args[0])).resolve()
            for resource in resources:
                if path != resource and resource not in path.parents:
                    continue
                if os.getpid() == owner:
                    reads.add((str(resource), str(path)))
                elif str(resource) not in recorded:
                    receipt = json.dumps({"resource": str(resource), "path": str(path),
                                          "pid": os.getpid()}).encode("utf-8") + b"\n"
                    fcntl.lockf(descriptor, fcntl.LOCK_EX)
                    try:
                        size = os.lseek(descriptor, 0, os.SEEK_END)
                        if size + len(receipt) <= limit:
                            os.write(descriptor, receipt)
                        else:
                            os.pwrite(descriptor, b"1", 0)
                    finally:
                        fcntl.lockf(descriptor, fcntl.LOCK_UN)
                    recorded.add(str(resource))

        sys.addaudithook(observe)
        try:
            yield
        finally:
            active = False
            child_reads: list[dict[str, Any]] = []
            journal_error = None
            try:
                fcntl.lockf(descriptor, fcntl.LOCK_EX)
                try:
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    content = os.read(descriptor, limit)
                    size = os.fstat(descriptor).st_size
                finally:
                    fcntl.lockf(descriptor, fcntl.LOCK_UN)
                rows = content.splitlines()
                if (len(content) != size or not content.endswith(b"\n")
                        or rows[:1] not in ([b"0"], [b"1"])):
                    raise ValueError("incomplete child read journal")
                for row in rows[1:]:
                    item = json.loads(row)
                    if (not isinstance(item, dict) or set(item) != {"resource", "path", "pid"}
                            or type(item["pid"]) is not int or item["pid"] <= 0
                            or item["pid"] == owner
                            or not isinstance(item["resource"], str)
                            or not isinstance(item["path"], str)
                            or Path(item["resource"]) not in resources
                            or not (item["path"] == item["resource"]
                                    or Path(item["resource"]) in Path(item["path"]).parents)):
                        raise ValueError("invalid child read receipt")
                    child_reads.append(item)
                complete = rows[:1] == [b"0"]
            except (OSError, ValueError, TypeError) as exc:
                complete = False
                journal_error = str(exc)
            if child_reads or not complete:
                observation = state.evidence.setdefault("child_read_observation", {
                    "transport": "inherited_private_audit_journal",
                    "scope": "first_observed_read_per_resource_per_child",
                    "maximum_journal_bytes": limit, "complete": True, "reads": []})
                observation["complete"] &= complete
                observation["reads"].extend(child_reads)
                if journal_error is not None:
                    observation["error"] = journal_error
                state.evidence["source_trace_complete"] = False
                state.evidence["source_trace_limitation"] = "child source lines were not collected"
                for item in child_reads:
                    reads.add((item["resource"], item["path"]))


def _loaded_code(submission: dict[str, Any]) -> list[dict[str, str]]:
    root = Path(submission["code_root"])
    declared = {item["path"]: item["sha256"] for item in submission["code_files"]}
    result = []
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str):
            continue
        path = Path(filename).resolve()
        if root not in path.parents or not path.is_file():
            continue
        if str(path) not in declared:
            raise StartupFailure("SUB004", f"imported helper is absent from code_files: {path}",
                                 "contract")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != declared[str(path)]:
            raise StartupFailure("SUB004", f"imported helper source changed: {path}", "contract")
        result.append({"path": str(path), "sha256": digest})
    return result


def _batch_metadata(
    batch: Any, submission: dict[str, Any], count: int, device: str,
) -> dict[str, Any]:
    if (any("tensor_layout" in spec for spec in submission["inputs"]["features"].values())
            and (type(batch) not in {dict, OrderedDict}
                 or type(batch) is OrderedDict and dict.__len__(vars(batch))
                 or type(batch.get("features")) not in {dict, OrderedDict}
                 or type(batch["features"]) is OrderedDict
                 and dict.__len__(vars(batch["features"])))):
        raise StartupFailure("SUB005", "declared tensor layout requires ordinary batch mappings",
                             "contract")
    if (not isinstance(batch, dict) or not isinstance(batch.get("features"), dict)
            or "target" not in batch):
        raise StartupFailure("DAT001", "collate must return features mapping and target")
    expected = submission["inputs"]
    if set(batch["features"]) != set(expected["features"]):
        raise StartupFailure("DAT001", "collated feature names differ from declared inputs")
    result: dict[str, Any] = {}
    target_for_convention = batch["target"]
    values = [(name, batch["features"][name], spec)
              for name, spec in expected["features"].items()]
    if expected["target"] is None:
        if batch["target"] is not None:
            raise StartupFailure("DAT002", "an unlabeled contract requires target=None")
    else:
        values.append(("target", batch["target"], expected["target"]))
    for name, value, contract in values:
        if "tensor_layout" in contract:
            import torch

            if (contract["tensor_layout"] != "strided"
                    or type(value) not in {torch.Tensor, torch.nn.Parameter}
                    or value.layout != torch.strided or value.is_nested
                    or torch.is_inference(value)):
                raise StartupFailure(
                    "SUB005", f"{name} tensor layout differs from the declared ordinary strided "
                    "Tensor or Parameter contract", "contract")
        shape = list(getattr(value, "shape", []))
        tabular = submission["kind"] == "cpu" and any(
            cls.__module__.startswith("pandas.") for cls in type(value).__mro__)
        if tabular:
            try:
                binding = _pandas_binding(value, count)
            except (ValueError, TypeError, AttributeError, ImportError) as exc:
                raise StartupFailure("RUN002", "unsupported native tabular batch: " + str(exc),
                                     "coverage", "INCONCLUSIVE") from exc
            dtype, kind = binding.dtype, None
            if name != "target" and contract["dtype"] == "dataframe":
                if binding.container != "DataFrame":
                    raise StartupFailure(
                        "DAT002", "dataframe dtype requires an exact native DataFrame")
                dtype = "dataframe"
            if name == "target":
                target_for_convention = value.to_numpy(copy=False)
        else:
            dtype = str(getattr(value, "dtype", "")).removeprefix("torch.")
            kind = getattr(getattr(value, "dtype", None), "kind", None)
            if dtype == "dataframe":
                raise StartupFailure("DAT002", "dataframe dtype requires an exact native DataFrame")
        if kind in {"U", "S"} or kind == "O" and all(
            isinstance(item, str) for item in value.flat
        ):
            dtype = "string"
        declared = [count if axis == "batch" else axis for axis in contract["shape"]]
        if len(shape) != len(declared) or any(
            (wanted is not None and actual != wanted) or (wanted is None and actual < 1)
            for actual, wanted in zip(shape, declared, strict=True)
        ):
            raise StartupFailure("DAT001", f"{name} shape {shape} differs from {declared}")
        if dtype != contract["dtype"]:
            raise StartupFailure("DAT002", f"{name} dtype {dtype} differs from {contract['dtype']}")
        if device == "cpu" and hasattr(value, "device") and str(value.device) != "cpu":
            raise StartupFailure("SUB005", f"{name} is not on the CPU", "software")
        result[name] = {"shape": shape, "dtype": dtype}
        if "tensor_layout" in contract:
            result[name]["tensor_layout"] = "strided"
        if tabular and dtype == "dataframe":
            result[name]["native_dataframe_binding"] = {
                "metadata": json.loads(binding.metadata), "sha256": binding.sha256,
                "native_dtype": binding.dtype, "container": binding.container,
                "buffer": asdict(binding.buffer) if binding.buffer is not None else None}
    target_contract = expected["target"]
    if target_contract is not None and target_contract["convention"] != "none":
        import torch

        try:
            target = torch.as_tensor(target_for_convention)
        except (TypeError, ValueError) as exc:
            raise StartupFailure("DAT002", "label convention requires numerical targets") from exc
        convention = target_contract["convention"]
        if convention == "class_index":
            if target.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                raise StartupFailure("DAT002", "class targets require an integer dtype")
        elif convention == "one_hot" and (
                target.ndim < 2 or target.shape[-1] != target_contract["num_classes"]):
            raise StartupFailure("DAT002", "one_hot targets do not match the declared classes")
    return result


def prepare_pipeline(
    submission: dict[str, Any], context: dict[str, Any], evidence: dict[str, Any] | None = None,
    *, operator_mode: str = "implementation", operator_stack: ExitStack | None = None,
) -> PipelineState:
    """The common preparation called by preflight and the actual training launcher."""
    if evidence is None:
        evidence = {}
    evidence.update({"completed_checks": [], "data_reads": [],
                     "required_checks": required_checks(submission["kind"], submission["pipeline"]),
                     "source_trace_complete": True,
                     "source_execution": {item["path"]: [] for item in submission["code_files"]}})
    state = PipelineState(submission, {}, evidence=evidence)
    state.cached_csv_reads = context.get("_bounded_cached_csv_reads")
    if operator_mode == "cpu_reference" and any(
        item.get("backend") == "triton" for item in submission.get("operators", {}).values()
    ):
        from model_preflight.execution.triton_runtime import _prepare_builtin_helpers

        _prepare_builtin_helpers()
    functions, identities = _operation(state, "imports", _functions, submission, operator_mode)
    state.functions = functions
    evidence.update({"callables": identities, "validation": {"status": "NOT_RUN"}})
    evidence["completed_checks"].append("imports")
    if submission.get("operators"):
        from model_preflight.execution.submission_operators import build_operators

        if operator_mode == "cpu_reference":
            from model_preflight.execution.triton_runtime import triton_operator_context

            if operator_stack is not None:
                operator_stack.enter_context(triton_operator_context(
                    submission["operators"], functions, evidence))
        context["operators"] = build_operators(submission["operators"], functions, evidence,
                                               mode=operator_mode)
    else:
        context["operators"] = {}
    random.seed(context["seed"])
    import torch

    torch.manual_seed(context["seed"])
    reads: set[tuple[str, str]] = set()
    resources = [Path(item["path"]).resolve() for item in submission["resources"]
                 if item["kind"] == "dataset" and item.get("required", True)
                 and item.get("startup_read", True)]
    if submission["kind"] == "triton":
        with _observe_dataset_reads(state, resources, {"inputs"}, reads):
            state.batch = _call(state, "inputs", context)
        if (not isinstance(state.batch, Mapping)
                or set(state.batch) != set(submission["operators"])
                or any(not isinstance(args, tuple) for args in state.batch.values())):
            raise StartupFailure("SUB004", "inputs must map each operator name to a tensor tuple",
                                 "contract")
        state.evidence["data_reads"] = [{"resource": resource, "path": path}
                                        for resource, path in sorted(reads)]
        source = submission["inputs"]["source"]
        if source == "files" and (not resources or not all(
            any(read[0] == str(resource) for read in reads) for resource in resources
        ) or not state.evidence.get("child_read_observation", {}).get("complete", True)):
            raise StartupFailure("DAT003", "required kernel fixture reads were not observed",
                                 "coverage", "INCONCLUSIVE")
        state.evidence["data_source"] = source
        state.evidence["completed_checks"].append("data_provenance")
        state.evidence["loaded_local_code"] = _loaded_code(submission)
        return state
    with _observe_dataset_reads(state, resources, {"dataset", "transform", "collate"}, reads):
        state.dataset = _call(state, "dataset", context)
        if any(not callable(getattr(type(state.dataset), name, None))
               for name in ("__len__", "__getitem__")):
            raise StartupFailure(
                "RUN002", "CPU startup currently requires a sized, indexable dataset with "
                "__len__ and integer __getitem__; iterable-only datasets are unsupported",
                "coverage", "INCONCLUSIVE",
            )
        state.evidence["dataset_length"] = _invoke("dataset", len, state.dataset)
        if context.get("bounded_startup") and context.get("sample_evidence", {}).get("reads"):
            context["batch_size"] = (state.evidence["dataset_length"]
                                     if submission["kind"] == "cpu" else
                                     min(context["batch_size"], state.evidence["dataset_length"]))
        count = context["batch_size"]
        if state.evidence["dataset_length"] < count:
            raise StartupFailure("DAT001", "dataset has fewer rows than the declared startup batch")
        state.evidence["sample_indices"] = list(range(count))
        state.evidence["active_check"] = "transform"
        state.samples = _operation(state, "transform", lambda: [
            functions["transform"](_dataset_item(state.dataset, index), context)
            for index in range(count)
        ])
        state.evidence["completed_checks"].append("transform")
        state.batch = _call(state, "collate", state.samples, context)
        state.evidence["batch"] = _batch_metadata(state.batch, submission, count, context["device"])
        resolved_shapes = {
            name: list(state.batch["features"][name].shape)
            for name, feature in submission["inputs"]["features"].items()
            if None in feature["shape"]
        }
        if resolved_shapes:
            state.evidence["resolved_feature_shapes"] = resolved_shapes
    state.evidence["data_reads"] = [{"resource": resource, "path": path}
                                    for resource, path in sorted(reads)]
    source = submission["inputs"]["source"]
    if source == "files" and (not resources or not all(
        any(read[0] == str(resource) for read in reads) for resource in resources
    ) or not state.evidence.get("child_read_observation", {}).get("complete", True)):
        raise StartupFailure(
            "DAT003", "required dataset reads were not observed during shared preparation; "
            "synthetic bypasses and unobserved native readers cannot establish coverage",
            "coverage", "INCONCLUSIVE",
        )
    state.evidence["data_source"] = source
    state.evidence["completed_checks"].append("data_provenance")
    state.evidence.setdefault("sample", {})["training_records"] = count
    from model_preflight.execution.startup_reductions import model_dimensions

    with model_dimensions(state, context):
        state.model = _call(state, "model", context)
    if submission["kind"] == "pytorch":
        state.optimizer = _call(state, "optimizer", state.model, context)
    state.evidence["loaded_local_code"] = _loaded_code(submission)
    return state


def _execute_validation(state: PipelineState, context: dict[str, Any], *,
                        target_probe: Any = None) -> None:
    import torch

    if "validation_dataset" not in state.functions:
        validation_context = {**context, "mode": "validation"}
        evidence = state.evidence["validation"]
        evidence.update({"status": "RUNNING", "scope": "reused_real_startup_batch",
                         "batch_size": context["batch_size"],
                         "data_provenance_source": "shared_prepared_training_batch",
                         "data_reads": state.evidence["data_reads"],
                         "sample_indices": state.evidence["sample_indices"],
                         "heldout_separation": "NOT_ESTABLISHED"})
        state.evidence["completed_checks"].append("validation_data_provenance")
        neural = state.submission["kind"] == "pytorch"
        modes = [(module, module.training) for module in state.model.modules()] if neural else []
        state.functions["validation_predict"] = state.functions["forward" if neural else "predict"]
        try:
            if neural:
                state.model.eval()
            with torch.no_grad():
                prediction = _call(state, "validation_predict", state.model, state.batch,
                                   validation_context)
                if neural:
                    state.functions["validation_loss"] = state.functions["loss"]
                    loss = _call(state, "validation_loss", prediction, state.batch,
                                 validation_context)
                    if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
                        raise StartupFailure("LOS001", "validation loss must be a scalar tensor")
                else:
                    values = torch.as_tensor(prediction)
                    if values.ndim == 0 or values.shape[0] != context["batch_size"]:
                        raise StartupFailure("OUT001", "validation predict must return one row "
                                             "per sample")
        finally:
            for module, training in modes:
                module.train(training)
        state.evidence.setdefault("sample", {})["validation_records"] = context["batch_size"]
        evidence["status"] = "PASS"
        return
    settings = state.submission["settings"]
    count = (target_probe.validation_batch_size if target_probe is not None else
             int(settings["parameters"].get("bounded_startup", {}).get("validation_records", 1))
             if context.get("bounded_startup") and context.get("reduced_workload", True) else
             settings.get("cpu_validation_batch_size", settings["cpu_batch_size"]))
    context = {**context, "mode": "validation", "batch_size": count}
    evidence = state.evidence["validation"]
    evidence.update({"status": "RUNNING", "scope": "declared_validation_batch",
                     "batch_size": count, "heldout_separation": "NOT_ESTABLISHED",
                     "callable_selection": {
                         role: role if role in state.functions else role.removeprefix("validation_")
                         for role in ("validation_transform", "validation_collate")}})
    resources = [Path(item["path"]).resolve() for item in state.submission["resources"]
                 if item["kind"] == "dataset" and item.get("required", True)]
    reads: set[tuple[str, str]] = set()
    cached_reads = state.cached_csv_reads
    cache_bound = context.get("_bounded_cached_csv_reads") is cached_reads
    cache_start = len(cached_reads()) if callable(cached_reads) and cache_bound else None
    try:
        with _observe_dataset_reads(state, resources, {
                "validation_dataset", "validation_transform", "validation_collate"}, reads):
            dataset = _call(state, "validation_dataset", context)
            if any(not callable(getattr(type(dataset), name, None))
                   for name in ("__len__", "__getitem__")):
                raise StartupFailure(
                    "RUN002", "CPU validation currently requires a sized, indexable dataset with "
                    "__len__ and integer __getitem__; iterable-only datasets are unsupported",
                    "coverage", "INCONCLUSIVE",
                )
            evidence["dataset_length"] = _invoke("validation_dataset", len, dataset)
            if context.get("bounded_startup") and context.get("sample_evidence", {}).get("reads"):
                count = (evidence["dataset_length"] if state.submission["kind"] == "cpu" else
                         min(count, evidence["dataset_length"]))
                context["batch_size"] = evidence["batch_size"] = count
            if evidence["dataset_length"] < count:
                raise StartupFailure("DAT001",
                                     "validation dataset has fewer rows than its CPU batch")
            evidence["sample_indices"] = list(range(count))
            state.evidence["active_check"] = "validation_transform"
            transform = state.functions[evidence["callable_selection"]["validation_transform"]]
            samples = _operation(state, "validation_transform", lambda: [
                transform(_dataset_item(dataset, index), context) for index in range(count)
            ])
            state.evidence["completed_checks"].append("validation_transform")
            state.evidence["active_check"] = "validation_collate"
            batch = _operation(state, "validation_collate",
                            state.functions[evidence["callable_selection"]["validation_collate"]],
                            samples, context)
            evidence["batch"] = _batch_metadata(batch, state.submission, count, context["device"])
            for name, feature in state.submission["inputs"]["features"].items():
                for axis, declared in enumerate(feature["shape"]):
                    if (declared is None and batch["features"][name].shape[axis]
                            != state.evidence["resolved_feature_shapes"][name][axis]):
                        raise StartupFailure(
                            "DAT001", f"validation {name} dimension {axis} differs from "
                            "the observed training feature dimension")
            state.evidence["completed_checks"].append("validation_collate")
    finally:
        evidence["data_reads"] = [{"resource": resource, "path": path}
                                   for resource, path in sorted(reads)]
    source = state.submission["inputs"]["source"]
    evidence["data_source"] = source
    training_paths = {item["path"] for item in state.evidence["data_reads"]}
    cache_bound = context.get("_bounded_cached_csv_reads") is cached_reads
    cached_paths = (training_paths & set(cached_reads()[cache_start:])
                    if cache_start is not None and callable(cached_reads) and cache_bound
                    else set())
    reused = bool(context.get("sample_evidence") and state.evidence.get("data_reads")
                  and any(key.startswith("_prepared_") for key in context))
    if source == "files" and (not reads and not reused and not cached_paths
                              or not state.evidence.get("child_read_observation", {}).get(
                                  "complete", True)):
        raise StartupFailure(
            "DAT003", "dataset reads were not observed during validation preparation; "
            "synthetic bypasses and unobserved native readers cannot establish coverage",
            "coverage", "INCONCLUSIVE",
        )
    if cached_paths:
        evidence["data_provenance_source"] = "observed_csv_cache"
        evidence["cached_csv_read_lineage"] = [
            item for item in state.evidence["data_reads"] if item["path"] in cached_paths]
        evidence["data_reads"] += evidence["cached_csv_read_lineage"]
    elif not reads and reused:
        evidence["data_provenance_source"] = "shared_sampled_preparation"
        evidence["data_reads"] = list(state.evidence["data_reads"])
    state.evidence.setdefault("sample", {})["validation_records"] = count
    evidence["read_paths_overlap_training"] = sorted(
        training_paths & ({path for _, path in reads} | cached_paths))
    state.evidence["completed_checks"].append("validation_data_provenance")
    if target_probe is not None:
        target_probe.observe_batch("validation", state, dataset, batch, context)
    modes = ([(module, module.training) for module in state.model.modules()]
             if state.submission["kind"] == "pytorch" else [])
    try:
        if modes:
            evidence["model_training_before"] = state.model.training
            _invoke("validation_predict", state.model.eval)
        with torch.no_grad():
            prediction = _call(state, "validation_predict", state.model, batch, context)
            try:
                values = torch.as_tensor(prediction)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise StartupFailure(
                    "OUT001", "validation_predict must return numerical values") from exc
            if values.ndim == 0 or values.shape[0] != count:
                raise StartupFailure("OUT001", "validation_predict must return one row per sample")
            if values.device.type != "cpu":
                raise StartupFailure("SUB005", "validation predictions are not on the CPU")
            evidence["prediction_shape"] = list(values.shape)
            metric = _call(state, "validation_metric", prediction, batch, context)
            metrics = metric if isinstance(metric, Mapping) else {"value": metric}
            if not metrics or any(not isinstance(name, str) for name in metrics):
                raise StartupFailure("VAL001", "validation_metric requires a nonempty scalar map")
            checked = {}
            for name, value in metrics.items():
                try:
                    scalar = (torch.as_tensor(value, dtype=torch.float64)
                              if isinstance(value, float) else torch.as_tensor(value))
                    if scalar.ndim != 0 or scalar.device.type != "cpu" or scalar.is_complex():
                        raise ValueError("not a real scalar")
                    checked[name] = float(scalar)
                except (TypeError, ValueError, RuntimeError) as exc:
                    raise StartupFailure(
                        "VAL001", "validation_metric must return a scalar or a "
                        "nonempty mapping of real scalars") from exc
            evidence["metric"] = checked if isinstance(metric, Mapping) else checked["value"]
    finally:
        for module, training in modes:
            _invoke("validation_predict", module.train, training)
        if modes:
            evidence["model_training_after"] = state.model.training
    evidence["status"] = "PASS"


def _next_training_batch(state: PipelineState, context: dict[str, Any], start: int) -> None:
    count = context["batch_size"]
    if state.evidence["dataset_length"] < start + count:
        raise StartupFailure(
            "DAT001", "dataset has fewer rows than the declared accumulation update")
    resources = [Path(item["path"]).resolve() for item in state.submission["resources"]
                 if item["kind"] == "dataset" and item.get("required", True)]
    reads = {(item["resource"], item["path"]) for item in state.evidence["data_reads"]}
    active = True

    def observe(event: str, args: tuple[Any, ...]) -> None:
        if (not active or event != "open" or not args or not isinstance(args[0], (str, bytes))
                or state.evidence.get("active_check") not in {"transform", "collate"}):
            return
        flags = args[2] if len(args) > 2 else 0
        if isinstance(flags, int) and flags & os.O_ACCMODE == os.O_WRONLY:
            return
        path = Path(os.fsdecode(args[0])).resolve()
        for resource in resources:
            if path == resource or resource in path.parents:
                reads.add((str(resource), str(path)))

    sys.addaudithook(observe)
    try:
        indices = list(range(start, start + count))
        state.evidence["sample_indices"].extend(indices)
        state.evidence["active_check"] = "transform"
        state.samples = _invoke("transform", lambda: [
            state.functions["transform"](_dataset_item(state.dataset, index), context)
            for index in indices
        ])
        state.evidence["completed_checks"].append("transform")
        state.batch = _call(state, "collate", state.samples, context)
        state.evidence["batch"] = _batch_metadata(
            state.batch, state.submission, count, context["device"])
    finally:
        active = False
        state.evidence["data_reads"] = [{"resource": resource, "path": path}
                                        for resource, path in sorted(reads)]


def execute_startup(state: PipelineState, context: dict[str, Any], *,
                    target_probe: Any = None) -> dict[str, Any]:
    """Execute one CPU optimizer update, or actual estimator fit and prediction."""
    import torch
    from torch.utils._pytree import tree_leaves

    state.evidence["required_checks"] = required_checks(state.submission["kind"],
                                                       state.submission["pipeline"])
    if state.submission["kind"] == "triton":
        from model_preflight.execution.submission_operators import finish_operator_checks
        from model_preflight.execution.triton_runtime import validate_triton_entrypoint_outputs

        outputs = _call(state, "entrypoint", state, context)
        if (not isinstance(outputs, Mapping)
                or set(outputs) != set(state.submission["operators"])
                or any(not isinstance(value, torch.Tensor) for value in outputs.values())):
            raise StartupFailure("SUB004", "kernel entrypoint must return each operator output",
                                 "contract")
        validate_triton_entrypoint_outputs(outputs)
        differentiable = [outputs[name].sum() for name, declaration in
                          state.submission["operators"].items() if declaration["gradient_inputs"]]
        if differentiable:
            _operation(state, "backward", torch.autograd.backward, differentiable)
        state.evidence["completed_checks"].append("backward")
        finish_operator_checks(state.submission["operators"], state.evidence)
        state.evidence["completed_checks"].append("reference_comparison")
        state.evidence["loaded_local_code"] = _loaded_code(state.submission)
        state.evidence["pipeline_complete"] = True
        state.evidence["pipeline_complete_scope"] = "declared bounded CPU kernel checks only"
        state.evidence.pop("active_check", None)
        return state.evidence
    if target_probe is not None:
        target_probe.observe_batch("training", state, state.dataset, state.batch, context)
    if state.submission["kind"] == "cpu":
        _call(state, "fit", state.model, state.batch, context)
        prediction = _call(state, "predict", state.model, state.batch, context)
        try:
            values = torch.as_tensor(prediction)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise StartupFailure("OUT001", "predict must return numerical values") from exc
        if values.ndim == 0 or values.shape[0] != context["batch_size"]:
            raise StartupFailure("OUT001", "predict must return one row per sample")
        state.evidence["prediction_shape"] = list(values.shape)
        state.evidence["prediction_scope"] = "training_batch"
    else:
        model, optimizer = state.model, state.optimizer
        if not isinstance(model, torch.nn.Module):
            raise StartupFailure("CON001", "model function did not construct torch.nn.Module")
        tensors = [*model.parameters(), *model.buffers()]
        if any(value.device.type != "cpu" for value in tensors):
            raise StartupFailure("CON001", "startup model parameters/buffers must be CPU tensors")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise StartupFailure("OPT001", "optimizer function did not construct an optimizer")
        parameters = list(model.parameters())
        state.evidence["observed_dtypes"] = {
            "model_parameters": sorted({str(value.dtype) for value in parameters}),
            "model_buffers": sorted({str(value.dtype) for value in model.buffers()}),
        }
        owned = {id(value) for value in parameters}
        optimizer_parameters = [value for group in optimizer.param_groups
                                for value in group["params"]]
        if not optimizer_parameters or any(
            id(value) not in owned for value in optimizer_parameters
        ):
            raise StartupFailure("OPT002", "optimizer parameters must belong to the declared model")
        _invoke("forward", model.train)
        _invoke("optimizer", optimizer.zero_grad, set_to_none=True)
        steps = context.get("accumulation_steps", 1)
        losses = []
        if steps > 1:
            state.evidence["gradient_accumulation"] = {
                "steps": steps, "completed_microbatches": 0, "optimizer_steps": 0,
                "loss_scaling": "mean_of_microbatch_losses",
            }
        for index in range(steps):
            if index:
                _next_training_batch(state, context, index * context["batch_size"])
            forwarded: list[bool] = []
            hook = model.register_forward_hook(lambda *_args, seen=forwarded: seen.append(True))
            try:
                prediction = _call(state, "forward", model, state.batch, context)
            finally:
                hook.remove()
            if not forwarded:
                raise StartupFailure(
                    "SUB004", "forward did not execute the declared model", "contract")
            state.evidence["prediction"] = {
                "type": type(prediction).__name__,
                "shape": list(prediction.shape) if isinstance(prediction, torch.Tensor) else None,
            }
            state.evidence["observed_dtypes"]["prediction_tensor_leaves"] = [
                str(value.dtype) for value in tree_leaves(prediction)
                if isinstance(value, torch.Tensor)
            ]
            loss = _call(state, "loss", prediction, state.batch, context)
            if isinstance(loss, torch.Tensor):
                state.evidence["observed_dtypes"]["loss"] = str(loss.dtype)
            if (not isinstance(loss, torch.Tensor) or loss.device.type != "cpu"
                    or loss.numel() != 1 or not loss.requires_grad):
                raise StartupFailure("LOS001", "loss must be a differentiable scalar CPU tensor")
            state.evidence["active_check"] = "backward"
            backward_loss = loss / steps if steps > 1 else loss
            received_gradients: list[bool] = []
            gradient_hooks = [
                value.register_hook(  # type: ignore[no-untyped-call]
                    lambda _gradient, seen=received_gradients: seen.append(True))
                for value in parameters if steps > 1 and value.requires_grad
                and not torch.nn.parameter.is_lazy(value)
            ]
            try:
                _operation(state, "backward", backward_loss.backward)
            finally:
                for gradient_hook in gradient_hooks:
                    gradient_hook.remove()
            state.evidence["completed_checks"].append("backward")
            gradients = [value.grad for value in parameters
                         if value.requires_grad and value.grad is not None]
            losses.append(float(loss.detach()))
            if steps > 1:
                state.evidence["gradient_accumulation"]["completed_microbatches"] += 1
                state.evidence["gradient_accumulation"]["microbatch_losses"] = list(losses)
        state.evidence["active_check"] = "optimizer_step"
        _operation(state, "optimizer_step", optimizer.step)
        state.evidence["completed_checks"].append("optimizer_step")
        initialized = [value for value in parameters if not torch.nn.parameter.is_lazy(value)]
        if len(initialized) != len(parameters):
            state.evidence["uninitialized_parameters"] = [
                name for name, value in model.named_parameters()
                if torch.nn.parameter.is_lazy(value)
            ]
            state.evidence["parameter_count_scope"] = "initialized_parameters_only"
        if steps > 1:
            state.evidence["gradient_accumulation"]["optimizer_steps"] = 1
        state.evidence.update({"loss": sum(losses) / len(losses),
                               "parameter_count": sum(value.numel() for value in initialized),
                               "parameters_with_gradients": len(gradients)})
    if target_probe is None:
        _execute_validation(state, context)
    else:
        _execute_validation(state, context, target_probe=target_probe)
    model_type = type(state.model)
    state.evidence["model_type"] = f"{model_type.__module__}.{model_type.__qualname__}"
    state.evidence["loaded_local_code"] = _loaded_code(state.submission)
    if state.submission.get("operators"):
        from model_preflight.execution.submission_operators import finish_operator_checks

        finish_operator_checks(state.submission["operators"], state.evidence)
    state.evidence["pipeline_complete"] = True
    state.evidence["pipeline_complete_scope"] = "declared bounded CPU checks only"
    state.evidence.pop("active_check", None)
    return state.evidence


def _resolved(manifest: dict[str, Any]) -> tuple[dict[str, Any], str]:
    from model_preflight.manifest.submission import validate_submission

    validation = validate_submission(manifest)
    if validation.status != "PASS":
        issue = validation.issues[0]
        raise StartupFailure(issue.code, issue.message, validation.category or "contract",
                             "INTERNAL_ERROR" if validation.status == "INFRA_ERROR" else "FAIL")
    assert validation.resolved is not None and validation.contract_sha256 is not None
    return validation.resolved, validation.contract_sha256


def _isolation() -> dict[str, Any]:
    if os.environ.get("MODEL_PREFLIGHT_CPU_ISOLATED") != "1":
        raise StartupFailure("INFRA001", "CPU startup requires OS device isolation", "infra",
                             "INTERNAL_ERROR")
    backend = os.environ.get("MODEL_PREFLIGHT_ISOLATION_BACKEND", "bubblewrap")
    if backend == "process_sandbox":
        try:
            host_pid = int(os.environ.get("MODEL_PREFLIGHT_HOST_PID", "0"))
        except ValueError as exc:
            raise StartupFailure("INFRA001", "CPU startup process isolation was not established",
                                 "infra", "INTERNAL_ERROR") from exc
        private_root = os.environ.get("MODEL_PREFLIGHT_PRIVATE_ROOT", "").strip()
        if (
            os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("MODEL_PREFLIGHT_DISABLE_NETWORK") != "1"
            or host_pid <= 0
            or os.getpid() == host_pid
            or not private_root
            or not Path(private_root).is_dir()
        ):
            raise StartupFailure("INFRA001", "CPU startup process isolation was not established",
                                 "infra", "INTERNAL_ERROR")
        return {
            "backend": "process_sandbox",
            "user_namespace_requested": False,
            "host_pid": host_pid,
            "worker_pid": os.getpid(),
            "private_root": private_root,
            "gpu_devices": [],
            "network": "isolated",
            "network_hook": "audit_hook",
            "inputs": "read_only",
            "writes": "private",
        }
    try:
        host = json.loads(os.environ.get("MODEL_PREFLIGHT_HOST_NAMESPACES", "{}"))
        current = {name: os.readlink(f"/proc/self/ns/{name}")
                   for name in ("mnt", "pid", "net", "user")}
    except (OSError, ValueError) as exc:
        raise StartupFailure("INFRA001", f"cannot verify CPU isolation: {exc}", "infra",
                             "INTERNAL_ERROR") from exc
    devices = [str(path) for pattern in ("nvidia*", "dxg", "dri")
               for path in Path("/dev").glob(pattern)]
    if devices or any(current[name] == host.get(name) for name in current) or not host:
        raise StartupFailure("INFRA001", "CPU startup device isolation was not established",
                             "infra", "INTERNAL_ERROR")
    return {"backend": "bubblewrap", "namespaces": current, "gpu_devices": devices,
            "network": "isolated", "inputs": "read_only", "writes": "private"}



def _candidate_not_implemented(error: BaseException, submission: dict[str, Any]) -> bool:
    trace = error.__traceback__
    if not isinstance(error, NotImplementedError) or trace is None:
        return False
    while trace.tb_next is not None:
        trace = trace.tb_next
    filename = Path(trace.tb_frame.f_code.co_filename).resolve()
    if filename not in {Path(item["path"]).resolve() for item in submission["code_files"]}:
        return False
    return any(instruction.offset == trace.tb_lasti and instruction.opname == "RAISE_VARARGS"
               and instruction.arg in (1, 2)
               for instruction in dis.get_instructions(trace.tb_frame.f_code))


def _dataset_item(dataset: Any, index: int) -> Any:
    if hasattr(dataset, "iloc"):
        return dataset.iloc[index]
    return dataset[index]


def _is_offline_hub_cache_miss(exc: BaseException) -> bool:
    """Return True when offline preflight prevented fetching an uncached remote HF/timm asset."""
    name = type(exc).__name__
    if name in {"LocalEntryNotFoundError", "OfflineModeIsEnabled"}:
        return True
    if not isinstance(exc, OSError):
        return False
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "cannot find the requested files in the cached path",
            "does not appear to have a file named",
            "local_files_only",
            "offline mode is enabled",
            "couldn't connect to 'https://huggingface.co'",
            "failed to establish a new connection",
        )
    )


def _file_resource_failure(error: BaseException) -> dict[str, Any] | None:
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if (isinstance(current, OSError) and current.errno is not None
                and current.errno in {errno.EFBIG, errno.ENOSPC, errno.EDQUOT}):
            return {"errno": current.errno, "errno_name": errno.errorcode[current.errno],
                    "exception_type": type(current).__name__,
                    "outer_exception_type": type(error).__name__,
                    "observed_rlimit_fsize_bytes": list(
                        posix_resource.getrlimit(posix_resource.RLIMIT_FSIZE)),
                    "scope": "file-size or storage resource failure; "
                             "candidate correctness unresolved"}
        for cause in (current.__cause__, current.__context__):
            if cause is not None:
                pending.append(cause)
    return None


def _process_creation_resource_failure(error: BaseException) -> dict[str, Any] | None:
    """Recognize native process creation failures at verified stdlib call sites."""
    if (not isinstance(error, OSError) or error.errno is None
            or error.errno not in {errno.EAGAIN, errno.ENOMEM}):
        return None
    trace = error.__traceback__
    if trace is None:
        return None
    while trace.tb_next is not None:
        trace = trace.tb_next
    from multiprocessing import popen_fork, util

    for function, module, callee in (
        (getattr(popen_fork.Popen, "_launch", None), popen_fork, "fork"),
        (util.spawnv_passfds, util, "fork_exec"),
    ):
        code = trace.tb_frame.f_code
        module_path = getattr(module, "__file__", None)
        if (code is not getattr(function, "__code__", None) or not isinstance(module_path, str)
                or Path(code.co_filename).resolve() != Path(module_path).resolve()):
            continue
        instructions = [item for item in dis.get_instructions(code)
                        if item.offset <= trace.tb_lasti]
        calls = {"CALL", "CALL_FUNCTION", "CALL_METHOD", "CALL_FUNCTION_EX"}
        if not instructions or instructions[-1].opname not in calls:
            continue
        # Nested argument calls leave values above the native callable. Stop at
        # the call that consumes it, so later cleanup calls cannot qualify.
        for index, instruction in enumerate(instructions[:-1]):
            if (instruction.opname not in {"LOAD_ATTR", "LOAD_METHOD"}
                    or instruction.argval != callee):
                continue
            depth = 0
            for argument in instructions[index + 1:]:
                if argument.opcode in dis.hasjabs or argument.opcode in dis.hasjrel:
                    break
                depth += dis.stack_effect(argument.opcode, argument.arg)
                if argument.opname not in calls or depth > 0:
                    continue
                if argument is not instructions[-1]:
                    break
                return {
                    "errno": error.errno, "errno_name": errno.errorcode[error.errno],
                    "exception_type": type(error).__name__,
                    "operation": "os.fork" if callee == "fork" else "_posixsubprocess.fork_exec",
                    "source_file": code.co_filename, "source_line": trace.tb_lineno,
                    "observed_rlimit_nproc": list(
                        posix_resource.getrlimit(posix_resource.RLIMIT_NPROC)),
                    "observed_rlimit_as_bytes": list(
                        posix_resource.getrlimit(posix_resource.RLIMIT_AS)),
                    "scope": "native multiprocessing process creation resource failure; "
                             "candidate correctness and exhausted resource unresolved",
                }
    return None


@contextmanager
def _observe_io(last_io: dict[str, Any]) -> Iterator[None]:
    """Remember the precise open call; never replace candidate IO or its exceptions."""
    active = True

    def observe(event: str, args: tuple[Any, ...]) -> None:
        if not active or event != "open" or not args or not isinstance(args[0], (str, bytes)):
            return
        frame = sys._getframe(1)
        last_io.clear()
        try:
            path = str(Path(os.fsdecode(args[0])).resolve())
        except (OSError, ValueError, RuntimeError):
            return
        last_io.update({"path": path, "flags": args[2] if len(args) > 2 else None,
                        "frame": frame, "instruction": frame.f_lasti})

    sys.addaudithook(observe)
    try:
        yield
    finally:
        active = False


def _missing_output_write(
    error: BaseException, submission: dict[str, Any], last_io: dict[str, Any],
) -> dict[str, Any] | None:
    """Confirm only an observed native failed write into declared private output paths."""
    if (not isinstance(error, FileNotFoundError) or error.errno != errno.ENOENT
            or not isinstance(error.filename, (str, bytes))):
        return None
    flags = last_io.get("flags")
    if not isinstance(flags, int) or flags & os.O_ACCMODE not in {os.O_WRONLY, os.O_RDWR}:
        return None
    path = Path(os.fsdecode(error.filename)).resolve()
    if str(path) != last_io.get("path"):
        return None
    roots = [Path(submission["paths"][name]).resolve()
             for name in ("output_dir", "scratch_dir") if name in submission.get("paths", {})]
    if not any(root in path.parents for root in roots):
        return None
    trace = error.__traceback__
    if trace is None:
        return None
    while trace.tb_next is not None:
        trace = trace.tb_next
    if trace.tb_frame is not last_io.get("frame"):
        return None
    instructions = list(dis.get_instructions(trace.tb_frame.f_code))
    # CPython may report an inline-cache offset following CALL in the traceback.
    actual = [item for item in instructions if item.offset <= trace.tb_lasti]
    observed = [item for item in instructions if item.offset <= last_io["instruction"]]
    if (not actual or not observed or actual[-1].offset != observed[-1].offset
            or actual[-1].opname not in {
                "CALL", "CALL_FUNCTION", "CALL_METHOD", "CALL_FUNCTION_EX"}):
        return None
    return {"operation": "write", "path": str(path), "flags": flags,
            "source_file": trace.tb_frame.f_code.co_filename, "source_line": trace.tb_lineno,
            "scope": "matching open audit event and native exception at a private output write"}


def _startup_gpu_risks(
    submission: dict[str, Any], evidence: dict[str, Any],
) -> list[dict[str, Any]]:
    risks = []
    settings = submission["settings"]
    if submission["kind"] in {"pytorch", "triton"} and str(settings["device"]).startswith("cuda"):
        risks.append({"kind": "target_gpu_execution", "requires_gpu_execution": True,
                      "id": "target_gpu_execution", "behavior": "native target-device execution",
                      "reason": "CPU isolation prevents target-GPU execution",
                      "evidence": {"declared_device": settings["device"],
                                   "cuda_execution": "NOT_RUN"}})
        if settings["precision"] != "fp32":
            risks.append({"kind": "target_precision", "requires_gpu_execution": True,
                          "id": "target_precision", "behavior": settings["precision"],
                          "reason": "CPU startup does not verify target-device precision behavior",
                          "evidence": {"observed_dtypes": evidence.get("observed_dtypes", {})}})
    for name, declaration in submission.get("operators", {}).items():
        interpreted = declaration.get("backend") == "triton"
        risks.append({"kind": "custom_cuda_kernel", "requires_gpu_execution": True,
                      "id": "operator:" + name, "behavior": declaration["implementation"],
                      "reason": ("CPU interpretation does not verify native CUDA behavior or races"
                                 if interpreted else
                                 "the CPU reference does not verify the target kernel"),
                      "evidence": {"cpu_reference": declaration["cpu_reference"],
                                   "implementation_execution": ("CPU_INTERPRETER" if interpreted
                                                                else "NOT_RUN")}})
    return risks


def run_startup(manifest: dict[str, Any], _scenario: dict[str, Any]) -> WorkerResponse:
    evidence: dict[str, Any] = {"scope": "bounded_startup", "pipeline_complete": False,
                                "cuda_execution": "NOT_RUN"}
    submission: dict[str, Any] = {}
    last_io: dict[str, Any] = {}
    file_limit: TorchFileLimitObserver | None = None
    try:
        evidence["isolation"] = _isolation()
        submitted = manifest["resolved_submission"]
        submission, digest = _resolved({"candidate": {"root": submitted["code_root"],
                                                       "kind": submitted["kind"]},
                                        "submission": submitted})
        if digest != manifest["submission_contract_sha256"]:
            raise StartupFailure("INFRA002", "resolved contract changed before worker execution",
                                 "infra", "INTERNAL_ERROR")
        if evidence["isolation"].get("backend") == "process_sandbox":
            # Use the same private paths for the candidate, IO observers and full CPU workflow.
            paths = dict(submission["paths"])
            paths["output_dir"] = os.environ["MODEL_PREFLIGHT_PRIVATE_OUTPUT_DIR"]
            paths["scratch_dir"] = os.environ["MODEL_PREFLIGHT_PRIVATE_SCRATCH_DIR"]
            submission = {**submission, "paths": paths}
        evidence["contract_sha256"] = digest
        evidence["required_checks"] = required_checks(submission["kind"], submission["pipeline"])
        evidence["completed_checks"] = []
        evidence["_progress_path"] = _scenario.get("_progress_path")
        evidence["active_check"] = "preparation"
        _save_progress(evidence)
        full_workflow = _scenario.get("_full_workflow_only", False)
        if full_workflow and (submission["kind"] != "cpu" or not
                             submission["settings"].get("cpu_execute_full_workflow", False)):
            raise StartupFailure("SUB004", "full CPU workflow execution was not authorized",
                                 "contract")
        context = pipeline_context(
            submission, cpu_startup=not full_workflow,
            reduced_workload=manifest.get("execution", {}).get("reduced_workload", True))
        evidence["reduced_workload"] = context["reduced_workload"]
        neural_native = _scenario.get("_neural_native_workflow")
        if neural_native is not None and (
                type(neural_native) is not dict or set(neural_native)
                != {"contract_sha256", "binding", "execute_full_native"}
                or neural_native.get("contract_sha256") != digest
                or neural_native.get("execute_full_native") is not True or full_workflow
                or "_neural_target_probe" in _scenario or submission["kind"] != "pytorch"):
            raise StartupFailure("RUN002", "invalid isolated native neural workflow request",
                                 "coverage", "INCONCLUSIVE")
        target_probe = None
        if "_neural_target_probe" in _scenario:
            from model_preflight.execution.neural_target_probe import TargetBatchProbe

            if full_workflow:
                raise StartupFailure("RUN002", "target probe cannot share the native worker",
                                     "coverage", "INCONCLUSIVE")
            target_probe = TargetBatchProbe(submission, context, digest,
                                            _scenario["_neural_target_probe"])
            context["batch_size"] = target_probe.train_batch_size
        if full_workflow or neural_native is not None or target_probe is not None:
            evidence["workflow_source"] = inspect_workflow_sources(submission)
        evidence["static_resolutions"] = []
        evidence["settings_changes"] = {
            name: {"declared": submission["settings"][declared],
                   "requested_context": context[name]}
            for name, declared in (("device", "device"), ("precision", "precision"),
                                   ("batch_size", "train_batch_size"))
            if context[name] != submission["settings"][declared]
        }
        evidence["settings_changes_scope"] = (
            "checker-requested context before preparation; "
            "native mutations are recorded separately")
        declared_steps = submission["settings"].get("train_accumulation_steps", 1)
        if context.get("accumulation_steps", 1) != declared_steps:
            evidence["settings_changes"]["accumulation_steps"] = {
                "declared": declared_steps, "requested_context": context["accumulation_steps"],
            }
        evidence["precision_scope"] = (
            "Native declared CPU precision is preserved through context; this does not prove "
            "all internal dtypes or target-GPU precision behavior" if full_workflow else
            "FP32 is requested through context; observed dtypes cover constructed model tensors, "
            "prediction tensor leaves and loss, not internal operations or autocast behavior"
        )
        if submission["kind"] == "triton":
            evidence["precision_scope"] = (
                "Kernel fixture and output dtypes are preserved and compared; "
                "unsupported interpreter dtypes remain inconclusive")
        import torch

        if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
            raise StartupFailure("INFRA001", "CUDA was initialized before CPU startup", "infra",
                                 "INTERNAL_ERROR")
        evidence["cuda_availability"] = {"value": False, "source": "cpu_simulation",
                                         "queried": False}
        file_limit = TorchFileLimitObserver(
            torch, submission, posix_resource.getrlimit(posix_resource.RLIMIT_FSIZE)[0])
        from model_preflight.execution.bounded_preparation import bounded_preparation
        from model_preflight.execution.startup_reductions import startup_reductions

        with (patch.object(torch.cuda, "is_available", lambda: False),
              patch.object(torch.cuda, "device_count", lambda: 0),
              _source_imports(submission), torch.device("cpu"), _observe_io(last_io),
              target_probe if target_probe is not None else nullcontext(), file_limit,
              startup_reductions(submission, context, evidence),
              bounded_preparation(context, evidence), ExitStack() as operator_stack):
            if neural_native is not None:
                from model_preflight.execution.neural_original_workflow import (
                    execute_native_neural_workflow,
                )

                evidence["scope"] = "fresh_native_cpu_neural_pilot"
                evidence["native_neural_workflow"] = execute_native_neural_workflow(
                    submission, context, digest, evidence, neural_native)
                evidence["loaded_local_code"] = _loaded_code(submission)
            elif full_workflow:
                evidence["scope"] = "fresh_native_cpu_workflow"
                with WorkflowObserver(None, context, evidence["workflow_source"],
                                      submission) as observer:
                    state = prepare_pipeline(submission, context, evidence,
                                             operator_mode="cpu_reference")
                    observer.bind(state)
                    _invoke("entrypoint", state.functions["entrypoint"], state, context)
                evidence["full_workflow_execution"] = observer.result(digest)
                evidence["native_context_changes"] = observer.context_changes
                if observer.metric_failure:
                    raise StartupFailure("VAL001", "native validation_metric must return finite "
                                         "real scalars")
                if observer.prediction_failure:
                    raise StartupFailure("VAL001", "native predictions must contain finite "
                                         "real values")
                evidence["loaded_local_code"] = _loaded_code(submission)
            else:
                state = prepare_pipeline(submission, context, evidence,
                                         operator_mode="cpu_reference",
                                         operator_stack=operator_stack)
                if target_probe is None:
                    evidence.update(execute_startup(state, context))
                else:
                    evidence.update(execute_startup(state, context, target_probe=target_probe))
                    evidence["target_batch_software_check"] = target_probe.finish(state)
        if full_workflow or neural_native is not None or target_probe is not None:
            evidence["workflow"] = workflow_evidence(submission, digest, evidence)
        else:
            evidence["gpu_only_risks"] = _startup_gpu_risks(submission, evidence)
        if evidence["isolation"].get("backend") == "process_sandbox":
            for item in submission.get("code_files", []):
                expected_sha = item.get("sha256")
                path = Path(item["path"])
                if not isinstance(expected_sha, str) or not path.is_file():
                    continue
                actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual_sha != expected_sha.removeprefix("sha256:"):
                    raise StartupFailure(
                        "INFRA001",
                        "candidate modified read-only input code during CPU startup",
                        "infra",
                        "INTERNAL_ERROR",
                    )
        evidence["cuda_initialized"] = torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
        _save_progress(evidence)
        evidence.pop("_progress_path", None)
        return WorkerResponse("PASS", [], evidence)
    except BaseException as exc:
        if "torch" in locals():
            evidence["cuda_initialized"] = (
                torch.cuda.is_initialized())  # type: ignore[no-untyped-call]
        original = exc.original if isinstance(exc, PipelineRaised) else exc
        from model_preflight.execution.triton_runtime import (
            TritonContractError,
            TritonInterpreterInfrastructureError,
        )

        if isinstance(original, StartupFailure):
            failure = original
        elif isinstance(original, TritonContractError):
            failure = StartupFailure("RUN001", str(original))
        elif isinstance(original, TritonInterpreterInfrastructureError):
            failure = StartupFailure("INFRA003", str(original), "infra", "INTERNAL_ERROR")
        elif (write_failure := _missing_output_write(original, submission, last_io)) is not None:
            evidence["failure_io"] = write_failure
            failure = StartupFailure("RUN001", f"native output write failed: {original}")
        elif isinstance(original, OSError) and original.errno == errno.EROFS:
            failure = StartupFailure("INFRA003",
                                     f"isolated CPU filesystem rejected a write: {original}",
                                     "infra", "INTERNAL_ERROR")
        elif (resource_failure := (_file_resource_failure(original) or
                                   (file_limit.failure(original)
                                    if file_limit is not None else None))) is not None:
            evidence["resource_error"] = resource_failure
            failure = StartupFailure("INFRA003", f"CPU file resource unavailable: {original}",
                                     "infra", "INTERNAL_ERROR")
        elif (process_failure := _process_creation_resource_failure(original)) is not None:
            evidence["resource_error"] = process_failure
            failure = StartupFailure(
                "RUN002", f"CPU process creation resource unavailable: {original}",
                "coverage", "INCONCLUSIVE")
        elif isinstance(original, (FileNotFoundError, ModuleNotFoundError)):
            failure = StartupFailure("SET001", str(original), "setup")
        elif evidence.get("sample", {}).get("selection_before_transform") and any(
                message in str(original).lower() for message in (
                    "empty vocabulary", "after pruning, no terms remain", "max_df corresponds",
                    "least populated class", "only one class", "number of folds",
                    "cannot be greater than the number", "must be <= n_features",
                    "with n_samples=", "minimum of 2 is required by truncatedsvd",
                    "expected more than 1 value per channel")):
            evidence["sample"]["validity"] = "REQUIRES_SAMPLE_ADJUSTMENT"
            failure = StartupFailure("RUN002", "bounded sample needs an adjustment: "
                                     + str(original), "contract", "INCONCLUSIVE")
        elif (_is_offline_hub_cache_miss(original)
              or cuda_environment_unavailable(original)
              or isinstance(original, MemoryError)
              or isinstance(original, NotImplementedError)
              and not (isinstance(exc, PipelineRaised)
                       and _candidate_not_implemented(original, submission))
              or isinstance(original, RuntimeError)
              and "defaultcpuallocator" in str(original).lower()
              and any(message in str(original).lower()
                      for message in ("allocate memory", "out of memory"))):
            failure = StartupFailure("RUN002", str(original), "coverage", "INCONCLUSIVE")
        elif isinstance(exc, PipelineRaised):
            failure = StartupFailure(
                "RUN001", f"{exc.area} raised {type(original).__name__}: {original}")
        else:
            failure = StartupFailure("INFRA003", f"{type(exc).__name__}: {exc}", "infra",
                                     "INTERNAL_ERROR")
        evidence["category"] = failure.category
        if evidence.get("validation", {}).get("status") == "RUNNING":
            evidence["validation"]["status"] = failure.status
        classification = (Classification.CHECKER_ERROR if failure.status == "INTERNAL_ERROR" else
                          Classification.INCONCLUSIVE if failure.status == "INCONCLUSIVE" else
                          Classification.CONFIRMED)
        diagnostic = Diagnostic(
            code=failure.code, severity=Severity.ERROR, stage="startup",
            classification=classification,
            message=failure.message, exception_type=type(exc).__name__,
            stack_trace=compact_stacktrace(traceback.format_exc()),
        )
        evidence["failure"] = diagnostic.to_dict()
        _save_progress(evidence)
        evidence.pop("_progress_path", None)
        return WorkerResponse(failure.status, [diagnostic.to_dict()], evidence)


def run_training(contract_path: str | Path, expected_hash: str | None = None) -> Any:
    """Start the actual job from the same resolved contract and preparation path."""
    submitted = json.loads(Path(contract_path).read_text())
    submission, digest = _resolved({"candidate": {"root": submitted["code_root"],
                                                   "kind": submitted["kind"]},
                                    "submission": submitted})
    if expected_hash is not None and digest != expected_hash:
        raise StartupFailure("SUB004", "training resolved contract hash changed", "contract")
    from model_preflight.execution.target_environment import verify_target_environment

    try:
        verify_target_environment(submission)
    except ValueError as exc:
        raise StartupFailure("SUB004", str(exc), "contract") from exc
    os.chdir(submission["paths"]["workdir"])
    context = pipeline_context(submission, cpu_startup=False)
    with _source_imports(submission):
        state = prepare_pipeline(submission, context)
        return state.functions["entrypoint"](state, context)
