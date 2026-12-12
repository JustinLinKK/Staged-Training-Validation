"""Fresh CPU target-batch evidence for the source-bound tensor-tuple loop grammar.

This is not a workflow certificate or a general dynamic-program exemption. The
parent must admit this disposable worker under its ordinary CPU resource gate.
"""

from __future__ import annotations

import dis
import hashlib
import json
import os
import sys
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

from model_preflight.core.enums import StageStatus
from model_preflight.core.results import StageResult
from model_preflight.execution.neural_program_profile import extract_split_program_profile
from model_preflight.execution.neural_workflow import _array, _context
from model_preflight.execution.pinned_workflow import (
    _code_sha256,
    _compiled,
    capture_native_batch,
    verify_native_batch,
    verify_pinned_execution,
)
from model_preflight.execution.startup_pipeline import StartupFailure
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.manifest.models import ExecutionConfig


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StartupFailure("RUN002", message, "coverage", "INCONCLUSIVE")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_target_probe(manifest: dict[str, Any], execution: ExecutionConfig,
                     timeout_seconds: float, *,
                     binding: dict[str, Any] | None = None) -> StageResult:
    """Use exactly one stock fresh sandbox; never run or reuse native training state."""
    digest = manifest["submission_contract_sha256"]
    try:
        submission = manifest["resolved_submission"]
        if binding is not None:
            from model_preflight.execution.neural_original_workflow import _pilot_submission

            submission = _pilot_submission(submission, binding)
        profile = extract_split_program_profile(submission)
    except ValueError as exc:
        return StageResult("startup", StageStatus.INCONCLUSIVE, evidence={
            "target_probe_unresolved": str(exc), "static_resolutions": []})
    train_count = profile.target_batch
    validation_count = train_count * profile.validation_multiplier
    request = WorkerRequest("startup", manifest, {"_neural_target_probe": {
        "contract_sha256": digest, "train_batch_size": train_count,
        "validation_batch_size": validation_count,
        **({"binding": binding} if binding is not None else {}),
    }})
    # run() may also request a full workflow. This independent software witness
    # deliberately uses one disposable process and never invokes the entrypoint.
    result = SubprocessRunner(execution)._run_once(request, timeout_seconds)
    receipt = result.evidence.get("target_batch_software_check", {})
    if result.status is StageStatus.PASS and not (
        receipt.get("status") == "PASS" and receipt.get("contract_sha256") == digest
        and receipt.get("train_batch_size") == train_count
        and receipt.get("validation_batch_size") == validation_count
    ):
        result.status = StageStatus.INCONCLUSIVE
        result.evidence["target_probe_unresolved"] = "fresh worker omitted exact target evidence"
    return result


class TargetBatchProbe:
    """Observe exact preparation and compare actual shared batches before their use."""

    def __init__(self, submission: dict[str, Any], context: dict[str, Any], digest: str,
                 request: Any) -> None:
        try:
            bound_submission = submission
            if isinstance(request, dict) and "binding" in request:
                from model_preflight.execution.neural_original_workflow import _pilot_submission

                bound_submission = _pilot_submission(submission, request["binding"])
            self.profile = extract_split_program_profile(bound_submission)
        except ValueError as exc:
            raise StartupFailure("RUN002", str(exc), "coverage", "INCONCLUSIVE") from exc
        self.train_batch_size = self.profile.target_batch
        self.validation_batch_size = self.train_batch_size * self.profile.validation_multiplier
        _require(type(request) is dict and request == {
            "contract_sha256": digest, "train_batch_size": self.train_batch_size,
            "validation_batch_size": self.validation_batch_size,
            **({"binding": request["binding"]} if "binding" in request else {}),
        } and type(request["train_batch_size"]) is int
                 and type(request["validation_batch_size"]) is int,
                 "target probe request is not bound to the exact contract and native batch sizes")
        self.submission, self.context, self.digest = submission, context, digest
        self.root = Path(submission["code_root"]).resolve(strict=True)
        self.source = self.profile.source_hashes
        _require(context["device"] == "cpu" and context["precision"] == "fp32"
                 and context["seed"] == self.profile.seed,
                 "target probe context differs from the native CPU mapping")
        self.resources: dict[str, str] = {}
        by_name = {item["name"]: item for item in submission["resources"]}
        input_root = Path(by_name["input"]["path"])
        for name, filename in (("labels", "train.csv"), ("test", "test.csv"),
                               ("schema", "sample_submission.csv")):
            item = by_name[name]
            _require(Path(item["path"]) == input_root / filename
                     and isinstance(item.get("sha256"), str),
                     "target probe requires exact hashed native CSV resources")
            self.resources[item["path"]] = item["sha256"].removeprefix("sha256:")
        self._check_files()
        self.submission_identity = _identity(submission)
        self.context_identity = _context(context)
        self.pin = self.profile.preparation
        self.active: dict[int, dict[str, Any]] = {}
        self.prepared: dict[str, dict[str, Any]] = {}
        self.reads: dict[str, set[str]] = {"train": set(), "validation": set()}
        self.bindings: dict[str, dict[str, Any]] = {}
        self.errors: list[str] = []
        self.executions: list[dict[str, Any]] = []
        self.model: Any = None
        self.previous: Any = None
        self.observing = False

    def _check_files(self) -> None:
        for filename, expected in {**self.source, **self.resources}.items():
            _require(_sha(Path(filename)) == expected,
                     "target probe source or dataset hash changed: " + filename)

    def __enter__(self) -> TargetBatchProbe:
        self.previous = sys.gettrace()
        _require(self.previous is None, "target probe requires exclusive fresh-worker tracing")
        self.observing = True

        def audit(event: str, args: tuple[Any, ...]) -> None:
            if not self.observing or not self.active or event != "open":
                return
            filename, _mode, flags = args
            if not isinstance(filename, (str, bytes, os.PathLike)) or not isinstance(flags, int):
                return
            path = str(Path(os.fsdecode(filename)).resolve())
            if path in self.resources and not flags & (os.O_WRONLY | os.O_RDWR):
                for item in self.active.values():
                    self.reads[item["mode"]].add(path)

        sys.addaudithook(audit)
        sys.settrace(self._trace)
        return self

    def __exit__(self, *_args: Any) -> None:
        sys.settrace(self.previous)
        self.observing = False

    def _trace(self, frame: FrameType, event: str, arg: Any) -> Any:
        try:
            self._observe(frame, event)
        except Exception as exc:
            self.errors.append(type(exc).__name__ + ": " + str(exc))
        return self._trace if id(frame) in self.active else None

    def _observe(self, frame: FrameType, event: str) -> None:
        parent = frame.f_back
        if (event == "call" and frame.f_code.co_name == "<module>" and parent is not None
                and parent.f_code.co_filename == str(self.pin.loader_path)
                and parent.f_code.co_name == self.pin.loader_function):
            proof = verify_pinned_execution(self.pin, frame)
            context = frame.f_globals[self.profile.names["contract"]]
            mode = context["mode"]
            _require(mode in self.reads and mode not in self.prepared
                     and _context(context) == self.context_identity,
                     "target preparation context or execution count changed")
            self.active[id(frame)] = {"mode": mode, "proof": proof, "failed": False}
        record = self.active.get(id(frame))
        if record is None:
            return
        if event == "exception":
            record["failed"] = True
        if event == "return":
            instruction = next((item for item in dis.get_instructions(frame.f_code)
                                if item.offset == frame.f_lasti), None)
            _require(not record["failed"] and instruction is not None
                     and instruction.opname in {"RETURN_VALUE", "RETURN_CONST"},
                     "native preparation did not return normally")
            self._capture(record["mode"], frame.f_globals)
            self.executions.append({**record["proof"], "mode": record["mode"],
                                    "completed": True})
            del self.active[id(frame)]

    def _capture(self, mode: str, values: dict[str, Any]) -> None:
        import torch

        names = self.profile.names
        role = "train_loader" if mode == "train" else "valid_loader"
        indices = values[names["train_indices" if mode == "train" else "valid_indices"]]
        loader = values[names[role]]
        train_ids, valid_ids = values[names["train_indices"]], values[names["valid_indices"]]
        _require(sorted([int(item) for item in train_ids] + [int(item) for item in valid_ids])
                 == list(range(len(values[names["population"]]))),
                 "native target-probe split does not partition the full real population")
        row_ids = tuple(str(value) for value in
                        values[names["population"]].iloc[indices][names["id_column"]])
        _require(len(loader.dataset) == len(row_ids) and len(set(row_ids)) == len(row_ids),
                 "native target-probe dataset shortened or duplicated split rows")
        native = self.profile.native_arrays(values, role)
        actual = {"features": {feature: _array(getattr(loader.dataset, attribute))
                               for feature, attribute in zip(
                                   self.profile.features, self.profile.dataset_attributes[:-1],
                                   strict=True)},
                  "target": _array(getattr(loader.dataset, self.profile.dataset_attributes[-1]))}
        binding_role = "fit" if mode == "train" else "heldout"
        binding = capture_native_batch(binding_role, native, self, row_ids)
        verify_native_batch(binding, actual, self, row_ids)
        count = self.train_batch_size if mode == "train" else self.validation_batch_size
        _require(len(row_ids) >= count, "native split has fewer rows than the target batch")
        # Actual default_collate stacks rows; preserve that layout in checker-held snapshots.
        expected_batch = {"features": {
            name: torch.stack([torch.from_numpy(value[index].copy())
                               for index in range(count)]).numpy()
            for name, value in native["features"].items()},
                          "target": torch.stack([
                              torch.from_numpy(native["target"][index].copy())
                              for index in range(count)]).numpy()}
        self.prepared[mode] = {"dataset": loader.dataset, "row_ids": row_ids,
                              "full_binding": binding, "target_width": native["target"].shape[1],
                              "expected_batch": expected_batch}

    def observe_batch(self, role: str, state: Any, dataset: Any, batch: Any,
                      context: dict[str, Any]) -> None:
        mode = "train" if role == "training" else "validation"
        count = self.train_batch_size if mode == "train" else self.validation_batch_size
        _require(mode in self.prepared and role not in self.bindings
                 and dataset is self.prepared[mode]["dataset"]
                 and context["batch_size"] == count,
                 "target batch is not from the observed native split/count")
        if self.model is None:
            _require(role == "training", "target validation was observed before training")
            self.model = state.model
        _require(state.model is self.model, "target validation replaced the trained model")
        full = {"features": {name: _array(getattr(dataset, attr))
                              for name, attr in zip(self.profile.features,
                                                    self.profile.dataset_attributes[:-1],
                                                    strict=True)},
                "target": _array(getattr(dataset, self.profile.dataset_attributes[-1]))}
        try:
            verify_native_batch(self.prepared[mode]["full_binding"], full, self,
                                self.prepared[mode]["row_ids"])
        except ValueError as exc:
            raise StartupFailure("RUN002", str(exc), "coverage", "INCONCLUSIVE") from exc
        expected = self.prepared[mode]["expected_batch"]
        actual = {"features": {name: _array(value) for name, value in batch["features"].items()},
                  "target": _array(batch["target"])}
        binding_role = "fit" if mode == "train" else "heldout"
        row_ids = self.prepared[mode]["row_ids"][:count]
        try:
            binding = capture_native_batch(binding_role, expected, self.model, row_ids)
            proof = verify_native_batch(binding, actual, state.model, row_ids)
        except ValueError as exc:
            raise StartupFailure("RUN002", str(exc), "coverage", "INCONCLUSIVE") from exc
        self.bindings[role] = {**proof, "sample_indices": list(range(count)),
                               "row_ids": list(row_ids),
                               "feature_shapes": {name: list(value.shape)
                                                  for name, value in actual["features"].items()},
                               "target_shape": list(actual["target"].shape),
                               "dtypes": {name: str(value.dtype)
                                          for name, value in actual["features"].items()},
                               "strides": {name: list(value.strides)
                                           for name, value in actual["features"].items()}}

    def finish(self, state: Any) -> dict[str, Any]:
        _require(not self.errors and not self.active, "; ".join(self.errors)
                 or "native target preparation is incomplete")
        _require(set(self.prepared) == {"train", "validation"} and len(self.executions) == 2,
                 "both exact native preparations must complete once")
        _require(all(paths == set(self.resources) for paths in self.reads.values()),
                 "target probe did not observe all original CSV reads in both preparations")
        _require(set(self.bindings) == {"training", "validation"},
                 "target probe omitted an actual training or held-out batch")
        evidence = state.evidence
        required = {"forward", "loss", "backward", "optimizer_step", "validation_predict",
                    "validation_metric", "data_provenance", "validation_data_provenance"}
        _require(required <= set(evidence["completed_checks"])
                 and evidence["prediction"]["shape"] == [
                     self.train_batch_size, self.prepared["train"]["target_width"]]
                 and evidence["validation"]["prediction_shape"] == [
                     self.validation_batch_size, self.prepared["validation"]["target_width"]]
                 and evidence["validation"]["status"] == "PASS",
                 "target probe lacks matching native update/prediction/metric evidence")
        _require(_identity(self.submission) == self.submission_identity
                 and _context(self.context) == self.context_identity,
                 "target probe mutated the original contract or execution context")
        self._check_files()
        pipeline, _ = _compiled(self.pin.loader_path, self.pin.loader_sha256)
        functions = {item.co_name: _code_sha256(item) for item in pipeline.co_consts
                     if isinstance(item, CodeType)}
        for role, function in state.functions.items():
            reference = evidence["callables"][role]["reference"]
            _require(_code_sha256(function.__code__) == functions[reference.split(":")[1]],
                     "target shared callable differs from pinned source: " + role)
        expected = self.profile.class_codes["model"]
        model_type = type(state.model)
        _require(all(_code_sha256(getattr(model_type, name).__code__) == expected[name]
                     for name in ("__init__", "forward")),
                 "target probe model code differs from its pinned native class")
        signature = {"model_class": model_type.__qualname__, "model_code": expected,
                     "batches": self.bindings,
                     "parameters": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                    for name, value in state.model.named_parameters()}}
        return {"status": "PASS", "scope": "first native split target-batch CPU software only",
                "contract_sha256": self.digest, "train_batch_size": self.train_batch_size,
                "validation_batch_size": self.validation_batch_size, "worker_pid": os.getpid(),
                "source_hashes": self.source, "resource_hashes": self.resources,
                "program_executions": self.executions, "batch_bindings": self.bindings,
                "model_signature": signature, "signature_sha256": _identity(signature),
                "callables": evidence["callables"], "static_resolutions": [],
                "training_loss": evidence["loss"],
                "parameters_with_gradients": evidence["parameters_with_gradients"],
                "native_validation_metric": evidence["validation"]["metric"],
                "observed_dtypes": evidence["observed_dtypes"],
                "isolation": "fresh stock startup sandbox; no native training state reused",
                "limits": ["Not a workflow certificate or GPU execution proof",
                           "No source UNKNOWN is automatically resolved",
                           "Other fold/signature or tail shapes require matching evidence"]}
