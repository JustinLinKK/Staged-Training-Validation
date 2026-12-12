"""Observe the AST-bound tensor-tuple neural loop without rewriting native code.

The supported grammar is deliberately narrow. It supplies scoped native execution
evidence, not a job certificate or permission to execute arbitrary dynamic code.
The separate target-batch software check and ordinary startup gates remain required.
"""

from __future__ import annotations

import csv
import dis
import hashlib
import json
import math
import pickle
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

from model_preflight.execution.neural_program_profile import extract_split_program_profile
from model_preflight.execution.pinned_workflow import (
    NativeBatchBinding,
    _code_sha256,
    verify_native_batch,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _context(context: dict[str, Any]) -> str:
    return json.dumps({key: context.get(key) for key in (
        "seed", "device", "precision", "parameters", "settings", "resources", "paths",
    )}, sort_keys=True, allow_nan=False)


def _array(value: Any) -> Any:
    # Import only inside the isolated worker, never for source/contract inspection.
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("native neural evidence requires CPU tensors")
        value = value.detach().numpy()
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf":
        raise ValueError("native neural evidence requires numeric arrays")
    if not np.isfinite(value).all():
        raise ValueError("observed native neural value is nonfinite")
    return value


def _rows(values: list[Any]) -> list[str]:
    arrays = [_array(value) for value in values]
    if not arrays or len({len(value) for value in arrays}) != 1:
        raise ValueError("native features and targets have different row counts")
    result = []
    for index in range(len(arrays[0])):
        digest = hashlib.sha256()
        for value in arrays:
            row = value[index]
            digest.update(str((row.dtype.str, row.shape)).encode())
            digest.update(row.tobytes(order="C"))
        result.append(digest.hexdigest())
    return result


def _layouts(values: list[Any]) -> list[dict[str, Any]]:
    arrays = [_array(value) for value in values]
    return [{"dtype": value.dtype.str, "shape": list(value.shape),
             "strides_bytes": list(value.strides),
             "c_contiguous": bool(value.flags.c_contiguous),
             "f_contiguous": bool(value.flags.f_contiguous)} for value in arrays]


def _same(left: Any, right: Any) -> bool:
    import numpy as np

    a, b = _array(left), _array(right)
    return bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b))


def _rng() -> dict[str, str]:
    import numpy as np
    import torch

    return {"numpy": hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
            "torch": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()}


def _state_hash(state: Any) -> str:
    import torch
    from torch.nn.parameter import is_lazy

    def encode(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if is_lazy(value):
                return {"uninitialized": type(value).__name__}
            array = _array(value)
            return {"dtype": array.dtype.str, "shape": list(array.shape),
                    "strides": list(array.strides),
                    "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
        if isinstance(value, dict):
            return [[encode(key), encode(item)] for key, item in value.items()]
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        if value is None or type(value) in {bool, int, float, str}:
            return value
        raise ValueError("unsupported prepared neural state value")

    content = encode({"model": state.model.state_dict(),
                      "optimizer": state.optimizer.state_dict()})
    return hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()


class NeuralWorkflowObserver:
    """Delegate trace events from a checker-owned, exclusive workflow observer.

    Installation must precede preparation; bind is called after preparation.
    This class never invokes a candidate, changes epochs/settings, or installs hooks.
    """

    def __init__(self, submission: dict[str, Any], context: dict[str, Any], digest: str, *,
                 source_findings: list[dict[str, Any]] | None = None) -> None:
        self.submission, self.context, self.digest = submission, context, digest
        self.root = Path(submission["code_root"]).resolve(strict=True)
        self.profile = extract_split_program_profile(submission)
        if (context["device"] != "cpu" or context["precision"] != "fp32"
                or context["seed"] != self.profile.seed):
            raise ValueError("neural observation requires the native CPU/fp32 source settings")
        self.original_context = _context(context)
        self.source_findings = list(source_findings or [])
        self.pins = {str(pin.program_path): pin for pin in (
            self.profile.preparation, self.profile.program)}
        self.sites = {(site["line"], site["end_line"], site["column"], site["end_column"]): site
                      for site in self.profile.call_sites}
        self.prepared_batches: dict[str, NativeBatchBinding] = {}
        self.rng_boundaries: list[dict[str, Any]] = []
        self.call_frames: dict[int, dict[str, Any]] = {}
        self.instructions: dict[CodeType, dict[int, dis.Instruction]] = {}
        self.pending: dict[int, dict[str, Any]] = {}
        self.executions: list[dict[str, Any]] = []
        self.folds: dict[int, dict[str, Any]] = {}
        self.state: Any = None
        self.unresolved: list[str] = []
        self.events: Counter[str] = Counter()
        self.returned_calls: list[dict[str, Any]] = []
        self.completed = False
        self.output: dict[str, Any] | None = None
        self.original_outputs = self.profile.output_paths(context)
        if any(path.exists() for path in self.original_outputs):
            raise ValueError(
                "native workflow observation requires fresh private output/checkpoints")

    def bind(self, state: Any) -> None:
        if self.state is not None:
            raise ValueError("native neural state may only be bound once")
        self.bound_state_hash = _state_hash(state)
        self.bound_rng = _rng()
        self.state = state
        self.rng_boundaries.append({"boundary": "bound_startup_state", **self.bound_rng})

    def observe(self, frame: FrameType, event: str, arg: Any) -> bool:
        try:
            self._trace(frame, event, arg)
        except Exception as exc:
            self.unresolved.append(type(exc).__name__ + ": " + str(exc))
        return frame.f_code.co_filename in self.pins or id(frame) in self.call_frames

    def _trace(self, frame: FrameType, event: str, arg: Any) -> None:
        path = frame.f_code.co_filename
        caller = frame.f_back
        loader = self.profile.program
        if (event == "call" and frame.f_code.co_name == "<module>" and caller is not None
                and caller.f_code.co_filename == str(loader.loader_path)
                and caller.f_code.co_name == loader.loader_function):
            proof = self.profile.verify_execution(frame)
            if frame.f_locals.get(self.profile.names["contract"]) is not self.context:
                raise ValueError("native program used another bound execution context")
            self.executions.append({**proof, "completed": False})
            if path == str(self.profile.program.program_path):
                if (self.state is None or self._v(frame.f_locals, "model") is not self.state.model
                        or self._v(frame.f_locals, "optimizer") is not self.state.optimizer):
                    raise ValueError("native suffix is not using the bound prepared model")
                if _state_hash(self.state) != self.bound_state_hash or _rng() != self.bound_rng:
                    raise ValueError("prepared model/optimizer/RNG changed before native suffix")
                self.rng_boundaries.append({"boundary": "suffix_entry", **_rng()})
                frame.f_trace_opcodes = True
        if event == "call" and caller is not None and id(caller) in self.pending:
            operation = self.pending[id(caller)]
            if operation["role"] in {"validation_predict", "test_predict", "validation_metric",
                                      "final_metric"}:
                function = caller.f_locals.get(operation["call"])
                if function is not None and getattr(function, "__code__", None) is frame.f_code:
                    if (_code_sha256(frame.f_code)
                            != self.profile.class_codes["helpers"][operation["call"]]):
                        raise ValueError("native prediction/metric helper code changed")
                    self.call_frames[id(frame)] = operation
        if id(frame) in self.call_frames:
            operation = self.call_frames[id(frame)]
            if event == "exception":
                operation["exception_seen"] = True
            elif event == "return":
                instruction = next((item for item in dis.get_instructions(frame.f_code)
                                    if item.offset == frame.f_lasti), None)
                if (instruction is None
                        or instruction.opname not in {"RETURN_VALUE", "RETURN_CONST"}):
                    raise ValueError("native prediction/metric did not return normally")
                operation["return_value"] = arg
                operation["returned"] = True
                del self.call_frames[id(frame)]
        if path not in self.pins or frame.f_code.co_name != "<module>":
            return
        key = id(frame)
        if event == "exception":
            self.pending.pop(key, None)
            return
        if event in {"line", "return"}:
            completed_operation = self.pending.pop(key, None)
            if completed_operation is not None:
                self._completed_call(completed_operation, frame.f_locals)
        if path == str(self.profile.program.program_path) and event == "opcode":
            if frame.f_code not in self.instructions:
                self.instructions[frame.f_code] = {
                    item.offset: item for item in dis.get_instructions(frame.f_code)}
            instruction = self.instructions[frame.f_code].get(frame.f_lasti)
            if instruction and instruction.opname in {
                "CALL", "CALL_KW", "CALL_FUNCTION", "CALL_FUNCTION_KW", "CALL_METHOD",
            }:
                position = getattr(instruction, "positions", None)
                if position is not None:
                    span = (position.lineno, position.end_lineno,
                            position.col_offset, position.end_col_offset)
                    site_operation = self.sites.get(span)
                    if site_operation is not None:
                        if key in self.pending:
                            raise ValueError("ambiguous native operations share a trace boundary")
                        self.pending[key] = dict(site_operation)
        if event == "return":
            # A Python return event also occurs while unwinding an exception; require
            # the normal module RETURN instruction, not merely a None return value.
            instructions = {item.offset: item for item in dis.get_instructions(frame.f_code)}
            instruction = instructions.get(frame.f_lasti)
            if instruction and instruction.opname in {"RETURN_VALUE", "RETURN_CONST"}:
                for execution in reversed(self.executions):
                    if execution["program"]["path"] == path and not execution["completed"]:
                        execution["completed"] = True
                        if path == str(self.profile.preparation.program_path):
                            self.prepared_batches = self.profile.capture_batches(
                                frame.f_locals, self)
                            self.rng_boundaries.append({"boundary": "preparation_return", **_rng()})
                        break
                if path == str(self.profile.program.program_path):
                    self.completed = True

    def _v(self, values: dict[str, Any], role: str) -> Any:
        return values[self.profile.names[role]]

    def _fold(self, values: dict[str, Any]) -> dict[str, Any]:
        index = self.profile.fold_index(values)
        if type(index) is not int or index not in range(self.profile.folds):
            raise ValueError("native fold identity differs from the source split")
        if index not in self.folds:
            if index != len(self.folds):
                raise ValueError("native fold was skipped or reordered")
            model = self._v(values, "model")
            snapshots = ({role: replace(proof, model=model)
                          for role, proof in self.prepared_batches.items()} if index == 0
                         else self.profile.capture_batches(values, model))
            construction = self.profile.verify_runtime(
                values, model, self._v(values, "optimizer"), self._v(values, "scheduler"),
                expected_batches=snapshots)
            loader, valid = self._v(values, "train_loader"), self._v(values, "valid_loader")
            data = loader.dataset
            arrays = [getattr(data, name) for name in self.profile.dataset_attributes]
            target = _array(arrays[-1])
            if target.ndim != 2:
                raise ValueError("native target must retain its full two-dimensional shape")
            valid_index = self._v(values, "valid_indices")
            self.folds[index] = {
                "model": model, "optimizer": self._v(values, "optimizer"),
                "scheduler": self._v(values, "scheduler"), "expected_rows": Counter(_rows(arrays)),
                "rows": Counter(), "epochs": [], "epoch": 0, "step": [],
                "events": Counter(), "checkpoints": [], "validation_rows": len(valid.dataset),
                "validation_indices": [int(value) for value in valid_index],
                "population_rows": len(self._v(values, "population")),
                "dataset_layouts": _layouts(arrays), "batch_layouts": [],
                "scheduler_transitions": [], "metrics": [], "construction": construction,
                "target_width": target.shape[1], "data_bindings": snapshots,
                "prediction_returns": [], "rng_at_construction": _rng(),
            }
        fold = self.folds[index]
        if any(self._v(values, name) is not fold[name]
               for name in ("model", "optimizer", "scheduler")):
            raise ValueError("native fold changed model, optimizer or scheduler identity")
        return fold

    def _completed_call(self, operation: dict[str, Any], values: dict[str, Any]) -> None:
        role = operation["role"]
        self.events[role] += 1
        site = {key: value for key, value in operation.items()
                if key not in {"return_value", "returned", "exception_seen"}}
        if site not in self.returned_calls:
            self.returned_calls.append(site)
        if (role in {"validation_predict", "test_predict", "validation_metric", "final_metric"}
                and not operation.get("returned")):
            raise ValueError("native prediction/metric return was not observed")
        if role in {"output", "final_metric"}:
            if role == "final_metric" and not math.isfinite(float(operation["return_value"])):
                raise ValueError("native final metric is nonfinite")
            if role == "output":
                self._output(values)
            return
        fold = self._fold(values)
        fold["events"][role] += 1
        if role == "validation_predict":
            data = self._v(values, "valid_loader").dataset
            actual = {"features": {name: _array(getattr(data, attr))
                                   for name, attr in zip(self.profile.features,
                                                        self.profile.dataset_attributes[:-1],
                                                        strict=True)},
                      "target": _array(getattr(data, self.profile.dataset_attributes[-1]))}
            verify_native_batch(fold["data_bindings"]["heldout"], actual, fold["model"],
                                tuple(fold["validation_indices"]))
        if role == "forward":
            if fold["step"] or self._v(values, "epoch") != fold["epoch"]:
                raise ValueError("native update/epoch sequence is incomplete")
            arrays = [self._v(values, "batch:" + name) for name in self.profile.features]
            arrays.append(self._v(values, "labels"))
            rows = _rows(arrays)
            layouts = _layouts(arrays)
            if layouts not in fold["batch_layouts"]:
                fold["batch_layouts"].append(layouts)
            fold["rows"].update(rows)
            prediction = _array(self._v(values, "prediction"))
            if prediction.shape != (len(rows), fold["target_width"]):
                raise ValueError("native forward has the wrong target shape")
            fold["step"] = ["forward"]
        elif role in {"loss", "backward", "optimizer_step"}:
            expected = {"loss": ["forward"], "backward": ["forward", "loss"],
                        "optimizer_step": ["forward", "loss", "backward"]}[role]
            if fold["step"] != expected:
                raise ValueError("native loss/backward/update sequence differs")
            loss = _array(self._v(values, "loss"))
            if loss.ndim != 0:
                raise ValueError("native loss must be a finite scalar")
            fold["step"].append(role)
            if role == "optimizer_step":
                fold["step"] = []
        elif role == "scheduler":
            if fold["step"] or fold["rows"] != fold["expected_rows"]:
                raise ValueError("native epoch did not train on every original row exactly once")
            epoch = self._v(values, "epoch")
            if (type(epoch) is not int or epoch != fold["epoch"]
                    or epoch not in range(self.profile.epochs)):
                raise ValueError("native scheduler horizon/epoch changed")
            if (self._v(values, "scheduler").T_max != self.profile.epochs
                    or self._v(values, "scheduler").last_epoch != epoch + 1):
                raise ValueError("native scheduler was not stepped once per completed epoch")
            fold["epochs"].append(epoch)
            fold["scheduler_transitions"].append({
                "epoch": epoch, "last_epoch": int(self._v(values, "scheduler").last_epoch),
                "learning_rates": [float(group["lr"])
                                   for group in self._v(values, "optimizer").param_groups],
            })
            fold["epoch"] += 1
            fold["rows"].clear()
        elif role == "checkpoint_save":
            path = Path(self._v(values, "checkpoint_path"))
            if (path != self.original_outputs[self.profile.fold_index(values) + 1]
                    or not path.is_file()):
                raise ValueError("native checkpoint did not appear at its declared fresh path")
            fold["checkpoints"].append({"path": str(path), "sha256": _sha(path),
                                        "epoch": self._v(values, "epoch")})
        elif role == "checkpoint_load":
            if (not fold["checkpoints"] or _sha(Path(self._v(values, "checkpoint_path")))
                    != fold["checkpoints"][-1]["sha256"]):
                raise ValueError("native load is not bound to the saved checkpoint")
            if self._v(values, "patience") != self.profile.patience or (
                    len(fold["epochs"]) < self.profile.epochs
                    and self._v(values, "bad_epochs") < self.profile.patience):
                raise ValueError("native training stopped before its original patience/horizon")
            fold["termination"] = {
                "path": ("patience_break" if len(fold["epochs"]) < self.profile.epochs
                         else "epoch_limit"),
                "epochs": len(fold["epochs"]), "bad_epochs": int(self._v(values, "bad_epochs")),
                "patience": self.profile.patience,
            }
            if set(self._v(values, "checkpoint")) != set(self.profile.checkpoint_keys.values()):
                raise ValueError("native checkpoint is missing original state")
        elif role == "validation_metric":
            if not math.isfinite(float(operation["return_value"])):
                raise ValueError("actual native validation metric is nonfinite")
            fold["metrics"].append({"epoch": int(self._v(values, "epoch")),
                                    "value": float(operation["return_value"]),
                                    "rows": fold["validation_rows"],
                                    "source": site})
        elif role in {"validation_predict", "test_predict"}:
            count = (len(self._v(values, "test_population")) if role == "test_predict"
                     else fold["validation_rows"])
            prediction = _array(operation["return_value"])
            if prediction.shape != (count, fold["target_width"]):
                raise ValueError("native prediction did not include every intended row/target")
            fold["prediction_returns"].append({"role": role, "shape": list(prediction.shape),
                                               "sha256": hashlib.sha256(
                                                   prediction.tobytes()).hexdigest()})

    def _output(self, values: dict[str, Any]) -> None:
        expected = self.original_outputs[0]
        if (not expected.is_file() or not _same(
                self._v(values, "output_frame").iloc[:, 1:].to_numpy(),
                self._v(values, "test_prediction"))):
            raise ValueError("native output does not contain its actual test predictions")
        columns = [self.profile.names["id_column"], *self._v(values, "target_columns")]
        if list(self._v(values, "output_frame").columns) != columns:
            raise ValueError("native output columns differ from the original schema")
        with expected.open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        ids = [str(value) for value in
               self._v(values, "test_population")[self.profile.names["id_column"]]]
        if (reader.fieldnames != columns
                or [row[self.profile.names["id_column"]] for row in rows] != ids):
            raise ValueError("native CSV changed output row identities/order")
        native = _array(self._v(values, "test_prediction"))
        for index, row in enumerate(rows):
            for column, name in enumerate(self._v(values, "target_columns")):
                value = float(row[name])
                if not math.isfinite(value) or native.dtype.type(value) != native[index, column]:
                    raise ValueError("native CSV differs from native test predictions")
        self.output = {"path": str(expected), "sha256": _sha(expected), "rows": len(rows),
                       "columns": columns,
                       "comparison": "exact after CSV round-trip to the native prediction dtype"}

    def result(self) -> dict[str, Any]:
        unresolved = list(self.unresolved)
        if any(_sha(Path(path)) != digest for path, digest in self.profile.source_hashes.items()):
            unresolved.append("native source changed after profile registration")
        if _context(self.context) != self.original_context:
            unresolved.append("native context changed after it was bound")
        if not self.completed or set(self.folds) != set(range(self.profile.folds)):
            unresolved.append("the complete source-bound native suffix did not return")
        if len(self.executions) != 2 or not all(item["completed"] for item in self.executions):
            unresolved.append("both exact preparation and remaining programs must complete once")
        required = {"forward", "loss", "backward", "optimizer_step", "scheduler",
                    "checkpoint_save", "checkpoint_load", "restore_model", "restore_optimizer",
                    "restore_scheduler", "restore_diagnostics", "validation_predict",
                    "validation_metric", "test_predict"}
        summaries = []
        for index, fold in self.folds.items():
            missing = sorted(required - set(fold["events"]))
            if missing or not fold["epochs"] or fold["rows"] or fold["step"]:
                unresolved.append(f"fold {index} has incomplete native operations: {missing}")
            summaries.append({"fold": index, "completed_epochs": len(fold["epochs"]),
                              "events": dict(fold["events"]), "missing_roles": missing,
                              "checkpoint_writes": fold["checkpoints"],
                              "native_dataset_layouts": fold["dataset_layouts"],
                              "native_batch_layouts": fold["batch_layouts"],
                              "native_validation_metrics": fold["metrics"],
                              "scheduler_transitions": fold["scheduler_transitions"],
                              "termination": fold.get("termination"),
                              "construction": fold["construction"],
                              "prediction_returns": fold["prediction_returns"],
                              "rng_at_construction": fold["rng_at_construction"],
                              "branch_scope": {
                                  "score_improvement_returns": len(fold["checkpoints"]),
                                  "score_nonimprovement_epochs": max(
                                      0, len(fold["epochs"]) - len(fold["checkpoints"])),
                                  "nonfinite_loss_arm": "NOT_VERIFIED",
                                  "scope": "observed native path only; absent arms are not passes",
                              }})
        if self.output is None or self.events["final_metric"] != 1:
            unresolved.append("native final validation or CSV output is incomplete")
        if self.folds:
            counts = Counter(index for fold in self.folds.values()
                             for index in fold["validation_indices"])
            populations = {fold["population_rows"] for fold in self.folds.values()}
            if self.profile.single_holdout:
                heldout = self.prepared_batches.get("heldout")
                if (len(populations) != 1 or heldout is None
                        or counts != Counter(heldout.row_ids)):
                    unresolved.append("native single holdout does not cover its full selected rows")
            elif len(populations) != 1 or counts != Counter(range(next(iter(populations)))):
                unresolved.append("native held-out folds do not cover every original row once")
        # This observer does not accept externally asserted target-batch evidence.
        # A separately verified target-size check must be composed by the host controller.
        target_gap = (f"native CPU{self.profile.cpu_batch} execution does not establish "
                      f"the target{self.profile.target_batch} software check")
        return {"status": "INCONCLUSIVE", "contract_sha256": self.digest,
                "native_execution_status": "PASS" if not unresolved else "INCONCLUSIVE",
                "scope": "AST-bound native tensor-tuple neural-loop observations only",
                "source_hashes": self.profile.source_hashes, "program_executions": self.executions,
                "returned_call_sites": self.returned_calls,
                "folds": summaries, "output": self.output,
                "unresolved": [*unresolved, target_gap,
                               "Preparation, side fits/blends and full-output semantics "
                               "remain external",
                               "RNG boundaries recorded; native-equivalent chronology "
                               "remains external"],
                "rng_boundaries": self.rng_boundaries,
                "unresolved_source_findings": self.source_findings, "static_resolutions": [],
                "target_batch_software_check": {"status": "INCONCLUSIVE",
                                                "batch_size": self.profile.target_batch},
                "scope_limits": ["No GPU execution or complete workflow certificate",
                                 "Unvisited branches are not reported as runtime checks",
                                 "Data reads, dependency identities, RNG chronology, independent "
                                 "original fidelity and ordinary startup gates remain external"]}
