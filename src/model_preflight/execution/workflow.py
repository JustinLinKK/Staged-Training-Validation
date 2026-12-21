"""Scoped workflow evidence; bounded startup alone is never a workflow certificate."""

from __future__ import annotations

import ast
import dis
import hashlib
import inspect
import json
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

from model_preflight.execution.call_positions import call_position
from model_preflight.execution.direct_workflow import matrix_rows_binding
from model_preflight.execution.literal_imports import LiteralImportObserver
from model_preflight.execution.native_workflow import (
    NativeProgramObserver,
    resolved_dynamic_calls,
)
from model_preflight.execution.pinned_workflow import (
    NativeBatchBinding,
    capture_native_batch,
    verify_native_batch,
)
from model_preflight.execution.split_workflow import SplitProgramObserver

_COMMON = ["data_provenance", "dataset", "transform", "collate", "model"]
_VALIDATION = ["validation_data_provenance", "validation_dataset", "validation_transform",
               "validation_collate", "validation_predict", "validation_metric"]


def required_workflow_checks(kind: str, pipeline: dict[str, Any]) -> list[str]:
    """Controller-owned minimum, including validation even when its hooks are absent."""
    return (_COMMON + (["fit", "predict", "full_fit_data", "full_validation_data"]
                       if kind == "cpu" else
                       ["optimizer", "forward", "loss", "backward", "optimizer_step"])
            + _VALIDATION + ["workflow_source", "full_workflow"])


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _call_name(node.value) + "." + node.attr
    return ""


def inspect_workflow_sources(submission: dict[str, Any]) -> dict[str, Any]:
    """Inventory pinned source and conservatively close declared local call reachability."""
    files, calls, unsupported, errors, exclusions = [], [], [], [], []
    units: dict[str, dict[str, Any]] = {}
    for item in submission["code_files"]:
        path = str(Path(item["path"]).resolve())
        try:
            content = Path(path).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != item["sha256"].removeprefix("sha256:"):
                raise ValueError("source hash differs from validated contract")
            tree = ast.parse(content, filename=path)
        except (OSError, ValueError, SyntaxError) as exc:
            errors.append({"path": path, "reason": str(exc)})
            continue
        files.append({"path": path, "sha256": digest})
        unit: dict[str, Any] = {"definitions": {}, "references": {}, "calls": []}
        units[path] = unit

        class Inventory(ast.NodeVisitor):
            owner = "<module>"

            def __init__(self, inventory: dict[str, Any], source_path: str) -> None:
                self.unit = inventory
                self.path = source_path

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.definition(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self.definition(node)

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.definition(node)

            def definition(self, node: Any) -> None:
                previous = self.owner
                name = node.name if previous == "<module>" else previous + "." + node.name
                self.unit["definitions"][name] = node
                # Decorators/defaults/bases execute when their enclosing scope executes.
                for child in ast.iter_child_nodes(node):
                    if child not in node.body:
                        self.visit(child)
                self.owner = name
                for child in node.body:
                    self.visit(child)
                self.owner = previous

            def visit_If(self, node: ast.If) -> None:
                self.visit(node.test)
                if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
                    active, inactive = (node.body, node.orelse) if node.test.value else (
                        node.orelse, node.body)
                    exclusions.append({"path": self.path, "line": node.lineno,
                                       "proof": "literal boolean branch", "value": node.test.value,
                                       "excluded_lines": [child.lineno for child in inactive]})
                    for child in active:
                        self.visit(child)
                else:
                    for child in [*node.body, *node.orelse]:
                        self.visit(child)

            def visit_Name(self, node: ast.Name) -> None:
                self.unit["references"].setdefault(self.owner, set()).add(node.id)

            def visit_Attribute(self, node: ast.Attribute) -> None:
                self.unit["references"].setdefault(self.owner, set()).add(node.attr)
                self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                self.unit["calls"].append((self.owner, node))
                self.generic_visit(node)

        Inventory(unit, path).visit(tree)
    roots: set[tuple[str, str]] = {(path, "<module>") for path in units}
    references = {**submission["pipeline"], "entrypoint": submission["entrypoint"]}
    for reference in references.values():
        filename = submission.get("callable_files", {}).get(reference)
        if filename:
            roots.add((str(Path(filename).resolve()), reference.split(":", 1)[1]))
        else:
            errors.append({"reference": reference, "reason": "callable source path missing"})
    reachable = set(roots)
    while True:
        previous = set(reachable)
        names = {name for path, owner in reachable for name in
                 units.get(path, {}).get("references", {}).get(owner, set())}
        for path, unit in units.items():
            for name in unit["definitions"]:
                if (name in names or name.rsplit(".", 1)[-1] in names
                        or any((path, parent) in reachable
                               for parent in unit["definitions"]
                               if isinstance(unit["definitions"][parent], ast.ClassDef)
                               and name.startswith(parent + "."))):
                    reachable.add((path, name))
        if reachable == previous:
            break
    for path, unit in units.items():
        for name in unit["definitions"]:
            if (path, name) not in reachable:
                exclusions.append({"path": path, "definition": name,
                                   "proof": "no local reference from declared roots/import scopes"})
        for owner, node in unit["calls"]:
            name = _call_name(node.func)
            leaf = name.rsplit(".", 1)[-1].lower()
            evidence = {"path": path, "line": node.lineno,
                        "end_line": node.end_lineno, "column": node.col_offset,
                        "end_column": node.end_col_offset, "call": name, "owner": owner}
            if (path, owner) not in reachable:
                continue
            if leaf in {"exec", "eval", "compile", "__import__", "import_module", "getattr",
                        "globals", "locals"} or name.startswith((
                            "subprocess.", "multiprocessing.", "os.system", "os.exec")):
                unsupported.append(evidence)
            obligation = None
            if isinstance(node.func, ast.Attribute) and leaf == "fit":
                obligation = "native_fit"
            elif isinstance(node.func, ast.Attribute) and leaf in {"predict", "predict_proba"}:
                obligation = "native_predict"
            elif "scheduler" in name.lower() or leaf == "step" or leaf.endswith("lr"):
                obligation = "scheduler"
            elif leaf in {"save", "load", "save_checkpoint", "load_checkpoint",
                          "save_state", "load_state_dict"}:
                obligation = "checkpoint"
            elif leaf in {"to_csv", "to_json", "to_parquet", "savetxt", "savez",
                          "dump", "write_text", "write_bytes", "write", "writelines"} or (
                leaf == "open" and any(
                    isinstance(value, ast.Constant) and isinstance(value.value, str)
                    and any(flag in value.value for flag in ("w", "a", "x", "+"))
                    for value in [*node.args[1:2],
                                  *(item.value for item in node.keywords if item.arg == "mode")]
                )
            ):
                obligation = "output"
            if obligation:
                calls.append({**evidence, "obligation": obligation})
    return {"status": "PASS" if files and not errors else "INCONCLUSIVE",
            "scope": "hash-verified AST reachability inventory; not an exhaustive path proof",
            "files": files, "relevant_calls": calls, "unsupported_dynamic_calls": unsupported,
            "roots": [list(item) for item in sorted(roots)], "exclusions": exclusions,
            "errors": errors}

def _full_rows(evidence: dict[str, Any]) -> bool:
    count = evidence.get("dataset_length")
    return (isinstance(count, int) and count > 0
            and evidence.get("sample_indices") == list(range(count)))


def workflow_evidence(
    submission: dict[str, Any], digest: str, startup: dict[str, Any],
    full: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = startup.get("workflow_source", {})
    required = required_workflow_checks(submission["kind"], submission["pipeline"])
    required += sorted({item["obligation"] for item in source.get("relevant_calls", [])})
    completed = set(startup.get("completed_checks", []))
    full_verified = bool(full and full.get("status") == "PASS"
                         and full.get("contract_sha256") == digest)
    obligations = []
    for name in required:
        passed = name in completed
        evidence: dict[str, Any] = {"scope": "bounded CPU shared pipeline", "check": name}
        if name == "full_fit_data":
            passed = "fit" in completed and _full_rows(startup)
            evidence = {"dataset_length": startup.get("dataset_length"),
                        "sample_count": len(startup.get("sample_indices", [])),
                        "scope": "all rows returned by the declared native dataset"}
        elif name == "full_validation_data":
            validation = startup.get("validation", {})
            passed = validation.get("status") == "PASS" and _full_rows(validation)
            evidence = {"dataset_length": validation.get("dataset_length"),
                        "sample_count": len(validation.get("sample_indices", [])),
                        "scope": "all rows returned by the declared held-out dataset"}
        elif name == "workflow_source":
            passed = source.get("status") == "PASS"
            evidence = source or {"reason": "source inspection absent"}
        elif name == "full_workflow":
            passed = full_verified
            evidence = full or {"reason": "native full workflow not executed or proven"}
        elif name in {"scheduler", "checkpoint", "output", "native_fit", "native_predict"}:
            expected = [item for item in source["relevant_calls"] if item["obligation"] == name]
            observed = full.get("observed_calls", []) if full else []
            passed = full_verified and all(item in observed for item in expected)
            evidence = {"required_calls": expected, "observed_calls": observed,
                        "scope": "exact pinned call sites returning during the native entrypoint"}
        if name in {"full_fit_data", "full_validation_data"} and full_verified:
            # The observer proves full fit/held-out coverage before returning PASS.
            # Its separate bounded startup probe need not repeat every native row.
            passed = True
            evidence = {"scope": "all declared rows verified in the fresh full CPU workflow",
                        "contract_sha256": digest, "source": "full_workflow"}
        obligations.append({"name": name, "status": "PASS" if passed else "INCONCLUSIVE",
                            "evidence": evidence})
    risks = []
    settings = submission.get("settings", {})
    if str(settings.get("device", "")).startswith("cuda"):
        risks.append({"kind": "target_gpu_execution", "requires_gpu_execution": True,
                      "id": "target_gpu_execution", "behavior": "native target-device execution",
                      "reason": "CPU isolation deliberately prevents target-GPU execution",
                      "evidence": {"declared_device": settings["device"],
                                   "cuda_execution": "NOT_RUN"}})
        if settings.get("precision", "fp32") != "fp32":
            risks.append({"kind": "target_precision", "requires_gpu_execution": True,
                          "id": "target_precision", "behavior": settings["precision"],
                          "reason": "bounded CPU FP32 execution does not verify target precision",
                          "evidence": {"declared_precision": settings["precision"],
                                       "observed_dtypes": startup.get("observed_dtypes", {})}})
    for name, declaration in submission.get("operators", {}).items():
        risks.append({"kind": "custom_cuda_kernel", "requires_gpu_execution": True,
                      "id": "operator:" + name, "behavior": declaration["implementation"],
                      "reason": "the CPU reference does not verify the native target kernel",
                      "evidence": {"cpu_reference": declaration["cpu_reference"],
                                   "implementation_execution": "NOT_RUN",
                                   "observations": startup.get("operators", [])}})
    return {"status": "PASS" if all(item["status"] == "PASS" for item in obligations)
            else "INCONCLUSIVE", "contract_sha256": digest,
            "scope": "declared workflow, with explicit bounded and full-entrypoint evidence",
            "required_obligations": required, "obligations": obligations,
            "gpu_only_risks": risks}


_CONTEXT_FIELDS = ("seed", "mode", "device", "precision", "batch_size", "accumulation_steps",
                   "parameters", "settings", "resources", "paths")


def _context_values(context: dict[str, Any]) -> dict[str, Any]:
    """Copy only declared execution settings, never prepared arrays/model/cache objects."""
    values = {}
    for name in _CONTEXT_FIELDS:
        value = context.get(name)
        try:
            values[name] = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
        except (TypeError, ValueError):
            values[name] = {"unsupported_context_value_type":
                            type(value).__module__ + "." + type(value).__qualname__}
    return values


def _rng_boundary() -> dict[str, Any]:
    """Observe loaded CPU RNGs without reseeding, restoring or importing absent libraries."""
    states: dict[str, Any] = {"python": random.getstate()}
    errors = []
    torch = sys.modules.get("torch")
    numpy_random = sys.modules.get("numpy.random")
    if torch is not None:
        try:
            states["torch_cpu"] = torch.get_rng_state().tolist()
        except Exception as exc:
            errors.append("torch_cpu: " + type(exc).__name__)
    if numpy_random is not None:
        try:
            state = numpy_random.get_state()
            states["numpy_legacy"] = [state[0], state[1].tolist(), int(state[2]),
                                      int(state[3]), float(state[4])]
        except Exception as exc:
            errors.append("numpy_legacy: " + type(exc).__name__)
    return {"state_sha256": {
        name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        for name, value in states.items()}, "errors": errors,
        "scope": "loaded Python/Torch CPU/NumPy legacy RNGs at this boundary only",
        "original_program_equivalence": "NOT_ESTABLISHED"}


class WorkflowObserver:
    """Observe exact shared calls without replacing candidate functions or their return values."""

    def __init__(self, state: Any, context: dict[str, Any], source: dict[str, Any],
                 submission: dict[str, Any] | None = None) -> None:
        self.state, self.context, self.source = state, context, source
        self.original_context = _context_values(context)
        self.context_changes: list[dict[str, Any]] = []
        self.rng_boundaries = {"before_preparation": _rng_boundary()}
        self.codes: dict[CodeType, str] = {}
        self.frames: dict[int, dict[str, Any]] = {}
        self.instructions: dict[CodeType, dict[int, dict[str, Any]]] = {}
        self.call_sites: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
        for call in source["relevant_calls"]:
            position = (call["line"], call["end_line"], call["column"], call["end_column"])
            self.call_sites.setdefault(call["path"], {})[position] = call
        self.filenames: dict[str, str] = {}
        self.completed: list[str] = []
        self.observed_calls: list[dict[str, Any]] = []
        self.unresolved: list[str] = []
        self.native: NativeProgramObserver | None = None
        self.split = SplitProgramObserver({item["path"]: item["sha256"]
                                           for item in source["files"]})
        self.literal_imports = LiteralImportObserver(
            source, submission.get("dependencies", []) if submission else [])
        if submission and submission.get("workflow", {}).get("native_program"):
            try:
                if submission['workflow']['native_program']['kind'] == 'cpu_refit':
                    from model_preflight.execution.refit_workflow import RefitProgramObserver

                    self.native = RefitProgramObserver(submission, context, _rng_boundary)
                else:
                    self.native = NativeProgramObserver(submission, context, _rng_boundary)
            except (OSError, ValueError, KeyError, TypeError, SyntaxError) as exc:
                self.unresolved.append("native binding unsupported: " + str(exc))
        self.validation_length: int | None = None
        self.validation_batch: Any = None
        self.validation_prediction: Any = None
        self.fit_binding: NativeBatchBinding | None = None
        self.heldout_binding: NativeBatchBinding | None = None
        self.heldout_source: dict[str, Any] = {}
        self.fit_row_ids: tuple[int, ...] = ()
        self.population_bindings: dict[str, Any] = {}
        self.metric_failure = False
        self.prediction_failure = False
        self.previous: Any = None
        self.paths = {item["path"] for item in source["files"]}
        if state is not None:
            self.bind(state)

    def bind(self, state: Any) -> None:
        self.state = state
        if self.native is not None:
            try:
                self.native.bind(state)
            except (ValueError, KeyError, TypeError) as exc:
                self.unresolved.append("native prepared binding mismatch: " + str(exc))
        else:
            try:
                if not _full_rows(state.evidence):
                    raise ValueError("preparation did not include every declared fit row")
                self.fit_row_ids = tuple(state.evidence["sample_indices"])
                self.fit_binding = capture_native_batch(
                    "fit", state.batch, state.model, self.fit_row_ids)
            except (ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
                self.unresolved.append("full prepared fit binding unavailable: " + str(exc))
        self._check_context("after_preparation", self.context)
        self.rng_boundaries["before_entrypoint"] = _rng_boundary()
        self.codes = {function.__code__: role for role, function in state.functions.items()}
        if len(self.codes) != len(state.functions):
            self.unresolved.append("aliased declared functions need distinct role evidence")

    def _check_context(self, boundary: str, context: dict[str, Any], *,
                       validation: bool = False) -> None:
        current = _context_values(context)
        for name, expected in self.original_context.items():
            if validation and name in {"mode", "batch_size"}:
                continue
            if json.dumps(current[name], sort_keys=True) != json.dumps(expected, sort_keys=True):
                self.context_changes.append({"boundary": boundary, "field": name,
                                             "declared": expected, "observed": current[name]})

    def __enter__(self) -> WorkflowObserver:
        self.previous = sys.gettrace()
        if self.previous is not None:
            self.unresolved.append("an existing trace prevents exclusive workflow observation")
        if self.native is not None:
            self.native.start()
        self.literal_imports.start()
        # CPython 3.12 enables opcode events only if a frame requests them at settrace.
        frame = sys._getframe()
        previous_opcodes = frame.f_trace_opcodes
        try:
            frame.f_trace_opcodes = True
            sys.settrace(self._trace)
        finally:
            frame.f_trace_opcodes = previous_opcodes
            del frame
        return self

    def __exit__(self, *_args: Any) -> None:
        sys.settrace(self.previous)
        self.literal_imports.stop()
        if self.native is not None:
            self.native.stop()

    def _trace(self, frame: FrameType, event: str, arg: Any) -> Any:
        try:
            return self._observe(frame, event, arg)
        except Exception as exc:
            self.unresolved.append(
                "workflow observer error: " + type(exc).__name__ + ": " + str(exc))
            sys.settrace(None)
            return None

    def _observe(self, frame: FrameType, event: str, arg: Any) -> Any:
        native_frame = self.native.observe(frame, event, arg) if self.native is not None else False
        split_frame = self.split.observe(frame, event, arg)
        # Generic/CPU observers consume call/opcode/return events, not line events.
        # A future neural delegate that consumes assignments must retain its line events.
        frame.f_trace_lines = False
        filename = frame.f_code.co_filename
        if filename not in self.filenames:
            self.filenames[filename] = str(Path(filename).resolve())
        path = self.filenames[filename]
        if path not in self.paths:
            return self._trace if native_frame or split_frame else None
        key = id(frame)
        record: dict[str, Any] | None
        if event == "call":
            if frame.f_code not in self.instructions:
                calls = self.call_sites.get(path, {})
                self.instructions[frame.f_code] = {}
                if calls:
                    for instruction in dis.get_instructions(frame.f_code):
                        position = call_position(frame.f_code, instruction)
                        if position is not None:
                            call = calls.get(position)
                            if call is not None:
                                self.instructions[frame.f_code][instruction.offset] = call
            role = self.codes.get(frame.f_code)
            if self.native is not None and role in {"fit", "predict"}:
                if not native_frame:
                    self.unresolved.append("shared role outside the pinned native site: " + role)
                self._check_context("before_" + role, self.context)
                role = None
            if (not role and not native_frame and not split_frame
                    and not self.instructions[frame.f_code]):
                return None
            record = {"role": role, "failed": False, "pending": None}
            if role:
                names = list(inspect.signature(self.state.functions[role]).parameters)
                record["arguments"] = [frame.f_locals.get(name) for name in names]
                if role in {"fit", "predict", "validation_dataset", "validation_predict",
                            "validation_metric"}:
                    arguments = record["arguments"]
                    context_index = 0 if role == "validation_dataset" else 2
                    context = arguments[context_index] if len(arguments) > context_index else None
                    if isinstance(context, dict):
                        self._check_context("before_" + role, context,
                                            validation=(role.startswith("validation_") or (
                                                role == "predict" and self.frames.get(
                                                    id(frame.f_back), {}).get("role")
                                                == "validation_predict")))
                    else:
                        self.unresolved.append(role + " has no observed execution context")
                    if role == "fit" and self.native is None:
                        try:
                            if self.fit_binding is None or len(arguments) < 3:
                                raise ValueError("full prepared fit binding is missing")
                            self.population_bindings["fit"] = {
                                **verify_native_batch(self.fit_binding, arguments[1], arguments[0],
                                                      self.fit_row_ids),
                                "row_id_scope": "indices of the declared prepared dataset",
                                "boundary": "before native fit body",
                            }
                            record["fit_bound"] = True
                        except (ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
                            self.unresolved.append("native fit population changed: " + str(exc))
                    if role == "validation_predict":
                        self._validation_population(arguments[1] if len(arguments) > 1 else None)
                    if (role in {"validation_predict", "validation_metric"}
                            and self.heldout_binding is not None):
                        try:
                            heldout_model = (arguments[0] if role == "validation_predict"
                                             else self.heldout_binding.model)
                            verify_native_batch(self.heldout_binding, arguments[1],
                                                heldout_model, tuple(range(
                                                    self.validation_length or 0)))
                            record["heldout_bound"] = True
                        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                            self.unresolved.append("native held-out population changed: "
                                                   + str(exc))
                    if role == "predict":
                        parent = self.frames.get(id(frame.f_back), {})
                        if parent.get("role") == "validation_predict":
                            expected = parent.get("arguments", [])
                            if (self.heldout_binding is not None and parent.get("heldout_bound")
                                    and len(expected) == len(arguments) == 3
                                    and all(left is right for left, right
                                            in zip(expected, arguments, strict=True))):
                                verify_native_batch(self.heldout_binding, arguments[1],
                                                    arguments[0], tuple(range(
                                                        self.validation_length or 0)))
                                record["heldout_predict_bound"] = True
                            else:
                                self.unresolved.append(
                                    "nested predict lacks its exact held-out binding")
            self.frames[key] = record
            frame.f_trace_opcodes = (frame.f_trace_opcodes
                                     or bool(self.instructions[frame.f_code]))
        record = self.frames.get(key)
        if record is None:
            return self._trace
        if event == "exception":
            record["failed"], record["pending"] = True, None
        elif event in {"opcode", "return"}:
            pending = record.pop("pending", None)
            if pending is not None and pending not in self.observed_calls:
                self.observed_calls.append(pending)
            if event == "opcode":
                record["pending"] = self.instructions[frame.f_code].get(frame.f_lasti)
            else:
                if record["role"] and not record["failed"]:
                    self._returned(record["role"], record["arguments"], arg, record)
                self.frames.pop(key, None)
        return self._trace

    def _validation_population(self, batch: Any, prediction: Any = None, *,
                               returned: bool = False) -> None:
        try:
            features = {name: value.shape[0] for name, value in batch["features"].items()}
            target_rows = batch["target"].shape[0]
            rows = {*features.values(), target_rows}
            prediction_rows: int | None = None
            if returned:
                prediction_rows = (len(prediction) if type(prediction) in {list, tuple}
                                   else prediction.shape[0])
                rows.add(prediction_rows)
            if not features or not self.validation_length or rows != {self.validation_length}:
                raise ValueError("incomplete held-out rows")
        except (TypeError, KeyError, AttributeError, IndexError, ValueError):
            self.unresolved.append("native prediction did not cover all held-out rows")
            return
        if returned:
            self.population_bindings["heldout"] = {
                "rows": self.validation_length, "feature_rows": features,
                "target_rows": target_rows, "prediction_rows": prediction_rows,
                "scope": "all rows returned by the declared held-out dataset",
            }

    def _returned(self, role: str, arguments: list[Any], result: Any,
                  record: dict[str, Any]) -> None:
        if role == "fit":
            if (not record.get("fit_bound") or self.fit_binding is None
                    or arguments[0] is not self.fit_binding.model
                    or arguments[2] is not self.context):
                self.unresolved.append("fit did not use its immutable full prepared binding")
                return
        elif role == "predict" and not record.get("heldout_predict_bound"):
            if (len(arguments) < 3 or arguments[0] is not self.state.model
                    or arguments[1] is not self.state.batch or arguments[2] is not self.context):
                self.unresolved.append(role + " did not use the full prepared state/context")
                return
        elif role == "validation_dataset":
            try:
                self.validation_length = len(result)
            except TypeError:
                self.unresolved.append("held-out dataset has no observed full length")
            if type(result).__name__ == "Rows" and self.fit_binding is not None:
                try:
                    features = list(self.state.batch["features"])
                    if len(features) != 1:
                        raise ValueError("matrix Rows requires one declared feature")
                    self.heldout_binding, self.heldout_source = matrix_rows_binding(
                        result, features[0], self.fit_binding.model,
                        {item["path"]: item["sha256"] for item in self.source["files"]})
                except (ValueError, KeyError, TypeError, RuntimeError, AttributeError) as exc:
                    self.unresolved.append("held-out dataset view is unsupported: " + str(exc))
        elif role == "validation_predict":
            fitted_model = (self.fit_binding.model if self.fit_binding is not None
                            else self.state.model)
            if len(arguments) < 3 or arguments[0] is not fitted_model:
                self.unresolved.append("held-out prediction did not use the declared fitted model")
                return
            batch = arguments[1]
            self._validation_population(batch, result, returned=True)
            if self.heldout_binding is not None:
                if not record.get("heldout_bound"):
                    self.unresolved.append("held-out prediction lacked an immutable CALL binding")
                elif "heldout" in self.population_bindings:
                    self.population_bindings["heldout"]["source_binding"] = self.heldout_source
            self.validation_batch, self.validation_prediction = batch, result
        elif role == "validation_metric":
            if (len(arguments) < 3 or arguments[0] is not self.validation_prediction
                    or arguments[1] is not self.validation_batch):
                self.unresolved.append("metric does not consume the observed held-out prediction")
                return
            import torch

            values = result if isinstance(result, Mapping) else {"value": result}
            try:
                self.metric_failure = self.metric_failure or not values or any(
                    not isinstance(name, str) or torch.as_tensor(value).ndim != 0
                    or torch.as_tensor(value).is_complex()
                    or not torch.isfinite(torch.as_tensor(value)).item()
                    for name, value in values.items())
            except (ValueError, TypeError, RuntimeError):
                self.metric_failure = True
        if role in {"predict", "validation_predict"} and "fit" not in self.completed:
            self.unresolved.append(role + " ran before the declared native fit completed")
        self.completed.append(role)

    def result(self, digest: str) -> dict[str, Any]:
        self._check_context("after_entrypoint", self.context)
        self.rng_boundaries["after_entrypoint"] = _rng_boundary()
        if self.context_changes:
            self.unresolved.append("native execution context changed from the declared settings")
        if any(item["errors"] for item in self.rng_boundaries.values()):
            self.unresolved.append("CPU RNG boundary observation was incomplete")
        required = {"entrypoint", "fit", "predict", "validation_dataset",
                    "validation_predict", "validation_metric"}
        required.update(name if name in self.state.functions else name.removeprefix("validation_")
                        for name in ("validation_transform", "validation_collate"))
        native = self.native.result() if self.native is not None else None
        split = self.split.result(self.source)
        literal_imports = self.literal_imports.result()
        dynamic = [item for item in self.source["unsupported_dynamic_calls"]
                   if item not in split["resolved_dynamic_calls"]
                   and item not in literal_imports["resolved_dynamic_calls"]]
        if native is not None:
            assert self.native is not None
            self.metric_failure = self.metric_failure or native["metric_failure"]
            self.prediction_failure = self.prediction_failure or native["prediction_failure"]
            required = {"entrypoint"}
            if native["status"] != "PASS":
                self.unresolved.append("pinned native fit/validation/output proof is incomplete")
            resolved = resolved_dynamic_calls(self.native.spec, self.source, native)
            dynamic = [item for item in dynamic if item not in resolved]
        elif set(self.population_bindings) != {"fit", "heldout"}:
            self.unresolved.append("native fit/held-out population bindings are incomplete")
        missing = sorted(required - set(self.completed))
        if dynamic:
            self.unresolved.append("dynamic code/process execution lacks a pinned workflow proof")
        if not _full_rows(self.state.evidence):
            self.unresolved.append("full entrypoint preparation did not include every training row")
        if self.source["status"] != "PASS":
            self.unresolved.append("source inventory is incomplete")
        if any(call not in self.observed_calls for call in self.source["relevant_calls"]):
            self.unresolved.append(
                "relevant scheduler/checkpoint/output call sites were not exercised")
        return {"status": "PASS" if not missing and not self.unresolved and not self.metric_failure
                else "INCONCLUSIVE", "contract_sha256": digest,
                "scope": "fresh CPU native entrypoint, original settings, full fit/heldout",
                "completed_roles": self.completed, "missing_roles": missing,
                "unresolved": self.unresolved, "observed_calls": self.observed_calls,
                "metric_failure": self.metric_failure, "native_program": native,
                "pinned_split_programs": split,
                "literal_dependency_imports": literal_imports,
                "prediction_failure": self.prediction_failure,
                "population_bindings": self.population_bindings,
                "settings_changes": self.context_changes, "rng_boundaries": self.rng_boundaries,
                "context_scope": "native settings at preparation/role/entrypoint boundaries"}
