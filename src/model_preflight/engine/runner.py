"""Controller orchestration. Candidate code is never imported here."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from model_preflight.checks.hardware import (
    load_profile,
    run_hardware_checks,
    run_target_compatibility_checks,
)
from model_preflight.checks.numeric import estimate_resources
from model_preflight.checks.source import run_static_checks
from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import (
    Classification,
    OverallStatus,
    Severity,
    StageName,
    StageStatus,
)
from model_preflight.core.exceptions import ProfileError
from model_preflight.core.policies import (
    startup_status,
    status_from_diagnostics,
)
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.engine.cache import ResultCache, cache_key
from model_preflight.engine.deadline import Deadline, PreflightTimeout
from model_preflight.engine.registry import STAGE_ORDER, validate_stage_names
from model_preflight.engine.stage import combine_stage_results
from model_preflight.engine.startup_policy import (
    bounded_startup_decision,
    inconclusive_admission,
    resolve_startup_findings,
)
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.manifest.models import Manifest
from model_preflight.version import __version__


def _hash_tree(root: Path | None) -> str:
    digest = hashlib.sha256()
    if root is None:
        return f"sha256:{digest.hexdigest()}"
    for path in sorted(root.rglob("*")):
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if (
            path.is_symlink()
            or not path.is_file()
            or any(
                part in {".git", "__pycache__", ".model-preflight-cache"}
                for part in relative.parts
            )
        ):
            continue
        digest.update(str(relative).encode("utf-8"))
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError:
            digest.update(b"<unreadable>")
    return f"sha256:{digest.hexdigest()}"


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _timed(function: Any, *args: Any, **kwargs: Any) -> StageResult:
    started = time.monotonic()
    result: StageResult = function(*args, **kwargs)
    result.duration_seconds = time.monotonic() - started
    return result


def _skipped(name: str, reason: str) -> StageResult:
    return StageResult(
        name=name,
        status=StageStatus.SKIPPED,
        evidence={"reason": reason},
    )


def _missing_evidence(result: StageResult) -> StageResult:
    result.diagnostics = [replace(
        item, classification=Classification.INCONCLUSIVE,
        evidence={**item.evidence, "original_diagnostic": item.to_dict()},
    ) if item.code == "SRC002" and item.classification is Classification.CONFIRMED
      else item for item in result.diagnostics]
    if (result.status is StageStatus.FAIL
            and status_from_diagnostics(result.diagnostics) is OverallStatus.INCONCLUSIVE):
        result.status = StageStatus.INCONCLUSIVE
    return result


def _runtime_shapes(
    startup: StageResult, submission: dict[str, Any], contract_sha256: str | None,
) -> dict[str, Any]:
    features = {name: feature for name, feature in
                submission.get("inputs", {}).get("features", {}).items()
                if None in feature.get("shape", [])}
    result: dict[str, Any] = {
        "status": "INCONCLUSIVE" if features else "NOT_APPLICABLE",
        "scope": "observed bounded startup feature shapes",
        "static_findings_changed": False, "contract_sha256": contract_sha256,
        "features": {}, "declared_features": features,
    }
    if not features:
        return result
    receipt = startup.evidence
    validation = receipt.get("validation", {})
    if (startup.status is not StageStatus.PASS
            or not contract_sha256 or receipt.get("contract_sha256") != contract_sha256
            or receipt.get("pipeline_complete") is not True
            or not isinstance(validation, dict)
            or validation.get("status") != "PASS"):
        result["reason"] = "startup and validation did not complete with a bound receipt"
        return result
    observed = receipt.get("resolved_feature_shapes", {})
    training_batch = receipt.get("batch", {})
    validation_batch = (training_batch if validation.get("scope") == "reused_real_startup_batch"
                        else validation.get("batch", {}))
    if not all(isinstance(item, dict) for item in (observed, training_batch, validation_batch)):
        result["reason"] = "observed feature metadata is incomplete"
        return result
    checked = {}
    for name, feature in features.items():
        shape = observed.get(name)
        train = training_batch.get(name, {})
        valid = validation_batch.get(name, {})
        heldout_shape = valid.get("shape")
        declared = feature["shape"]
        if (not isinstance(shape, list) or len(shape) != len(declared)
                or any(type(size) is not int or size < 1 for size in shape)
                or train.get("shape") != shape or train.get("dtype") != feature["dtype"]
                or not isinstance(heldout_shape, list) or len(heldout_shape) != len(declared)
                or any(type(size) is not int or size < 1 for size in heldout_shape)
                or valid.get("dtype") != feature["dtype"]
                or any(wanted != "batch" and (
                    actual != heldout_shape[axis] or wanted is not None and actual != wanted)
                    for axis, (actual, wanted) in enumerate(zip(shape, declared, strict=True)))):
            result["reason"] = "observed training and validation metadata do not bind all axes"
            return result
        checked[name] = {"declared_shape": declared, "training_shape": shape,
                         "validation_shape": heldout_shape, "dtype": train["dtype"],
                         "resolved_axes": {str(axis): shape[axis]
                                           for axis, wanted in enumerate(declared)
                                           if wanted is None}}
    result.update({
        "status": "PASS", "features": checked,
        "resolution": "actual preparation and model interfaces completed",
        "code_files": submission.get("code_files", []),
        "completed_checks": receipt.get("completed_checks", []),
        "data_source": submission.get("inputs", {}).get("source"),
        "sample": receipt.get("sample", {}),
        "validation_scope": validation.get("scope"),
        "heldout_separation": validation.get("heldout_separation", "NOT_ESTABLISHED"),
        "full_dataset_shapes": "NOT_ESTABLISHED",
    })
    return result


class PreflightRunner:
    def __init__(
        self,
        manifest: Manifest,
        *,
        only: set[str] | None = None,
        use_cache: bool | None = None,
        deadline: Deadline | None = None,
    ) -> None:
        self.deadline = deadline or Deadline(manifest.execution.total_timeout_seconds)
        self.completed_stages: list[StageResult] = []
        self.speculative: dict[str, Any] | None = None
        self.manifest = manifest
        self.component_mode = only is not None
        self.only = set(STAGE_ORDER) if only is None else set(only)
        validate_stage_names(self.only)
        self.use_cache = manifest.execution.cache if use_cache is None else use_cache
        # Full startup validates external resources and the worker on every invocation.
        if not self.component_mode:
            self.use_cache = False
        # Worker-local kernel bindings must be checked on every evidence-backed run.
        if manifest.execution.operator_evidence is not None:
            self.use_cache = False
        fixture_root = manifest.task.fixture_root
        if self.use_cache and fixture_root is not None and any(
            path.is_symlink() for path in fixture_root.rglob("*")
        ):
            # Linked inputs are readable by candidates but excluded from tree hashing.
            self.use_cache = False
        self.profile = ({} if not self.component_mode or manifest.candidate.kind == "cpu"
                        else load_profile(manifest))
        if self.component_mode:
            self.candidate_hash = _hash_tree(manifest.candidate.root)
        else:
            # Actual declared code hashes are verified by submission validation.
            # Do not traverse outputs, datasets or unrelated files under candidate.root.
            declaration = (manifest.submission or {}).get("code_files", [])
            self.candidate_hash = "sha256:" + hashlib.sha256(
                json.dumps(declaration, sort_keys=True).encode()).hexdigest()
        self.fixture_hash = _hash_tree(fixture_root) if self.use_cache else None
        self.subprocess = SubprocessRunner(manifest.execution)

    def _worker(
        self, stage: StageName, scenario: dict[str, Any], timeout: float
    ) -> StageResult:
        worker_manifest = self.manifest.to_dict()
        worker_manifest["_target_profile"] = self.profile
        return _missing_evidence(self.subprocess.run(
            WorkerRequest(
                stage=stage.value,
                manifest=worker_manifest,
                scenario=scenario,
            ),
            min(timeout, self.deadline.remaining()),
        ))

    def _phase(self, name: str) -> None:
        self.deadline.stage = name
        self._progress()
        self.deadline.remaining()

    def _progress(self) -> None:
        destination = os.environ.get("MODEL_PREFLIGHT_PROGRESS_PATH")
        if destination:
            path = Path(destination)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(self.timeout_report(in_progress=True).to_dict()),
                                 encoding="utf-8")
            temporary.replace(path)

    def _record_speculative(
        self, stages: list[StageResult], contract_sha256: str | None, *, eligible: bool,
    ) -> None:
        source = next((stage for stage in stages if stage.name == "static_source"), None)
        shapes = source.evidence.get("source_shapes", []) if source else []
        shape_status = (
            "NOT_APPLICABLE" if self.manifest.candidate.kind in {"cpu", "triton"} else
            "NOT_RUN" if source is None else
            "FAIL" if any(item["status"] == "FAIL" for item in shapes) else
            "PASS" if shapes and all(item["status"] == "PASS" for item in shapes) else "UNKNOWN"
        )
        self.speculative = deepcopy({
            "scope": "pre_execution_static", "candidate_id": self.manifest.candidate.id,
            "candidate_hash": self.candidate_hash, "contract_sha256": contract_sha256,
            "checker_version": __version__, "startup_certificate": False,
            "gpu_submission_recommended": False,
            "inconclusive_admission": inconclusive_admission(
                stages, supported_path=not self.component_mode),
            "next_action": "CPU_STARTUP" if eligible else "STOP",
            "elapsed_seconds": self.deadline.evidence()["elapsed_seconds"],
            "stages": [stage.to_dict() for stage in stages],
            "source_shapes": {"status": shape_status, "findings": shapes},
        })
        destination = os.environ.get("MODEL_PREFLIGHT_PROGRESS_PATH")
        if destination:
            path = Path(destination).with_suffix(".speculative.json")
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(self.speculative), encoding="utf-8")
            temporary.replace(path)

    def timeout_report(self, *, in_progress: bool = False) -> PreflightReport:
        diagnostic = Diagnostic(
            "CHK001" if in_progress else "CHK002", Severity.WARNING,
            self.deadline.stage, Classification.INCONCLUSIVE,
            (f"bounded preflight is running {self.deadline.stage}" if in_progress else
             f"total preflight budget exhausted during {self.deadline.stage}"),
        )
        stages = [*self.completed_stages, StageResult(
            self.deadline.stage, StageStatus.INCONCLUSIVE, diagnostics=[diagnostic],
            evidence={"termination_cause": "in_progress" if in_progress else "total_wall_timeout"},
        )]
        admission = inconclusive_admission(
            self.completed_stages, supported_path=not self.component_mode)
        contract = next((stage.evidence for stage in self.completed_stages
                         if stage.name == "submission_contract"), {})
        return PreflightReport(
            candidate_id=self.manifest.candidate.id, candidate_hash=self.candidate_hash,
            checker_version=__version__, overall_status=OverallStatus(admission["status"]),
            gpu_submission_recommended=admission["eligible"],
            normalized_manifest=self.manifest.to_dict(),
            stages=stages, diagnostics=[d for stage in stages for d in stage.diagnostics],
            coverage={"scope": "bounded_startup", "budget": self.deadline.evidence(),
                      "speculative": self.speculative,
                      "inconclusive_admission": admission,
                      "startup": {"certificate": False, "status": admission["status"],
                                  "contract_sha256": contract.get("contract_sha256"),
                                  "resolved_submission": contract.get("resolved_submission"),
                                  "outcome_category": "in_progress" if in_progress else "timeout"}},
        )

    def _cache_inputs(self) -> dict[str, Any]:
        evidence_hashes = {}
        if self.manifest.execution.operator_evidence is not None:
            from model_preflight.execution.operator_evidence import evidence_files

            try:
                evidence_hashes = {
                    str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in evidence_files(self.manifest.execution.operator_evidence)
                }
            except (OSError, ValueError, KeyError, TypeError):
                evidence_hashes = {"status": "unavailable"}
        return {
            "candidate_hash": self.candidate_hash,
            "fixture_hash": self.fixture_hash,
            "manifest": self.manifest.to_dict(),
            "checker_version": __version__,
            "analysis_revision": 77,
            "operator_evidence_hashes": evidence_hashes,
            "torch_version": _distribution_version("torch"),
            "triton_version": _distribution_version("triton"),
            "numpy_version": _distribution_version("numpy"),
            "profile": self.profile,
            "stages": sorted(self.only),
            "component_mode": self.component_mode,
        }

    def _run_startup(self) -> PreflightReport:
        from model_preflight.execution.startup_pipeline import required_checks
        from model_preflight.execution.target_environment import (
            target_environment_fingerprint,
        )
        from model_preflight.manifest.submission import validate_submission

        self._phase("submission_contract")
        started = time.monotonic()
        validation = validate_submission(self.manifest)
        contract_status = {
            "PASS": StageStatus.PASS, "FAIL": StageStatus.INCONCLUSIVE,
            "INCONCLUSIVE": StageStatus.INCONCLUSIVE,
            "INFRA_ERROR": StageStatus.INTERNAL_ERROR,
        }[validation.status]
        contract = StageResult(
            name=StageName.SUBMISSION_CONTRACT.value, status=contract_status,
            duration_seconds=time.monotonic() - started,
            diagnostics=[Diagnostic(
                code=issue.code, severity=Severity.ERROR,
                stage=StageName.SUBMISSION_CONTRACT.value,
                classification=(Classification.CHECKER_ERROR
                                if contract_status is StageStatus.INTERNAL_ERROR
                                else Classification.INCONCLUSIVE),
                message=issue.message,
                evidence={"category": validation.category, "path": issue.path},
            ) for issue in validation.issues],
            evidence={"category": validation.category,
                      "contract_sha256": validation.contract_sha256,
                      "resolved_submission": validation.resolved},
        )
        stages = [contract]
        self.completed_stages = stages
        required_stages = [contract]
        hardware: StageResult | None = None
        source: StageResult | None = None
        supporting_failures: list[Diagnostic] = []
        startup = _skipped(StageName.STARTUP.value, "submission contract did not pass")
        resolved = validation.resolved
        expected = required_checks(self.manifest.candidate.kind,
                                   resolved.get("pipeline", {}) if resolved else None)
        if contract.status is StageStatus.PASS and resolved is not None:
            source_manifest = self.manifest
            if not source_manifest.candidate.adapter:
                source_manifest = replace(source_manifest, candidate=replace(
                    source_manifest.candidate, adapter=resolved["entrypoint"]))
            self._phase("static_source")
            source = _missing_evidence(_timed(
                run_static_checks, source_manifest, resolved_submission=resolved))
            if (source.status is StageStatus.INTERNAL_ERROR
                    and not any(item.classification is Classification.CHECKER_ERROR
                                for item in source.diagnostics)):
                source.diagnostics.append(Diagnostic(
                    "CHK003", Severity.ERROR, "static_source", Classification.CHECKER_ERROR,
                    "source analysis failed without a complete diagnostic",
                ))
            stages.append(source)
            # Legacy adapter findings do not establish defects in the shared pipeline.
            # Declared source files must be valid before the shared pipeline can load.
            declared_files = {item["path"] for item in resolved["code_files"]}
            for item in source.diagnostics:
                source_path = Path(item.file) if item.file else None
                if source_path is not None and not source_path.is_absolute():
                    source_path = self.manifest.candidate.root / source_path
                if (item.classification is Classification.CHECKER_ERROR or (
                    item.classification is Classification.CONFIRMED
                    and item.evidence.get("pipeline_scope") == "shared_pipeline"
                ) or (
                    item.code == "SRC001" and source_path is not None
                    and str(source_path.resolve()) in declared_files
                ) or (
                    item.classification in {Classification.INCONCLUSIVE, Classification.RISK}
                    and (source_path is None or str(source_path.resolve()) in declared_files)
                )):
                    supporting_failures.append(item)
            source.evidence["startup_blocking"] = any(
                item.classification in {Classification.CONFIRMED, Classification.CHECKER_ERROR}
                for item in supporting_failures
            )
            source.evidence["contract_sha256"] = validation.contract_sha256
            if resolved["settings"]["device"].startswith("cuda"):
                target = resolved.get("target_environment")
                requirements = resolved.get("requirements")
                inferred = source.evidence.get("triton", {}).get("requirements", {})
                if inferred:
                    requirements = dict(requirements or {})
                    for section, values in inferred.items():
                        requirements[section] = [*requirements.get(section, []), *values]
                if requirements is not None and resolved["kind"] in {"pytorch", "triton"}:
                    requirements = {**requirements, "software": [
                        *requirements.get("software", []), {"name": "torch", "phase": "runtime"}]}
                self._phase("hardware")
                hardware = _timed(run_target_compatibility_checks, target, requirements)
                if target and self.manifest.target.profile not in {"unknown", "auto"}:
                    try:
                        profile = load_profile(self.manifest)
                        checked_target = hardware.evidence["target_environment"]
                        matched = (profile["compute_capability"]
                                   == checked_target.get("gpu", {}).get("compute_capability"))
                        message = (
                            "Configured target profile does not match the declared intended GPU")
                    except ProfileError as exc:
                        matched, message = False, str(exc)
                    if not matched:
                        if hardware.status is StageStatus.PASS:
                            hardware.status = StageStatus.INCONCLUSIVE
                        hardware.diagnostics.append(Diagnostic(
                            "GPU110", Severity.WARNING, "hardware", Classification.INCONCLUSIVE,
                            message, evidence={"configured_profile": self.manifest.target.profile},
                        ))
                if target and target.get("device") != "cuda":
                    hardware.status = StageStatus.FAIL
                    hardware.diagnostics.append(Diagnostic(
                        "GPU109", Severity.ERROR, "hardware", Classification.CONFIRMED,
                        "Target metadata device differs from the CUDA execution contract",
                    ))
                precision = resolved["settings"]["precision"]
                features = {item["name"] for item in (requirements or {}).get("features", [])
                            if item["operation"] == "training"}
                if (precision == "fp8" and not features.intersection(
                        {"fp8_per_tensor", "fp8_block_scaling", "mxfp8"})
                        or precision == "nvfp4" and "nvfp4" not in features):
                    if hardware.status is StageStatus.PASS:
                        hardware.status = StageStatus.INCONCLUSIVE
                    hardware.diagnostics.append(Diagnostic(
                        "GPU101", Severity.WARNING, "hardware", Classification.INCONCLUSIVE,
                        "Selected low precision requires an explicit training backend and recipe",
                    ))
                if target:
                    hardware.evidence["target_fingerprint"] = target_environment_fingerprint(target)
                hardware.evidence["contract_sha256"] = validation.contract_sha256
                hardware.evidence["declared_target_environment"] = target
                stages.append(hardware)
                required_stages.append(hardware)
            self._record_speculative(stages, validation.contract_sha256, eligible=(
                not source.evidence["startup_blocking"]
                and (hardware is None or hardware.status is StageStatus.PASS)))
            if source.evidence["startup_blocking"]:
                startup = _skipped(StageName.STARTUP.value, "declared pipeline source failed")
            elif hardware is not None and hardware.status is not StageStatus.PASS:
                startup = _skipped(StageName.STARTUP.value, "target compatibility did not pass")
            else:
                worker_manifest = self.manifest.to_dict()
                worker_manifest["resolved_submission"] = resolved
                worker_manifest["submission_contract_sha256"] = validation.contract_sha256
                startup_gate = os.environ.get("MODEL_PREFLIGHT_STARTUP_GATE")
                if startup_gate:
                    self._phase("startup_admission")
                    while not Path(startup_gate).is_file():
                        time.sleep(min(0.1, self.deadline.remaining()))
                self._phase("startup")
                startup = self.subprocess.run(WorkerRequest(
                    stage=StageName.STARTUP.value, manifest=worker_manifest,
                    scenario=self.manifest.scenarios.cpu_scenarios()[0],
                ), self.deadline.remaining())
                if startup.status is StageStatus.PASS:
                    receipt = startup.evidence
                    required = receipt.get("required_checks")
                    completed = receipt.get("completed_checks")
                    from model_preflight.execution.isolation import is_valid_isolation_evidence

                    isolation = receipt.get("isolation", {})
                    isolated = (
                        is_valid_isolation_evidence(isolation)
                        and receipt.get("cuda_execution") == "NOT_RUN"
                        and receipt.get("cuda_initialized") is False
                    )
                    complete = (
                        receipt.get("scope") == "bounded_startup"
                        and receipt.get("pipeline_complete") is True
                        and isinstance(required, list) and required == expected
                        and isinstance(completed, list)
                        and all(name in completed for name in expected)
                    )
                    startup.evidence["admission_receipt_valid"] = (
                        receipt.get("contract_sha256") == validation.contract_sha256
                        and isolated and receipt.get("scope") == "bounded_startup"
                        and type(receipt.get("pipeline_complete")) is bool
                        and required == expected and isinstance(completed, list)
                        and all(isinstance(name, str) for name in completed)
                    )
                    if (receipt.get("contract_sha256") != validation.contract_sha256
                            or not isolated):
                        startup.status = StageStatus.INTERNAL_ERROR
                        startup.diagnostics.append(Diagnostic(
                            code="CHK003", severity=Severity.ERROR, stage=StageName.STARTUP.value,
                            classification=Classification.CHECKER_ERROR,
                            message="startup receipt lacks contract or CPU isolation verification",
                        ))
                    elif not complete:
                        startup.status = StageStatus.INCONCLUSIVE
                        startup.diagnostics.append(Diagnostic(
                            code="CHK001", severity=Severity.WARNING, stage=StageName.STARTUP.value,
                            classification=Classification.INCONCLUSIVE,
                            message="required CPU startup checks were not all completed",
                            evidence={"required_checks": expected, "completed_checks": completed},
                        ))
        if self.speculative is None:
            self._record_speculative(stages, validation.contract_sha256, eligible=False)
        stages.append(startup)
        required_stages.append(startup)
        cpu_algorithm = self.manifest.candidate.kind == "cpu"
        gpu_target = (resolved["settings"]["device"].startswith("cuda") if resolved
                      else not cpu_algorithm)
        shapes = source.evidence.get("source_shapes", []) if source else []
        shape_status = (
            "NOT_APPLICABLE" if self.manifest.candidate.kind == "triton" else
            "FAIL" if any(item["status"] == "FAIL" for item in shapes) else
            "PASS" if shapes and all(item["status"] == "PASS" for item in shapes) else "UNKNOWN"
        )
        supporting_failures, resolutions = resolve_startup_findings(
            supporting_failures, startup.evidence, resolved or {}, validation.contract_sha256,
        )
        status, unresolved_startup = bounded_startup_decision(
            required_stages, supporting_failures, startup.evidence, gpu_target=gpu_target,
        )
        diagnostics = [item for stage in stages for item in stage.diagnostics]
        if unresolved_startup:
            diagnostics.append(Diagnostic(
                "CHK001", Severity.WARNING, "startup", Classification.INCONCLUSIVE,
                "bounded startup has incomplete evidence",
                evidence={"unresolved": unresolved_startup},
            ))
        category = {
            OverallStatus.PASS: "pass", OverallStatus.PASS_WITH_RISK: "gpu_execution_risk",
            OverallStatus.INCONCLUSIVE: "inconclusive", OverallStatus.FAIL: "software_failure",
        }[status]
        if status is OverallStatus.INCONCLUSIVE and (
            any(stage.status is StageStatus.INTERNAL_ERROR for stage in stages)
            or any(item.classification is Classification.CHECKER_ERROR for item in diagnostics)
        ):
            category = "checker_infrastructure_error"
        elif status is OverallStatus.FAIL and hardware is not None \
                and hardware.status is StageStatus.FAIL:
            category = "hardware_incompatibility"
        certified = status in {OverallStatus.PASS, OverallStatus.PASS_WITH_RISK}
        admission = inconclusive_admission(stages)
        if status is OverallStatus.INCONCLUSIVE:
            status = OverallStatus(admission["status"])
        elif certified and not admission["eligible"]:
            status = OverallStatus(admission["status"])
            certified = False
        coverage = {
            "scope": "bounded_startup",
            "speculative": self.speculative,
            "inconclusive_admission": admission,
            "budget": self.deadline.evidence(),
            "remaining_risks": startup.evidence.get("gpu_only_risks", []),
            "static_resolutions": resolutions,
            "startup": {
                "certificate": certified, "status": status.value,
                "scope": "bounded_startup",
                "bounded_checks_complete": startup_status(
                    [*required_stages], supporting_failures) is OverallStatus.PASS,
                "outcome_category": category, "required_checks": expected,
                "completed_checks": startup.evidence.get("completed_checks", []),
                "operator_substitutions": startup.evidence.get("operators", []),
                "triton": startup.evidence.get("triton_interpreter", {}),
                "sampling": startup.evidence.get("sampling", {}),
                "sample": startup.evidence.get("sample", {}),
                "settings_changes": startup.evidence.get("settings_changes", {}),
                "configuration": startup.evidence.get("configuration", {}),
                "reduced_workload": self.manifest.execution.reduced_workload,
                "observed_operations": startup.evidence.get("observed_operations", []),
                "contract_sha256": validation.contract_sha256,
                "resolved_submission": resolved,
                "required_stages": [stage.name for stage in required_stages],
                "supporting_stages": [source.name] if source else [],
                "unresolved_required": [stage.name for stage in required_stages
                                        if stage.status in {StageStatus.SKIPPED,
                                                            StageStatus.INCONCLUSIVE,
                                                            StageStatus.INTERNAL_ERROR}],
            },
            "source_shapes": {"status": "NOT_APPLICABLE" if cpu_algorithm else shape_status,
                              "scope": "declared shared pipeline source analysis",
                              "findings": shapes},
            "runtime_shapes": _runtime_shapes(startup, resolved or {},
                                               validation.contract_sha256),
            "validation": startup.evidence.get("validation", {"status": "NOT_RUN"}),
            "target_metadata": {"status": hardware.status.value if hardware else "NOT_APPLICABLE",
                                "scope": "selected target compatibility; no GPU execution",
                                "fingerprint": hardware.evidence.get("target_fingerprint")
                                if hardware else None},
            "cuda_execution": {"status": "NOT_RUN" if gpu_target else "NOT_APPLICABLE"},
            "stages": {stage.name: stage.status.value for stage in stages},
            "unresolved": [{"stage": item.stage, "code": item.code, "message": item.message}
                           for item in diagnostics
                           if item.classification in {Classification.INCONCLUSIVE,
                                                      Classification.CHECKER_ERROR,
                                                      Classification.RISK}],
            "unresolved_startup": unresolved_startup,
            "infrastructure_errors": [item.to_dict() for item in diagnostics
                                      if item.classification is Classification.CHECKER_ERROR],
            "resource_validation": {
                "datasets": "path availability and observed bounded reads; no full content hash",
                "code": "declared source SHA256 verified before execution",
            },
            "failure_evidence": [item.to_dict() for item in supporting_failures + [
                item for stage in required_stages for item in stage.diagnostics]
                if item.classification is Classification.CONFIRMED
                and item.severity is Severity.ERROR],
        }
        self._phase("reporting")
        return PreflightReport(
            candidate_id=self.manifest.candidate.id, candidate_hash=self.candidate_hash,
            checker_version=__version__, overall_status=status,
            gpu_submission_recommended=certified or status is OverallStatus.PASS_INCONCLUSIVE,
            gpu_check_required=gpu_target, normalized_manifest=self.manifest.to_dict(),
            stages=stages, diagnostics=diagnostics, coverage=coverage,
            environment={
                "python_version": platform.python_version(),
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(), "torch_version": _distribution_version("torch"),
                "worker_python": sys.executable,
                "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
            },
        )

    def run(self) -> PreflightReport:
        if not self.component_mode:
            try:
                return self._run_startup()
            except PreflightTimeout:
                return self.timeout_report()
        key = cache_key(self._cache_inputs())
        cache = ResultCache()
        if self.use_cache:
            cached = cache.load(key)
            if cached is not None:
                return cached

        stages: list[StageResult] = []
        self.completed_stages = stages
        by_name: dict[str, StageResult] = {}
        normal_scenario = self.manifest.scenarios.cpu_scenarios()[0]
        cpu_algorithm = self.manifest.candidate.kind == "cpu"
        selected = set(self.only)
        if not self.manifest.candidate.adapter:
            for name in STAGE_ORDER:
                if name in selected and name != StageName.HARDWARE.value:
                    result = StageResult(name, StageStatus.INCONCLUSIVE, diagnostics=[Diagnostic(
                        code="CHK001", severity=Severity.WARNING, stage=name,
                        classification=Classification.INCONCLUSIVE,
                        message=("legacy component requires candidate.adapter; run the default "
                                 "workflow to check the declared shared pipeline"),
                    )])
                    stages.append(result)
                    by_name[name] = result
                    selected.remove(name)
        if cpu_algorithm:
            for name in ("hardware", "abstract_forward", "memory"):
                if name in selected:
                    stages.append(_skipped(name, "not applicable to a CPU algorithm"))
                    selected.remove(name)

        if StageName.STATIC_SOURCE.value in selected:
            result = _missing_evidence(_timed(run_static_checks, self.manifest))
            stages.append(result)
            by_name[result.name] = result
        static_failed = (
            by_name.get(StageName.STATIC_SOURCE.value, _skipped("", "")).status
            is StageStatus.FAIL
        )

        if StageName.HARDWARE.value in selected:
            result = _timed(run_hardware_checks, self.manifest, self.profile)
            stages.append(result)
            by_name[result.name] = result

        runtime_names = {
            StageName.CONSTRUCTION.value,
            StageName.DATA_CONTRACT.value,
            StageName.ABSTRACT_FORWARD.value,
            StageName.CPU_TRAINING.value,
            StageName.VALIDATION.value,
        }
        if static_failed:
            for name in STAGE_ORDER:
                if name in selected and name in runtime_names:
                    result = _skipped(name, "static source failure prevents safe import")
                    stages.append(result)
                    by_name[name] = result
        else:
            if StageName.CONSTRUCTION.value in selected:
                result = self._worker(
                    StageName.CONSTRUCTION,
                    normal_scenario,
                    self.manifest.execution.cpu_timeout_seconds,
                )
                stages.append(result)
                by_name[result.name] = result

            if StageName.DATA_CONTRACT.value in selected:
                data_scenarios = [normal_scenario]
                largest_batch = max(self.manifest.scenarios.train_batch_sizes)
                if largest_batch != normal_scenario["batch_size"]:
                    data_scenarios.append({**normal_scenario, "batch_size": largest_batch})
                data_results = [self._worker(
                    StageName.DATA_CONTRACT, scenario,
                    self.manifest.execution.cpu_timeout_seconds,
                ) for scenario in data_scenarios]
                result = (data_results[0] if len(data_results) == 1 else
                          combine_stage_results(StageName.DATA_CONTRACT.value, data_results))
                stages.append(result)
                by_name[result.name] = result
                if result.status is StageStatus.FAIL:
                    for name in (StageName.ABSTRACT_FORWARD.value,
                                 StageName.CPU_TRAINING.value, StageName.VALIDATION.value):
                        if name in selected:
                            skipped = _skipped(name, "invalid fixture prevents dependent execution")
                            stages.append(skipped)
                            by_name[name] = skipped
                            selected.remove(name)

            if StageName.ABSTRACT_FORWARD.value in selected:
                abstract_results = [
                    self._worker(
                        StageName.ABSTRACT_FORWARD,
                        scenario,
                        max(self.manifest.execution.abstract_timeout_seconds,
                            self.manifest.execution.cpu_timeout_seconds)
                        if (self.manifest.execution.cpu_model_initialization or
                            self.manifest.execution.cpu_fixture_initialization) else
                        self.manifest.execution.abstract_timeout_seconds,
                    )
                    for scenario in self.manifest.scenarios.matrix()
                ]
                result = combine_stage_results(
                    StageName.ABSTRACT_FORWARD.value, abstract_results
                )
                stages.append(result)
                by_name[result.name] = result

            if StageName.CPU_TRAINING.value in selected:
                cpu_scenarios = self.manifest.scenarios.cpu_scenarios()
                if cpu_algorithm or self.manifest.task.drop_last:
                    cpu_scenarios = cpu_scenarios[:1]
                cpu_results = [
                    self._worker(
                        StageName.CPU_TRAINING,
                        scenario,
                        self.manifest.execution.cpu_timeout_seconds,
                    )
                    for scenario in cpu_scenarios
                ]
                result = combine_stage_results(StageName.CPU_TRAINING.value, cpu_results)
                stages.append(result)
                by_name[result.name] = result

            if StageName.VALIDATION.value in selected:
                if self.manifest.scenarios.run_validation:
                    validation_scenarios = [
                        {**scenario, "mode": "validation"}
                        for scenario in self.manifest.scenarios.cpu_scenarios()
                    ]
                    largest_batch = max(self.manifest.scenarios.train_batch_sizes)
                    if largest_batch not in {s["batch_size"] for s in validation_scenarios}:
                        validation_scenarios.append({
                            **normal_scenario, "mode": "validation", "batch_size": largest_batch,
                        })
                    validation_results = [
                        self._worker(
                            StageName.VALIDATION,
                            scenario,
                            self.manifest.execution.cpu_timeout_seconds,
                        )
                        for scenario in validation_scenarios
                    ]
                    result = (
                        combine_stage_results(StageName.VALIDATION.value, validation_results)
                        if cpu_algorithm or len(validation_results) > 1 else validation_results[0]
                    )
                else:
                    result = _skipped(
                        StageName.VALIDATION.value,
                        "scenarios.run_validation is false",
                    )
                stages.append(result)
                by_name[result.name] = result

        resource_estimate: dict[str, Any] | None = None
        if StageName.MEMORY.value in selected:
            construction = by_name.get(StageName.CONSTRUCTION.value)
            if construction is None and not static_failed:
                construction = self._worker(
                    StageName.CONSTRUCTION,
                    normal_scenario,
                    self.manifest.execution.cpu_timeout_seconds,
                )
            if construction is None or construction.status is not StageStatus.PASS:
                result = _skipped(
                    StageName.MEMORY.value,
                    "memory estimate requires successful construction",
                )
            else:
                activation_bytes = 0
                abstract = by_name.get(StageName.ABSTRACT_FORWARD.value)
                if abstract is not None:
                    activation_bytes = max(
                        (
                            int(item.get("estimated_forward_activation_bytes", 0))
                            for item in abstract.evidence.get("scenarios", [])
                        ),
                        default=0,
                    )
                result, resource_estimate = estimate_resources(
                    self.manifest,
                    self.profile,
                    construction.evidence,
                    activation_bytes,
                )
            stages.append(result)
            by_name[result.name] = result

        if cpu_algorithm:
            stages.sort(key=lambda stage: STAGE_ORDER.index(stage.name))
        abstract = by_name.get(StageName.ABSTRACT_FORWARD.value)
        abstract_scenarios = abstract.evidence.get("scenarios", []) if abstract else []
        if abstract is not None and any(s.get("requires_cpu_training") for s in abstract_scenarios):
            training = by_name.get(StageName.CPU_TRAINING.value)
            resolved = training is not None and training.status is StageStatus.PASS
            abstract.evidence["loss_validation"] = {
                "status": "PASS" if resolved else "UNKNOWN",
                "stage": StageName.CPU_TRAINING.value,
                "scope": "normal and configured partial CPU fixtures; not every GPU batch size",
            }
            if not resolved:
                abstract.diagnostics.append(Diagnostic(
                    code="CHK001", severity=Severity.WARNING,
                    stage=StageName.ABSTRACT_FORWARD.value,
                    classification=Classification.INCONCLUSIVE,
                    message="declared model metadata path requires successful CPU loss validation",
                ))
                if abstract.status is StageStatus.PASS:
                    abstract.status = StageStatus.INCONCLUSIVE
        source = by_name.get(StageName.STATIC_SOURCE.value)
        training = by_name.get(StageName.CPU_TRAINING.value)
        if (source is not None and self.manifest.execution.target_autocast
                and abstract is not None and abstract.status is StageStatus.PASS
                and training is not None and training.status is StageStatus.PASS
                and {s.get("precision", {}).get("requested") for s in abstract_scenarios}
                    >= set(self.manifest.scenarios.precision)
                and all(s.get("logical_device") == "cuda" and (
                    s.get("precision", {}).get("requested") == "fp32"
                    or s.get("precision", {}).get("autocast_enabled") is True
                ) for s in abstract_scenarios)):
            source.evidence["precision_selection_coverage"] = {
                "resolution": "target_autocast_metadata",
                "checked_precisions": list(self.manifest.scenarios.precision),
                "scope": "precision selection only; CUDA numerics untested",
                "original_findings": [d.to_dict() for d in source.diagnostics
                                      if d.code == "GPU003" and d.evidence.get(
                                          "availability_scope") == "precision_selection"],
            }
        diagnostics = [diagnostic for stage in stages for diagnostic in stage.diagnostics]
        status = status_from_diagnostics(diagnostics)
        if status is not OverallStatus.FAIL:
            status = OverallStatus.BLOCK_INCONCLUSIVE
        gpu_check_required = not cpu_algorithm
        source = by_name.get(StageName.STATIC_SOURCE.value)
        shapes = source.evidence.get("source_shapes", []) if source else []
        shape_status = (
            "FAIL" if any(s["status"] == "FAIL" for s in shapes) else
            "PASS" if shapes and all(s["status"] == "PASS" for s in shapes) else "UNKNOWN"
        )
        coverage = {
            "scope": "component_diagnostics",
            "inconclusive_admission": inconclusive_admission(stages, supported_path=False),
            "workflow_certificate": False,
            "startup": {"certificate": False, "status": "NOT_RUN",
                        "reason": "explicit stages do not validate the submission pipeline"},
            "source_shapes": {"status": "NOT_APPLICABLE" if cpu_algorithm else shape_status,
                              "scope": "supported forward shape constraints"},
            "stages": {stage.name: stage.status.value for stage in stages},
            "cuda_execution": {"status": "NOT_APPLICABLE" if cpu_algorithm else "NOT_RUN"},
            "unresolved": [{"stage": d.stage, "code": d.code, "message": d.message}
                           for d in diagnostics if d.classification in {
                               Classification.INCONCLUSIVE, Classification.CHECKER_ERROR,
                               Classification.RISK,
                           }] + [{
                               "stage": "workflow", "code": "WFL001", "message":
                               "selected components do not validate bounded submission startup",
                           }],
        }
        coverage["target_metadata"] = {
            "status": "NOT_APPLICABLE" if cpu_algorithm else (
                "PASS" if abstract_scenarios and all(
                    s.get("status") == "PASS" and s.get("logical_device") == "cuda"
                    for s in abstract_scenarios
                ) else "UNKNOWN"
            ),
            "scope": ("model.forward only; loss validated on CPU fixtures"
                      if any(s.get("metadata_path") for s in abstract_scenarios) else
                      "configured adapter paths; no numerical or kernel validation"),
        }
        training = by_name.get(StageName.CPU_TRAINING.value)
        cpu_scenarios = training.evidence.get("scenarios", []) if training else []
        coverage["precision"] = {
            "requested": list(self.manifest.scenarios.precision),
            "target_numerics": "NOT_APPLICABLE" if cpu_algorithm else "NOT_RUN",
            "target_metadata": [s["precision"] for s in abstract_scenarios if "precision" in s],
            "cpu_checks": [s["precision"] for s in cpu_scenarios if "precision" in s],
        }
        report = PreflightReport(
            candidate_id=self.manifest.candidate.id,
            candidate_hash=self.candidate_hash,
            checker_version=__version__,
            overall_status=status,
            gpu_submission_recommended=False,
            gpu_check_required=gpu_check_required,
            normalized_manifest=self.manifest.to_dict(),
            stages=stages,
            diagnostics=diagnostics,
            resource_estimate=resource_estimate,
            coverage=coverage,
            environment={
                "python_version": platform.python_version(),
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "torch_version": _distribution_version("torch"),
                "worker_python": sys.executable,
                "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
            },
        )
        if self.use_cache:
            cache.store(key, report)
        return report
