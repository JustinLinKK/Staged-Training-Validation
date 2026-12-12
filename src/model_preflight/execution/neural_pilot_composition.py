"""Private host composition of pinned, fresh NN evidence; never execute candidate code.

The receipt index is a checker-controller artifact, pinned by the caller's reviewed
run plan. Candidate-produced JSON is never an accepted evidence origin. No legacy
runtime reuse, generic exec exemption, or production admission hook is introduced.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
from typing import Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, OverallStatus, Severity, StageStatus
from model_preflight.core.policies import workflow_decision
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.execution.neural_batch_shapes import bind_batch_shapes, prove_batch_grammar
from model_preflight.execution.neural_original_workflow import (
    _pilot_submission,
    prove_original_split,
)
from model_preflight.execution.neural_program_profile import extract_split_program_profile
from model_preflight.execution.workflow import required_workflow_checks
from model_preflight.manifest.loader import load_manifest
from model_preflight.manifest.models import Manifest
from model_preflight.manifest.submission import validate_submission


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def execution_identity(manifest: Manifest) -> dict[str, Any]:
    """Capture controller identity before/after each independently isolated phase."""
    _require(load_manifest(manifest.source_path).to_dict() == manifest.to_dict(),
             "manifest file changed after it was loaded")
    checked = validate_submission(manifest)
    _require(checked.status == "PASS" and checked.resolved is not None,
             "original submission is missing or invalid")
    submission = checked.resolved
    assert submission is not None
    code = {item["path"]: _sha(Path(item["path"])) for item in submission["code_files"]}
    _require(all(code[item["path"]] == item["sha256"].removeprefix("sha256:")
                 for item in submission["code_files"]), "candidate source identity changed")
    resources = {}
    for item in submission["resources"]:
        path = Path(item["path"])
        if path.is_dir():
            _require(item["name"] == "input", "unbound optional directory resource")
            continue
        _require(path.is_file() and isinstance(item.get("sha256"), str),
                 "resource has no exact file binding")
        resources[str(path)] = _sha(path)
        _require(resources[str(path)] == item["sha256"].removeprefix("sha256:"),
                 "resource bytes changed")
    root = Path(__file__).resolve().parents[1]
    checker = {str(path.relative_to(root)): _sha(path) for path in sorted(root.rglob("*"))
               if path.is_file() and path.suffix in {".py", ".json", ".yaml"}
               and "__pycache__" not in path.parts}
    dependencies = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch"):
        distribution = importlib.metadata.distribution(name)
        metadata = distribution.read_text("METADATA")
        record = distribution.read_text("RECORD")
        _require(metadata is not None and record is not None,
                 "dependency metadata/inventory is unavailable: " + name)
        assert metadata is not None and record is not None
        dependencies[name] = {"version": distribution.version,
                              "metadata_sha256": hashlib.sha256(metadata.encode()).hexdigest(),
                              "record_sha256": hashlib.sha256(record.encode()).hexdigest()}
    reconstruction = Path(submission["code_root"]) / "reconstruction.json"
    _require(reconstruction.is_file(), "independent fidelity input is missing")
    profile = Path(manifest.target.profile)
    _require(profile.is_file(), "intended GPU profile must be an exact local file")
    python = submission["worker"]["python_executable"]
    return {"contract_sha256": checked.contract_sha256,
            "manifest_sha256": _digest(manifest.to_dict()),
            "manifest_file": {"path": str(manifest.source_path),
                              "sha256": _sha(manifest.source_path)}, "code_files": code,
            "resources": resources, "checker_source_files": checker,
            "worker_python": python, "worker_python_sha256": _sha(Path(python)),
            "dependencies": dependencies,
            "fidelity_input_files": {str(reconstruction): _sha(reconstruction)},
            "target_profile_files": {str(profile): _sha(profile)}}


def load_receipts(index_path: Path, index_sha256: str,
                  expected_identity: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a caller-pinned host index after all phases finish; no phase is launched here.

    The parent must record each identity before AND after that phase, use a fresh
    isolated worker, and pin this index from its own controller receipt. A candidate
    cannot supply or choose the index. Artifact hashes alone do not prove execution.
    """
    _require(_sha(index_path) == index_sha256, "host receipt index changed")
    index = json.loads(index_path.read_text())
    _require(index["origin"] == "checker_host" and index["status"] == "COMPLETE"
             and isinstance(index["run_id"], str) and bool(index["run_id"]),
             "host execution receipt is incomplete")
    phases = index["phases"]
    roles = ["default", "native", "target", "fidelity"]
    _require(list(phases) == roles and index.get("phase_order") == roles,
             "composition requires exactly four evidence phases")
    controller = index["controller"]
    _require(_sha(Path(controller["path"])) == controller["sha256"],
             "host controller changed")
    results = {}
    previous_end = None
    artifact_paths = set()
    for role, phase in phases.items():
        _require(phase["execution"] == "fresh_cpu" and phase["run_id"] == index["run_id"]
                 and phase["identity_before"] == expected_identity
                 and phase["identity_after"] == expected_identity
                 and phase["exit_code"] == 0,
                 "phase identity or successful process completion is missing: " + role)
        _require(isinstance(phase["start"], (int, float))
                 and isinstance(phase["end"], (int, float))
                 and phase["end"] >= phase["start"]
                 and (previous_end is None or phase["start"] >= previous_end),
                 "host phases are not sequential completed observations")
        previous_end = phase["end"]
        producer = phase["producer"]
        _require(_sha(Path(producer["path"])) == producer["sha256"],
                 "phase producer changed: " + role)
        _require(role == "fidelity" or producer == controller,
                 "phase producer differs from the pinned controller: " + role)
        artifact = phase["artifact"]
        path = Path(artifact["path"])
        _require(path == index_path.parent / (role + ".json") and path not in artifact_paths,
                 "phase artifact is not its distinct host-owned result: " + role)
        artifact_paths.add(path)
        _require(_sha(path) == artifact["sha256"], "phase artifact changed: " + role)
        results[role] = json.loads(path.read_text())
    return results, {"path": str(index_path), "sha256": index_sha256,
                     "run_id": index["run_id"], "phases": phases,
                     "identity": expected_identity}


def _isolated(evidence: dict[str, Any], digest: str) -> None:
    isolation = evidence.get("isolation", {})
    names = ("mnt", "pid", "net", "user")
    namespaces = isolation.get("namespaces", {})
    _require(type(namespaces) is dict and set(namespaces) == set(names)
             and all(type(namespaces[name]) is str
                     and re.fullmatch(rf"{name}:\[[1-9][0-9]*\]", namespaces[name])
                     for name in names),
             "phase lacks exact kernel namespace identities")
    host = {name: os.readlink(f"/proc/self/ns/{name}") for name in names}
    _require(all(re.fullmatch(rf"{name}:\[[1-9][0-9]*\]", host[name])
                 and namespaces[name] != host[name] for name in names),
             "phase namespace identities do not establish host separation")
    _require(evidence.get("contract_sha256") == digest
             and evidence.get("cuda_execution") == "NOT_RUN"
             and evidence.get("cuda_initialized") is False
             and isolation.get("backend") == "bubblewrap"
             and isolation.get("gpu_devices") == [] and isolation.get("network") == "isolated"
             and isolation.get("inputs") == "read_only" and isolation.get("writes") == "private",
             "phase lacks exact contract and fresh CPU-isolation evidence")


def _native_proof(profile: Any, submission: dict[str, Any], digest: str,
                  stage: StageResult) -> dict[str, Any]:
    _isolated(stage.evidence, digest)
    receipt = stage.evidence["native_neural_workflow"]
    _require(isinstance(receipt, dict), "native workflow receipt must be a mapping")
    assert isinstance(receipt, dict)
    request = receipt["private_request"]
    _require(receipt["contract_sha256"] == digest
             and receipt["native_execution_status"] == "PASS"
             and request == {"contract_sha256": digest,
                             "binding": submission["workflow"]["native_program"],
                             "execute_full_native": True}
             and receipt["private_request_sha256"] == _digest(request),
             "native execution is incomplete or bound to a different request")
    original = prove_original_split(submission, profile)
    _require(receipt["original_source_equivalence"] == original,
             "native source preservation proof differs from current pinned source")
    observed = receipt["native_observations"]
    _require(observed["native_execution_status"] == "PASS"
             and observed["contract_sha256"] == digest
             and observed["source_hashes"] == profile.source_hashes
             and len(observed["program_executions"]) == 2
             and all(item["completed"] is True for item in observed["program_executions"])
             and [item["boundary"] for item in receipt["rng_boundaries"]]
             == ["preparation_return", "model_construction", "suffix_entry"],
             "complete original preparation/suffix or RNG boundary evidence is missing")
    _require(bool(observed["output"]) and len(observed["folds"]) == profile.folds,
             "native output or fold completion was not observed")
    return receipt


def compose_pilot(manifest: Manifest, binding: dict[str, Any],
                  records: dict[str, Any], provenance: dict[str, Any]) -> PreflightReport:
    """Compose verified host records, preserving failures and every unresolved CPU gap."""
    report = PreflightReport.from_dict(records["default"])
    report = copy.deepcopy(report)
    native = StageResult.from_dict(records["native"].get("stage", records["native"]))
    target = StageResult.from_dict(records["target"].get("stage", records["target"]))
    fidelity = records["fidelity"]
    unresolved: list[str] = []
    stages = {stage.name: stage for stage in report.stages}
    required = [stages.get(name) for name in ("submission_contract", "hardware", "startup")]
    # Raw native/target candidate errors remain independent failure evidence, even
    # when another artifact cannot support a successful composition.
    diagnostics = [item for stage in (native, target) for item in stage.diagnostics]
    diagnostics += [Diagnostic.from_dict(item)
                    for item in report.coverage.get("failure_evidence", [])]
    diagnostics += [item for item in report.diagnostics
                    if item.code != "WFL001"
                    and item.classification in {Classification.INCONCLUSIVE,
                                                Classification.CHECKER_ERROR, Classification.RISK}]
    workflow: dict[str, Any] = {}
    digest = None
    required_names: list[str] = []
    identity_bound = False
    try:
        checked = validate_submission(manifest)
        _require(checked.status == "PASS" and checked.resolved is not None,
                 "submission contract is missing or invalid")
        digest = checked.contract_sha256
        _require(isinstance(digest, str), "validated contract has no identity")
        assert checked.resolved is not None and isinstance(digest, str)
        submission = _pilot_submission(checked.resolved, binding)
        current = execution_identity(manifest)
        verified_records, verified_provenance = load_receipts(
            Path(provenance["path"]), provenance["sha256"], current)
        _require(verified_records == records and verified_provenance == provenance,
                 "composition inputs differ from the pinned host receipt index")
        _require(provenance["identity"] == current
                 and report.normalized_manifest == manifest.to_dict()
                 and report.candidate_id == manifest.candidate.id,
                 "default checks or host evidence refer to a different job")
        _require(set(provenance["phases"]) == {"default", "native", "target", "fidelity"}
                 and all(phase["identity_before"] == current
                         and phase["identity_after"] == current
                         and phase["execution"] == "fresh_cpu"
                         for phase in provenance["phases"].values()),
                 "host phases are not bound to one unchanged fresh execution identity")
        identity_bound = True
        _require(report.coverage.get("scope") == "declared_workflow"
                 and report.coverage["startup"]["contract_sha256"] == digest
                 and report.coverage["startup"]["bounded_checks_complete"] is True,
                 "default component-only or incomplete startup cannot certify the job")
        source = stages.get("static_source")
        _require(source is not None and source.status is StageStatus.PASS
                 and report.coverage["source_shapes"]["status"] == "PASS",
                 "source CPU obligations remain unresolved")
        _require(submission["kind"] == "pytorch"
                 and submission["settings"]["device"].startswith("cuda")
                 and submission["settings"]["precision"] == "fp32",
                 "private composition supports the declared FP32 CUDA-target neural pilot")
        _isolated(stages["startup"].evidence, digest)
        profile = extract_split_program_profile(submission)
        native_receipt = _native_proof(profile, submission, digest, native)
        _require(native.status in {StageStatus.PASS, StageStatus.INCONCLUSIVE}
                 and target.status is StageStatus.PASS, "fresh native or target phase did not pass")
        _isolated(target.evidence, digest)
        target_receipt = target.evidence["target_batch_software_check"]
        _require(target_receipt["contract_sha256"] == digest
                 and target_receipt["resource_hashes"] == current["resources"],
                 "target evidence input identity differs")
        required_fidelity = ("candidate_preserved", "full_datasets_equal", "initial_weights_equal",
                             "updated_weights_equal", "scheduler_state_equal", "predictions_equal",
                             "metric_equal")
        _require(fidelity.get("status") == "PASS" and fidelity.get("contract_sha256") == digest
                 and all(fidelity.get(name) is True for name in required_fidelity)
                 and fidelity.get("cuda_initialized") is False,
                 "independent original-source fidelity is incomplete")
        first = native_receipt["native_observations"]["folds"][0]["construction"]["dataset_rows"]
        _require(fidelity["training_rows"] == first["train_loader"]
                 and fidelity["validation_rows"] == first["valid_loader"]
                 and fidelity["training_samples"] == submission["settings"]["cpu_batch_size"]
                 and fidelity["validation_samples"]
                 == submission["settings"]["cpu_validation_batch_size"],
                 "independent fidelity used a different native split or bounded witness")
        grammar = prove_batch_grammar(submission, profile)
        shapes = bind_batch_shapes(profile, grammar, native_receipt["native_observations"],
                                   target_receipt)
        required_names = required_workflow_checks("pytorch", submission["pipeline"])
        required_names += [name for name in ("scheduler", "checkpoint", "output")
                           if name not in required_names]
        obligations = [{"name": name, "status": "PASS", "evidence": {
            "contract_sha256": digest, "host_index_sha256": provenance["sha256"],
            "phase_artifacts": {role: phase["artifact"]
                                for role, phase in provenance["phases"].items()},
            "original_source_proof_sha256": _digest(native_receipt["original_source_equivalence"]),
            "target_shape_proof_sha256": _digest(shapes),
        }} for name in required_names]
        workflow = {"status": "PASS", "contract_sha256": digest,
                    "scope": "complete unchanged native CPU workflow, current default checks, "
                    "independent original-AST fidelity and all derived target batch/tail shapes",
                    "required_obligations": required_names, "obligations": obligations,
                    "original_source_proof": native_receipt["original_source_equivalence"],
                    "target_shape_proof": shapes,
                    "static_resolutions": [], "gpu_only_risks": [{
                        "id": "intended_cuda_execution", "kind": "target_gpu_execution",
                        "requires_gpu_execution": True,
                        "behavior": "target CUDA transfers, allocator, kernels and device seeding",
                        "reason": "CPU mapping and metadata compatibility passed; intended GPU "
                        "execution, capacity and backend behavior have not been exercised",
                        "evidence": {"target_metadata": report.coverage["target_metadata"],
                                     "cpu_target_shape_proof": shapes},
                    }]}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError,
            OSError, ImportError) as exc:
        unresolved.append(type(exc).__name__ + ": " + str(exc))
    if not identity_bound:
        # A failure belonging to another/unbound job cannot reject this candidate.
        required, diagnostics = [None], []
    status, gaps = workflow_decision(required, diagnostics, workflow, digest, required_names,
                                     unresolved, gpu_target=True)
    # Preserve the exact old reports and static findings in the composition evidence.
    # Only the generic absent-workflow summary is superseded after the proof above.
    report.diagnostics = [item for item in report.diagnostics if item.code != "WFL001"]
    report.diagnostics.extend(item for stage in (native, target) for item in stage.diagnostics)
    if not identity_bound:
        report.diagnostics = []
    if gaps:
        report.diagnostics.append(Diagnostic(
            "WFL001", Severity.WARNING, "workflow", Classification.INCONCLUSIVE,
            "private neural workflow composition lacks required evidence",
            evidence={"unresolved": gaps}))
    report.overall_status = status
    report.gpu_submission_recommended = status in {OverallStatus.PASS, OverallStatus.PASS_WITH_RISK}
    report.gpu_check_required = True
    report.coverage.update({"workflow": workflow,
                            "workflow_certificate": report.gpu_submission_recommended,
                            "required_workflow_obligations": required_names,
                            "remaining_risks": workflow.get("gpu_only_risks", []),
                            "unresolved_workflow": gaps, "static_resolutions": [],
                            "composition": {"host_provenance": provenance,
                                            "original_records": records,
                                            "scope": "private staged pilot; no production hook"}})
    report.coverage["unresolved"] = [
        {"stage": item.stage, "code": item.code, "message": item.message}
        for item in report.diagnostics
        if item.classification in {Classification.INCONCLUSIVE, Classification.CHECKER_ERROR,
                                   Classification.RISK}]
    report.coverage["infrastructure_errors"] = [
        item.to_dict() for item in report.diagnostics
        if item.classification is Classification.CHECKER_ERROR]
    category = {OverallStatus.PASS: "pass", OverallStatus.PASS_WITH_RISK: "gpu_execution_risk",
                OverallStatus.FAIL: "software_failure", OverallStatus.INCONCLUSIVE: "inconclusive"}
    if status is OverallStatus.FAIL and stages.get("hardware") is not None \
            and stages["hardware"].status is StageStatus.FAIL:
        category[status] = "hardware_incompatibility"
    if status is OverallStatus.INCONCLUSIVE and report.coverage["infrastructure_errors"]:
        category[status] = "checker_infrastructure_error"
    report.coverage.setdefault("startup", {}).update({
                                       "certificate": report.gpu_submission_recommended,
                                       "status": status.value,
                                       "outcome_category": category[status]})
    return report
