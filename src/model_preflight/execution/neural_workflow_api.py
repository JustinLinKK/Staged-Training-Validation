"""Host-owned fresh neural phases; no candidate-supplied evidence or archive driver."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageStatus
from model_preflight.core.results import StageResult
from model_preflight.execution.neural_batch_shapes import bind_batch_shapes, prove_batch_grammar
from model_preflight.execution.neural_original_workflow import prove_original_split
from model_preflight.execution.neural_program_profile import extract_split_program_profile
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.execution.workflow import required_workflow_checks
from model_preflight.manifest.submission import submission_hash

if TYPE_CHECKING:
    from model_preflight.execution.subprocess_runner import SubprocessRunner


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("neural phases exhausted the shared startup wall-time budget")
    return remaining


def _hash_file(path: Path, deadline: float) -> str:
    _require(path.is_file(), "host identity requires a regular file: " + str(path))
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            _remaining(deadline)
            digest.update(chunk)
    return digest.hexdigest()


def _identity(request: WorkerRequest, deadline: float) -> dict[str, Any]:
    """Read actual host inputs, including complete declared directory resources."""
    _remaining(deadline)
    submission = request.manifest["resolved_submission"]
    _require(submission_hash(submission) == request.manifest["submission_contract_sha256"],
             "resolved contract identity changed")
    code = {}
    for item in submission["code_files"]:
        digest = _hash_file(Path(item["path"]), deadline)
        _require(digest == item["sha256"].removeprefix("sha256:"), "pinned source changed")
        code[item["path"]] = digest
    resources: dict[str, Any] = {}
    for item in submission["resources"]:
        path = Path(item["path"])
        if not path.exists() and not item.get("required", True):
            resources[item["name"]] = {"path": str(path), "missing": True}
            continue
        directories = None
        if path.is_dir():
            members = sorted(path.rglob("*"))
            _require(not any(member.is_symlink() for member in members),
                     "neural directory identity does not support symbolic links")
            _require(all(member.is_file() or member.is_dir() for member in members),
                     "neural directory identity requires regular files and directories")
            values = {str(member.relative_to(path)): _hash_file(member, deadline)
                      for member in members if member.is_file()}
            directories = [str(member.relative_to(path)) for member in members if member.is_dir()]
            digest = hashlib.sha256(json.dumps(
                values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        else:
            digest = _hash_file(path, deadline)
        _require(not item.get("sha256") or digest == item["sha256"].removeprefix("sha256:"),
                 "pinned resource changed: " + item["name"])
        resources[item["name"]] = {"path": str(path), "sha256": digest,
                                   "directories": directories}
        if item.get("version_file"):
            marker = Path(item["version_file"])
            resources[item["name"]]["version_file_sha256"] = _hash_file(marker, deadline)
            _require(marker.read_text().strip() == item.get("version"),
                     "resource version marker changed")
    dependencies: dict[str, Any] = {}
    for item in submission["dependencies"]:
        try:
            package = importlib.metadata.distribution(item["name"])
        except importlib.metadata.PackageNotFoundError:
            _require(not item.get("required", True), "required dependency disappeared")
            dependencies[item["name"]] = {"missing": True}
            continue
        _require(package.version == item["version"], "declared dependency version changed")
        metadata, record = package.read_text("METADATA"), package.read_text("RECORD")
        _require(metadata is not None and record is not None,
                 "dependency metadata/inventory unavailable")
        dependencies[item["name"]] = {"version": package.version,
                                      "metadata_sha256": _digest(metadata),
                                      "record_sha256": _digest(record)}
    root = Path(__file__).resolve().parents[1]
    checker = {str(path.relative_to(root)): _hash_file(path, deadline)
               for path in sorted(root.rglob("*")) if path.is_file()
               and path.suffix in {".py", ".json", ".yaml"} and "__pycache__" not in path.parts}
    target = request.manifest.get("target", {})
    profile = Path(target.get("profile", ""))
    return {"contract_sha256": request.manifest["submission_contract_sha256"],
            "manifest_sha256": _digest(request.manifest), "code_files": code,
            "resources": resources, "dependencies": dependencies, "checker_files": checker,
            "worker_python_sha256": _hash_file(Path(submission["worker"]["python_executable"]),
                                                deadline),
            "target": target, "external_target_profile_sha256":
                _hash_file(profile, deadline) if profile.is_file() else None}


def _isolated(stage: StageResult, digest: str) -> None:
    evidence = stage.evidence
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
             "phase lacks contract-bound isolated CPU execution")


def _workflow(submission: dict[str, Any], digest: str, identity: dict[str, Any],
              profile: Any, original: dict[str, Any], grammar: dict[str, Any],
              stages: dict[str, StageResult], phases: list[dict[str, Any]]) -> dict[str, Any]:
    from model_preflight.execution.startup_pipeline import required_checks

    _require(list(stages) == ["default", "native", "target"], "a fresh neural phase is missing")
    _require([phase["role"] for phase in phases] == list(stages)
             and all(phase["origin"] == "checker_host_fresh_worker"
                     and phase["identity_before_sha256"] == _digest(identity)
                     and phase["identity_after_sha256"] == _digest(identity)
                     for phase in phases), "host phase identity binding is incomplete")
    for stage in stages.values():
        _require(stage.status is StageStatus.PASS, "neural phase did not pass")
        _require(not stage.diagnostics, "neural phase has unresolved or failing diagnostics")
        _isolated(stage, digest)
    startup = stages["default"].evidence
    expected = required_checks("pytorch", submission["pipeline"])
    _require(startup.get("scope") == "declared_cpu_startup"
             and startup.get("pipeline_complete") is True
             and startup.get("required_checks") == expected
             and all(name in startup.get("completed_checks", []) for name in expected),
             "default shared-pipeline checks are incomplete")
    native = stages["native"].evidence["native_neural_workflow"]
    request = {"contract_sha256": digest, "binding": submission["workflow"]["native_program"],
               "execute_full_native": True}
    _require(native["contract_sha256"] == digest and native["native_execution_status"] == "PASS"
             and native["private_request"] == request
             and native["private_request_sha256"] == _digest(request)
             and native["original_source_equivalence"] == original,
             "native observation lacks the exact host-verified original source proof")
    observed = native["native_observations"]
    _require(observed["native_execution_status"] == "PASS"
             and observed["contract_sha256"] == digest
             and observed["source_hashes"] == profile.source_hashes
             and len(observed["program_executions"]) == 2
             and all(item["completed"] is True for item in observed["program_executions"])
             and [item["boundary"] for item in native["rng_boundaries"]]
             == ["preparation_return", "model_construction", "suffix_entry"]
             and bool(observed["output"]) and len(observed["folds"]) == profile.folds,
             "native preparation, folds, RNG chronology or complete output is missing")
    target = stages["target"].evidence["target_batch_software_check"]
    expected_resources = {identity["resources"][name]["path"]:
                          identity["resources"][name]["sha256"]
                          for name in ("labels", "test", "schema")}
    _require(target["contract_sha256"] == digest
             and target["resource_hashes"] == expected_resources,
             "target batch evidence refers to different host-verified inputs")
    shapes = bind_batch_shapes(profile, grammar, observed, target)
    names = list(dict.fromkeys([*required_workflow_checks("pytorch", submission["pipeline"]),
                               "scheduler", "checkpoint", "output"]))
    evidence = {"contract_sha256": digest, "host_identity_sha256": _digest(identity),
                "host_phases_sha256": _digest(phases), "original_source_proof": original,
                "target_shape_proof": shapes,
                "scope": "complete source-bound native CPU path plus fresh declared target-size "
                         "software witness; unvisited branches are not runtime observations"}
    return {"status": "PASS", "contract_sha256": digest,
            "scope": "fresh default/native/target CPU evidence and exact original source proof",
            "required_obligations": names,
            "obligations": [{"name": name, "status": "PASS", "evidence": evidence}
                            for name in names],
            "static_resolutions": [], "gpu_only_risks": [{
                "id": "intended_cuda_execution", "kind": "target_gpu_execution",
                "requires_gpu_execution": True,
                "behavior": "target CUDA transfers, allocator, kernels and device seeding",
                "reason": "Only the original CPU FP32 path and target-batch software were run; "
                          "the declared GPU remains unexecuted",
                "evidence": {"declared_target": identity["target"],
                             "cpu_target_shape_proof": shapes}}]}


def run_neural_workflow(runner: SubprocessRunner, request: WorkerRequest,
                        timeout_seconds: float) -> StageResult:
    """Run normal API phases with one budget and host identity checks around each child."""
    started = time.monotonic()
    deadline = started + timeout_seconds
    stages: dict[str, StageResult] = {}
    phases: list[dict[str, Any]] = []
    identity: dict[str, Any] = {}
    submission = request.manifest["resolved_submission"]
    digest = request.manifest["submission_contract_sha256"]
    result = StageResult(request.stage, StageStatus.INCONCLUSIVE)
    try:
        binding = submission.get("workflow", {}).get("native_program", {})
        _require(binding.get("kind") == "neural_training"
                 and submission["kind"] == "pytorch"
                 and submission["settings"].get("cpu_execute_full_workflow") is True
                 and submission["settings"]["precision"] == "fp32"
                 and submission["settings"]["device"].startswith("cuda")
                 and not {"_neural_native_workflow", "_neural_target_probe", "_full_workflow_only"}
                 & request.scenario.keys(), "unsupported or unauthorised neural workflow request")
        identity = _identity(request, deadline)
        profile: Any = None
        original: dict[str, Any] = {}
        grammar: dict[str, Any] = {}
        for role in ("default", "native", "target"):
            if role == "native":
                profile = extract_split_program_profile(submission)
                original = prove_original_split(submission, profile)
                grammar = prove_batch_grammar(submission, profile)
            before = _identity(request, deadline)
            _require(before == identity, "host execution identity changed before " + role)
            scenario = copy.deepcopy(request.scenario)
            if role == "native":
                scenario["_neural_native_workflow"] = {
                    "contract_sha256": digest, "binding": copy.deepcopy(binding),
                    "execute_full_native": True}
            elif role == "target":
                scenario["_neural_target_probe"] = {
                    "contract_sha256": digest, "train_batch_size": profile.target_batch,
                    "validation_batch_size": profile.target_batch * profile.validation_multiplier}
            remaining = _remaining(deadline)
            phase_start = time.monotonic()
            stage = runner._run_once(WorkerRequest(request.stage, request.manifest, scenario),
                                     remaining)
            stages[role] = stage
            phase = {"role": role, "origin": "checker_host_fresh_worker", "start": phase_start,
                     "end": time.monotonic(), "timeout_seconds": remaining,
                     "identity_before_sha256": _digest(before), "stage": stage.to_dict()}
            phases.append(phase)
            after = _identity(request, deadline)
            phase["identity_after_sha256"] = _digest(after)
            _require(after == identity, "host execution identity changed after " + role)
            if role == "default":
                result = copy.deepcopy(stage)
            if stage.status in {StageStatus.PASS, StageStatus.FAIL}:
                _isolated(stage, digest)
            if stage.status is not StageStatus.PASS:
                result.status = stage.status
                result.diagnostics = copy.deepcopy(stage.diagnostics)
                result.evidence["category"] = stage.evidence.get("category")
                _require(stage.status is not StageStatus.FAIL or (
                    stage.evidence.get("category") == "software" and any(
                        item.classification is Classification.CONFIRMED
                        and item.severity is Severity.ERROR for item in stage.diagnostics)),
                    "phase FAIL lacks reproduced candidate failure evidence")
                break
        else:
            result.evidence["workflow"] = _workflow(submission, digest, identity, profile,
                                                     original, grammar, stages, phases)
            result.evidence["workflow_isolation"] = "sequential_fresh_processes"
            _remaining(deadline)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError,
            ImportError) as exc:
        result.status = StageStatus.INCONCLUSIVE
        result.diagnostics = [Diagnostic(
            "CHK002" if isinstance(exc, TimeoutError) else "WFL001", Severity.WARNING,
            "startup", Classification.INCONCLUSIVE,
            "neural workflow evidence is incomplete: " + str(exc))]
        result.evidence["workflow"] = {"status": "INCONCLUSIVE", "contract_sha256": digest,
                                      "unresolved": [type(exc).__name__ + ": " + str(exc)]}
    result.evidence["neural_workflow_phases"] = phases
    result.evidence["neural_workflow_host_identity"] = identity
    result.duration_seconds = time.monotonic() - started
    return result
