import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageStatus
from model_preflight.core.results import StageResult
from model_preflight.engine.runner import PreflightRunner
from model_preflight.manifest import load_manifest
from model_preflight.reporting.json_report import validate_report
from model_preflight.reporting.junit_report import write_junit
from model_preflight.reporting.text_report import render_text

FIXTURES = Path(__file__).parents[1] / "fixtures"
CHECKS = ["data_provenance", "dataset", "transform", "collate", "model",
          "forward", "loss", "backward", "optimizer_step",
          "validation_data_provenance", "validation_predict", "validation_loss"]


@pytest.fixture
def startup_runner(monkeypatch):
    from model_preflight.manifest import submission

    manifest = load_manifest(FIXTURES / "valid.yaml")
    manifest = replace(manifest, target=replace(manifest.target, profile="unknown"))
    runner = PreflightRunner(manifest)
    code_path = str(manifest.candidate.root / "preflight_adapter.py")
    resolved = {"version": 1, "entrypoint": "preflight_adapter:entrypoint", "kind": "pytorch",
                "code_root": str(manifest.candidate.root),
                "callable_files": {"preflight_adapter:entrypoint": code_path},
                "worker": {"id": "test", "environment_id": "test", "python_executable": "/python",
                           "python_version": "3.11.0"},
                "dependencies": [], "resources": [],
                "paths": {name: str(manifest.candidate.root) for name in
                          ("workdir", "output_dir", "scratch_dir")},
                "inputs": {"source": "files", "features": {
                    "x": {"shape": ["batch", 2], "dtype": "float32"}}, "target": None},
                "settings": {"device": "cuda", "precision": "fp32", "seed": 0,
                             "train_batch_size": 2, "cpu_batch_size": 1, "parameters": {}},
                "pipeline": {name: "preflight_adapter:entrypoint" for name in
                             ("dataset", "transform", "collate", "model", "optimizer",
                              "forward", "loss")},
                "requirements": {}, "target_environment": {
                    "device": "cuda", "gpu": {"compute_capability": "12.0"},
                    "platform": {"os": "linux"}, "software": {
                        "driver": "621.47", "cuda_runtime": "13.0",
                        "torch": "2.11.0", "torch_cuda_build": "13.0"}},
                "code_files": [{"path": code_path,
                                "sha256": "2" * 64}]}
    validation = SimpleNamespace(status="PASS", category=None, issues=(), resolved=resolved,
                                 contract_sha256=submission.submission_hash(resolved))
    source = StageResult("static_source", StageStatus.PASS,
                         evidence={"source_shapes": [{"status": "PASS"}],
                                   "python_files": [code_path],
                                   "source_scope":
                                   "declared code files and actual shared pipeline"})
    monkeypatch.setattr("model_preflight.engine.runner.run_static_checks",
                        lambda manifest, **kwargs: source)
    monkeypatch.setattr("model_preflight.execution.target_environment.verify_target_environment",
                        lambda submission: None)
    startup = StageResult("startup", StageStatus.PASS, evidence={
        "scope": "bounded_startup", "pipeline_complete": True,
        "required_checks": CHECKS.copy(), "completed_checks": CHECKS.copy(),
        "contract_sha256": validation.contract_sha256,
        "cuda_execution": "NOT_RUN", "cuda_initialized": False,
        "isolation": {"backend": "bubblewrap", "gpu_devices": [], "network": "isolated",
                      "inputs": "read_only", "writes": "private",
                      "namespaces": {name: "private" for name in ("mnt", "pid", "net", "user")}},
    })
    startup.evidence["gpu_only_risks"] = []
    requests = []

    def validate(manifest):
        if validation.resolved is not None:
            original = validation.contract_sha256
            validation.contract_sha256 = submission.submission_hash(validation.resolved)
            if startup.evidence.get("contract_sha256") == original:
                startup.evidence["contract_sha256"] = validation.contract_sha256
        return validation

    monkeypatch.setattr(submission, "validate_submission", validate)

    def run(request, timeout):
        requests.append(request)
        return startup

    monkeypatch.setattr(runner.subprocess, "run", run)
    return runner, validation, source, startup, requests


def test_default_missing_contract_fails_before_candidate_import(monkeypatch):
    runner = PreflightRunner(load_manifest(FIXTURES / "valid.yaml"))
    monkeypatch.setattr(runner.subprocess, "run", lambda *args: pytest.fail("candidate imported"))
    report = runner.run()
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert report.coverage["startup"]["outcome_category"] == "inconclusive"
    assert not report.coverage["startup"]["certificate"]
    assert not report.gpu_submission_recommended
    assert any(item.code == "SUB001" for item in report.diagnostics)
    assert report.coverage["speculative"]["next_action"] == "STOP"
    assert report.coverage["speculative"]["source_shapes"]["status"] == "NOT_RUN"
    validate_report(report)


def test_cpu_preflight_does_not_discover_or_refresh_local_gpus(startup_runner, monkeypatch):
    runner, validation, _, _, requests = startup_runner
    validation.resolved["target_environment"]["gpu"] = {"name": "NVIDIA GeForce RTX 5090"}
    for name in ("verify_target_environment", "collect_target_environment"):
        monkeypatch.setattr("model_preflight.execution.target_environment." + name,
                            lambda *args: pytest.fail("local GPU query during CPU preflight"))
    report = runner.run()
    assert report.overall_status.value == "PASS", report.to_dict()
    assert len(requests) == 1


def test_junit_keeps_supporting_findings_without_rejecting_completed_startup(
    startup_runner, tmp_path,
):
    runner, _, source, _, _ = startup_runner
    source.status = StageStatus.FAIL
    source.diagnostics.append(Diagnostic(
        "SHP001", Severity.ERROR, "static_source", Classification.CONFIRMED,
        "unused legacy adapter mismatch", evidence={"backend": "source_shapes"},
    ))
    report = runner.run()
    output = tmp_path / "report.xml"
    write_junit(report, output)
    suite = ElementTree.parse(output).getroot()
    assert suite.attrib["failures"] == "0"
    assert "Supporting coverage only" in output.read_text()
    assert report.stages[1].status is StageStatus.FAIL


@pytest.mark.parametrize(("code", "classification", "backend"), [
    ("GPU003", Classification.INCONCLUSIVE, None),
    ("SRC002", Classification.CONFIRMED, None),
    ("SHP001", Classification.CONFIRMED, "source_shapes"),
    ("SRC_ADAPTER_SIGNATURE001", Classification.CONFIRMED, "adapter_signature"),
])
def test_supporting_adapter_or_cuda_findings_do_not_replace_startup_evidence(
    startup_runner, code, classification, backend,
):
    runner, validation, source, _, requests = startup_runner
    finding = Diagnostic(code, Severity.ERROR, "static_source", classification,
                         "supporting finding", evidence={"backend": backend})
    source.diagnostics.append(finding)
    source.status = (StageStatus.INCONCLUSIVE if classification is Classification.INCONCLUSIVE
                     else StageStatus.FAIL)
    report = runner.run()
    unresolved = code in {"GPU003", "SRC002"}
    assert report.overall_status.value == ("PASS_INCONCLUSIVE" if unresolved else "PASS")
    assert report.coverage["startup"]["certificate"] is not unresolved
    assert report.coverage["source_shapes"]["status"] == "PASS"
    assert report.coverage["cuda_execution"]["status"] == "NOT_RUN"
    assert any(item == finding or item.evidence.get("original_diagnostic") == finding.to_dict()
               for item in report.diagnostics)
    assert requests[0].stage == "startup"
    assert requests[0].manifest["resolved_submission"] == report.coverage["startup"][
        "resolved_submission"]
    assert requests[0].manifest["submission_contract_sha256"] == validation.contract_sha256
    validate_report(report)


@pytest.mark.parametrize(("field", "value"), [
    ("pipeline_complete", False), ("pipeline_complete", "true"),
    ("required_checks", []), ("completed_checks", CHECKS[:-1]),
    ("completed_checks", []), ("scope", "legacy_adapter"),
])
def test_incomplete_required_receipt_never_passes(startup_runner, field, value):
    runner, _, _, startup, _ = startup_runner
    startup.evidence[field] = value
    report = runner.run()
    provisional = field == "completed_checks" or field == "pipeline_complete" and value is False
    assert report.overall_status.value == (
        "PASS_INCONCLUSIVE" if provisional else "BLOCK_INCONCLUSIVE")
    assert not report.coverage["startup"]["certificate"]
    assert report.gpu_submission_recommended is provisional
    assert report.coverage["startup"]["unresolved_required"] == ["startup"]


def test_changed_contract_receipt_is_infrastructure_error(startup_runner):
    runner, _, _, startup, _ = startup_runner
    startup.evidence["contract_sha256"] = "sha256:" + "0" * 64
    report = runner.run()
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert report.coverage["startup"]["outcome_category"] == "checker_infrastructure_error"


def _dynamic_shape_receipt(validation, startup, *, reused=False):
    from model_preflight.execution.startup_pipeline import required_checks

    validation.resolved["inputs"] = {"source": "files", "features": {
        "x": {"shape": ["batch", None], "dtype": "float32"}}, "target": None}
    if not reused:
        validation.resolved["pipeline"]["validation_dataset"] = "candidate:validation_dataset"
    checks = required_checks("pytorch", validation.resolved["pipeline"])
    startup.evidence.update({
        "required_checks": checks, "completed_checks": checks.copy(),
        "resolved_feature_shapes": {"x": [2, 7]},
        "batch": {"x": {"shape": [2, 7], "dtype": "float32"}},
        "validation": {"status": "PASS",
                       "scope": "reused_real_startup_batch" if reused else
                                "declared_validation_batch",
                       "batch": {"x": {"shape": [1, 7], "dtype": "float32"}}},
    })


@pytest.mark.parametrize("reused", [False, True])
def test_runtime_width_resolution_preserves_raw_static_unknown(startup_runner, reused):
    runner, validation, source, startup, requests = startup_runner
    _dynamic_shape_receipt(validation, startup, reused=reused)
    finding = {"status": "UNKNOWN", "reason": "declared batch contains unresolved dimensions"}
    source.evidence["source_shapes"] = [finding]
    report = runner.run()
    observed = report.coverage["runtime_shapes"]
    assert observed["status"] == "PASS"
    assert observed["features"]["x"]["resolved_axes"] == {"1": 7}
    assert observed["features"]["x"]["training_shape"] == [2, 7]
    assert observed["features"]["x"]["validation_shape"] == ([2, 7] if reused else [1, 7])
    assert observed["contract_sha256"] == validation.contract_sha256
    assert observed["code_files"] == validation.resolved["code_files"]
    assert observed["full_dataset_shapes"] == "NOT_ESTABLISHED"
    assert report.coverage["source_shapes"]["status"] == "UNKNOWN"
    assert report.coverage["source_shapes"]["findings"] == [finding]
    assert report.coverage["speculative"]["source_shapes"] == {
        "status": "UNKNOWN", "findings": [finding]}
    assert len(requests) == 1
    validate_report(report)


@pytest.mark.parametrize("missing", [
    "startup_failed", "completed_check", "contract_binding", "observed_shape",
    "validation_width", "validation_dtype", "validation_status",
])
def test_runtime_width_resolution_requires_completed_bound_interfaces(startup_runner, missing):
    runner, validation, _, startup, _ = startup_runner
    _dynamic_shape_receipt(validation, startup)
    if missing == "startup_failed":
        startup.status = StageStatus.FAIL
    elif missing == "completed_check":
        startup.evidence["completed_checks"].remove("forward")
    elif missing == "contract_binding":
        startup.evidence["contract_sha256"] = "sha256:" + "0" * 64
    elif missing == "observed_shape":
        startup.evidence["resolved_feature_shapes"] = {}
    elif missing == "validation_width":
        startup.evidence["validation"]["batch"]["x"]["shape"] = [1, 8]
    elif missing == "validation_dtype":
        startup.evidence["validation"]["batch"]["x"]["dtype"] = "float64"
    else:
        startup.evidence["validation"]["status"] = "FAIL"
    report = runner.run()
    assert report.coverage["runtime_shapes"]["status"] == "INCONCLUSIVE"
    assert report.coverage["runtime_shapes"]["features"] == {}


def test_total_deadline_includes_final_report_construction(startup_runner, monkeypatch):
    runner, _, _, startup, _ = startup_runner
    clock = [runner.deadline.started + 299]
    monkeypatch.setattr("model_preflight.engine.deadline.time.monotonic", lambda: clock[0])
    timeouts = []

    def run(request, timeout):
        timeouts.append(timeout)
        clock[0] = runner.deadline.started + 300
        return startup

    monkeypatch.setattr(runner.subprocess, "run", run)
    report = runner.run()
    assert timeouts == [1]
    assert report.overall_status.value == "PASS_INCONCLUSIVE"
    assert report.coverage["budget"]["hard_limit_seconds"] == 300
    assert report.coverage["budget"]["current_stage"] == "reporting"
    assert report.gpu_submission_recommended is True
    assert report.coverage["startup"]["certificate"] is False


@pytest.mark.parametrize("permit", [False, True])
def test_startup_gate_keeps_static_snapshot_visible_without_spawning_early(
    startup_runner, monkeypatch, tmp_path, permit,
):
    runner, _, _, _, requests = startup_runner
    gate = tmp_path / "startup.permit"
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("MODEL_PREFLIGHT_STARTUP_GATE", str(gate))
    monkeypatch.setenv("MODEL_PREFLIGHT_PROGRESS_PATH", str(progress))
    clock = [runner.deadline.started]
    monkeypatch.setattr("model_preflight.engine.deadline.time.monotonic", lambda: clock[0])
    waits = []

    def wait(seconds):
        waits.append(seconds)
        assert not requests
        snapshot = json.loads(progress.with_suffix(".speculative.json").read_text())
        assert snapshot["next_action"] == "CPU_STARTUP"
        assert json.loads(progress.read_text())["coverage"]["budget"]["current_stage"] == (
            "startup_admission")
        if permit:
            gate.touch()
            clock[0] += seconds
        else:
            clock[0] = runner.deadline.started + 300

    monkeypatch.setattr("model_preflight.engine.runner.time.sleep", wait)
    report = runner.run()
    assert waits == [0.1]
    assert len(requests) == (1 if permit else 0)
    assert report.overall_status.value == ("PASS" if permit else "PASS_INCONCLUSIVE")
    if not permit:
        assert report.coverage["budget"]["current_stage"] == "startup_admission"
        assert report.gpu_submission_recommended is True


def test_api_preserves_startup_admission_as_timeout_stage(startup_runner, monkeypatch):
    from model_preflight import api

    runner, _, _, _, _ = startup_runner
    runner.deadline.stage = "startup_admission"
    expected = runner.timeout_report()
    monkeypatch.setattr(api, "load_manifest", lambda path: runner.manifest)
    monkeypatch.setattr(api, "PreflightRunner", lambda *args, **kwargs: runner)
    monkeypatch.setattr(runner, "run", lambda: expected)
    actual = api.check("preflight.yaml")
    assert actual is expected
    assert actual.coverage["budget"]["current_stage"] == "startup_admission"


def test_operator_substitutions_remain_visible_in_final_report(startup_runner):
    runner, _, _, startup, _ = startup_runner
    startup.evidence["operators"] = [{"name": "custom", "implementation": "opaque:operation",
                                     "cpu_reference": "reference:operation",
                                     "implementation_execution": "NOT_RUN",
                                     "cuda_equivalence": "NOT_ESTABLISHED"}]
    report = runner.run()
    assert report.coverage["startup"]["operator_substitutions"] == startup.evidence["operators"]
    text = render_text(report)
    assert "opaque:operation -> reference:operation" in text
    assert "CUDA equivalence NOT_ESTABLISHED" in text
    validate_report(report)


@pytest.mark.parametrize("field", ["isolation", "cuda_initialized", "cuda_execution"])
def test_missing_cpu_isolation_receipt_is_infrastructure_error(startup_runner, field):
    runner, _, _, startup, _ = startup_runner
    del startup.evidence[field]
    assert runner.run().overall_status.value == "BLOCK_INCONCLUSIVE"


def test_target_incompatibility_cannot_be_overridden_by_cpu_pass(startup_runner):
    runner, validation, _, _, requests = startup_runner
    validation.resolved["requirements"] = {"gpu": {"min_compute_capability": "12.0"}}
    validation.resolved["target_environment"]["gpu"]["compute_capability"] = "8.9"
    report = runner.run()
    assert report.overall_status.value == "FAIL"
    assert report.coverage["startup"]["outcome_category"] == "hardware_incompatibility"
    assert "hardware" in report.coverage["startup"]["required_stages"]
    assert not requests
    assert not report.gpu_submission_recommended
    assert report.coverage["speculative"]["next_action"] == "STOP"
    assert report.coverage["speculative"]["stages"][-1]["status"] == "FAIL"
    validate_report(report)


def test_local_gpu_cannot_substitute_for_a_different_requested_target(startup_runner):
    runner, _, _, _, requests = startup_runner
    runner.manifest = replace(runner.manifest, target=replace(
        runner.manifest.target, profile="nvidia/a10_24gb"))
    report = runner.run()
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert any(d.code == "GPU110" for d in report.diagnostics)
    assert not requests


def test_cpu_pytorch_job_does_not_require_gpu_metadata(startup_runner):
    runner, validation, _, _, _ = startup_runner
    validation.resolved["settings"]["device"] = "cpu"
    del validation.resolved["target_environment"]
    report = runner.run()
    assert report.overall_status.value == "PASS"
    assert not report.gpu_check_required
    assert report.coverage["target_metadata"]["status"] == "NOT_APPLICABLE"
    assert report.coverage["cuda_execution"]["status"] == "NOT_APPLICABLE"


@pytest.mark.parametrize("mutation", ["missing", "device", "precision", "cuda_index"])
def test_cuda_contract_cannot_bypass_metadata_or_selected_recipe(startup_runner, mutation):
    runner, validation, _, _, requests = startup_runner
    if mutation in {"missing", "cuda_index"}:
        del validation.resolved["target_environment"]
        if mutation == "cuda_index":
            validation.resolved["settings"]["device"] = "cuda:0"
    elif mutation == "device":
        validation.resolved["target_environment"]["device"] = "cpu"
    else:
        validation.resolved["settings"]["precision"] = "nvfp4"
    report = runner.run()
    assert report.overall_status.value == ("FAIL" if mutation == "device" else "BLOCK_INCONCLUSIVE")
    assert not report.gpu_submission_recommended
    assert not requests


def test_proven_shared_pipeline_shape_defect_blocks_startup(startup_runner):
    runner, _, source, _, requests = startup_runner
    source.diagnostics.append(Diagnostic(
        "SHP001", Severity.ERROR, "static_source", Classification.CONFIRMED,
        "declared model output incompatible", evidence={"pipeline_scope": "shared_pipeline"},
    ))
    assert runner.run().overall_status.value == "FAIL"
    assert not requests


@pytest.mark.parametrize("operation", ["inference", "forward"])
def test_inference_recipe_cannot_certify_training(startup_runner, operation):
    runner, validation, _, _, requests = startup_runner
    resolved = validation.resolved
    resolved["settings"]["precision"] = "nvfp4"
    resolved["target_environment"]["software"].update(
        transformer_engine="2.21.0", cudnn="9.12")
    resolved["requirements"] = {"features": [{
        "name": "nvfp4", "backend": "transformer_engine", "operation": operation,
        "config": {"rht": True, "stochastic_rounding": True}}]}
    report = runner.run()
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert not report.gpu_submission_recommended
    assert not requests


@pytest.mark.parametrize(("status", "category", "expected"), [
    ("FAIL", "contract", "inconclusive"),
    ("FAIL", "setup", "inconclusive"),
    ("INFRA_ERROR", "infra", "checker_infrastructure_error"),
])
def test_failed_contract_gate_preserves_provenance_without_startup(
    startup_runner, status, category, expected,
):
    runner, validation, _, _, requests = startup_runner
    validation.status, validation.category = status, category
    validation.resolved = None
    report = runner.run()
    assert report.coverage["startup"]["outcome_category"] == expected
    assert requests == []


@pytest.mark.parametrize("status", [StageStatus.FAIL, StageStatus.INCONCLUSIVE,
                                   StageStatus.INTERNAL_ERROR, StageStatus.SKIPPED])
def test_required_worker_status_counts_without_diagnostics(startup_runner, status):
    runner, _, _, startup, _ = startup_runner
    startup.status = status
    report = runner.run()
    assert report.overall_status.value == (
        "BLOCK_INCONCLUSIVE" if status is StageStatus.FAIL else "PASS_INCONCLUSIVE")
    assert not report.coverage["startup"]["certificate"]


def test_declared_source_syntax_error_prevents_startup(startup_runner):
    runner, _, source, _, requests = startup_runner
    source.diagnostics.append(Diagnostic(
        "SRC001", Severity.ERROR, "static_source", Classification.CONFIRMED,
        "invalid syntax", file="preflight_adapter.py",
    ))
    report = runner.run()
    assert report.overall_status.value == "FAIL"
    assert report.coverage["startup"]["outcome_category"] == "software_failure"
    assert not requests
    assert report.coverage["speculative"]["next_action"] == "STOP"


def test_explicit_components_cannot_certify_or_recommend_whole_submission(monkeypatch):
    from model_preflight.manifest import submission

    monkeypatch.setattr(submission, "validate_submission",
                        lambda manifest: pytest.fail("full gate"))
    runner = PreflightRunner(load_manifest(FIXTURES / "valid.yaml"), only={"hardware"})
    report = runner.run()
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert report.coverage["scope"] == "component_diagnostics"
    assert not report.coverage["startup"]["certificate"]
    assert not report.gpu_submission_recommended
    assert "no bounded startup certificate" in render_text(report)


def test_full_startup_does_not_reuse_legacy_or_external_asset_cache():
    runner = PreflightRunner(load_manifest(FIXTURES / "valid.yaml"), use_cache=True)
    assert not runner.use_cache


def test_default_pipeline_does_not_require_legacy_adapter(startup_runner):
    runner, _, _, _, requests = startup_runner
    runner.manifest = replace(runner.manifest, candidate=replace(
        runner.manifest.candidate, adapter=""))
    assert runner.run().overall_status.value == "PASS"
    assert requests[0].stage == "startup"


def test_component_without_adapter_reports_its_scope_limit(monkeypatch):
    manifest = load_manifest(FIXTURES / "valid.yaml")
    manifest = replace(manifest, candidate=replace(manifest.candidate, adapter=""))
    runner = PreflightRunner(manifest, only={"static_source", "construction"})
    monkeypatch.setattr(runner.subprocess, "run", lambda *args: pytest.fail("candidate imported"))
    report = runner.run()
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert all(item.code == "CHK001" for item in report.diagnostics)
    assert not report.coverage["startup"]["certificate"]


def test_bounded_startup_without_full_workflow_is_sufficient(startup_runner):
    runner, _, _, startup, requests = startup_runner
    report = runner.run()
    assert report.overall_status.value == "PASS"
    assert report.coverage["startup"]["bounded_checks_complete"]
    assert report.coverage["startup"]["certificate"]
    assert "workflow_certificate" not in report.coverage
    assert report.gpu_submission_recommended
    assert requests


def test_static_unknown_preserved_after_successful_runtime(startup_runner):
    runner, _, source, _, requests = startup_runner
    finding = {"status": "UNKNOWN", "reason": "unmodeled data-dependent model branch"}
    source.evidence["source_shapes"] = [finding]
    report = runner.run()
    assert report.overall_status.value == "PASS"
    assert report.coverage["source_shapes"]["findings"] == [finding]
    assert report.coverage["static_resolutions"] == []
    assert requests


def test_speculative_snapshot_exists_before_worker_and_survives_timeout(
    startup_runner, monkeypatch, tmp_path,
):
    from model_preflight.engine.deadline import PreflightTimeout

    runner, validation, source, _, _ = startup_runner
    finding = {"status": "UNKNOWN", "reason": "data-dependent feature width"}
    source.evidence["source_shapes"] = [finding]
    monkeypatch.setenv("MODEL_PREFLIGHT_PROGRESS_PATH", str(tmp_path / "progress.json"))
    snapshots = []

    def run(request, timeout):
        snapshot = json.loads((tmp_path / "progress.speculative.json").read_text())
        snapshots.append(snapshot)
        assert snapshot["next_action"] == "CPU_STARTUP"
        assert snapshot["source_shapes"] == {"status": "UNKNOWN", "findings": [finding]}
        assert snapshot["contract_sha256"] == validation.contract_sha256
        assert not snapshot["startup_certificate"]
        assert not snapshot["gpu_submission_recommended"]
        assert "startup" not in {stage["name"] for stage in snapshot["stages"]}
        progress = json.loads((tmp_path / "progress.json").read_text())
        assert progress["coverage"]["speculative"] == snapshot
        finding["reason"] = "later mutation"
        raise PreflightTimeout("worker budget exhausted")

    monkeypatch.setattr(runner.subprocess, "run", run)
    report = runner.run()
    assert report.overall_status.value == "PASS_INCONCLUSIVE"
    assert report.coverage["speculative"] == snapshots[0]
    assert snapshots[0]["source_shapes"]["findings"][0]["reason"] != finding["reason"]
    validate_report(report)


def test_source_only_component_never_launches_worker(monkeypatch):
    runner = PreflightRunner(load_manifest(FIXTURES / "valid.yaml"),
                             only={"static_source"}, use_cache=False)
    monkeypatch.setattr(runner.subprocess, "run", lambda *args: pytest.fail("worker launched"))
    report = runner.run()
    assert [stage.name for stage in report.stages] == ["static_source"]
    assert not report.coverage["startup"]["certificate"]
    assert not report.gpu_submission_recommended


def test_valid_gpu_only_risk_requires_complete_cpu_startup(startup_runner):
    runner, _, _, startup, _ = startup_runner
    startup.evidence["gpu_only_risks"] = [{
        "id": "kernel", "kind": "custom_cuda_kernel", "requires_gpu_execution": True,
        "behavior": "native custom kernel", "reason": "CPU uses audited reference",
        "evidence": {"cpu_reference": "PASS", "target_metadata": "PASS"},
    }]
    report = runner.run()
    assert report.overall_status.value == "PASS_WITH_RISK"
    assert report.coverage["startup"]["certificate"]
    assert report.gpu_submission_recommended
    assert report.coverage["remaining_risks"]
    validate_report(report)
    startup.evidence["completed_checks"].pop()
    assert runner.run().overall_status.value == "PASS_INCONCLUSIVE"


def test_proven_startup_defect_is_not_erased_by_missing_workflow(startup_runner):
    runner, _, _, startup, _ = startup_runner
    startup.status = StageStatus.FAIL
    startup.diagnostics.append(Diagnostic(
        "RUN001", Severity.ERROR, "startup", Classification.CONFIRMED,
        "original validation raised IndexError", evidence={"exception": "IndexError"},
    ))
    report = runner.run()
    assert report.overall_status.value == "FAIL"
    assert report.coverage["failure_evidence"][0]["code"] == "RUN001"


def test_source_infrastructure_status_without_diagnostic_is_unresolved(startup_runner):
    runner, _, source, _, requests = startup_runner
    source.status = StageStatus.INTERNAL_ERROR
    report = runner.run()
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert report.coverage["infrastructure_errors"]
    assert not requests


@pytest.mark.parametrize("mutation", [
    "contract_missing", "contract_unvalidated", "contract_tampered", "contract_malformed",
    "contract_duplicate", "source_missing", "source_binding", "source_files", "source_scope",
    "hardware_missing", "hardware_binding", "hardware_fingerprint", "receipt_binding",
    "receipt_isolation", "receipt_parent_rejected", "protocol_error", "component_only",
])
def test_provisional_admission_requires_bound_prerequisite_evidence(startup_runner, mutation):
    from model_preflight.engine.startup_policy import inconclusive_admission

    runner, _, _, _, _ = startup_runner
    report = runner.run()
    stages = report.stages
    contract, source, hardware, startup = stages
    if mutation == "contract_missing":
        stages.remove(contract)
    elif mutation == "contract_unvalidated":
        contract.status = StageStatus.INCONCLUSIVE
    elif mutation == "contract_tampered":
        contract.evidence["resolved_submission"]["settings"]["seed"] += 1
    elif mutation == "contract_malformed":
        contract.evidence["resolved_submission"] = {}
    elif mutation == "contract_duplicate":
        stages.append(contract)
    elif mutation == "source_missing":
        stages.remove(source)
    elif mutation == "source_binding":
        source.evidence["contract_sha256"] = "wrong"
    elif mutation == "source_files":
        source.evidence["python_files"] = [{}]
    elif mutation == "source_scope":
        source.evidence["source_scope"] = "legacy adapter"
    elif mutation == "hardware_missing":
        stages.remove(hardware)
    elif mutation == "hardware_binding":
        hardware.evidence["contract_sha256"] = "wrong"
    elif mutation == "hardware_fingerprint":
        hardware.evidence["target_fingerprint"] = "wrong"
    elif mutation == "receipt_binding":
        startup.evidence["contract_sha256"] = "wrong"
    elif mutation == "receipt_isolation":
        startup.evidence["isolation"]["gpu_devices"] = ["/dev/nvidia0"]
    elif mutation == "receipt_parent_rejected":
        startup.evidence["admission_receipt_valid"] = False
    elif mutation == "protocol_error":
        startup.status = StageStatus.INTERNAL_ERROR
        startup.evidence = {"termination_cause": "protocol_error"}
    decision = inconclusive_admission(stages, supported_path=mutation != "component_only")
    assert decision["status"] == "BLOCK_INCONCLUSIVE"
    assert not decision["eligible"] and not decision["certificate"]
    assert decision["reasons"]


def test_timeout_before_static_prerequisites_blocks_even_with_valid_contract(startup_runner):
    runner, _, _, _, _ = startup_runner
    report = runner.run()
    runner.completed_stages = report.stages[:1]
    runner.deadline.stage = "static_source"
    timeout = runner.timeout_report()
    assert timeout.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert not timeout.gpu_submission_recommended
    assert timeout.coverage["inconclusive_admission"]["prerequisites"][
        "submission_contract"] == "PASS"


def test_timeout_cannot_erase_confirmed_candidate_failure(startup_runner):
    runner, _, _, startup, _ = startup_runner
    startup.status = StageStatus.FAIL
    startup.diagnostics.append(Diagnostic(
        "RUN001", Severity.ERROR, "startup", Classification.CONFIRMED, "candidate exception"))
    runner.run()
    runner.deadline.stage = "reporting"
    timeout = runner.timeout_report()
    assert timeout.overall_status.value == "FAIL"
    assert not timeout.gpu_submission_recommended
    assert any(d.code == "RUN001" for d in timeout.diagnostics)


@pytest.mark.parametrize(("status", "allowed", "exit_code"), [
    ("PASS_INCONCLUSIVE", True, 0), ("BLOCK_INCONCLUSIVE", False, 20),
    ("INCONCLUSIVE", False, 20),
])
def test_split_states_roundtrip_reporting_and_cli(
    startup_runner, monkeypatch, tmp_path, status, allowed, exit_code,
):
    from model_preflight import cli
    from model_preflight.core.enums import OverallStatus
    from model_preflight.core.results import PreflightReport

    runner, _, _, _, _ = startup_runner
    report = runner.run()
    report.overall_status = OverallStatus(status)
    report.gpu_submission_recommended = allowed
    report.coverage["startup"]["certificate"] = False
    restored = PreflightReport.from_dict(report.to_dict())
    validate_report(restored)
    assert restored.overall_status.value == status
    monkeypatch.setattr(cli, "check", lambda *args, **kwargs: restored)
    assert cli.main(["check", "unused.yaml", "--format", "json"]) == exit_code
    path = tmp_path / "junit.xml"
    write_junit(restored, path)
    decision = ElementTree.parse(path).getroot().find("testcase")
    assert decision.find("skipped") is not None
    assert "no certificate" in decision.find("skipped").attrib["message"]
