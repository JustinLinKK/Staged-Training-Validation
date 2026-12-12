"""Bounded admission and shared-deadline controls; no archived candidates."""

import json
import subprocess
import time
from pathlib import Path

import pytest

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageStatus
from model_preflight.core.results import StageResult
from model_preflight.engine.deadline import Deadline, PreflightTimeout
from model_preflight.engine.startup_policy import resolve_startup_findings
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.manifest.models import ExecutionConfig


def test_deadline_is_absolute_and_can_only_be_shortened(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("model_preflight.engine.deadline.time.monotonic", lambda: clock[0])
    deadline = Deadline(900)
    assert deadline.remaining() == 300
    clock[0] = 110
    deadline.shorten(250)
    assert deadline.remaining() == 150
    deadline.shorten(600)
    assert deadline.remaining() == 150
    clock[0] = 260
    with pytest.raises(PreflightTimeout):
        deadline.remaining()


def test_api_deadline_covers_manifest_loading_and_returns_inconclusive(monkeypatch):
    from model_preflight import api
    from model_preflight.reporting.json_report import validate_report

    monkeypatch.setattr(api, "Deadline", lambda: Deadline(0.03))
    monkeypatch.setattr(api, "load_manifest", lambda path: time.sleep(1))
    report = api.check("never-loaded.yaml")
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert report.coverage["budget"]["current_stage"] == "submission_contract"
    assert report.diagnostics[0].code == "CHK002"
    assert report.coverage["startup"]["certificate"] is False
    validate_report(report)


@pytest.mark.parametrize("kind", ["cpu", "pytorch"])
def test_legacy_full_workflow_flag_does_not_launch_additional_phases(monkeypatch, kind):
    calls = []
    runner = SubprocessRunner(ExecutionConfig())

    def execute(request, timeout, backend, operation):
        calls.append(request)
        return StageResult("startup", StageStatus.PASS)

    monkeypatch.setattr(runner, "_run_once", execute)
    request = WorkerRequest("startup", {"resolved_submission": {
        "kind": kind, "settings": {"cpu_execute_full_workflow": True}}})
    assert runner.run(request, 300).status is StageStatus.PASS
    assert calls == [request]
    assert request.scenario == {}


@pytest.mark.parametrize(("visited", "hash_matches", "trace_complete", "expected"), [
    (True, True, True, "same_observed_startup_operation"),
    (True, False, True, None),
    (False, True, True, "outside_observed_startup_path"),
    (False, True, False, None),
])
def test_source_unknown_only_resolves_observed_operation_or_records_unvisited_scope(
    tmp_path, visited, hash_matches, trace_complete, expected,
):
    path = str(tmp_path / "candidate.py")
    finding = Diagnostic("SRC002", Severity.WARNING, "static_source",
                         Classification.INCONCLUSIVE, "dynamic operation", file=path, line=12)
    receipt = {
        "contract_sha256": "contract", "pipeline_complete": True,
        "completed_checks": ["fit"], "source_trace_complete": trace_complete,
        "source_execution": {path: [12] if visited else [20]},
        "observed_operations": [{"role": "fit", "status": "PASS",
                                 "callable": {"file": path,
                                              "sha256": "a" if hash_matches else "b"},
                                 "executed_lines": {path: [12] if visited else [20]}}],
    }
    unresolved, resolutions = resolve_startup_findings(
        [finding], receipt, {"code_files": [{"path": path, "sha256": "a"}]}, "contract")
    assert bool(resolutions) is (expected is not None)
    assert unresolved == ([] if expected else [finding])
    if expected:
        assert resolutions[0]["resolution"] == expected
        assert resolutions[0]["original_diagnostic"] == finding.to_dict()


@pytest.mark.parametrize("changed_helper_hash", [False, True])
def test_successful_wrapper_records_pinned_helper_execution(tmp_path, changed_helper_hash):
    wrapper, helper = (str(tmp_path / name) for name in ("pipeline.py", "model.py"))
    finding = Diagnostic("SHP001", Severity.WARNING, "static_source",
                         Classification.INCONCLUSIVE, "unknown helper", file=helper, line=42)
    operations = [{"role": "forward", "status": "PASS",
                   "callable": {"file": path, "sha256": digest},
                   "executed_lines": {path: lines}} for path, digest, lines in (
                       (wrapper, "wrapper", [7]),
                       (helper, "changed" if changed_helper_hash else "helper", [42]))]
    receipt = {"contract_sha256": "contract", "pipeline_complete": True,
               "completed_checks": ["forward"], "observed_operations": operations}
    unresolved, resolutions = resolve_startup_findings([finding], receipt, {"code_files": [
        {"path": wrapper, "sha256": "wrapper"}, {"path": helper, "sha256": "helper"}]},
        "contract")
    assert unresolved == ([finding] if changed_helper_hash else [])
    assert bool(resolutions) is not changed_helper_hash


def test_worker_setup_time_and_partial_sampling_survive_timeout(monkeypatch):
    clock = [0.0]
    killed = []
    calls = []
    monkeypatch.setattr("model_preflight.execution.subprocess_runner.time.monotonic",
                        lambda: clock[0])

    def command(request, temporary, environment):
        clock[0] += 4
        return ["fake-worker"], temporary

    class Process:
        pid = 123

        def communicate(self, payload=None, timeout=None):
            calls.append(timeout)
            if payload is not None:
                request = json.loads(payload)
                Path(request["scenario"]["_progress_path"]).write_text(json.dumps({
                    "completed_checks": ["dataset"], "current_operation": "fit",
                    "sampling": {"training_records": 2},
                }))
                raise subprocess.TimeoutExpired("fake-worker", timeout)
            return "", ""

    monkeypatch.setattr("model_preflight.execution.subprocess_runner._startup_command", command)
    monkeypatch.setattr("model_preflight.execution.subprocess_runner.subprocess.Popen",
                        lambda *args, **kwargs: Process())
    monkeypatch.setattr("model_preflight.execution.subprocess_runner.kill_process_group",
                        killed.append)
    monkeypatch.delenv("MODEL_PREFLIGHT_PROGRESS_PATH", raising=False)
    result = SubprocessRunner(ExecutionConfig()).run(WorkerRequest("startup", {}), 5)
    assert calls == [1, None]
    assert killed == [123]
    assert result.status is StageStatus.INCONCLUSIVE
    assert result.evidence["sampling"]["training_records"] == 2
    assert result.evidence["current_operation"] == "fit"
    assert result.evidence["completed_checks"] == ["dataset"]
    assert result.evidence["pipeline_complete"] is False
