"""Evaluation receipts must preserve checker evidence and process ownership."""

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "triton_corpus_harness", Path(__file__).parents[2] / "scripts" / "evaluate_triton_corpus.py")
harness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(harness)


@pytest.mark.parametrize("status", harness.STATUSES)
def test_report_status_and_raw_unknown_are_preserved(status):
    report = {"overall_status": status,
              "stages": [{"name": "static_source", "evidence": {"triton": {"kernels": [
                  {"kernel": "candidate:kernel", "status": "UNKNOWN"}]}}}],
              "coverage": {"source_shapes": {"status": "UNKNOWN"},
                           "static_resolutions": [{"code": "TRITON101"}],
                           "startup": {"certificate": True}}}
    fields = harness.report_fields(report, status)
    assert fields["status"] == status
    assert fields["expected_status_match"] is True
    assert fields["source_unknown"] is True
    assert fields["static_triton_unknown"] is True
    assert fields["active_coverage"]["static_resolutions"] == [{"code": "TRITON101"}]
    assert harness.report_fields({}, status)["status"] is None


def test_unresolved_launch_without_kernel_receipt_remains_raw_unknown():
    diagnostic = {"code": "TRITON101", "classification": "inconclusive",
                  "evidence": {"kernel": "candidate:unknown", "reason": "unresolved wrapper"}}
    report = {"overall_status": "PASS_WITH_RISK", "diagnostics": [diagnostic],
              "stages": [{"name": "static_source", "diagnostics": [diagnostic],
                          "evidence": {"triton": {"kernels": []}}}]}
    fields = harness.report_fields(report, "PASS_WITH_RISK")
    assert fields["static_triton_unknown"] is True
    assert fields["static_triton_unknown_diagnostics"] == [diagnostic]
    assert fields["raw_inconclusive"] is True
    assert fields["status"] == "PASS_WITH_RISK"


def make_case(tmp_path, identifier="case001"):
    directory = tmp_path / identifier
    directory.mkdir()
    (directory / "candidate.py").write_text("value = 1\n")
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"execution": {"maximum_cpu_memory_mb": 4096}}))
    return {"id": identifier, "family": "scale", "kind": "triton", "category": "valid",
            "expected_status": "PASS_WITH_RISK", "manifest": str(manifest),
            "manifest_sha256": harness.sha256(manifest),
            "source_sha256": harness.sha256(directory / "candidate.py")}


def test_resume_rejects_changed_input_or_completed_artifact(tmp_path):
    row = make_case(tmp_path)
    identity = harness.case_identity(row, "checker")
    output = tmp_path / "output"
    run = output / "cases" / row["id"]
    run.mkdir(parents=True)
    report = run / "report.json"
    report.write_text('{"overall_status":"PASS_WITH_RISK"}\n')
    outcome = {"id": row["id"], "identity": identity, "status": "PASS_WITH_RISK",
               "artifact_sha256": {str(report): harness.sha256(report)}}
    harness.write_json(run / "outcome.json", outcome)
    assert harness.load_completed(output, {row["id"]: identity}) == [outcome]
    with pytest.raises(ValueError, match="identity mismatch"):
        harness.load_completed(output, {row["id"]: dict(identity, checker_tree_sha256="changed")})
    report.write_text("{}\n")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        harness.load_completed(output, {row["id"]: identity})
    Path(row["manifest"]).with_name("candidate.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="source_sha256 mismatch"):
        harness.case_identity(row, "checker")


def test_case_subset_rejects_unknown_and_preserves_index_order(tmp_path):
    rows = [make_case(tmp_path, f"case{number}") for number in range(3)]
    index = tmp_path / "index.json"
    ids = tmp_path / "ids.json"
    harness.write_json(index, rows)
    harness.write_json(ids, ["case2", "case0"])
    assert [row["id"] for row in harness.load_index(index, ids)] == ["case0", "case2"]
    harness.write_json(ids, ["missing"])
    with pytest.raises(ValueError, match="unknown IDs"):
        harness.load_index(index, ids)


def test_interrupted_attempt_is_preserved_before_requeue(tmp_path):
    row = make_case(tmp_path)
    identity = harness.case_identity(row, "checker")
    output = tmp_path / "output"
    run = output / "cases" / row["id"]
    run.mkdir(parents=True)
    marker = "0123456789abcdef0123456789abcdef"
    harness.write_json(run / "started.json", {"id": row["id"], "identity": identity,
                                              "marker": marker, "owned": {str(2 ** 30): 1}})
    (run / "stderr.txt").write_text("retained evidence\n")
    before = {path.name: harness.sha256(path) for path in run.iterdir()}
    archived = harness.preserve_interrupted(output, {row["id"]: identity})
    assert archived == [str(output / "interrupted" / f"{row['id']}-{marker}")]
    assert not run.exists()
    assert {path.name: harness.sha256(path) for path in Path(archived[0]).iterdir()} == before
    assert harness.load_completed(output, {row["id"]: identity}) == []
    assert harness.preserve_interrupted(output, {row["id"]: identity}) == []


def test_interrupted_attempt_with_live_owned_process_refuses_resume(tmp_path):
    row = make_case(tmp_path)
    identity = harness.case_identity(row, "checker")
    output = tmp_path / "output"
    run = output / "cases" / row["id"]
    run.mkdir(parents=True)
    pid = os.getpid()
    started = harness.process_snapshot()[pid]["started"]
    harness.write_json(run / "started.json", {"id": row["id"], "identity": identity,
        "marker": "0123456789abcdef0123456789abcdef", "owned": {str(pid): started}})
    with pytest.raises(ValueError, match="live owned processes"):
        harness.preserve_interrupted(output, {row["id"]: identity})
    assert (run / "started.json").exists()
    assert not (output / "interrupted").exists()


@pytest.mark.parametrize("used,age,allowed,expected", [
    (89, 1, True, True), (90, 1, True, False), (1, 2101, True, False),
    (1, 1, False, False), (1, -1, True, False),
])
def test_quota_uses_task_authorization_freshness_and_90_percent(
    tmp_path, used, age, allowed, expected,
):
    path = tmp_path / "quota.json"
    harness.write_json(path, {"checkedAt": 10_000 - age, "task_allowed": allowed,
                              "windows": [{"usedPercent": used}], "allowed": False,
                              "thresholdPercent": 60})
    assert harness.quota_gate(path, now=10_000)["allowed"] is expected


def test_admission_reserves_memory_and_obeys_live_available():
    pending = [{"id": "large"}, {"id": "small"}]
    reserves = {"large": 8 * 1024 ** 3, "small": 2 * 1024 ** 3}
    observed = {"available_bytes": 5 * 1024 ** 3, "host_process_rss_bytes": 1024 ** 3}
    assert harness.first_fitting(pending, reserves, 2 * 1024 ** 3, observed) == 1
    observed["host_process_rss_bytes"] = harness.MEMORY_BUDGET
    assert harness.first_fitting(pending, reserves, 0, observed) is None


def test_deadline_kills_controller_and_detached_owned_child(tmp_path):
    marker = "test-timeout-" + str(os.getpid())
    child_path = tmp_path / "child.json"
    program = """
import json, os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                         start_new_session=True)
Path(sys.argv[1]).write_text(json.dumps({'pid': child.pid}))
time.sleep(60)
"""
    process = subprocess.Popen([sys.executable, "-c", program, str(child_path)],
                               start_new_session=True,
                               env=dict(os.environ, MODEL_PREFLIGHT_CORPUS_JOB=marker))
    job = {"process": process, "marker": marker, "owned": {}, "harness_failure": None}
    try:
        deadline = time.monotonic() + 5
        while not child_path.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert child_path.exists()
        child_pid = json.loads(child_path.read_text())["pid"]
        snapshot = harness.process_snapshot()
        job["owned"] = {process.pid: snapshot[process.pid]["started"]}
        harness.expire(job)
        assert process.wait(timeout=5) == -9
        assert job["harness_failure"] == "deadline_exceeded"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            child = harness.process_snapshot().get(child_pid)
            if child is None or child["state"] == "Z":
                break
            time.sleep(.01)
        assert child is None or child["state"] == "Z"
    finally:
        harness.kill_owned(job)
        process.wait(timeout=5)
