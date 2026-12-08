"""The staged worker must never turn missing evidence into candidate blame."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

from Preflight_checker import plugin


def _worker(
    tmp_path: Path, final_status: str, *, wrong_request: bool = False,
    exit_code: int | None = None,
):
    marker = tmp_path / "submitted"
    initial = {
        "event_schema_version": 1,
        "request_id": "request-1",
        "candidate_id": "candidate-1",
        "candidate_hash": "sha256:abc",
        "fixture_hash": "sha256:fixture",
        "manifest_hash": "sha256:manifest",
        "sequence": 1,
        "status": "STATIC_PASS",
        "terminal": False,
    }
    final = {
        **initial,
        "request_id": "other-request" if wrong_request else "request-1",
        "sequence": 2,
        "status": final_status,
        "terminal": True,
        "report": ({"overall_status": "PASS" if final_status == "FULL_PASS" else final_status,
                    "candidate_id": "candidate-1", "candidate_hash": "sha256:abc"}
                   if final_status != "INTERNAL_ERROR" else None),
        "error": ({"code": "CONTROLLER_ERROR", "message": "example"}
                  if final_status == "INTERNAL_ERROR" else None),
    }
    script = (
        "import json,os,pathlib,time\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'\n"
        f"print(json.dumps({initial!r}),flush=True)\n"
        f"marker=pathlib.Path({str(marker)!r})\n"
        "for _ in range(100):\n"
        "    if marker.exists(): break\n"
        "    time.sleep(0.01)\n"
        "assert marker.exists(), 'scheduler was not submitted after static pass'\n"
        f"print(json.dumps({final!r}),flush=True)\n"
        f"raise SystemExit({exit_code if exit_code is not None else {'FULL_PASS': 0, 'FAIL': 10, 'INCONCLUSIVE': 20, 'INTERNAL_ERROR': 40}[final_status]})\n"
    )
    return plugin.StagedSpec((sys.executable, "-u", "-c", script), tmp_path, 5)


def _callbacks(tmp_path: Path):
    submitted = []
    cancelled = []

    def submit():
        submitted.append("job-1")
        (tmp_path / "submitted").write_text("yes")
        return "job-1"

    return submitted, cancelled, submit


def test_static_rejection_does_not_launch_staged_worker_or_scheduler(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    result = plugin.StagedPreflight().run(
        "def broken(:\n", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec(("missing-command",), tmp_path, 5),
    )
    assert result["status"] == "static_rejected"
    assert submitted == cancelled == []


def test_image_cache_warning_reaches_staged_candidate_report(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    source = 'import numpy as np\ndef load_images(paths, size=224):\n return np.empty((len(paths), size, size, 3), dtype=np.uint8)\n'
    outcome = plugin.StagedPreflight().run(
        source, workspace=tmp_path, node_id="candidate-1", submit=submit,
        cancel=cancelled.append, staged=_worker(tmp_path, "FULL_PASS"),
    )
    assert outcome["status"] == "staged_passed"
    assert submitted == ["job-1"] and not cancelled
    static = json.loads((tmp_path / "preflight/candidate-1/static.json").read_text())
    decision = json.loads((tmp_path / "preflight/candidate-1/decision.json").read_text())
    for report in (static, decision["static"], outcome["static"]):
        assert any(w["code"] == "possible_dataset_image_tensor_memory" for w in report["warnings"])


def test_host_service_rejection_is_visible_without_blaming_candidate(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    script = (
        "import json\n"
        "print(json.dumps({'error':'ValueError'}),flush=True)\n"
        "raise SystemExit(40)\n"
    )
    outcome = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec((sys.executable, "-u", "-c", script), tmp_path, 5),
    )
    assert outcome["status"] == "staged_inconclusive"
    assert outcome["reason"] == "host_service_error"
    assert outcome["detail"] == "ValueError"
    assert submitted == cancelled == []


@pytest.mark.parametrize(
    ("final_status", "expected", "cancelled_job"),
    [
        ("FULL_PASS", "staged_passed", False),
        ("FAIL", "staged_rejected", True),
        ("INCONCLUSIVE", "staged_inconclusive", False),
        ("INTERNAL_ERROR", "staged_inconclusive", False),
    ],
)
def test_staged_verdict_controls_exact_provisional_job(
    tmp_path: Path, final_status: str, expected: str, cancelled_job: bool,
) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=_worker(tmp_path, final_status),
    )
    assert result["status"] == expected
    assert result["job_id"] == "job-1"
    assert submitted == ["job-1"]
    assert cancelled == (["job-1"] if cancelled_job else [])
    timeline = result["timeline"]
    assert (
        timeline["static_pass_received_monotonic_ns"]
        <= timeline["submit_started_monotonic_ns"]
        <= timeline["submit_returned_monotonic_ns"]
        <= timeline["terminal_received_monotonic_ns"]
    )
    assert json.loads((tmp_path / "preflight" / "candidate-1" / "staged.json").read_text())[
        "status"
    ] == final_status


def test_cpu_check_overlaps_review_before_provisional_submission(tmp_path: Path) -> None:
    marker = tmp_path / "cpu_started"
    submitted, cancelled, submit = _callbacks(tmp_path)
    staged = _worker(tmp_path, "FULL_PASS")
    script = staged.argv[-1].replace(
        "for _ in range(100):",
        f"pathlib.Path({str(marker)!r}).write_text('running')\nfor _ in range(100):",
    )
    attempt = plugin.SpeculativeReviewAttempt(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        staged=plugin.StagedSpec((*staged.argv[:-1], script), tmp_path, 5),
    )
    deadline = time.monotonic() + 3
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert marker.exists(), "CPU check did not start during review"
    assert submitted == []
    assert attempt.matches("print('candidate')", node_id="candidate-1", workspace=tmp_path)
    outcome = attempt.activate(submit=submit, cancel=cancelled.append)
    assert outcome["status"] == "staged_passed", outcome
    assert submitted == ["job-1"]
    assert cancelled == []


def test_fast_cpu_verdict_is_not_lost_when_review_outlasts_worker_timeout(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    staged = _worker(tmp_path, "FULL_PASS")
    script = staged.argv[-1].replace(
        "for _ in range(100):\n    if marker.exists(): break\n    time.sleep(0.01)\nassert marker.exists(), 'scheduler was not submitted after static pass'\n",
        "",
    )
    script = script.replace("),flush=True)\n", "),flush=True)\ntime.sleep(0.04)\n", 1)
    attempt = plugin.SpeculativeReviewAttempt(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        staged=plugin.StagedSpec((*staged.argv[:-1], script), tmp_path, 0.1),
    )
    time.sleep(0.2)  # Language-model review finishes after the CPU worker.
    outcome = attempt.activate(submit=submit, cancel=cancelled.append)
    assert outcome["status"] == "staged_passed"
    assert submitted == ["job-1"] and cancelled == []


def test_confirmed_cpu_failure_before_review_never_enters_scheduler(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    staged = _worker(tmp_path, "FAIL")
    script = staged.argv[-1].replace(
        "for _ in range(100):\n    if marker.exists(): break\n    time.sleep(0.01)\nassert marker.exists(), 'scheduler was not submitted after static pass'\n",
        "",
    )
    attempt = plugin.SpeculativeReviewAttempt(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        staged=plugin.StagedSpec((*staged.argv[:-1], script), tmp_path, 5),
    )
    time.sleep(0.2)  # The two-epoch verdict is ready before review accepts.
    outcome = attempt.activate(submit=submit, cancel=cancelled.append)
    assert outcome["status"] == "staged_rejected"
    assert outcome["job_id"] is None
    assert submitted == cancelled == []


def test_large_cpu_verdict_is_drained_while_review_is_still_pending(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    first = {
        "event_schema_version": 1, "request_id": "request-1",
        "candidate_id": "candidate-1", "candidate_hash": "sha256:abc",
        "fixture_hash": "sha256:fixture", "manifest_hash": "sha256:manifest",
        "sequence": 1, "status": "STATIC_PASS", "terminal": False,
    }
    final = {
        **first, "sequence": 2, "status": "FULL_PASS", "terminal": True,
        "report": {"overall_status": "PASS", "candidate_id": "candidate-1",
                   "candidate_hash": "sha256:abc"},
    }
    script = (
        "import json\n"
        f"print(json.dumps({first!r}),flush=True)\n"
        f"final={final!r}\n"
        "final['padding']='x'*200000\n"
        "print(json.dumps(final),flush=True)\n"
    )
    attempt = plugin.SpeculativeReviewAttempt(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        staged=plugin.StagedSpec((sys.executable, "-u", "-c", script), tmp_path, 0.25),
    )
    time.sleep(0.5)  # A completed worker must not block on an unread pipe.
    outcome = attempt.activate(submit=submit, cancel=cancelled.append)
    assert outcome["status"] == "staged_passed", outcome
    assert submitted == ["job-1"] and cancelled == []


def test_reviewed_source_change_discards_cpu_attempt_without_submission(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    attempt = plugin.SpeculativeReviewAttempt(
        "print('old')", workspace=tmp_path, node_id="candidate-1",
        staged=_worker(tmp_path, "FULL_PASS"),
    )
    assert not attempt.matches("print('revised')", node_id="candidate-1", workspace=tmp_path)
    attempt.discard()
    assert submitted == cancelled == []
    with pytest.raises(ValueError, match="discarded"):
        attempt.activate(submit=submit, cancel=cancelled.append)


def test_discard_interrupts_worker_waiting_for_initial_static_event(tmp_path: Path) -> None:
    staged = plugin.StagedSpec(
        (sys.executable, "-u", "-c", "import time;time.sleep(5)"), tmp_path, 6,
    )
    attempt = plugin.SpeculativeReviewAttempt(
        "print('original')", workspace=tmp_path, node_id="candidate-1", staged=staged,
    )
    started = time.monotonic()
    attempt.discard()
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("verdict", ["FULL_PASS", "FAIL"])
def test_review_overlap_attempt_reaches_scheduler_bridge_once(
    tmp_path: Path, monkeypatch, verdict: str,
) -> None:
    source = tmp_path / "candidate.py"
    source.write_text("print('candidate')")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_SPECULATIVE", "1")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "test:cpu")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST", "1")
    attempt = plugin.SpeculativeReviewAttempt(
        source.read_text(), workspace=tmp_path, node_id="candidate-1",
        staged=_worker(tmp_path, verdict),
    )

    class Client:
        submitted = []
        cancelled = []

        def submit(self, job):
            self.submitted.append(job)
            (tmp_path / "submitted").write_text("yes")
            return type("Job", (), {"job_id": "job-1"})()

        def cancel(self, job_id):
            self.cancelled.append(job_id)

    client = Client()
    submitted, outcome = plugin.submit_with_speculation(
        client, object(), source.read_text(), source, tmp_path, "candidate-1",
        {"admitted": True}, staged_manifest=manifest, review_attempt=attempt,
    )
    assert submitted.job_id == "job-1"
    assert outcome["status"] == ("staged_rejected" if verdict == "FAIL" else "staged_passed")
    assert len(client.submitted) == 1
    assert client.cancelled == (["job-1"] if verdict == "FAIL" else [])


def test_internal_error_report_is_a_valid_correlated_terminal_event() -> None:
    first = {
        "event_schema_version": 1, "request_id": "request-1", "candidate_id": "candidate-1",
        "candidate_hash": "sha256:abc", "fixture_hash": "sha256:fixture",
        "manifest_hash": "sha256:manifest", "sequence": 1,
        "status": "STATIC_PASS", "terminal": False,
    }
    final = {
        **first, "sequence": 2, "status": "INTERNAL_ERROR", "terminal": True,
        "report": {
            "overall_status": "INTERNAL_ERROR", "candidate_id": "candidate-1",
            "candidate_hash": "sha256:abc",
        },
    }
    assert plugin.StagedPreflight._valid_terminal(first, final)


def test_mismatched_terminal_identity_is_inconclusive_not_candidate_failure(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=_worker(tmp_path, "FAIL", wrong_request=True),
    )
    assert result["status"] == "staged_inconclusive"
    assert submitted == ["job-1"]
    assert cancelled == []
    assert result["reason"] == "invalid_terminal_event"


def test_unbacked_fail_does_not_cancel_candidate(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    staged = _worker(tmp_path, "FAIL")
    script = staged.argv[-1].replace("'overall_status': 'FAIL'", "'overall_status': 'PASS'")
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec((*staged.argv[:-1], script), tmp_path, 5),
    )
    assert result["status"] == "staged_inconclusive"
    assert result["reason"] == "invalid_terminal_event"
    assert submitted == ["job-1"]
    assert cancelled == []


def test_success_event_with_failing_worker_exit_is_not_admitted(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=_worker(tmp_path, "FULL_PASS", exit_code=17),
    )
    assert result["status"] == "staged_inconclusive"
    assert result["reason"] == "worker_exit_mismatch"
    assert submitted == ["job-1"]
    assert cancelled == []


def test_stalled_worker_is_inconclusive_and_preserves_submitted_job(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    script = (
        "import json,time\n"
        "print(json.dumps({'event_schema_version':1,'request_id':'r',"
        "'candidate_id':'candidate-1','candidate_hash':'sha256:abc',"
        "'fixture_hash':'sha256:fixture','manifest_hash':'sha256:manifest',"
        "'sequence':1,'status':'STATIC_PASS','terminal':False}),flush=True)\n"
        "time.sleep(20)\n"
    )
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec((sys.executable, "-u", "-c", script), tmp_path, 1),
    )
    assert result["status"] == "staged_inconclusive"
    assert result["reason"] == "worker_timeout"
    assert submitted == ["job-1"]
    assert cancelled == []


def test_staged_container_requires_explicit_image_and_read_only_manifest(tmp_path: Path, monkeypatch) -> None:
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.delenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", raising=False)
    with pytest.raises(ValueError, match="LIGHTNING_PREFLIGHT_STAGED_IMAGE"):
        plugin.staged_spec_from_environment(manifest, tmp_path)
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")
    spec = plugin.staged_spec_from_environment(manifest, tmp_path)
    assert spec.argv[:3] == ("docker", "run", "--rm")
    assert ("--network", "none") == spec.argv[spec.argv.index("--network"):spec.argv.index("--network") + 2]
    assert "--read-only" in spec.argv
    assert spec.argv[spec.argv.index("--workdir") + 1] == "/tmp"
    assert spec.argv[spec.argv.index("--memory") + 1] == "2g"
    assert "--gpus" not in spec.argv
    assert "--cap-drop" in spec.argv
    assert f"type=bind,src={tmp_path},dst=/work,readonly" in spec.argv
    assert spec.argv[-5:] == (
        "model-preflight:cpu", "check", "/work/preflight.yaml", "--format", "events",
    )


def test_trusted_host_can_bound_staged_container_memory(tmp_path: Path, monkeypatch) -> None:
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")
    spec = plugin.staged_spec_from_environment(
        manifest, tmp_path, transport="docker", worker_memory_mb=6144,
    )
    assert spec.argv[spec.argv.index("--memory") + 1] == "6144m"
    assert spec.argv[spec.argv.index("--pids-limit") + 1] == "64"
    with pytest.raises(ValueError, match="staged worker memory"):
        plugin.staged_spec_from_environment(
            manifest, tmp_path, transport="docker", worker_memory_mb=16384,
        )


def test_manifest_cannot_validate_an_unrelated_candidate(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "actual" / "runfile.py"
    source.parent.mkdir()
    source.write_text("print('actual')")
    other = tmp_path / "other"
    other.mkdir()
    (other / "adapter.py").write_text("class CandidateAdapter: pass")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        "candidate:\n  id: candidate-1\n  root: ./other\n"
        "  adapter: adapter:CandidateAdapter\n"
    )
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")
    with pytest.raises(ValueError, match="candidate source"):
        plugin.staged_spec_from_environment(manifest, tmp_path, source)


def test_staged_checker_can_use_candidate_dependency_image_without_rebuild(tmp_path: Path, monkeypatch) -> None:
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "candidate-env:local")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_ENTRYPOINT", "python")
    spec = plugin.staged_spec_from_environment(manifest, tmp_path)
    assert spec.argv[-7:] == (
        "candidate-env:local", "-m", "model_preflight.cli", "check",
        "/work/preflight.yaml", "--format", "events",
    )
    assert "--entrypoint" in spec.argv
    assert "--mount" in spec.argv
    assert any(item.endswith("dst=/checker,readonly") for item in spec.argv)
    assert ("--env", "PYTHONPATH=/checker/src") == spec.argv[
        spec.argv.index("PYTHONPATH=/checker/src") - 1:spec.argv.index("PYTHONPATH=/checker/src") + 1
    ]


def test_staged_checker_can_read_exact_candidate_model_cache(tmp_path: Path, monkeypatch) -> None:
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    model_cache = tmp_path / "candidate-model-cache"
    model_cache.mkdir()
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "candidate-env:local")
    spec = plugin.staged_spec_from_environment(
        manifest, tmp_path, model_cache_root=model_cache,
    )
    assert f"type=bind,src={model_cache},dst=/mnt/candidate-model-cache,readonly" in spec.argv
    assert "HF_HOME=/mnt/candidate-model-cache/hf" in spec.argv
    assert "XDG_CACHE_HOME=/mnt/candidate-model-cache/xdg" in spec.argv
    assert "TORCH_HOME=/mnt/candidate-model-cache/torch" in spec.argv
    assert "HF_HUB_OFFLINE=1" in spec.argv


def test_staged_checker_rejects_symlinked_model_cache(tmp_path: Path, monkeypatch) -> None:
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    model_cache = tmp_path / "candidate-model-cache"
    actual_cache = tmp_path / "actual-cache"
    actual_cache.mkdir()
    model_cache.symlink_to(actual_cache)
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "candidate-env:local")
    with pytest.raises(ValueError, match="model cache"):
        plugin.staged_spec_from_environment(
            manifest, tmp_path, model_cache_root=model_cache,
        )


def test_staged_static_terminal_rejects_without_scheduler_submission(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    event = {
        "event_schema_version": 1, "request_id": "r", "candidate_id": "candidate-1",
        "candidate_hash": "sha256:abc", "fixture_hash": "sha256:fixture",
        "manifest_hash": "sha256:manifest", "sequence": 1,
        "status": "FAIL", "terminal": True,
        "static_result": {"name": "static_source", "status": "FAIL"},
        "report": {"overall_status": "FAIL", "candidate_id": "candidate-1",
                   "candidate_hash": "sha256:abc"},
    }
    script = f"import json; print(json.dumps({event!r}),flush=True); raise SystemExit(10)"
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec((sys.executable, "-u", "-c", script), tmp_path, 5),
    )
    assert result["status"] == "staged_static_rejected"
    assert submitted == cancelled == []


def test_real_staged_package_reaches_terminal_report_after_static_submission(tmp_path: Path) -> None:
    example = Path(__file__).parents[2] / "examples" / "image_classification"
    source = (example / "candidate" / "preflight_adapter.py").read_text()
    submitted, cancelled, submit = _callbacks(tmp_path)
    result = plugin.StagedPreflight().run(
        source, workspace=tmp_path, node_id="example_image_classifier",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec(
            (sys.executable, "-m", "model_preflight.cli", "check",
             str(example / "preflight.yaml"), "--format", "events"),
            example, 90,
        ),
    )
    assert result["status"] == "staged_passed"
    assert result["staged"]["report"]["overall_status"] == "PASS"
    assert {stage["name"] for stage in result["staged"]["report"]["stages"]} >= {
        "static_source", "construction", "cpu_training", "validation",
    }
    assert submitted == ["job-1"]
    assert cancelled == []


def test_staged_candidate_must_match_statically_checked_source(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    candidate = tmp_path / "candidate.py"
    candidate.write_text("print('different candidate')")
    staged = _worker(tmp_path, "FAIL")
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec(staged.argv, staged.cwd, staged.timeout_seconds, candidate),
    )
    assert result["status"] == "staged_inconclusive"
    assert result["reason"] == "candidate_source_mismatch"
    assert submitted == cancelled == []


def test_changed_candidate_after_submission_cannot_trigger_late_cancellation(tmp_path: Path) -> None:
    submitted, cancelled, submit = _callbacks(tmp_path)
    candidate = tmp_path / "candidate.py"
    source = "print('candidate')"
    candidate.write_text(source)
    staged = _worker(tmp_path, "FAIL")
    script = staged.argv[-1].replace(
        "assert marker.exists(), 'scheduler was not submitted after static pass'\n",
        "assert marker.exists(), 'scheduler was not submitted after static pass'\n"
        f"pathlib.Path({str(candidate)!r}).write_text('changed')\n",
        1,
    )
    result = plugin.StagedPreflight().run(
        source, workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec((*staged.argv[:-1], script), tmp_path, 5, candidate),
    )
    assert result["status"] == "staged_inconclusive"
    assert result["reason"] == "candidate_source_changed"
    assert submitted == ["job-1"]
    assert cancelled == []


def test_timed_out_docker_worker_removes_only_its_exact_container(tmp_path: Path, monkeypatch) -> None:
    docker = tmp_path / "docker"
    marker = tmp_path / "removed"
    script = (
        f"#!{sys.executable}\n"
        "import json,os,pathlib,sys,time\n"
        "if sys.argv[1]=='rm':\n"
        "    pathlib.Path(os.environ['REMOVED_MARKER']).write_text(' '.join(sys.argv[2:]))\n"
        "else:\n"
        "    print(json.dumps({'event_schema_version':1,'request_id':'r',"
        "'candidate_id':'candidate-1','candidate_hash':'sha256:abc',"
        "'fixture_hash':'sha256:fixture','manifest_hash':'sha256:manifest',"
        "'sequence':1,'status':'STATIC_PASS','terminal':False}),flush=True)\n"
        "    time.sleep(20)\n"
    )
    docker.write_text(script)
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("REMOVED_MARKER", str(marker))
    submitted, cancelled, submit = _callbacks(tmp_path)
    result = plugin.StagedPreflight().run(
        "print('candidate')", workspace=tmp_path, node_id="candidate-1",
        submit=submit, cancel=cancelled.append,
        staged=plugin.StagedSpec(
            ("docker", "run", "--rm", "--name", "preflight-staged-test-abc"), tmp_path, 1,
        ),
    )
    assert result["status"] == "staged_inconclusive"
    assert result["reason"] == "worker_timeout"
    assert result["container_cleanup"] == "removed"
    assert marker.read_text() == "-f preflight-staged-test-abc"
    assert submitted == ["job-1"]
    assert cancelled == []


def test_scheduler_bridge_uses_staged_worker_when_manifest_is_supplied(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "candidate.py"
    source.write_text("print('candidate')")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_SPECULATIVE", "1")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")
    monkeypatch.setattr(
        plugin, "staged_spec_from_environment",
        lambda *_: _worker(tmp_path, "FAIL"),
    )

    class Client:
        cancelled = []
        submitted = []

        def submit(self, job):
            self.submitted.append(job)
            (tmp_path / "submitted").write_text("yes")
            return type("Job", (), {"job_id": "job-1"})()

        def cancel(self, job_id):
            self.cancelled.append(job_id)

    client = Client()
    job, outcome = plugin.submit_with_speculation(
        client, object(), source.read_text(), source, tmp_path, "candidate-1",
        {"admitted": True}, staged_manifest=manifest,
    )
    assert job.job_id == "job-1"
    assert outcome["status"] == "staged_rejected"
    assert client.cancelled == ["job-1"]


def test_staged_mode_without_candidate_manifest_is_visible_inconclusive(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "candidate.py"
    source.write_text("print('candidate')")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_SPECULATIVE", "1")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")

    class Client:
        submitted = []

        def submit(self, job):
            self.submitted.append(job)
            return type("Job", (), {"job_id": "job-1"})()

    client = Client()
    job, outcome = plugin.submit_with_speculation(
        client, object(), source.read_text(), source, tmp_path, "candidate-1",
        {"admitted": True},
    )
    assert job.job_id == "job-1"
    assert outcome["status"] == "staged_inconclusive"
    assert outcome["reason"] == "missing_manifest"
    assert len(client.submitted) == 1


def test_required_staged_manifest_never_submits_unchecked_candidate(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "candidate.py"
    source.write_text("print('candidate')")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_SPECULATIVE", "1")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST", "1")

    class Client:
        submitted = []

        def submit(self, job):
            self.submitted.append(job)
            return type("Job", (), {"job_id": "job-1"})()

    client = Client()
    job, outcome = plugin.submit_with_speculation(
        client, object(), source.read_text(), source, tmp_path, "candidate-1",
        {"admitted": True},
    )
    assert job is None
    assert client.submitted == []
    assert outcome["status"] == "staged_contract_missing"
    assert outcome["reason"] == "missing_manifest"
    assert outcome["job_id"] is None
    assert json.loads((tmp_path / "preflight" / "candidate-1" / "decision.json").read_text()) == outcome


def test_invalid_initial_worker_event_falls_back_to_gpu_check(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "candidate.py"
    source.write_text("print('candidate')")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_SPECULATIVE", "1")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")
    monkeypatch.setattr(
        plugin, "staged_spec_from_environment",
        lambda *_: plugin.StagedSpec((sys.executable, "-c", "print('{}')"), tmp_path, 5),
    )

    class Client:
        submitted = []
        cancelled = []

        def submit(self, job):
            self.submitted.append(job)
            return type("Job", (), {"job_id": "job-1"})()

        def cancel(self, job_id):
            self.cancelled.append(job_id)

    client = Client()
    job, outcome = plugin.submit_with_speculation(
        client, object(), source.read_text(), source, tmp_path, "candidate-1",
        {"admitted": True}, staged_manifest=manifest,
    )
    assert job.job_id == "job-1"
    assert outcome["status"] == "staged_inconclusive"
    assert outcome["reason"] == "invalid_initial_event"
    assert outcome["job_id"] == "job-1"
    assert client.cancelled == []
    assert len(client.submitted) == 1


def test_invalid_candidate_manifest_is_explicitly_inconclusive(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "candidate.py"
    source.write_text("print('candidate')")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_SPECULATIVE", "1")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")

    class Client:
        submitted = []

        def submit(self, job):
            self.submitted.append(job)
            return type("Job", (), {"job_id": "job-1"})()

    client = Client()
    job, outcome = plugin.submit_with_speculation(
        client, object(), source.read_text(), source, tmp_path, "candidate-1",
        {"admitted": True}, staged_manifest=manifest,
    )
    assert job.job_id == "job-1"
    assert outcome["status"] == "staged_inconclusive"
    assert outcome["reason"] == "invalid_manifest"
    assert len(client.submitted) == 1


def test_required_staged_manifest_rejects_invalid_contract_before_submission(
    tmp_path: Path, monkeypatch,
) -> None:
    source = tmp_path / "candidate.py"
    source.write_text("print('candidate')")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text("schema_version: 1\n")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_SPECULATIVE", "1")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "model-preflight:cpu")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST", "1")

    class Client:
        submitted = []

        def submit(self, job):
            self.submitted.append(job)
            return type("Job", (), {"job_id": "job-1"})()

    client = Client()
    job, outcome = plugin.submit_with_speculation(
        client, object(), source.read_text(), source, tmp_path, "candidate-1",
        {"admitted": True}, staged_manifest=manifest,
    )
    assert job is None
    assert client.submitted == []
    assert outcome["status"] == "staged_contract_missing"
    assert outcome["reason"] == "invalid_manifest"
    assert outcome["job_id"] is None
