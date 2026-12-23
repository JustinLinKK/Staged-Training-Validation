"""Lifecycle controls for the public service; admission evidence has separate policy tests."""

import hashlib
import json
import os
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_preflight import speculative
from model_preflight.core.enums import OverallStatus
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.manifest.submission import submission_hash


@pytest.fixture
def controlled_service(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    source = tmp_path / "candidate.py"
    source.write_text("value = 1\n")
    processes = []
    started = threading.Condition()
    code_files = [{"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}]
    roles = ("dataset", "transform", "collate", "model", "fit", "predict")
    resolved = {
        "version": 1, "kind": "cpu", "entrypoint": "candidate:train",
        "code_root": str(tmp_path), "code_files": code_files,
        "worker": {"id": "test", "environment_id": "test", "python_executable": "/python",
                   "python_version": "3.11"},
        "dependencies": [], "resources": [],
        "paths": {name: str(tmp_path) for name in ("workdir", "output_dir", "scratch_dir")},
        "inputs": {"source": "procedural", "target": None,
                   "features": {"x": {"dtype": "float32", "shape": ["batch", 1]}}},
        "settings": {"device": "cpu", "precision": "fp32", "seed": 1,
                     "train_batch_size": 1, "cpu_batch_size": 1, "parameters": {}},
        "pipeline": {role: "candidate:" + role for role in roles},
        "callable_files": {"candidate:" + role: str(source) for role in (*roles, "train")},
    }
    loaded = SimpleNamespace(
        execution=SimpleNamespace(total_timeout_seconds=10, maximum_cpu_memory_mb=8192),
        candidate=SimpleNamespace(id="controlled"), submission=resolved)
    monkeypatch.setattr(speculative, "load_manifest", lambda path: loaded)
    monkeypatch.setattr(speculative, "_memory", lambda: (0, 60 * 1024 ** 3))
    monkeypatch.setattr(speculative, "_RESERVATIONS", {})
    digest = submission_hash(resolved)
    candidate_hash = "sha256:" + hashlib.sha256(
        json.dumps(code_files, sort_keys=True).encode()).hexdigest()

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 10000 + len(processes)
            self.returncode = None
            self.finish = threading.Event()
            self.output = Path(command[-1])
            snapshot = {"candidate_hash": candidate_hash, "candidate_id": "controlled",
                        "scope": "pre_execution_static", "startup_certificate": False,
                        "contract_sha256": digest, "stages": [
                {"name": "submission_contract", "status": "PASS", "evidence": {
                    "resolved_submission": resolved, "contract_sha256": digest}},
                {"name": "static_source", "status": "PASS", "evidence": {
                    "contract_sha256": digest, "startup_blocking": False,
                    "source_scope": "declared code files and actual shared pipeline",
                    "python_files": [str(source)]}},
            ]}
            progress = Path(kwargs["env"]["MODEL_PREFLIGHT_PROGRESS_PATH"])
            self.progress = progress
            progress.with_suffix(".speculative.json").write_text(json.dumps(snapshot))
            stages = [StageResult.from_dict(stage) for stage in snapshot["stages"]]
            self.report = PreflightReport(
                candidate_id="controlled", candidate_hash=candidate_hash,
                checker_version="test", overall_status=OverallStatus.PASS_INCONCLUSIVE,
                gpu_submission_recommended=True, normalized_manifest={}, stages=stages,
                diagnostics=[], coverage={
                    "scope": "bounded_startup",
                    "inconclusive_admission": speculative.inconclusive_admission(stages),
                    "startup": {"certificate": False, "contract_sha256": digest},
                },
            )
            with started:
                processes.append(self)
                started.notify_all()

        def poll(self):
            if self.returncode is None and self.finish.is_set():
                self.output.write_text(json.dumps(self.report.to_dict()))
                self.returncode = 0
            return self.returncode

        def wait(self):
            assert self.returncode is not None
            return self.returncode

    def kill(pid, sig):
        process = next(p for p in processes if p.pid == pid)
        process.returncode = -sig

    monkeypatch.setattr(speculative.subprocess, "Popen", Process)
    monkeypatch.setattr(speculative, "kill_process_tree", lambda pid: kill(pid, signal.SIGKILL))
    service = speculative.PreflightService()
    yield service, manifest, source, processes, started
    requests = tuple(service._requests)
    service.close()
    for request in requests:
        request.completion.result(timeout=2)


def test_default_service_has_four_slots_and_rejects_invalid_limits():
    assert speculative._DEFAULT_SERVICE.max_workers == 4
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            speculative.PreflightService(value)


def test_fifth_check_waits_and_cancellation_releases_slot(controlled_service):
    service, manifest, _, processes, started = controlled_service
    handles = [service.submit(manifest) for _ in range(4)]
    assert all(h.initial.status == "PASS_INCONCLUSIVE" and not h.initial.terminal for h in handles)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(service.submit, manifest)
        with started:
            assert not started.wait_for(lambda: len(processes) > 4, timeout=0.15)
        assert not waiting.done()
        assert handles[0].cancel("gpu_failed")
        assert handles[0].completion.result(timeout=2).error["code"] == "CANCELLED"
        fifth = waiting.result(timeout=2)
        assert len(processes) == 5
        assert sum(p.poll() is None for p in processes) == 4
        fifth.cancel()


@pytest.mark.parametrize("changed", ["manifest", "source", "deleted_source"])
def test_changed_input_revokes_provisional_admission(controlled_service, changed):
    service, manifest, source, processes, _ = controlled_service
    handle = service.submit(manifest)
    if changed == "deleted_source":
        source.unlink()
    else:
        (manifest if changed == "manifest" else source).write_text("changed")
    processes[0].finish.set()
    final = handle.completion.result(timeout=2)
    assert final.status == "BLOCK_INCONCLUSIVE"
    assert not final.admission_allowed
    assert final.error["code"] == "INPUT_CHANGED"


def test_completed_uncertainty_is_terminal_and_slot_is_reusable(controlled_service):
    service, manifest, _, processes, _ = controlled_service
    handle = service.submit(manifest)
    processes[0].finish.set()
    final = handle.completion.result(timeout=2)
    assert final.status == "PASS_INCONCLUSIVE" and final.terminal
    assert final.admission_allowed and final.report is not None
    assert final.to_dict()["provisional"] is True
    assert not handle.cancel()
    assert service._slots.acquire(blocking=False)
    service._slots.release()


def test_timeout_before_a_slot_blocks_without_launch(controlled_service, monkeypatch):
    service, manifest, _, processes, _ = controlled_service
    for _ in range(4):
        assert service._slots.acquire(blocking=False)
    speculative.load_manifest(manifest).execution.total_timeout_seconds = 0.05
    handle = service.submit(manifest)
    assert handle.initial.terminal
    assert handle.initial.status == "BLOCK_INCONCLUSIVE"
    assert handle.initial.error["code"] == "TIMEOUT"
    assert not processes
    for _ in range(4):
        service._slots.release()


def test_shutdown_cancels_owned_checks_and_rejects_new_work(controlled_service):
    service, manifest, _, processes, _ = controlled_service
    handle = service.submit(manifest)
    service.close()
    final = handle.completion.result(timeout=2)
    assert final.status == "BLOCK_INCONCLUSIVE" and not final.admission_allowed
    assert final.error == {"code": "CANCELLED", "message": "service_shutdown"}
    assert processes[0].returncode < 0
    with pytest.raises(RuntimeError, match="closed"):
        service.submit(manifest)


def test_memory_reservations_are_shared_across_service_instances(controlled_service):
    service, manifest, _, _, _ = controlled_service
    speculative.load_manifest(manifest).execution.maximum_cpu_memory_mb = 20 * 1024
    second = speculative.PreflightService()
    requests = [speculative._Request(owner, manifest) for owner in (service, second, service)]
    try:
        assert service._reserve(requests[0])
        assert second._reserve(requests[1])
        assert not service._reserve(requests[2])
        assert sum(speculative._RESERVATIONS.values()) == 42 * 1024 ** 3
    finally:
        for request in requests:
            speculative._RESERVATIONS.pop(request.id, None)
        second.close()


@pytest.mark.parametrize(("rss", "available"), [(59, 60), (0, 8)])
def test_host_memory_wait_uses_same_deadline_and_releases_slot(
    controlled_service, monkeypatch, rss, available,
):
    service, manifest, _, processes, _ = controlled_service
    speculative.load_manifest(manifest).execution.total_timeout_seconds = 0.05
    monkeypatch.setattr(speculative, "_memory", lambda: (rss * 1024 ** 3, available * 1024 ** 3))
    handle = service.submit(manifest)
    assert handle.initial.status == "BLOCK_INCONCLUSIVE"
    assert handle.initial.error["code"] == "TIMEOUT"
    assert not processes and not speculative._RESERVATIONS
    assert service._slots.acquire(blocking=False)
    service._slots.release()


@pytest.mark.parametrize("boundary", ["reservation", "temporary_directory"])
def test_expired_setup_never_launches_worker(controlled_service, monkeypatch, boundary):
    service, manifest, _, processes, _ = controlled_service
    clock = [100.0]
    monkeypatch.setattr(speculative.time, "monotonic", lambda: clock[0])
    request = speculative._Request(service, manifest)
    if boundary == "reservation":
        reserve = service._reserve

        def late_reserve(item):
            result = reserve(item)
            clock[0] = 111.0
            return result

        monkeypatch.setattr(service, "_reserve", late_reserve)
    else:
        temporary = speculative.tempfile.TemporaryDirectory

        def late_directory(**kwargs):
            result = temporary(**kwargs)
            clock[0] = 111.0
            return result

        monkeypatch.setattr(speculative.tempfile, "TemporaryDirectory", late_directory)
    request.run()
    assert request.completion.result().error["code"] == "TIMEOUT"
    assert not processes and not speculative._RESERVATIONS


def test_finished_process_after_deadline_is_not_accepted(controlled_service, monkeypatch):
    service, manifest, _, processes, _ = controlled_service
    handle = service.submit(manifest)
    process = processes[0]
    poll = process.poll

    def late_poll():
        result = poll()
        if result == 0:
            handle._request.deadline = 0
        return result

    monkeypatch.setattr(process, "poll", late_poll)
    process.finish.set()
    final = handle.completion.result(timeout=2)
    assert final.error["code"] == "TIMEOUT"
    assert final.report is None and final.status == "PASS_INCONCLUSIVE"
    assert not speculative._RESERVATIONS


@pytest.mark.parametrize("ending", ["timeout", "controller_error"])
def test_changed_source_blocks_error_fallback(controlled_service, ending):
    service, manifest, source, processes, _ = controlled_service
    handle = service.submit(manifest)
    source.write_text("changed\n")
    if ending == "timeout":
        handle._request.deadline = 0
    else:
        processes[0].returncode = 1
    final = handle.completion.result(timeout=2)
    assert final.status == "BLOCK_INCONCLUSIVE" and not final.admission_allowed
    assert final.error["code"] == "INPUT_CHANGED"


@pytest.mark.parametrize("ending", ["timeout", "controller_error", "cancelled"])
def test_observed_failure_survives_later_terminal_errors(controlled_service, ending):
    service, manifest, _, processes, _ = controlled_service
    handle = service.submit(manifest)
    report = processes[0].report
    report.overall_status = OverallStatus.FAIL
    report.gpu_submission_recommended = False
    processes[0].progress.write_text(json.dumps(report.to_dict()))
    if ending == "timeout":
        handle._request.deadline = 0
    elif ending == "controller_error":
        processes[0].returncode = 1
    else:
        handle.cancel("gpu_failed")
    final = handle.completion.result(timeout=2)
    assert final.status == "FAIL" and not final.admission_allowed
    assert final.report is not None and final.report.overall_status is OverallStatus.FAIL


@pytest.mark.parametrize("mutation", ["candidate", "digest", "missing_stages", "certificate"])
def test_malformed_final_receipt_cannot_reuse_provisional_admission(controlled_service, mutation):
    service, manifest, _, processes, _ = controlled_service
    handle = service.submit(manifest)
    report = processes[0].report
    if mutation == "candidate":
        report.candidate_id = "another"
    elif mutation == "digest":
        report.coverage["startup"]["contract_sha256"] = "sha256:" + "0" * 64
    elif mutation == "missing_stages":
        report.stages.clear()
    else:
        report.coverage["startup"]["certificate"] = True
    processes[0].finish.set()
    final = handle.completion.result(timeout=2)
    assert final.status == "BLOCK_INCONCLUSIVE" and not final.admission_allowed
    assert final.error["code"] == "MALFORMED_REPORT"


def test_terminal_event_uses_report_hash_without_snapshot(controlled_service):
    service, manifest, _, processes, _ = controlled_service
    handle = service.submit(manifest)
    report = processes[0].report
    handle._request.snapshot = {}
    processes[0].progress.with_suffix(".speculative.json").unlink()
    processes[0].finish.set()
    final = handle.completion.result(timeout=2)
    assert final.candidate_hash == report.candidate_hash
    assert final.status == "PASS_INCONCLUSIVE"


def test_spawn_error_releases_memory_and_worker_slot(controlled_service, monkeypatch):
    service, manifest, _, _, _ = controlled_service

    def fail(*args, **kwargs):
        raise OSError("cannot spawn")

    monkeypatch.setattr(speculative.subprocess, "Popen", fail)
    handle = service.submit(manifest)
    assert handle.initial.status == "BLOCK_INCONCLUSIVE"
    assert handle.initial.error["code"] == "CONTROLLER_ERROR"
    assert not speculative._RESERVATIONS
    assert service._slots.acquire(blocking=False)
    service._slots.release()


def test_memory_scopes_rss_to_self_process_tree_not_unrelated_host_pids():
    rss, available = speculative._memory()
    assert rss > 0
    assert available > 0
    assert os.getpid() in speculative._descendant_pids(os.getpid())
    assert 1 not in speculative._descendant_pids(os.getpid())
    # Shared-host guard: own process RSS must be far smaller than full /proc sum when PID 1 exists.
    assert rss < 10 * 1024 ** 3
