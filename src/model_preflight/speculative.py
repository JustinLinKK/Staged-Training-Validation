"""Owned asynchronous checks with provisional admission and bounded concurrency."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from model_preflight.core.exceptions import ManifestError
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.engine.startup_policy import inconclusive_admission
from model_preflight.execution.timeout import kill_process_tree
from model_preflight.manifest.loader import load_manifest
from model_preflight.reporting.json_report import validate_report

_MEMORY_BUDGET = 60 * 1024 ** 3
_RESOURCE_LOCK = threading.Lock()
_RESERVATIONS: dict[str, int] = {}


def _descendant_pids(root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        with suppress(OSError, ValueError, IndexError):
            raw = path.read_text()
            rparen = raw.rfind(")")
            if rparen == -1:
                continue
            pid = int(path.parent.name)
            ppid = int(raw[rparen + 2:].split()[1])
            children.setdefault(ppid, []).append(pid)
    owned = {root_pid}
    stack = [root_pid]
    while stack:
        current = stack.pop()
        for child in children.get(current, ()):
            if child not in owned:
                owned.add(child)
                stack.append(child)
    return owned


def _memory() -> tuple[int, int]:
    page_size = os.sysconf("SC_PAGE_SIZE")
    rss = 0
    for pid in _descendant_pids(os.getpid()):
        with suppress(OSError, ValueError, IndexError):
            rss += int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * page_size
    available = next(int(line.split()[1]) * 1024
                     for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    return rss, available


@dataclass(frozen=True)
class CheckUpdate:
    request_id: str
    candidate_id: str
    candidate_hash: str
    manifest_hash: str
    status: str
    sequence: int
    terminal: bool
    admission_allowed: bool
    static_result: StageResult | None = None
    report: PreflightReport | None = None
    error: dict[str, str] | None = None
    speculative: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_schema_version": 2, "request_id": self.request_id,
            "candidate_id": self.candidate_id, "candidate_hash": self.candidate_hash,
            "manifest_hash": self.manifest_hash, "status": self.status,
            "sequence": self.sequence, "terminal": self.terminal,
            "admission_allowed": self.admission_allowed,
            "provisional": self.admission_allowed and self.status == "PASS_INCONCLUSIVE",
            "speculative_submission_allowed": self.admission_allowed and not self.terminal,
            "gpu_check_required": self.report.gpu_check_required if self.report else True,
            "static_result": self.static_result.to_dict() if self.static_result else None,
            "report": self.report.to_dict() if self.report else None,
            "error": self.error, "speculative": self.speculative,
        }


@dataclass(frozen=True)
class PreflightSubmission:
    initial: CheckUpdate
    completion: Future[CheckUpdate]
    _request: _Request = field(repr=False)

    def poll(self) -> CheckUpdate:
        return self.completion.result() if self.completion.done() else self.initial

    def cancel(self, reason: str = "execution_finished") -> bool:
        """Stop this check and its owned process tree after execution terminates."""
        return self._request.cancel(reason)


class PreflightService:
    """Share four concurrent checks by default within one framework process.

    Each check uses an API supervisor and its isolated CPU child. The slot covers
    both static setup and active startup; candidate loader children are governed
    separately by the manifest's maximum_processes limit.
    """

    def __init__(self, max_workers: int = 4) -> None:
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        self.max_workers = max_workers
        self._slots = threading.BoundedSemaphore(max_workers)
        self._lock = threading.Lock()
        self._requests: set[_Request] = set()
        self._closed = False
        atexit.register(self.close)

    def _reserve(self, request: _Request) -> bool:
        with _RESOURCE_LOCK:
            if request.reserved:
                return True
            rss, available = _memory()
            outstanding = sum(_RESERVATIONS.values())
            required = outstanding + request.memory_bytes
            if rss + required >= _MEMORY_BUDGET or required >= available:
                return False
            request.reserved = request.memory_bytes
            _RESERVATIONS[request.id] = request.reserved
            return True

    def submit(self, manifest_path: str | Path) -> PreflightSubmission:
        request = _Request(self, Path(manifest_path).resolve())
        with self._lock:
            if self._closed:
                raise RuntimeError("preflight service is closed")
            self._requests.add(request)
        threading.Thread(target=request.run, name="preflight-" + request.id,
                         daemon=True).start()
        request.ready.wait()
        assert request.initial is not None
        return PreflightSubmission(request.initial, request.completion, request)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            requests = tuple(self._requests)
        for request in requests:
            request.cancel("service_shutdown")


class _Request:
    def __init__(self, service: PreflightService, path: Path) -> None:
        self.service, self.path = service, path
        self.started = time.monotonic()
        try:
            self.source = path.read_bytes()
        except OSError as exc:
            raise ManifestError(str(exc)) from exc
        manifest = load_manifest(path)
        self.deadline = self.started + min(300.0, manifest.execution.total_timeout_seconds)
        self.memory_bytes = (manifest.execution.maximum_cpu_memory_mb + 1024) * 1024 ** 2
        self.reserved = 0
        self.candidate_id = manifest.candidate.id
        self.candidate_hash = "sha256:" + hashlib.sha256(json.dumps(
            (manifest.submission or {}).get("code_files", []), sort_keys=True,
        ).encode()).hexdigest()
        self.manifest_hash = "sha256:" + hashlib.sha256(self.source).hexdigest()
        self.id = uuid4().hex
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.completion: Future[CheckUpdate] = Future()
        self.completion.set_running_or_notify_cancel()
        self.initial: CheckUpdate | None = None
        self.snapshot: dict[str, Any] = {}
        self.process: subprocess.Popen[str] | None = None
        self.cancelled: str | None = None
        self.progress: Path | None = None
        self.failure: PreflightReport | None = None

    def _retained_failure(self, progress: Path) -> PreflightReport | None:
        with suppress(OSError, ValueError, KeyError, TypeError):
            report = PreflightReport.from_dict(json.loads(progress.read_text()))
            if (report.overall_status.value in {"FAIL", "BLOCK_INCONCLUSIVE"}
                    and report.candidate_id == self.candidate_id
                    and report.candidate_hash == self.candidate_hash):
                return report
        return None

    def _stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            with suppress(ProcessLookupError):
                kill_process_tree(self.process.pid)

    def cancel(self, reason: str) -> bool:
        with self.lock:
            if self.cancelled is not None or self.completion.done():
                return False
            self.cancelled = reason
            if self.progress is not None:
                self.failure = self._retained_failure(self.progress)
            self._stop()
            return True

    def _unchanged(self, report: PreflightReport | None = None) -> bool:
        try:
            return self._inputs_match(report)
        except (OSError, KeyError, TypeError, AttributeError):
            return False

    def _inputs_match(self, report: PreflightReport | None = None) -> bool:
        if self.path.read_bytes() != self.source:
            return False
        stages = ([stage.to_dict() for stage in report.stages] if report is not None
                  else self.snapshot.get("stages", []))
        contract = next((stage.get("evidence", {}).get("resolved_submission")
                         for stage in stages
                         if stage.get("name") == "submission_contract"), None)
        if not isinstance(contract, dict):
            return not stages
        return (all(hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
                    == item["sha256"].removeprefix("sha256:")
                    for item in contract["code_files"])
                and all(Path(item["path"]).exists() for item in contract.get("resources", [])
                        if item.get("required", True)))

    def _valid_report(self, report: PreflightReport) -> bool:
        validate_report(report)
        if report.candidate_id != self.candidate_id or report.candidate_hash != self.candidate_hash:
            return False
        if report.overall_status.value in {"FAIL", "BLOCK_INCONCLUSIVE"}:
            return not report.gpu_submission_recommended
        decision = inconclusive_admission(report.stages)
        startup = report.coverage.get("startup", {})
        if (not decision["eligible"] or not report.gpu_submission_recommended
                or report.coverage.get("scope") != "bounded_startup"
                or startup.get("contract_sha256") != decision["contract_sha256"]
                or self.snapshot and self.snapshot.get("contract_sha256")
                != decision["contract_sha256"]):
            return False
        if report.overall_status.value == "PASS_INCONCLUSIVE":
            return bool(startup.get("certificate") is False
                        and report.coverage.get("inconclusive_admission") == decision)
        execution = next((stage.evidence for stage in report.stages
                          if stage.name == "startup" and stage.status.value == "PASS"), {})
        required = startup.get("required_checks")
        completed = startup.get("completed_checks")
        return bool(report.overall_status.value in {"PASS", "PASS_WITH_RISK"}
                and startup.get("certificate") is True
                and startup.get("bounded_checks_complete") is True
                and isinstance(required, list) and bool(required)
                and isinstance(completed, list) and all(item in completed for item in required)
                and execution.get("scope") == "bounded_startup"
                and execution.get("pipeline_complete") is True
                and execution.get("contract_sha256") == decision["contract_sha256"])

    def _update(
        self, *, terminal: bool, report: PreflightReport | None = None,
        error: dict[str, str] | None = None,
    ) -> CheckUpdate:
        try:
            stages = [StageResult.from_dict(item) for item in self.snapshot.get("stages", [])]
            decision = inconclusive_admission(stages)
        except (KeyError, TypeError, ValueError):
            stages = []
            decision = {"eligible": False, "status": "BLOCK_INCONCLUSIVE"}
        allowed = decision["eligible"] is True
        status = decision["status"]
        if allowed and (self.snapshot.get("scope") != "pre_execution_static"
                        or self.snapshot.get("startup_certificate") is not False
                        or self.snapshot.get("contract_sha256") != decision["contract_sha256"]):
            status, allowed = "BLOCK_INCONCLUSIVE", False
        if report is not None:
            status = report.overall_status.value
            allowed = report.gpu_submission_recommended
        if allowed and not self._unchanged(report):
            error = {"code": "INPUT_CHANGED", "message": "inputs changed during preflight"}
        if error and (error["code"] == "INPUT_CHANGED"
                      or error["code"] in {"MALFORMED_REPORT", "CANCELLED"} and status != "FAIL"):
            status, allowed = "BLOCK_INCONCLUSIVE", False
        return CheckUpdate(
            request_id=self.id, candidate_id=self.candidate_id,
            candidate_hash=report.candidate_hash if report else self.candidate_hash,
            manifest_hash=self.manifest_hash, status=status,
            sequence=2 if terminal and self.initial is not None else 1,
            terminal=terminal, admission_allowed=allowed,
            static_result=next((stage for stage in stages if stage.name == "static_source"), None),
            report=report, error=error, speculative=self.snapshot,
        )

    def run(self) -> None:
        acquired = False
        final = None
        retained = None
        try:
            while not acquired:
                if self.cancelled:
                    raise InterruptedError(self.cancelled)
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("total preflight budget exhausted waiting for a worker")
                acquired = self.service._slots.acquire(timeout=min(0.1, remaining))
            while not self.service._reserve(self):
                if self.cancelled:
                    raise InterruptedError(self.cancelled)
                if time.monotonic() >= self.deadline:
                    raise TimeoutError("total preflight budget exhausted waiting for memory")
                time.sleep(0.05)
            if time.monotonic() >= self.deadline:
                raise TimeoutError("total preflight budget exhausted after resource acquisition")
            with tempfile.TemporaryDirectory(prefix="model-preflight-") as temporary:
                directory = Path(temporary)
                progress = directory / "progress.json"
                self.progress = progress
                result = directory / "report.json"
                environment = dict(os.environ)
                environment["MODEL_PREFLIGHT_PROGRESS_PATH"] = str(progress)
                environment.pop("MODEL_PREFLIGHT_STARTUP_GATE", None)
                environment["CUDA_VISIBLE_DEVICES"] = ""
                command = [sys.executable, "-c", (
                    "import json,sys; from pathlib import Path; "
                    "from model_preflight.api import check; "
                    "r=check(sys.argv[1],use_cache=False); "
                    "Path(sys.argv[2]).write_text(json.dumps(r.to_dict()))"
                ), str(self.path), str(result)]
                with self.lock:
                    if self.cancelled:
                        raise InterruptedError(self.cancelled)
                    if time.monotonic() >= self.deadline:
                        raise TimeoutError("total preflight budget exhausted before launch")
                    self.process = subprocess.Popen(
                        command, env=environment, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, start_new_session=True, text=True,
                    )
                snapshot_path = progress.with_suffix(".speculative.json")
                while True:
                    retained = self._retained_failure(progress)
                    if self.cancelled:
                        raise InterruptedError(self.cancelled)
                    if not self.snapshot and snapshot_path.exists():
                        self.snapshot = json.loads(snapshot_path.read_text())
                        if (self.snapshot.get("candidate_id") != self.candidate_id
                                or self.snapshot.get("candidate_hash") != self.candidate_hash
                                or not self._unchanged()):
                            raise ValueError("INPUT_CHANGED")
                        update = self._update(terminal=False)
                        if update.admission_allowed:
                            self.initial = update
                            self.ready.set()
                    if time.monotonic() >= self.deadline:
                        raise TimeoutError("total preflight budget exhausted")
                    if self.process.poll() is not None:
                        break
                    time.sleep(0.05)
                if not self._unchanged():
                    raise ValueError("INPUT_CHANGED")
                if self.process.returncode != 0:
                    retained = self._retained_failure(progress)
                    raise RuntimeError(f"preflight API exited {self.process.returncode}")
                retained = self._retained_failure(progress)
                try:
                    report = PreflightReport.from_dict(json.loads(result.read_text()))
                    if not self._valid_report(report):
                        raise ValueError("invalid final receipt")
                except Exception as exc:
                    raise ValueError("MALFORMED_REPORT") from exc
                if not self._unchanged(report):
                    raise ValueError("INPUT_CHANGED")
                if report.overall_status.value in {"FAIL", "BLOCK_INCONCLUSIVE"}:
                    retained = report
                if time.monotonic() >= self.deadline:
                    raise TimeoutError("total preflight budget exhausted before final acceptance")
                final = self._update(terminal=True, report=report)
        except Exception as exc:
            code = ("CANCELLED" if self.cancelled else "INPUT_CHANGED"
                    if str(exc) == "INPUT_CHANGED" else "MALFORMED_REPORT"
                    if str(exc) == "MALFORMED_REPORT" else "TIMEOUT"
                    if isinstance(exc, TimeoutError) else "CONTROLLER_ERROR")
            final = self._update(terminal=True, report=retained or self.failure,
                                 error={"code": code, "message": str(exc)})
        finally:
            self._stop()
            if self.process is not None:
                self.process.wait()
            with _RESOURCE_LOCK:
                _RESERVATIONS.pop(self.id, None)
                self.reserved = 0
            if acquired:
                self.service._slots.release()
            with self.lock:
                if self.cancelled:
                    final = self._update(terminal=True, report=retained or self.failure, error={
                        "code": "CANCELLED", "message": self.cancelled})
                assert final is not None
                if self.initial is None:
                    self.initial = final
                self.completion.set_result(final)
            self.ready.set()
            with self.service._lock:
                self.service._requests.discard(self)


_DEFAULT_SERVICE = PreflightService()


def submit(manifest_path: str | Path) -> PreflightSubmission:
    """Submit through the shared four-worker service; static admission is provisional."""
    return _DEFAULT_SERVICE.submit(manifest_path)
