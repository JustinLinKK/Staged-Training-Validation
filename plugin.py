"""Agent-neutral static-check protocol and speculative two-epoch admission.

The light image checks source, not arbitrary training environments. Agents
provide a CPU probe command from their own candidate environment. A probe is
accepted only if it exits cleanly and reports exactly two completed epochs.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
import uuid
import yaml
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from typing import Any, Callable

from .preflight import check_source


def check_request(request: dict[str, Any]) -> dict[str, Any]:
    """One JSON request to one JSON report; never run candidate source."""
    if request.get("version") != 1 or not isinstance(request.get("source"), str):
        raise ValueError("expected version=1 and string source")
    working_directory = request.get("working_directory")
    if working_directory is not None and not Path(working_directory).is_dir():
        raise ValueError("working_directory does not exist")
    modules = request.get("available_modules")
    if modules is not None and (not isinstance(modules, list) or not all(isinstance(x, str) for x in modules)):
        raise ValueError("available_modules must be a list of strings")
    shared_memory_bytes = request.get("shared_memory_bytes")
    if shared_memory_bytes is not None and (type(shared_memory_bytes) is not int or shared_memory_bytes < 0):
        raise ValueError("shared_memory_bytes must be a nonnegative integer")
    candidate_memory_limit_bytes = request.get("candidate_memory_limit_bytes")
    if candidate_memory_limit_bytes is not None and (
        type(candidate_memory_limit_bytes) is not int or candidate_memory_limit_bytes <= 0
    ):
        raise ValueError("candidate_memory_limit_bytes must be a positive integer")
    report = check_source(
        request["source"],
        filename=str(request.get("filename") or "<candidate>"),
        execution_timeout_seconds=request.get("execution_timeout_seconds", 3600),
        working_directory=working_directory,
        available_modules=set(modules) if modules is not None else None,
        shared_memory_bytes=shared_memory_bytes,
        candidate_memory_limit_bytes=candidate_memory_limit_bytes,
    )
    return {"version": 1, **report}


class DockerStaticChecker:
    """Run the small static checker without network, GPU, or writable mounts."""

    def __init__(
        self, image: str = "lightning-preflight:local", timeout_seconds: int = 60,
        available_modules: set[str] | None = None,
    ):
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.available_modules = available_modules

    def __call__(
        self, source: str, *, filename: str = "<candidate>",
        execution_timeout_seconds: int | None = 3600,
        working_directory: str | os.PathLike[str] | None = None,
        candidate_memory_limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        root = Path(working_directory).resolve() if working_directory is not None else None
        command = [
            "docker", "run", "--rm", "-i", "--network", "none", "--read-only",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "64", "--memory", "512m", "--cpus", "1",
        ]
        if root is not None:
            command += ["--mount", f"type=bind,src={root},dst=/candidate,readonly"]
        command += [self.image]
        request = {
            "version": 1, "source": source, "filename": filename,
            "execution_timeout_seconds": execution_timeout_seconds,
            "working_directory": "/candidate" if root is not None else None,
        }
        if candidate_memory_limit_bytes is not None:
            request["candidate_memory_limit_bytes"] = candidate_memory_limit_bytes
        if self.available_modules is not None:
            request["available_modules"] = sorted(self.available_modules)
        try:
            stats = os.statvfs("/dev/shm")
            request["shared_memory_bytes"] = stats.f_bavail * stats.f_frsize
        except OSError:
            pass
        completed = subprocess.run(
            command, input=json.dumps(request), text=True, capture_output=True,
            timeout=self.timeout_seconds, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"preflight container failed ({completed.returncode}): {completed.stderr[-1000:]}")
        report = json.loads(completed.stdout)
        if report.get("version") != 1 or not isinstance(report.get("admitted"), bool):
            raise RuntimeError("preflight container returned an invalid report")
        report["container_limits"] = [
            "third-party library registry checks require libraries installed in the checker image",
            "hardware-specific checks requiring nvidia-smi are unavailable in the CPU-only image",
        ]
        return report


@dataclass(frozen=True)
class ProbeSpec:
    argv: tuple[str, ...]
    cwd: Path
    timeout_seconds: int = 300


@dataclass(frozen=True)
class StagedSpec:
    """A bounded JSON-lines staged checker process; production argv is CPU Docker."""

    argv: tuple[str, ...]
    cwd: Path
    timeout_seconds: int = 300
    candidate_source_path: Path | None = None


def staged_spec_from_environment(
    manifest_path: Path, workspace: Path, candidate_source_path: Path | None = None,
    *, transport: str = "auto", model_cache_root: Path | None = None,
    worker_memory_mb: int = 2048,
) -> StagedSpec:
    """Run the complete staged package in a restricted CPU image, directly or via host socket."""
    image = os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip()
    if not image:
        raise ValueError("LIGHTNING_PREFLIGHT_STAGED_IMAGE is required")
    root = Path(workspace).resolve()
    manifest = Path(manifest_path).resolve()
    if not root.is_dir() or not manifest.is_file():
        raise ValueError("staged workspace and manifest must exist")
    manifest_data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    execution_data = manifest_data.get("execution") if isinstance(manifest_data, dict) else None
    maximum_processes = (
        execution_data.get("maximum_processes", 64)
        if isinstance(execution_data, dict) else 64
    )
    if type(maximum_processes) is not int or maximum_processes < 1:
        raise ValueError("staged maximum_processes must be a positive integer")
    pids_limit = min(maximum_processes, 128)
    try:
        relative = manifest.relative_to(root)
    except ValueError as exc:
        raise ValueError("staged manifest must be inside the read-only workspace") from exc
    candidate_source = Path(candidate_source_path).resolve() if candidate_source_path else None
    if candidate_source is not None:
        try:
            candidate_source.relative_to(root)
        except ValueError as exc:
            raise ValueError("staged candidate source must be inside the read-only workspace") from exc
        if not candidate_source.is_file():
            raise ValueError("staged candidate source must exist")
        candidate_data = manifest_data.get("candidate") if isinstance(manifest_data, dict) else None
        candidate_root_value = candidate_data.get("root") if isinstance(candidate_data, dict) else None
        candidate_id = candidate_data.get("id") if isinstance(candidate_data, dict) else None
        if not isinstance(candidate_id, str) or not candidate_id or Path(candidate_id).name != candidate_id:
            raise ValueError("staged manifest requires a one-component candidate ID")
        if not isinstance(candidate_root_value, str) or not candidate_root_value:
            raise ValueError("staged manifest requires a candidate root")
        candidate_root = (manifest.parent / candidate_root_value).resolve()
        try:
            candidate_root.relative_to(root)
            candidate_source.relative_to(candidate_root)
        except ValueError as exc:
            raise ValueError("staged candidate source must be inside the manifest candidate root") from exc
    timeout = int(os.environ.get("LIGHTNING_PREFLIGHT_STAGED_TIMEOUT", "300"))
    if timeout <= 0:
        raise ValueError("staged timeout must be positive")
    if transport not in {"auto", "docker"}:
        raise ValueError("unknown staged transport")
    if type(worker_memory_mb) is not int or not 512 <= worker_memory_mb <= 8192:
        raise ValueError("staged worker memory must be 512-8192 MiB")
    socket_name = os.environ.get("LIGHTNING_PREFLIGHT_STAGED_SOCKET", "").strip()
    if transport == "auto" and socket_name:
        if model_cache_root is not None:
            raise ValueError("model cache is configured only by the trusted Docker host service")
        if worker_memory_mb != 2048:
            raise ValueError("staged worker memory is configured only by the trusted Docker host service")
        socket_path = Path(socket_name).resolve()
        if not socket_path.is_socket() or candidate_source is None:
            raise ValueError("staged socket and bound candidate source are required")
        host_root_name = os.environ.get("LIGHTNING_PREFLIGHT_STAGED_RUN_ROOT", "").strip()
        host_root = Path(host_root_name).resolve(strict=True) if host_root_name else root
        if not root.is_relative_to(host_root):
            raise ValueError("staged workspace must be inside the host run root")
        argv = (
            sys.executable, "-m", "Preflight_checker.staged_service", "client",
            "--socket", str(socket_path), "--manifest", str(manifest.relative_to(host_root)),
            "--source", str(candidate_source.relative_to(host_root)),
            "--node-id", candidate_id, "--timeout", str(timeout),
        )
        return StagedSpec(argv, root, timeout, candidate_source)
    entrypoint = os.environ.get("LIGHTNING_PREFLIGHT_STAGED_ENTRYPOINT", "model-preflight").strip()
    if entrypoint not in {"model-preflight", "python"}:
        raise ValueError("staged entrypoint must be model-preflight or python")
    fixture_alias: tuple[str, ...] = ()
    if candidate_source is not None:
        task_data = manifest_data.get("task") if isinstance(manifest_data, dict) else None
        if isinstance(task_data, dict) and task_data.get("fixture_root") in {"./fixture", "fixture"}:
            fixture = manifest.parent / "fixture"
            if fixture.is_symlink() or not fixture.is_dir():
                raise ValueError("staged fixture must be a real directory")
            fixture = fixture.resolve(strict=True)
            if not fixture.is_relative_to(root) or not fixture.is_relative_to(candidate_root):
                raise ValueError("staged fixture escapes the candidate root")
            # Each stage uses its own temporary cwd, so the worker links that cwd's
            # input name to this already read-only workspace fixture.
            fixture_alias = ("--env", "MODEL_PREFLIGHT_WORKER_INPUT_ALIAS=1")
    argv = (
        "docker", "run", "--rm", "--init", "--name", f"preflight-staged-{uuid.uuid4().hex}",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", str(pids_limit),
        "--cpus", "4", "--memory", "2g" if worker_memory_mb == 2048 else f"{worker_memory_mb}m",
        "--workdir", "/tmp",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=1g,mode=1777",
        "--mount", f"type=bind,src={root},dst=/work,readonly",
        "--env", "CUDA_VISIBLE_DEVICES=-1", "--env", "NVIDIA_VISIBLE_DEVICES=void",
    )
    argv += fixture_alias
    if model_cache_root is not None:
        cache = Path(model_cache_root)
        if cache.is_symlink() or not cache.is_dir():
            raise ValueError("model cache must be an existing non-symlink directory")
        cache = cache.resolve(strict=True)
        argv += (
            "--mount", f"type=bind,src={cache},dst=/mnt/candidate-model-cache,readonly",
            "--env", "HOME=/tmp",
            "--env", "HF_HOME=/mnt/candidate-model-cache/hf",
            "--env", "XDG_CACHE_HOME=/mnt/candidate-model-cache/xdg",
            "--env", "TORCH_HOME=/mnt/candidate-model-cache/torch",
            "--env", "HF_HUB_OFFLINE=1",
        )
    if entrypoint == "python":
        checker_root = Path(__file__).resolve().parent
        argv += (
            "--mount", f"type=bind,src={checker_root},dst=/checker,readonly",
            "--env", "PYTHONPATH=/checker/src", "--entrypoint", "python",
            image, "-m", "model_preflight.cli", "check",
            str(Path("/work") / relative), "--format", "events",
        )
    else:
        argv += (image, "check", str(Path("/work") / relative), "--format", "events")
    return StagedSpec(argv, root, timeout, candidate_source)


def immutable_candidate_staged_spec(
    manifest_path: Path, workspace: Path, candidate_source_path: Path,
) -> StagedSpec:
    """Bind a CPU check to inputs outside the GPU candidate's writable directory.

    Some GPU jobs write submissions and training caches next to runfile.py.
    Hashing that shared directory after speculative submission falsely reports
    INPUT_CHANGED. The CPU service instead receives an immutable input snapshot;
    the GPU runner still receives the original source path.
    """
    if (Path(workspace).is_symlink() or Path(manifest_path).is_symlink()
            or Path(candidate_source_path).is_symlink()):
        raise ValueError("immutable staged inputs must not be linked")
    root = Path(workspace).resolve(strict=True)
    manifest = Path(manifest_path).resolve(strict=True)
    source = Path(candidate_source_path).resolve(strict=True)
    if (manifest.name != "preflight.yaml" or source.name != "runfile.py"
            or manifest.parent != source.parent or not source.parent.is_relative_to(root)
            or source.parent == root):
        raise ValueError("immutable staged inputs require a per-node source")
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    candidate = data.get("candidate") if isinstance(data, dict) else None
    task = data.get("task") if isinstance(data, dict) else None
    node_id = candidate.get("id") if isinstance(candidate, dict) else None
    if (not isinstance(node_id, str) or not node_id or Path(node_id).name != node_id
            or candidate.get("root") != "." or not isinstance(task, dict)
            or task.get("name") not in {
                "cassava-leaf-disease-classification",
                "uw-madison-gi-tract-image-segmentation",
            }
            or task.get("fixture_root") not in {"fixture", "./fixture"}):
        raise ValueError("immutable staged inputs require an approved fixture contract")
    fixture = manifest.parent / "fixture"
    if (fixture.is_symlink() or not fixture.is_dir()
            or any(path.is_symlink() or not (path.is_file() or path.is_dir())
                   for path in fixture.rglob("*"))):
        raise ValueError("immutable staged fixture must contain only real files")
    snapshots = root / "preflight_input_snapshots"
    if snapshots.is_symlink():
        raise ValueError("immutable staged snapshot root is linked")
    snapshots.mkdir(exist_ok=True)
    destination = snapshots / node_id
    if destination.is_relative_to(source.parent):
        raise ValueError("immutable snapshot cannot be inside the GPU writable directory")
    destination.mkdir(mode=0o700)
    try:
        staged_source = destination / source.name
        staged_manifest = destination / manifest.name
        source_bytes = source.read_bytes()
        manifest_bytes = manifest.read_bytes()
        staged_source.write_bytes(source_bytes)
        staged_manifest.write_bytes(manifest_bytes)
        shutil.copytree(fixture, destination / "fixture", symlinks=False)
        if source.read_bytes() != source_bytes or manifest.read_bytes() != manifest_bytes:
            raise ValueError("candidate inputs changed while being snapshotted")
        for path in destination.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)
        destination.chmod(0o555)
        return staged_spec_from_environment(staged_manifest, root, staged_source)
    except Exception:
        for path in destination.rglob("*"):
            if path.is_dir() and not path.is_symlink():
                path.chmod(0o700)
        destination.chmod(0o700)
        shutil.rmtree(destination)
        raise


class StagedPreflight:
    """Keep the source gate, then correlate a staged CPU verdict with one job."""

    def __init__(self, static_check: Callable[..., dict[str, Any]] = check_source):
        self.static_check = static_check

    @staticmethod
    def _next_event(
        process: subprocess.Popen, pending: bytearray, deadline: float,
        abort_event: Event | None = None,
    ) -> dict[str, Any]:
        assert process.stdout is not None
        while True:
            if abort_event is not None and abort_event.is_set():
                raise ValueError("speculative check discarded after code revision")
            if b"\n" in pending:
                raw, _, rest = pending.partition(b"\n")
                pending[:] = rest
                event = json.loads(raw)
                if not isinstance(event, dict):
                    raise ValueError("staged event is not an object")
                return event
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("staged worker timed out")
            if not select.select(
                [process.stdout], [], [], min(remaining, 0.1) if abort_event is not None else remaining,
            )[0]:
                if abort_event is not None:
                    continue
                raise TimeoutError("staged worker timed out")
            chunk = os.read(process.stdout.fileno(), 4096)
            if not chunk:
                raise EOFError("staged worker ended before terminal event")
            pending.extend(chunk)
            if len(pending) > 1_000_000:
                raise ValueError("staged event exceeds one megabyte")

    @staticmethod
    def _valid_initial(event: dict[str, Any], node_id: str) -> bool:
        return (
            event.get("event_schema_version") == 1
            and event.get("candidate_id") == node_id
            and isinstance(event.get("request_id"), str)
            and bool(event["request_id"])
            and isinstance(event.get("candidate_hash"), str)
            and bool(event["candidate_hash"])
            and isinstance(event.get("fixture_hash"), str)
            and bool(event["fixture_hash"])
            and isinstance(event.get("manifest_hash"), str)
            and bool(event["manifest_hash"])
            and event.get("sequence") == 1
            and event.get("status") == "STATIC_PASS"
            and event.get("terminal") is False
        )

    @staticmethod
    def _valid_terminal(first: dict[str, Any], final: dict[str, Any]) -> bool:
        envelope_valid = (
            final.get("event_schema_version") == 1
            and final.get("request_id") == first["request_id"]
            and final.get("candidate_id") == first["candidate_id"]
            and final.get("candidate_hash") == first["candidate_hash"]
            and final.get("fixture_hash") == first["fixture_hash"]
            and final.get("manifest_hash") == first["manifest_hash"]
            and final.get("sequence") == 2
            and final.get("terminal") is True
            and final.get("status") in {"FULL_PASS", "FAIL", "INCONCLUSIVE", "INTERNAL_ERROR"}
        )
        if not envelope_valid:
            return False
        report = final.get("report")
        if final["status"] in {"FULL_PASS", "FAIL"}:
            return (
                isinstance(report, dict)
                and report.get("overall_status") == (
                    "PASS" if final["status"] == "FULL_PASS" else "FAIL"
                )
                and report.get("candidate_id") == first["candidate_id"]
                and report.get("candidate_hash") == first["candidate_hash"]
            )
        return report is None or (
            isinstance(report, dict)
            and report.get("overall_status") == final["status"]
            and report.get("candidate_id") == first["candidate_id"]
            and report.get("candidate_hash") == first["candidate_hash"]
        )

    @staticmethod
    def _valid_static_terminal(event: dict[str, Any], node_id: str) -> bool:
        report = event.get("report")
        static = event.get("static_result")
        return (
            event.get("event_schema_version") == 1
            and event.get("candidate_id") == node_id
            and isinstance(event.get("request_id"), str)
            and bool(event["request_id"])
            and event.get("sequence") == 1
            and event.get("status") == "FAIL"
            and event.get("terminal") is True
            and isinstance(static, dict)
            and static.get("name") == "static_source"
            and static.get("status") == "FAIL"
            and isinstance(report, dict)
            and report.get("overall_status") == "FAIL"
            and report.get("candidate_id") == node_id
            and report.get("candidate_hash") == event.get("candidate_hash")
        )

    def run(
        self, source: str, *, workspace: Path, node_id: str,
        submit: Callable[[], str], cancel: Callable[[str], Any], staged: StagedSpec,
        execution_timeout_seconds: int | None = 3600,
        static_report: dict[str, Any] | None = None,
        abort_event: Event | None = None,
        admission_ready: Event | None = None,
    ) -> dict[str, Any]:
        if not node_id or Path(node_id).name != node_id:
            raise ValueError("node_id must be one path component")
        report_dir = Path(workspace) / "preflight" / node_id
        report_dir.mkdir(parents=True, exist_ok=True)
        report = static_report if static_report is not None else self.static_check(
            source, filename=f"candidate-{node_id}.py",
            execution_timeout_seconds=execution_timeout_seconds,
            working_directory=workspace,
        )
        (report_dir / "static.json").write_text(json.dumps(report, indent=2) + "\n")
        if not report["admitted"]:
            outcome = {"status": "static_rejected", "static": report, "job_id": None}
            (report_dir / "decision.json").write_text(json.dumps(outcome, indent=2) + "\n")
            return outcome
        if not staged.argv or staged.timeout_seconds <= 0:
            raise ValueError("staged worker requires argv and a positive timeout")
        if staged.candidate_source_path is not None:
            try:
                source_matches = staged.candidate_source_path.read_bytes() == source.encode("utf-8")
            except OSError:
                source_matches = False
            if not source_matches:
                outcome = {"status": "staged_inconclusive", "job_id": None,
                           "reason": "candidate_source_mismatch", "static": report}
                (report_dir / "decision.json").write_text(json.dumps(outcome, indent=2) + "\n")
                return outcome
        environment = os.environ.copy()
        environment.update({"CUDA_VISIBLE_DEVICES": "-1", "NVIDIA_VISIBLE_DEVICES": "void"})
        deadline = time.monotonic() + staged.timeout_seconds
        job_id: str | None = None
        process = None
        terminal_reader: ThreadPoolExecutor | None = None
        pending = bytearray()
        timeline: dict[str, int] = {}
        outcome: dict[str, Any]
        with (report_dir / "staged.stderr.log").open("wb") as stderr:
            try:
                process = subprocess.Popen(
                    staged.argv, cwd=staged.cwd, env=environment,
                    stdout=subprocess.PIPE, stderr=stderr, start_new_session=True,
                )
                first = self._next_event(process, pending, deadline, abort_event)
                (report_dir / "staged.initial.json").write_text(json.dumps(first, indent=2) + "\n")
                if (set(first) == {"error"} and isinstance(first.get("error"), str)
                        and 0 < len(first["error"]) <= 80):
                    outcome = {"status": "staged_inconclusive", "job_id": None,
                               "reason": "host_service_error", "detail": first["error"],
                               "static": report}
                elif self._valid_static_terminal(first, node_id):
                    exit_code = process.wait(timeout=max(0.001, deadline - time.monotonic()))
                    outcome = (
                        {"status": "staged_static_rejected", "job_id": None,
                         "staged": first, "static": report}
                        if exit_code == 10 else
                        {"status": "staged_inconclusive", "job_id": None,
                         "reason": "worker_exit_mismatch", "exit_code": exit_code,
                         "staged": first, "static": report}
                    )
                elif not self._valid_initial(first, node_id):
                    outcome = {"status": "staged_inconclusive", "job_id": None,
                               "reason": "invalid_initial_event", "static": report}
                else:
                    timeline["static_pass_received_monotonic_ns"] = time.monotonic_ns()
                    # A reviewed draft can wait behind later draft generation.
                    # Keep draining the CPU worker while admission waits for
                    # review, otherwise a full pipe can block its terminal
                    # verdict until after the worker's timeout.
                    terminal_reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="staged-terminal")

                    def read_terminal() -> tuple[dict[str, Any], int]:
                        event = self._next_event(process, pending, deadline, abort_event)
                        return event, time.monotonic_ns()

                    terminal_future = terminal_reader.submit(read_terminal)
                    if admission_ready is not None:
                        while not admission_ready.wait(0.05):
                            if abort_event is not None and abort_event.is_set():
                                raise ValueError("speculative check discarded after code revision")
                    if abort_event is not None and abort_event.is_set():
                        raise ValueError("speculative check discarded after code revision")
                    early_failure = False
                    if admission_ready is not None and terminal_future.done():
                        early_final, _ = terminal_future.result()
                        if self._valid_terminal(first, early_final) and early_final["status"] == "FAIL":
                            exit_code = process.wait(timeout=max(0.001, deadline - time.monotonic()))
                            early_failure = exit_code == 10 and (
                                staged.candidate_source_path is None or (
                                    staged.candidate_source_path.is_file()
                                    and staged.candidate_source_path.read_bytes() == source.encode("utf-8")
                                )
                            )
                    if not early_failure:
                        timeline["submit_started_monotonic_ns"] = time.monotonic_ns()
                        job_id = submit()
                        timeline["submit_returned_monotonic_ns"] = time.monotonic_ns()
                    final, buffered_at = terminal_future.result()
                    timeline["terminal_buffered_monotonic_ns"] = buffered_at
                    timeline["terminal_received_monotonic_ns"] = time.monotonic_ns()
                    (report_dir / "staged.json").write_text(json.dumps(final, indent=2) + "\n")
                    if not self._valid_terminal(first, final):
                        outcome = {"status": "staged_inconclusive", "job_id": job_id,
                                   "reason": "invalid_terminal_event", "static": report}
                    else:
                        exit_code = process.wait(timeout=max(0.001, deadline - time.monotonic()))
                        expected_exit = {
                            "FULL_PASS": 0, "FAIL": 10, "INCONCLUSIVE": 20,
                            "INTERNAL_ERROR": 40,
                        }[final["status"]]
                        if exit_code != expected_exit:
                            outcome = {"status": "staged_inconclusive", "job_id": job_id,
                                       "reason": "worker_exit_mismatch", "exit_code": exit_code,
                                       "staged": final, "static": report}
                        elif staged.candidate_source_path is not None and (
                            not staged.candidate_source_path.is_file()
                            or staged.candidate_source_path.read_bytes() != source.encode("utf-8")
                        ):
                            outcome = {"status": "staged_inconclusive", "job_id": job_id,
                                       "reason": "candidate_source_changed",
                                       "staged": final, "static": report}
                        elif final["status"] == "FAIL":
                            if job_id is not None:
                                cancel(job_id)
                            outcome = {"status": "staged_rejected", "job_id": job_id,
                                       "staged": final, "static": report}
                        elif final["status"] == "FULL_PASS":
                            outcome = {"status": "staged_passed", "job_id": job_id,
                                       "staged": final, "static": report}
                        else:
                            outcome = {"status": "staged_inconclusive", "job_id": job_id,
                                       "reason": final["status"], "staged": final, "static": report}
            except (OSError, ValueError, EOFError, TimeoutError, subprocess.TimeoutExpired) as exc:
                outcome = {"status": "staged_inconclusive", "job_id": job_id,
                           "reason": "worker_timeout" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else "worker_error",
                           "detail": f"{type(exc).__name__}: {exc}", "static": report}
            finally:
                if process is not None:
                    killed = process.poll() is None
                    if killed:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            killed = False
                    if terminal_reader is not None:
                        terminal_reader.shutdown(wait=True)
                    process.wait()
                    if process.stdout is not None:
                        process.stdout.close()
                    if killed and staged.argv[:2] == ("docker", "run") and "--name" in staged.argv:
                        index = staged.argv.index("--name")
                        name = staged.argv[index + 1] if index + 1 < len(staged.argv) else ""
                        if name.startswith("preflight-staged-"):
                            try:
                                removed = subprocess.run(
                                    ["docker", "rm", "-f", name], capture_output=True,
                                    text=True, timeout=15, check=False,
                                )
                                outcome["container_cleanup"] = (
                                    "removed" if removed.returncode == 0 else "failed"
                                )
                            except (OSError, subprocess.TimeoutExpired):
                                outcome["container_cleanup"] = "failed"
        if timeline:
            outcome["timeline"] = timeline
        (report_dir / "decision.json").write_text(json.dumps(outcome, indent=2) + "\n")
        return outcome


class SpeculativeReviewAttempt:
    """Start static/CPU checks while the agent reviews immutable candidate source.

    The GPU submission callback is deliberately withheld until review finishes.
    Revised source invalidates this attempt; callers discard it and check the
    revised source afresh rather than applying an old CPU verdict to new code.
    """

    def __init__(
        self, source: str, *, workspace: Path, node_id: str, staged: StagedSpec,
        execution_timeout_seconds: int | None = 3600,
        static_report: dict[str, Any] | None = None,
    ) -> None:
        self.source = source
        self.workspace = Path(workspace).resolve()
        self.node_id = node_id
        self.static_report = static_report
        self._ready = Event()
        self._aborted = Event()
        self._lock = Lock()
        self._discarded = False
        self._activated = False
        self._submit_callback: Callable[[], str] | None = None
        self._cancel_callback: Callable[[str], Any] | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="staged-review")
        self._future = self._pool.submit(
            StagedPreflight().run, source, workspace=self.workspace,
            node_id=node_id, submit=self._submit, cancel=self._cancel,
            staged=staged, execution_timeout_seconds=execution_timeout_seconds,
            static_report=static_report,
            abort_event=self._aborted,
            admission_ready=self._ready,
        )

    def matches(self, source: str, *, node_id: str, workspace: Path) -> bool:
        return (
            source == self.source and node_id == self.node_id
            and Path(workspace).resolve() == self.workspace
        )

    def _submit(self) -> str:
        self._ready.wait()
        with self._lock:
            if self._discarded:
                raise ValueError("reviewed candidate changed; speculative attempt discarded")
            callback = self._submit_callback
        assert callback is not None
        return callback()

    def _cancel(self, job_id: str) -> Any:
        with self._lock:
            callback = self._cancel_callback
        assert callback is not None
        return callback(job_id)

    def activate(
        self, *, submit: Callable[[], str], cancel: Callable[[str], Any],
    ) -> dict[str, Any]:
        with self._lock:
            if self._discarded:
                raise ValueError("speculative attempt was discarded")
            if self._activated:
                raise ValueError("speculative attempt was already activated")
            self._activated = True
            self._submit_callback = submit
            self._cancel_callback = cancel
        self._ready.set()
        try:
            return self._future.result()
        finally:
            self._pool.shutdown(wait=True)

    def discard(self) -> None:
        with self._lock:
            if self._activated:
                raise ValueError("cannot discard an activated speculative attempt")
            if self._discarded:
                return
            self._discarded = True
        self._aborted.set()
        self._ready.set()
        try:
            self._future.result()
        finally:
            self._pool.shutdown(wait=True)
            report_dir = self.workspace / "preflight" / self.node_id
            discarded_dir = report_dir / "pre_review_discarded"
            for name in (
                "static.json", "staged.stderr.log", "staged.initial.json",
                "staged.json", "decision.json",
            ):
                evidence = report_dir / name
                if evidence.is_file():
                    discarded_dir.mkdir(parents=True, exist_ok=True)
                    evidence.replace(discarded_dir / name)

    def discard_if_pending(self) -> None:
        with self._lock:
            pending = not self._activated and not self._discarded
        if pending:
            self.discard()


def probe_from_environment(script_path: Path, working_directory: Path, node_id: str) -> ProbeSpec:
    """Run a trusted probe command in a CPU-only container, never on the host."""
    image = os.environ.get("LIGHTNING_PREFLIGHT_CPU_PROBE_IMAGE", "").strip()
    if not image:
        raise ValueError("LIGHTNING_PREFLIGHT_CPU_PROBE_IMAGE is required for isolated CPU probing")
    workspace = Path(working_directory).resolve()
    candidate = Path(script_path).resolve()
    if not workspace.is_dir() or not candidate.is_file():
        raise ValueError("CPU probe workspace and candidate script must exist")
    try:
        candidate_relative = candidate.relative_to(workspace)
    except ValueError as exc:
        raise ValueError("CPU probe candidate must be inside the read-only workspace") from exc
    raw = os.environ.get("LIGHTNING_PREFLIGHT_CPU_PROBE_ARGV")
    if not raw:
        raise ValueError("LIGHTNING_PREFLIGHT_CPU_PROBE_ARGV is required")
    try:
        template = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("CPU probe command must be a JSON argv array") from exc
    if not isinstance(template, list) or not template or not all(isinstance(item, str) for item in template):
        raise ValueError("CPU probe command must be a nonempty JSON argv array")
    if not any("{script_path}" in item for item in template):
        raise ValueError("CPU probe command must include {script_path}")
    if not any("{epochs}" in item for item in template):
        raise ValueError("CPU probe command must include {epochs}")
    replacements = {
        "{script_path}": str(Path("/candidate") / candidate_relative),
        "{working_directory}": "/candidate",
        "{scratch_directory}": "/scratch",
        "{node_id}": str(node_id),
        "{epochs}": "2",
    }
    argv = []
    for item in template:
        for key, value in replacements.items():
            item = item.replace(key, value)
        argv.append(item)
    timeout = int(os.environ.get("LIGHTNING_PREFLIGHT_CPU_PROBE_TIMEOUT", "300"))
    if timeout <= 0:
        raise ValueError("CPU probe timeout must be positive")
    checker_root = Path(__file__).resolve().parent
    command = [
        "docker", "run", "--rm", "--name", f"preflight-probe-{uuid.uuid4().hex}",
        "-i", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "64", "--memory", "2g", "--cpus", "2",
        "--user", "10001:10001", "--workdir", "/scratch",
        "--tmpfs", "/scratch:rw,nosuid,nodev,size=512m,mode=1777",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m,mode=1777",
        "--mount", f"type=bind,src={workspace},dst=/candidate,readonly",
        "--mount", f"type=bind,src={checker_root},dst=/checker,readonly",
        "--env", "CUDA_VISIBLE_DEVICES=-1", "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--env", "LIGHTNING_CPU_EPOCHS=2", "--entrypoint", argv[0],
        image, *argv[1:],
    ]
    return ProbeSpec(tuple(command), workspace, timeout)


def _cpu_probe(spec: ProbeSpec) -> dict[str, Any]:
    if not spec.argv or spec.timeout_seconds <= 0:
        return {"status": "failed", "reason": "invalid_probe_spec"}
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": "-1", "NVIDIA_VISIBLE_DEVICES": "void",
        "LIGHTNING_CPU_EPOCHS": "2",
    })
    process = subprocess.Popen(
        spec.argv, cwd=spec.cwd, env=environment, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=spec.timeout_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        cleanup = "not_applicable"
        if spec.argv[:2] == ("docker", "run") and "--name" in spec.argv:
            index = spec.argv.index("--name")
            if index + 1 < len(spec.argv):
                try:
                    removed = subprocess.run(
                        ["docker", "rm", "-f", spec.argv[index + 1]],
                        capture_output=True, text=True, timeout=15, check=False,
                    )
                    cleanup = "removed" if removed.returncode == 0 else "failed"
                except (OSError, subprocess.TimeoutExpired):
                    cleanup = "failed"
        return {"status": "failed", "reason": "timeout", "container_cleanup": cleanup}
    if process.returncode != 0:
        return {"status": "failed", "reason": "nonzero_exit", "exit_code": process.returncode,
                "stderr_tail": stderr[-2000:]}
    try:
        evidence = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"status": "failed", "reason": "missing_epoch_evidence", "stdout_tail": stdout[-2000:]}
    if isinstance(evidence, dict) and evidence.get("status") == "failed" and evidence.get("bug_confirmed") is True:
        return {"status": "confirmed_bug", "epochs_completed": evidence.get("epochs_completed"), "evidence": evidence}
    if not isinstance(evidence, dict) or evidence.get("status") != "passed" or evidence.get("epochs_completed") != 2:
        return {"status": "inconclusive", "reason": "incomplete_or_failed_epochs", "evidence": evidence}
    return {"status": "passed", "epochs_completed": 2, "evidence": evidence}


class SpeculativePreflight:
    """Static gate, provisional scheduler submission, then bounded CPU proof."""

    def __init__(self, static_check: Callable[..., dict[str, Any]] = check_source):
        self.static_check = static_check

    def run(
        self, source: str, *, workspace: Path, node_id: str,
        submit: Callable[[], str], cancel: Callable[[str], Any], probe: ProbeSpec,
        execution_timeout_seconds: int | None = 3600,
        static_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        report_dir = Path(workspace) / "preflight" / str(node_id)
        report_dir.mkdir(parents=True, exist_ok=True)
        report = static_report if static_report is not None else self.static_check(
            source, filename=f"candidate-{node_id}.py",
            execution_timeout_seconds=execution_timeout_seconds,
            working_directory=workspace,
        )
        (report_dir / "static.json").write_text(json.dumps(report, indent=2) + "\n")
        if not report["admitted"]:
            (report_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            outcome = {"status": "static_rejected", "static": report, "job_id": None}
        else:
            job_id = submit()
            try:
                evidence = _cpu_probe(probe)
            except (OSError, ValueError) as exc:
                evidence = {"status": "failed", "reason": type(exc).__name__, "detail": str(exc)}
            if evidence["status"] == "passed":
                outcome = {"status": "probe_passed", "static": report, "job_id": job_id, "probe": evidence}
            elif evidence["status"] == "confirmed_bug":
                final_report = {
                    "status": "rejected", "admitted": False,
                    "assurance": "two_epoch_cpu_probe", "issues": ["cpu_probe_confirmed_bug"],
                    "diagnostics": [{"code": "cpu_probe_confirmed_bug",
                                     "message": "The candidate CPU probe reproduced a defect",
                                     "evidence": evidence}],
                }
                (report_dir / "report.json").write_text(json.dumps(final_report, indent=2) + "\n")
                cancel(job_id)
                outcome = {"status": "probe_rejected", "static": report, "job_id": job_id, "probe": evidence}
            else:
                outcome = {"status": "probe_inconclusive", "static": report, "job_id": job_id, "probe": evidence}
        (report_dir / "decision.json").write_text(json.dumps(outcome, indent=2) + "\n")
        return outcome


def submit_with_speculation(
    client: Any, job: Any, source: str, script_path: Path,
    workspace: Path, node_id: str, static_report: dict[str, Any] | None,
    execution_timeout_seconds: int | None = 3600,
    staged_manifest: Path | None = None,
    review_attempt: SpeculativeReviewAttempt | None = None,
) -> tuple[Any | None, dict[str, Any] | None]:
    """Drop-in scheduler bridge; old admission remains unchanged unless enabled."""
    if os.environ.get("LIGHTNING_PREFLIGHT_SPECULATIVE") != "1":
        if review_attempt is not None:
            review_attempt.discard_if_pending()
        return client.submit(job), None
    if static_report is None or not static_report.get("admitted"):
        if review_attempt is not None:
            review_attempt.discard_if_pending()
        raise ValueError("speculative admission requires a successful static report")
    if review_attempt is not None and not os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip():
        review_attempt.discard_if_pending()
        review_attempt = None
    if os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip():
        if not node_id or Path(node_id).name != node_id:
            raise ValueError("node_id must be one path component")

        def submit_unverified(reason: str, detail: str | None = None) -> tuple[Any, dict[str, Any]]:
            submitted_job = client.submit(job)
            outcome = {
                "status": "staged_inconclusive", "reason": reason,
                "job_id": submitted_job.job_id, "static": static_report,
                **({"detail": detail} if detail is not None else {}),
            }
            report_dir = Path(workspace) / "preflight" / node_id
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / "decision.json").write_text(json.dumps(outcome, indent=2) + "\n")
            return submitted_job, outcome

        def reject_missing_contract(reason: str, detail: str | None = None) -> tuple[None, dict[str, Any]]:
            outcome = {
                "status": "staged_contract_missing", "reason": reason,
                "job_id": None, "static": static_report,
                **({"detail": detail} if detail is not None else {}),
            }
            report_dir = Path(workspace) / "preflight" / node_id
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / "decision.json").write_text(json.dumps(outcome, indent=2) + "\n")
            return None, outcome

        if staged_manifest is None:
            if review_attempt is not None:
                review_attempt.discard_if_pending()
            if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1":
                return reject_missing_contract("missing_manifest")
            return submit_unverified("missing_manifest")
        if review_attempt is not None and not Path(staged_manifest).is_file():
            review_attempt.discard_if_pending()
            if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1":
                return reject_missing_contract("invalid_manifest", "staged manifest disappeared")
            return submit_unverified("invalid_manifest", "staged manifest disappeared")
        if review_attempt is not None and not review_attempt.matches(
            source, node_id=node_id, workspace=workspace,
        ):
            review_attempt.discard()
            review_attempt = None
        staged = None
        if review_attempt is None:
            try:
                staged = staged_spec_from_environment(staged_manifest, workspace, script_path)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1":
                    return reject_missing_contract("invalid_manifest", f"{type(exc).__name__}: {exc}")
                return submit_unverified("invalid_manifest", f"{type(exc).__name__}: {exc}")
        staged_submitted: list[Any] = []

        def staged_submit() -> str:
            submitted_job = client.submit(job)
            staged_submitted.append(submitted_job)
            return submitted_job.job_id

        outcome = (
            review_attempt.activate(submit=staged_submit, cancel=client.cancel)
            if review_attempt is not None else
            StagedPreflight().run(
                source, workspace=workspace, node_id=node_id,
                submit=staged_submit, cancel=client.cancel, staged=staged,
                static_report=static_report,
                execution_timeout_seconds=execution_timeout_seconds,
            )
        )
        if not staged_submitted and outcome["status"] == "staged_inconclusive" and outcome.get("reason") != "candidate_source_mismatch":
            submitted_job = client.submit(job)
            staged_submitted.append(submitted_job)
            outcome["job_id"] = submitted_job.job_id
            report_dir = Path(workspace) / "preflight" / node_id
            (report_dir / "decision.json").write_text(json.dumps(outcome, indent=2) + "\n")
        return (staged_submitted[0] if staged_submitted else None), outcome
    if not os.environ.get("LIGHTNING_PREFLIGHT_CPU_PROBE_IMAGE", "").strip():
        raise ValueError("LIGHTNING_PREFLIGHT_CPU_PROBE_IMAGE is required for isolated CPU probing")
    probe = probe_from_environment(script_path, workspace, node_id)
    submitted: list[Any] = []

    def submit() -> str:
        submitted_job = client.submit(job)
        submitted.append(submitted_job)
        return submitted_job.job_id

    outcome = SpeculativePreflight().run(
        source, workspace=workspace, node_id=node_id,
        submit=submit, cancel=client.cancel, probe=probe,
        static_report=static_report,
        execution_timeout_seconds=execution_timeout_seconds,
    )
    return submitted[0], outcome


def main() -> int:
    argparse.ArgumentParser(description="Lightning preflight JSON protocol v1").parse_args()
    try:
        report = check_request(json.load(sys.stdin))
    except (ValueError, TypeError, KeyError) as exc:
        print(json.dumps({"version": 1, "status": "invalid_request", "error": str(exc)}))
        return 2
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
