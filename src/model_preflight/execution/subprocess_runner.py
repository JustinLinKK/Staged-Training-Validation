"""Fresh-process worker execution with bounded resources and output."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageStatus
from model_preflight.core.results import StageResult
from model_preflight.execution.isolation import probe_bubblewrap, resolve_isolation_mode
from model_preflight.execution.resource_limits import apply_resource_limits
from model_preflight.execution.timeout import kill_process_group
from model_preflight.execution.worker_protocol import PROTOCOL_VERSION, WorkerRequest
from model_preflight.manifest.models import ExecutionConfig
from model_preflight.reporting.stacktrace import compact_stacktrace

_SECRET_FRAGMENTS = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY", "AUTH")


def _safe_environment(temp_dir: Path, disable_network: bool) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not any(fragment in key.upper() for fragment in _SECRET_FRAGMENTS)
    }
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HOME": str(temp_dir),
            "TMPDIR": str(temp_dir),
            "XDG_CACHE_HOME": str(temp_dir / "cache"),
            "HF_HUB_OFFLINE": "1" if disable_network else "0",
            "TRANSFORMERS_OFFLINE": "1" if disable_network else "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "LOKY_MAX_CPU_COUNT": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "MODEL_PREFLIGHT_DISABLE_NETWORK": "1" if disable_network else "0",
            "PYTHONNOUSERSITE": "1",
        }
    )
    return environment


def _diagnostic(
    *,
    stage: str,
    code: str,
    message: str,
    classification: Classification,
    exception_type: str | None = None,
    stack_trace: str | None = None,
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=(
            Severity.WARNING
            if classification is Classification.INCONCLUSIVE
            else Severity.ERROR
        ),
        stage=stage,
        classification=classification,
        message=message,
        exception_type=exception_type,
        stack_trace=compact_stacktrace(stack_trace or "") or None,
        reproduction=("model-preflight check preflight.yaml" if stage == "startup" else
                      f"model-preflight check preflight.yaml --only {stage}"),
    )


def _status(value: str) -> StageStatus:
    try:
        return StageStatus(value)
    except ValueError:
        return StageStatus.INTERNAL_ERROR


def _startup_command(
    request: WorkerRequest, temp_dir: Path, environment: dict[str, str],
) -> tuple[list[str], Path]:
    """Preserve logical input paths while giving startup private devices and writes."""
    mode = resolve_isolation_mode()
    bubblewrap = shutil.which("bwrap")
    use_bubblewrap = False
    if mode == "bubblewrap":
        if bubblewrap is None or sys.platform != "linux":
            raise OSError("CPU startup requires Linux bubblewrap device/network isolation")
        use_bubblewrap = True
    elif mode == "auto":
        use_bubblewrap = (
            sys.platform == "linux"
            and bubblewrap is not None
            and probe_bubblewrap(bubblewrap)
        )

    submission = request.manifest["resolved_submission"]
    paths = submission["paths"]
    workdir = Path(paths["workdir"])
    package_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (
        package_root, environment.get("PYTHONPATH", ""),
    )))

    private_dirs: dict[str, Path] = {}
    for name in sorted(("output_dir", "scratch_dir"), key=lambda key: len(Path(paths[key]).parts)):
        destination = Path(paths[name])
        if not destination.is_absolute() or str(destination) in {
            "/", "/dev", "/proc", "/sys", "/usr", "/etc", "/run", "/tmp",
        }:
            raise OSError(f"unsafe private writable location: {destination}")
        private = temp_dir / name
        private.mkdir(exist_ok=True)
        private_dirs[name] = private

    if not use_bubblewrap:
        resolved_temp = temp_dir.resolve()
        environment.update({
            "MODEL_PREFLIGHT_CPU_ISOLATED": "1",
            "MODEL_PREFLIGHT_ISOLATION_BACKEND": "process_sandbox",
            "MODEL_PREFLIGHT_HOST_PID": str(os.getpid()),
            "MODEL_PREFLIGHT_PRIVATE_ROOT": str(resolved_temp),
            "MODEL_PREFLIGHT_PRIVATE_OUTPUT_DIR": str(private_dirs["output_dir"].resolve()),
            "MODEL_PREFLIGHT_PRIVATE_SCRATCH_DIR": str(private_dirs["scratch_dir"].resolve()),
            "CUDA_VISIBLE_DEVICES": "",
            "NVIDIA_VISIBLE_DEVICES": "void",
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MODEL_PREFLIGHT_DISABLE_NETWORK": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        })
        command = [
            submission["worker"]["python_executable"],
            "-m",
            "model_preflight.execution.worker_main",
        ]
        for name, private in private_dirs.items():
            if workdir == Path(paths[name]):
                return command, private
        return command, workdir

    assert bubblewrap is not None
    environment.update({
        "MODEL_PREFLIGHT_CPU_ISOLATED": "1",
        "MODEL_PREFLIGHT_ISOLATION_BACKEND": "bubblewrap",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MODEL_PREFLIGHT_DISABLE_NETWORK": "1", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MODEL_PREFLIGHT_HOST_NAMESPACES": json.dumps({
            name: os.readlink(f"/proc/self/ns/{name}") for name in ("mnt", "pid", "net", "user")
        }),
    })
    command = [bubblewrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
               "--unshare-user", "--unshare-net", "--unshare-pid", "--unshare-ipc",
               "--unshare-uts", "--die-with-parent", "--new-session", "--tmpfs", "/tmp",
               "--tmpfs", "/run", "--bind", str(temp_dir), str(temp_dir)]
    command.extend(["--ro-bind", str(workdir), str(workdir)])
    for name in sorted(("output_dir", "scratch_dir"), key=lambda key: len(Path(paths[key]).parts)):
        destination = Path(paths[name])
        command.extend(["--bind", str(private_dirs[name]), str(destination)])
    # A declared scratch directory may also contain source/helpers. Re-expose
    # those immutable files after installing its private writable replacement.
    inputs = [Path(item["path"]) for item in submission["code_files"]]
    inputs += [Path(item["path"]) for item in submission["resources"]
               if Path(item["path"]).exists()]
    for path in sorted(set(inputs), key=lambda item: (len(item.parts), str(item))):
        if path == Path("/") or any(part in {"dev", "proc", "sys"} for part in path.parts[:2]):
            raise OSError(f"device/system trees cannot be startup resources: {path}")
        command.extend(["--ro-bind", str(path), str(path)])
    command.extend(["--chdir", str(workdir), submission["worker"]["python_executable"],
                    "-m", "model_preflight.execution.worker_main"])
    return command, workdir


class SubprocessRunner:
    """Run one worker request in one disposable process."""

    def __init__(self, execution: ExecutionConfig) -> None:
        self.execution = execution

    def run(self, request: WorkerRequest, timeout_seconds: float) -> StageResult:
        started = time.monotonic()
        backend: str | None = None
        operation: str | None = None
        attempts: list[dict[str, Any]] = []
        evidence: dict[str, Any] = {}
        remaining = timeout_seconds
        while True:
            result = self._run_once(request, remaining, backend, operation)
            next_backend = result.evidence.pop("_abstract_fallback", None)
            if next_backend is None:
                break
            allowed = {None: {"meta", "real_cpu"}, "meta": {"fake_cpu"},
                       "fake_cpu": {"real_cpu"}}
            operation = result.evidence.get("fallback_operation")
            execution = request.manifest.get("execution", {})
            authorized = next_backend != "real_cpu" or (
                execution.get("allow_real_cpu_abstract_fallback", False)
                or any(contract["operation"] == operation and not contract.get("metadata_path")
                       for contract in execution.get("data_dependent_shapes", []))
            )
            if (request.stage != "abstract_forward"
                    or result.status is not StageStatus.INCONCLUSIVE
                    or not isinstance(next_backend, str)
                    or next_backend not in allowed.get(backend, set()) or not authorized):
                result.status = StageStatus.INTERNAL_ERROR
                result.diagnostics.append(_diagnostic(
                    stage=request.stage, code="CHK003",
                    message="worker requested an invalid abstract fallback",
                    classification=Classification.CHECKER_ERROR,
                ))
                break
            attempts.append({"backend": backend or "fake_cuda", **result.to_dict()})
            if evidence.get("fallback_reason") and result.evidence.get("fallback_reason"):
                result.evidence["fallback_reason"] = (
                    f"{evidence['fallback_reason']}; {result.evidence['fallback_reason']}"
                )[:1000]
            evidence.update(result.evidence)
            backend = next_backend
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                result = StageResult(
                    name=request.stage, status=StageStatus.INCONCLUSIVE,
                    diagnostics=[_diagnostic(
                        stage=request.stage, code="CHK002",
                        message=f"worker exceeded the {timeout_seconds:g}s wall-time limit",
                        classification=Classification.INCONCLUSIVE,
                        exception_type="TimeoutExpired",
                    )], evidence={"termination_cause": "wall_timeout"},
                )
                break
        if attempts:
            result.evidence = {**evidence, **result.evidence,
                               "abstract_fallback_attempts": attempts,
                               "fallback_isolation": "fresh_process"}
        result.duration_seconds = time.monotonic() - started
        return result

    def _run_once(
        self, request: WorkerRequest, timeout_seconds: float,
        backend: str | None = None, operation: str | None = None,
    ) -> StageResult:
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="model-preflight-") as temp_name:
            temp_dir = Path(temp_name)
            (temp_dir / "cache").mkdir()
            command = [sys.executable, "-m", "model_preflight.execution.worker_main"]
            environment = _safe_environment(temp_dir, self.execution.disable_network)
            progress_path = temp_dir / "progress.json"
            fixture_root = request.manifest.get("task", {}).get("fixture_root")
            if fixture_root is not None:
                environment["MLEVOLVE_INPUT_DIR"] = str(fixture_root)
            worker_cwd = temp_dir
            if request.stage == "startup":
                operators = request.manifest.get("resolved_submission", {}).get("operators", {})
                if any(item.get("backend") == "triton" for item in operators.values()):
                    environment.update(TRITON_INTERPRET="1", TRITON_DEBUG="1")
                try:
                    command, worker_cwd = _startup_command(request, temp_dir, environment)
                except (KeyError, OSError, ValueError) as exc:
                    return StageResult(
                        name=request.stage, status=StageStatus.INTERNAL_ERROR,
                        diagnostics=[_diagnostic(
                            stage=request.stage, code="INFRA001", message=str(exc),
                            classification=Classification.CHECKER_ERROR,
                        )], evidence={"category": "infra", "isolation": "unavailable"},
                    )

            def set_limits() -> None:
                apply_resource_limits(
                    timeout_seconds=timeout_seconds,
                    memory_mb=self.execution.maximum_cpu_memory_mb,
                    maximum_processes=self.execution.maximum_processes,
                    maximum_output_bytes=self.execution.maximum_output_bytes,
                    apply_nproc_limit=(
                        environment.get("MODEL_PREFLIGHT_ISOLATION_BACKEND") != "process_sandbox"
                    ),
                )

            payload_data = request.to_dict()
            if request.stage == "startup":
                payload_data["scenario"] = {**payload_data["scenario"],
                                            "_progress_path": str(progress_path)}
                payload_data["_startup_limits"] = {
                    "timeout_seconds": timeout_seconds,
                    "memory_mb": self.execution.maximum_cpu_memory_mb,
                    "maximum_processes": self.execution.maximum_processes,
                    "maximum_output_bytes": self.execution.maximum_output_bytes,
                    "apply_nproc_limit": (
                        environment.get("MODEL_PREFLIGHT_ISOLATION_BACKEND") != "process_sandbox"
                    ),
                }
            if backend is not None:
                payload_data["_abstract_backend"] = backend
                payload_data["_fallback_operation"] = operation
            payload = json.dumps(payload_data, sort_keys=True)
            parent_progress = os.environ.get("MODEL_PREFLIGHT_PROGRESS_PATH")
            if parent_progress and request.stage == "startup":
                checkpoint = Path(parent_progress)
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                saved["coverage"]["worker_progress_path"] = str(progress_path)
                temporary = checkpoint.with_name(checkpoint.name + ".tmp")
                temporary.write_text(json.dumps(saved), encoding="utf-8")
                temporary.replace(checkpoint)
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=worker_cwd,
                env=environment,
                start_new_session=True,
                preexec_fn=None if request.stage == "startup" else set_limits,
            )
            try:
                remaining = timeout_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_seconds)
                stdout, stderr = process.communicate(payload, timeout=remaining)
            except (subprocess.TimeoutExpired, TimeoutError):
                kill_process_group(process.pid)
                stdout, stderr = process.communicate()
                partial: dict[str, Any] = {}
                if progress_path.is_file():
                    with suppress(OSError, ValueError):
                        partial = json.loads(progress_path.read_text(encoding="utf-8"))
                diagnostic = _diagnostic(
                    stage=request.stage,
                    code="CHK002",
                    message=f"worker exceeded the {timeout_seconds:g}s wall-time limit",
                    classification=Classification.INCONCLUSIVE,
                    exception_type="TimeoutExpired",
                    stack_trace=stderr,
                )
                return StageResult(
                    name=request.stage,
                    status=StageStatus.INCONCLUSIVE,
                    duration_seconds=time.monotonic() - started,
                    diagnostics=[diagnostic],
                    evidence={**partial, "pipeline_complete": False,
                              "termination_cause": "wall_timeout"},
                )
            except BaseException:
                kill_process_group(process.pid)
                process.communicate()
                raise

            duration = time.monotonic() - started
            if process.returncode != 0:
                signal_number = -process.returncode if process.returncode < 0 else None
                resource_signal = signal_number in {
                    signal.SIGKILL,
                    signal.SIGXCPU,
                    signal.SIGXFSZ,
                }
                diagnostic = _diagnostic(
                    stage=request.stage,
                    code="CHK001" if resource_signal else "CHK003",
                    message=(
                        "worker was terminated by a resource limit"
                        if resource_signal
                        else f"worker exited unexpectedly with status {process.returncode}"
                    ),
                    classification=(
                        Classification.INCONCLUSIVE
                        if resource_signal
                        else Classification.CHECKER_ERROR
                    ),
                    stack_trace=stderr,
                )
                return StageResult(
                    name=request.stage,
                    status=(
                        StageStatus.INCONCLUSIVE
                        if resource_signal
                        else StageStatus.INTERNAL_ERROR
                    ),
                    duration_seconds=duration,
                    diagnostics=[diagnostic],
                    evidence={
                        **({"category": "infra"} if request.stage == "startup"
                           and not resource_signal else {}),
                        "termination_cause": (
                            "resource_limit" if resource_signal else "worker_crash"
                        ),
                        "exit_status": process.returncode,
                        "signal": signal_number,
                    },
                )
            try:
                response: dict[str, Any] = json.loads(stdout)
                if response.get("protocol_version") != PROTOCOL_VERSION:
                    raise ValueError("unsupported worker protocol version")
                diagnostics = [
                    Diagnostic.from_dict(item) for item in response.get("diagnostics", [])
                ]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                diagnostic = _diagnostic(
                    stage=request.stage,
                    code="CHK003",
                    message=f"worker returned an invalid protocol response: {exc}",
                    classification=Classification.CHECKER_ERROR,
                    exception_type=type(exc).__name__,
                    stack_trace=stderr or stdout,
                )
                return StageResult(
                    name=request.stage,
                    status=StageStatus.INTERNAL_ERROR,
                    duration_seconds=duration,
                    diagnostics=[diagnostic],
                    evidence={"termination_cause": "protocol_error"},
                )
            evidence = dict(response.get("evidence", {}))
            if response.get("captured_stdout"):
                evidence["captured_stdout"] = str(response["captured_stdout"])
            if response.get("captured_stderr"):
                evidence["captured_stderr"] = str(response["captured_stderr"])
            return StageResult(
                name=request.stage,
                status=_status(str(response.get("status", "INTERNAL_ERROR"))),
                duration_seconds=duration,
                diagnostics=diagnostics,
                evidence=evidence,
            )
