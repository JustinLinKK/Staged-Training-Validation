"""CPU startup isolation policy and receipt verification helpers."""

from __future__ import annotations

import os
import re
import subprocess
from functools import lru_cache
from typing import Any

ISOLATION_ENV_VAR = "MODEL_PREFLIGHT_ISOLATION"
_VALID_MODES = frozenset({"process", "bubblewrap", "auto"})
_NS_NAMES = ("mnt", "pid", "net", "user")


def resolve_isolation_mode() -> str:
    """Return configured isolation mode; defaults to 'process' to avoid userns requests."""
    raw = os.environ.get(ISOLATION_ENV_VAR, "process").strip().lower() or "process"
    if raw not in _VALID_MODES:
        raise ValueError(f"unsupported {ISOLATION_ENV_VAR}: {raw!r}")
    return raw


@lru_cache(maxsize=4)
def probe_bubblewrap(bubblewrap: str) -> bool:
    """Return True if bubblewrap user-namespace isolation works in this environment."""
    try:
        proc = subprocess.run(
            [
                bubblewrap,
                "--ro-bind", "/", "/",
                "--dev", "/dev",
                "--proc", "/proc",
                "--unshare-user",
                "--unshare-net",
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--die-with-parent",
                "--new-session",
                "--",
                "/bin/true",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def is_valid_isolation_evidence(
    isolation: Any,
    *,
    require_host_separation: bool = False,
) -> bool:
    """Validate receipt evidence produced by either bubblewrap or process_sandbox."""
    if not isinstance(isolation, dict):
        return False
    if (
        isolation.get("gpu_devices") != []
        or isolation.get("network") != "isolated"
        or isolation.get("inputs") != "read_only"
        or isolation.get("writes") != "private"
    ):
        return False

    backend = isolation.get("backend")
    if backend == "bubblewrap":
        namespaces = isolation.get("namespaces")
        if not isinstance(namespaces, dict) or not all(
            isinstance(namespaces.get(name), str) and bool(namespaces.get(name))
            for name in _NS_NAMES
        ):
            return False
        if require_host_separation:
            if set(namespaces) != set(_NS_NAMES) or not all(
                re.fullmatch(rf"{name}:\[[1-9][0-9]*\]", namespaces[name])
                for name in _NS_NAMES
            ):
                return False
            try:
                host = {name: os.readlink(f"/proc/self/ns/{name}") for name in _NS_NAMES}
            except OSError:
                return False
            if any(
                not re.fullmatch(rf"{name}:\[[1-9][0-9]*\]", host[name])
                or namespaces[name] == host[name]
                for name in _NS_NAMES
            ):
                return False
        return True

    if backend == "process_sandbox":
        if isolation.get("user_namespace_requested") is not False:
            return False
        if isolation.get("network_hook") != "audit_hook":
            return False
        private_root = isolation.get("private_root")
        if not isinstance(private_root, str) or not private_root:
            return False
        host_pid = isolation.get("host_pid")
        worker_pid = isolation.get("worker_pid")
        if (
            type(host_pid) is not int
            or type(worker_pid) is not int
            or host_pid <= 0
            or worker_pid <= 0
            or worker_pid == host_pid
        ):
            return False
        if require_host_separation and worker_pid == os.getpid():
            return False
        return True

    return False
