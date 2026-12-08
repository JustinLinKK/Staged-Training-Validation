"""POSIX resource-limit setup for worker subprocesses."""

from __future__ import annotations

import math
import os
import resource
from pathlib import Path


def _cgroup_pids_ceiling() -> int | None:
    """Return a kernel-enforced cgroup process ceiling when one is visible."""
    for location in (Path("/sys/fs/cgroup/pids.max"), Path("/sys/fs/cgroup/pids/pids.max")):
        try:
            value = location.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value.isdecimal() and int(value) > 0:
            return int(value)
    return None


def apply_resource_limits(
    *,
    timeout_seconds: float,
    memory_mb: int,
    maximum_processes: int,
    maximum_output_bytes: int,
) -> None:
    cpu_seconds = max(1, math.ceil(timeout_seconds))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    memory_bytes = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (maximum_output_bytes, maximum_output_bytes))
    # RLIMIT_NPROC counts every process owned by this UID on the host, including
    # unrelated containers. A tighter cgroup ceiling already bounds this worker
    # without falsely rejecting it because a sibling job happens to be alive.
    cgroup_pids = _cgroup_pids_ceiling()
    if (hasattr(resource, "RLIMIT_NPROC") and os.getuid() != 0
            and (cgroup_pids is None or cgroup_pids > maximum_processes)):
        resource.setrlimit(resource.RLIMIT_NPROC, (maximum_processes, maximum_processes))

