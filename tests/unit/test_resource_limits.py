"""Process ceilings in a container must not count unrelated host UID processes."""

import resource
from unittest.mock import patch

from model_preflight.execution import resource_limits


def test_container_pids_ceiling_replaces_uid_wide_nproc_limit() -> None:
    with (
        patch.object(resource_limits.os, "getuid", return_value=1000),
        patch.object(resource_limits, "_cgroup_pids_ceiling", return_value=64),
        patch.object(resource_limits.resource, "setrlimit") as set_limit,
    ):
        resource_limits.apply_resource_limits(
            timeout_seconds=30, memory_mb=512,
            maximum_processes=64, maximum_output_bytes=1000,
        )
    assert not any(call.args[0] == resource.RLIMIT_NPROC for call in set_limit.call_args_list)


def test_without_container_pids_ceiling_retains_nproc_limit() -> None:
    with (
        patch.object(resource_limits.os, "getuid", return_value=1000),
        patch.object(resource_limits, "_cgroup_pids_ceiling", return_value=None),
        patch.object(resource_limits.resource, "setrlimit") as set_limit,
    ):
        resource_limits.apply_resource_limits(
            timeout_seconds=30, memory_mb=512,
            maximum_processes=64, maximum_output_bytes=1000,
        )
    assert any(
        call.args == (resource.RLIMIT_NPROC, (64, 64))
        for call in set_limit.call_args_list
    )


def test_reads_finite_cgroup_v2_pid_ceiling() -> None:
    with patch.object(resource_limits.Path, "read_text", return_value="64\n"):
        assert resource_limits._cgroup_pids_ceiling() == 64
