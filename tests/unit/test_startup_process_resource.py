import errno
from multiprocessing import popen_fork, util
from types import TracebackType

import pytest

from model_preflight.execution import startup_pipeline
from model_preflight.execution.startup_pipeline import (
    PipelineRaised,
    _process_creation_resource_failure,
)


def process_error(monkeypatch, method, number, *, other_call=None):
    """Use the real stdlib caller, with no process creation or resource-limit changes."""
    def unavailable(*args, **kwargs):
        raise OSError(number, "process resource unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(popen_fork.os, "pipe", lambda: (100, 101))
        patch.setattr(popen_fork.os, "close", lambda descriptor: None)
        process_call = unavailable if other_call is None else lambda *args: 1
        if method == "fork":
            patch.setattr(popen_fork.os, "fork", process_call)
        else:
            import _posixsubprocess

            patch.setattr(_posixsubprocess, "fork_exec", process_call)
        if other_call is not None:
            patch.setattr(popen_fork.os, other_call, unavailable)
        try:
            if method == "fork":
                popen_fork.Popen._launch(object.__new__(popen_fork.Popen), None)
            else:
                util.spawnv_passfds("unused", ["unused"], [])
        except OSError as error:
            captured = error
    assert _process_creation_resource_failure(captured) is None
    # A native C exception has no Python callee frame. Remove only our raising
    # stub's frame to represent that shape, retaining the actual stdlib CALL.
    frames = []
    trace = captured.__traceback__
    while trace is not None:
        frames.append(trace)
        trace = trace.tb_next
    assert frames[-1].tb_frame.f_code is unavailable.__code__
    trace = None
    for frame in reversed(frames[:-1]):
        trace = TracebackType(trace, frame.tb_frame, frame.tb_lasti, frame.tb_lineno)
    captured.__traceback__ = trace
    return captured


@pytest.mark.parametrize("method", ["fork", "spawn"])
@pytest.mark.parametrize("number", [errno.EAGAIN, errno.ENOMEM])
def test_stdlib_process_resource_failure_is_inconclusive(monkeypatch, method, number):
    error = process_error(monkeypatch, method, number)
    receipt = _process_creation_resource_failure(error)
    assert receipt["errno"] == number
    assert receipt["operation"] == ("os.fork" if method == "fork"
                                     else "_posixsubprocess.fork_exec")
    assert len(receipt["observed_rlimit_nproc"]) == 2
    assert len(receipt["observed_rlimit_as_bytes"]) == 2

    def observed_failure():
        raise PipelineRaised("forward", error)

    monkeypatch.setattr(startup_pipeline, "_isolation", observed_failure)
    result = startup_pipeline.run_startup({}, {})
    assert result.status == "INCONCLUSIVE"
    assert result.diagnostics[0]["code"] == "RUN002"
    assert result.evidence["category"] == "coverage"
    assert result.evidence["resource_error"] == receipt


@pytest.mark.parametrize("number", [errno.EAGAIN, errno.ENOMEM])
def test_candidate_raised_resource_errno_remains_failure(monkeypatch, number):
    def candidate():
        raise OSError(number, "candidate raised this error")

    def observed_failure():
        startup_pipeline._invoke("forward", candidate)

    monkeypatch.setattr(startup_pipeline, "_isolation", observed_failure)
    result = startup_pipeline.run_startup({}, {})
    assert result.status == "FAIL"
    assert result.diagnostics[0]["code"] == "RUN001"
    assert "resource_error" not in result.evidence


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_other_stdlib_process_errors_are_not_resource_coverage(monkeypatch, method):
    error = process_error(monkeypatch, method, errno.EINVAL)
    assert _process_creation_resource_failure(error) is None


@pytest.mark.parametrize("method", ["fork", "spawn"])
@pytest.mark.parametrize("other_call", ["pipe", "close"])
def test_different_native_call_in_stdlib_launcher_is_not_process_coverage(
    monkeypatch, method, other_call,
):
    error = process_error(monkeypatch, method, errno.ENOMEM, other_call=other_call)
    assert _process_creation_resource_failure(error) is None


def test_resource_error_without_an_observed_callsite_is_not_coverage():
    assert _process_creation_resource_failure(OSError(errno.EAGAIN, "unobserved")) is None
