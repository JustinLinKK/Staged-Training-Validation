"""Real isolated Triton workers retain speculative admission and cancellation."""

import importlib.util
import json
import os
import signal
import time
from contextlib import suppress
from pathlib import Path

import pytest

from model_preflight.speculative import PreflightService

EXAMPLE = Path(__file__).parents[2] / "examples" / "shared_triton"
SPEC = importlib.util.spec_from_file_location("triton_service_prepare", EXAMPLE / "prepare.py")
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def manifest_for(root, *, delayed=False):
    pytest.importorskip("triton")
    root.mkdir()
    source = (EXAMPLE / "candidate.py").read_text()
    if delayed:
        source = source.replace("def loss(prediction, batch, context):",
                                "def loss(prediction, batch, context):\n"
                                "    import time\n    time.sleep(60)")
    (root / "candidate.py").write_text(source)
    target = {"device": "cuda", "gpu": {"name": "Orin (nvgpu)",
              "compute_capability": "8.7"}, "platform": {"os": "linux"},
              "software": {"driver": "540.5.0", "cuda_runtime": "12.6.68", "torch": "2.11.0",
                           "torch_cuda_build": "12.6", "triton": "3.6.0", "ptxas": "12.6"}}
    manifest = prepare.build_manifest(root, root, target, "pytorch")
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def processes():
    found = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            found[int(path.parent.name)] = (int(fields[1]), fields[19], fields[0])
        except (OSError, ValueError, IndexError):
            continue
    return found


def descendants(pid, observed):
    owned = {pid}
    while True:
        added = {child for child, (parent, _, _) in observed.items() if parent in owned}
        if added <= owned:
            return {child: observed[child][1] for child in owned if child in observed}
        owned.update(added)


def test_mixed_triton_public_service_emits_speculative_and_final_results(tmp_path):
    service = PreflightService(max_workers=1)
    try:
        handle = service.submit(manifest_for(tmp_path / "valid"))
        assert handle.initial.admission_allowed
        assert handle.initial.speculative["scope"] == "pre_execution_static"
        assert handle.initial.speculative["startup_certificate"] is False
        final = handle.completion.result(timeout=30)
        assert final.status == "PASS_WITH_RISK", final.to_dict()
        startup = next(stage.evidence for stage in final.report.stages if stage.name == "startup")
        assert startup["pipeline_complete"] is True
        assert startup["cuda_initialized"] is False
    finally:
        service.close()


@pytest.mark.parametrize("finish", ["gpu_failed", "deadline"])
def test_cancel_mixed_triton_stops_real_cpu_worker_and_releases_slot(tmp_path, finish):
    service = PreflightService(max_workers=1)
    owned = {}
    try:
        handle = service.submit(manifest_for(tmp_path / "delayed", delayed=True))
        assert handle.initial.admission_allowed
        request = handle._request
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            observed = processes()
            owned.update(descendants(request.process.pid, observed))
            progress = json.loads(request.progress.read_text())
            path = progress.get("coverage", {}).get("worker_progress_path")
            if path and Path(path).exists():
                evidence = json.loads(Path(path).read_text())
                if evidence.get("current_operation") == "loss":
                    break
            if handle.completion.done():
                pytest.fail(f"worker finished before cancellation: {handle.poll().to_dict()}")
            time.sleep(0.05)
        else:
            pytest.fail("active Triton worker did not enter the delayed loss hook")
        assert len(owned) > 1
        started = time.monotonic()
        if finish == "deadline":
            request.deadline = time.monotonic() + 0.1
        else:
            assert handle.cancel(finish)
        final = handle.completion.result(timeout=5)
        assert final.error["code"] == ("TIMEOUT" if finish == "deadline" else "CANCELLED")
        assert time.monotonic() - started < 5
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            observed = processes()
            remaining = [pid for pid, identity in owned.items()
                         if pid in observed and observed[pid][1] == identity
                         and observed[pid][2] != "Z"]
            if not remaining:
                break
            time.sleep(0.05)
        assert not remaining, remaining
        assert request.reserved == 0
        assert service._slots.acquire(blocking=False)
        service._slots.release()
    finally:
        service.close()
        observed = processes()
        for pid, identity in owned.items():
            if pid in observed and observed[pid][1] == identity and observed[pid][2] != "Z":
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
