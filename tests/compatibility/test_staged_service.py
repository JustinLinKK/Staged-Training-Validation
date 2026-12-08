"""A controller can stream a staged verdict through a private host socket."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from Preflight_checker import plugin, staged_service


def test_socket_spec_needs_no_docker_client_in_controller(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "node" / "runfile.py"
    source.parent.mkdir()
    source.write_text("class CandidateAdapter: pass\n")
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({"candidate": {"id": "node", "root": "."}}))
    address = tmp_path / "staged.sock"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(address))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "fixed:cpu")
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_SOCKET", str(address))
        spec = plugin.staged_spec_from_environment(manifest, tmp_path, source)
    assert spec.argv[:3] == (sys.executable, "-m", "Preflight_checker.staged_service")
    assert "docker" not in spec.argv


def test_docker_spec_exposes_only_bound_fixture_at_input_alias(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "node" / "runfile.py"
    source.parent.mkdir()
    source.write_text("class CandidateAdapter: pass\n")
    fixture = source.parent / "fixture"
    fixture.mkdir()
    (fixture / "train.csv").write_text("Id,Pawpularity\npet-0,20\n")
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({
        "candidate": {"id": "node", "root": "."},
        "task": {"name": "petfinder-pawpularity-score", "fixture_root": "./fixture"},
    }))
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "fixed:cpu")

    spec = plugin.staged_spec_from_environment(
        manifest, tmp_path, source, transport="docker",
    )

    assert "MODEL_PREFLIGHT_WORKER_INPUT_ALIAS=1" in spec.argv
    assert not any("dst=/tmp/input" in argument for argument in spec.argv)
    assert "--network" in spec.argv and spec.argv[spec.argv.index("--network") + 1] == "none"
    assert "--read-only" in spec.argv


def test_docker_spec_rejects_fixture_symlink_outside_run_root(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "node" / "runfile.py"
    source.parent.mkdir()
    source.write_text("class CandidateAdapter: pass\n")
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (source.parent / "fixture").symlink_to(outside, target_is_directory=True)
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({
        "candidate": {"id": "node", "root": "."},
        "task": {"name": "petfinder-pawpularity-score", "fixture_root": "./fixture"},
    }))
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "fixed:cpu")

    with pytest.raises(ValueError, match="fixture"):
        plugin.staged_spec_from_environment(manifest, tmp_path, source, transport="docker")


def test_socket_client_paths_are_relative_to_pinned_host_run_root(tmp_path: Path, monkeypatch) -> None:
    run_root = tmp_path / "run"
    workspace = run_root / "experiment" / "workspace"
    source = workspace / "scheduler_sources" / "node" / "runfile.py"
    source.parent.mkdir(parents=True)
    source.write_text("class CandidateAdapter: pass\n")
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({"candidate": {"id": "node", "root": "."}}))
    address = tmp_path / "staged.sock"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(address))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "fixed:cpu")
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_SOCKET", str(address))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_RUN_ROOT", str(run_root))
        spec = plugin.staged_spec_from_environment(manifest, workspace, source)
    assert spec.argv[spec.argv.index("--manifest") + 1] == (
        "experiment/workspace/scheduler_sources/node/preflight.yaml"
    )
    assert spec.argv[spec.argv.index("--source") + 1] == (
        "experiment/workspace/scheduler_sources/node/runfile.py"
    )


def test_socket_rejects_host_run_root_outside_workspace(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    source = workspace / "node" / "runfile.py"
    source.parent.mkdir(parents=True)
    source.write_text("class CandidateAdapter: pass\n")
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({"candidate": {"id": "node", "root": "."}}))
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    address = tmp_path / "staged.sock"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(address))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "fixed:cpu")
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_SOCKET", str(address))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_RUN_ROOT", str(unrelated))
        with pytest.raises(ValueError, match="run root"):
            plugin.staged_spec_from_environment(manifest, workspace, source)


def test_nested_controller_workspace_reaches_pinned_host_service(tmp_path: Path, monkeypatch) -> None:
    run_root = tmp_path / "run"
    workspace = run_root / "experiment" / "workspace"
    source = workspace / "scheduler_sources" / "node" / "runfile.py"
    source.parent.mkdir(parents=True)
    source.write_text("class CandidateAdapter: pass\n")
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({"candidate": {"id": "node", "root": "."}}))
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    address = private / "staged.sock"
    script = (
        "import json\n"
        "print(json.dumps({'status':'STATIC_PASS','sequence':1}),flush=True)\n"
        "print(json.dumps({'status':'FULL_PASS','sequence':2}),flush=True)\n"
    )
    server = staged_service.create_staged_server(
        address, run_root,
        lambda _manifest, _source: plugin.StagedSpec(
            (sys.executable, "-u", "-c", script), run_root, 5, source,
        ),
    )
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "fixed:cpu")
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_SOCKET", str(address))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_RUN_ROOT", str(run_root))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_TIMEOUT", "5")
        spec = plugin.staged_spec_from_environment(manifest, workspace, source)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
        result = subprocess.run(
            spec.argv, cwd=spec.cwd, env=environment,
            capture_output=True, text=True, timeout=10,
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert result.returncode == 0
    assert [json.loads(line)["status"] for line in result.stdout.splitlines()] == [
        "STATIC_PASS", "FULL_PASS",
    ]


def test_nested_host_service_submits_after_static_before_cpu_terminal(
    tmp_path: Path, monkeypatch,
) -> None:
    run_root = tmp_path / "run"
    workspace = run_root / "experiment" / "workspace"
    source = workspace / "scheduler_sources" / "node" / "runfile.py"
    source.parent.mkdir(parents=True)
    source.write_text("print('candidate')\n")
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({"candidate": {"id": "node", "root": "."}}))
    marker = tmp_path / "submitted"
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    address = private / "staged.sock"
    first = {
        "event_schema_version": 1, "request_id": "request-1", "candidate_id": "node",
        "candidate_hash": "sha256:source", "fixture_hash": "sha256:fixture",
        "manifest_hash": "sha256:manifest", "sequence": 1,
        "status": "STATIC_PASS", "terminal": False,
    }
    final = {
        **first, "sequence": 2, "status": "FULL_PASS", "terminal": True,
        "report": {"overall_status": "PASS", "candidate_id": "node",
                   "candidate_hash": "sha256:source"},
    }
    script = (
        "import json,pathlib,time\n"
        f"print(json.dumps({first!r}),flush=True)\n"
        f"marker=pathlib.Path({str(marker)!r})\n"
        "for _ in range(100):\n"
        "    if marker.exists(): break\n"
        "    time.sleep(0.01)\n"
        "assert marker.exists(), 'scheduler submission did not precede CPU terminal'\n"
        f"print(json.dumps({final!r}),flush=True)\n"
    )
    server = staged_service.create_staged_server(
        address, run_root,
        lambda _manifest, _source: plugin.StagedSpec(
            (sys.executable, "-u", "-c", script), run_root, 5, source,
        ),
    )
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    submitted: list[str] = []
    cancelled: list[str] = []
    try:
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "fixed:cpu")
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_SOCKET", str(address))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_RUN_ROOT", str(run_root))
        monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_TIMEOUT", "5")
        monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[3]))
        spec = plugin.staged_spec_from_environment(manifest, workspace, source)

        def submit() -> str:
            submitted.append("job-1")
            marker.write_text("submitted")
            return "job-1"

        result = plugin.StagedPreflight().run(
            source.read_text(), workspace=workspace, node_id="node",
            submit=submit, cancel=cancelled.append, staged=spec,
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert result["status"] == "staged_passed"
    assert result["job_id"] == "job-1"
    assert submitted == ["job-1"]
    assert cancelled == []
    assert (workspace / "preflight" / "node" / "staged.initial.json").is_file()
    assert (workspace / "preflight" / "node" / "staged.json").is_file()


def test_host_service_streams_initial_event_before_terminal(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    address = private / "staged.sock"
    source = run_root / "node" / "runfile.py"
    source.parent.mkdir()
    source.write_text("class CandidateAdapter: pass\n")
    manifest = source.parent / "preflight.yaml"
    manifest.write_text(json.dumps({"candidate": {"id": "node", "root": "."}}))
    script = (
        "import json,time\n"
        "print(json.dumps({'status':'STATIC_PASS','sequence':1,'error':None}),flush=True)\n"
        "time.sleep(0.2)\n"
        "print(json.dumps({'status':'FULL_PASS','sequence':2,'error':None}),flush=True)\n"
    )
    server = staged_service.create_staged_server(
        address, run_root,
        lambda _manifest, _source: plugin.StagedSpec(
            (sys.executable, "-u", "-c", script), run_root, 5, source,
        ),
        max_parallel=1,
    )
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        received = []
        exit_code = staged_service.stream_staged_events(
            address, "node/preflight.yaml", "node/runfile.py", "node", 5,
            received.append,
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert exit_code == 0
    assert [json.loads(line)["status"] for line in received] == [
        "STATIC_PASS", "FULL_PASS",
    ]


def test_host_service_rejects_source_outside_pinned_run_root(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    address = private / "staged.sock"
    server = staged_service.create_staged_server(
        address, run_root, lambda *_: (_ for _ in ()).throw(AssertionError("launched")),
        max_parallel=1,
    )
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(address))
            client.sendall(json.dumps({
                "manifest": "../escape.yaml", "source": "../escape.py", "node_id": "node",
                "timeout_seconds": 5,
            }).encode() + b"\n")
            response = client.recv(4096)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert b"error" in response


def test_host_service_error_is_forwarded_to_staged_client(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    address = private / "staged.sock"
    server = staged_service.create_staged_server(
        address, run_root, lambda *_: (_ for _ in ()).throw(AssertionError("launched")),
    )
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    received: list[str] = []
    try:
        exit_code = staged_service.stream_staged_events(
            address, "../escape.yaml", "../escape.py", "node", 5,
            received.append,
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert exit_code == 40
    assert [json.loads(line) for line in received] == [{"error": "ValueError"}]
