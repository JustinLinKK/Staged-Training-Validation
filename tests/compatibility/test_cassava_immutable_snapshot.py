"""Cassava CPU checks must not hash GPU candidate output directories."""

from pathlib import Path
import socket

import pytest
import yaml

from Preflight_checker.plugin import immutable_candidate_staged_spec
from model_preflight.engine.runner import _hash_tree


def _inputs(root: Path) -> tuple[Path, Path, Path]:
    workspace = root / "workspace"
    candidate = workspace / "scheduler_sources" / "node-1"
    fixture = candidate / "fixture"
    fixture.mkdir(parents=True)
    source = candidate / "runfile.py"
    source.write_text("class CandidateAdapter: pass\n", encoding="utf-8")
    (fixture / "train.csv").write_text("image_id,label\na.jpg,0\n", encoding="utf-8")
    manifest = candidate / "preflight.yaml"
    manifest.write_text(yaml.safe_dump({
        "candidate": {"id": "node-1", "root": ".", "adapter": "runfile:CandidateAdapter"},
        "task": {"name": "cassava-leaf-disease-classification", "fixture_root": "./fixture"},
        "execution": {"maximum_processes": 4},
    }), encoding="utf-8")
    return workspace, manifest, source


def test_gpu_outputs_do_not_invalidate_immutable_cpu_inputs(tmp_path, monkeypatch):
    workspace, manifest, source = _inputs(tmp_path)
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "sha256:cpu-test")
    monkeypatch.delenv("LIGHTNING_PREFLIGHT_STAGED_SOCKET", raising=False)
    spec = immutable_candidate_staged_spec(manifest, workspace, source)
    snapshot = spec.candidate_source_path
    assert snapshot is not None
    assert snapshot != source
    assert snapshot.read_bytes() == source.read_bytes()
    assert snapshot.parent == workspace / "preflight_input_snapshots" / "node-1"
    assert (snapshot.parent / "fixture/train.csv").read_bytes() == (
        source.parent / "fixture/train.csv").read_bytes()
    original_hash = _hash_tree(snapshot.parent)
    for name in ("submission/submission_node-1.csv", "working/cache.npy"):
        output = source.parent / name
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(b"GPU candidate output")
    assert _hash_tree(source.parent) != original_hash
    assert _hash_tree(snapshot.parent) == original_hash
    with pytest.raises(FileExistsError):
        immutable_candidate_staged_spec(manifest, workspace, source)


def test_immutable_cpu_inputs_reject_linked_fixture(tmp_path, monkeypatch):
    workspace, manifest, source = _inputs(tmp_path)
    fixture_file = source.parent / "fixture/train.csv"
    fixture_file.unlink()
    fixture_file.symlink_to(tmp_path / "outside.csv")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "sha256:cpu-test")
    with pytest.raises(ValueError, match="real files"):
        immutable_candidate_staged_spec(manifest, workspace, source)


def test_socket_service_receives_snapshot_paths_not_gpu_source(tmp_path, monkeypatch):
    workspace, manifest, source = _inputs(tmp_path)
    socket_path = tmp_path / "checker.sock"
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "sha256:cpu-test")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_SOCKET", str(socket_path))
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_STAGED_RUN_ROOT", str(tmp_path))
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(socket_path))
        spec = immutable_candidate_staged_spec(manifest, workspace, source)
    assert spec.candidate_source_path is not None
    assert spec.candidate_source_path != source
    assert spec.argv[spec.argv.index("--manifest") + 1] == str(
        (spec.candidate_source_path.parent / "preflight.yaml").relative_to(tmp_path))
    assert spec.argv[spec.argv.index("--source") + 1] == str(
        spec.candidate_source_path.relative_to(tmp_path))
