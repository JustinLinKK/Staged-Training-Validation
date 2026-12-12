import copy
import sys
from types import SimpleNamespace

import pytest

from model_preflight.execution import target_environment as target


@pytest.fixture
def metadata(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(target, "_torch_build", lambda: "13.0")
    monkeypatch.setattr(target, "_version", lambda *names: "13.0.1")
    monkeypatch.setattr(target.shutil, "which", lambda name: "/bin/nvidia-smi"
                        if name == "nvidia-smi" else None)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="0, RTX 5090, 12.0, 621.47, GPU-test\n")

    monkeypatch.setattr(target.subprocess, "run", run)
    return calls


def test_read_only_metadata_does_not_import_torch_or_execute_cuda(metadata):
    before = "torch" in sys.modules
    result = target.collect_target_environment()
    assert result["collection"]["status"] == "ok"
    assert result["gpu"]["compute_capability"] == "12.0"
    assert result["software"]["torch_cuda_build"] == "13.0"
    assert "cuda_toolkit" not in result["software"]
    assert ("torch" in sys.modules) is before
    assert len(metadata) == 1
    assert metadata[0][1].startswith("--query-gpu=")


def test_cpu_needs_no_gpu_metadata(monkeypatch):
    monkeypatch.setattr(target.subprocess, "run", lambda *args, **kwargs: pytest.fail("GPU query"))
    assert target.collect_target_environment("cpu")["device"] == "cpu"
    target.verify_target_environment({"settings": {"device": "cpu"}})


def test_metadata_collection_error_is_not_an_invented_profile(metadata, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("metadata unavailable")

    monkeypatch.setattr(target.subprocess, "run", fail)
    result = target.collect_target_environment()
    assert result["collection"]["status"] == "failed"
    assert "gpu" not in result


def test_ambiguous_gpu_requires_worker_assignment(metadata, monkeypatch):
    monkeypatch.setattr(target.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        stdout="0, RTX 5090, 12.0, 621.47, GPU-first\n1, L40S, 8.9, 621.47, GPU-second\n"))
    assert "gpu" not in target.collect_target_environment()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-second")
    assert target.collect_target_environment()["gpu"]["compute_capability"] == "8.9"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-first,GPU-second")
    assert target.collect_target_environment("cuda:1")["gpu"]["uuid"] == "GPU-second"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    assert "gpu" not in target.collect_target_environment()
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert target.collect_target_environment()["gpu"]["uuid"] == "GPU-second"


def test_unavailable_capability_is_missing_metadata_not_a_malformed_contract(metadata, monkeypatch):
    monkeypatch.setattr(target.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        stdout="0, GPU, [N/A], 621.47, GPU-first\n"))
    result = target.collect_target_environment()
    assert result["collection"]["status"] == "ok"
    assert "compute_capability" not in result["gpu"]


@pytest.mark.parametrize("field,value", [("driver", "580.0"), ("cuda_runtime", "12.9")])
def test_environment_change_invalidates_admission(metadata, field, value):
    result = target.collect_target_environment()
    declared = copy.deepcopy(result)
    declared["software"][field] = value
    with pytest.raises(ValueError, match="changed"):
        target.verify_target_environment({"settings": {"device": "cuda"},
                                          "target_environment": declared})


def test_same_worker_environment_remains_valid(metadata):
    result = target.collect_target_environment()
    target.verify_target_environment({"settings": {"device": "cuda"},
                                      "target_environment": result})


def test_training_verifies_declared_model_without_requiring_observed_uuid(metadata):
    intended = {"device": "cuda", "gpu": {"name": "NVIDIA GeForce RTX 5090"},
                "software": {"cuda_runtime": "13.0.1"}, "platform": {"os": "linux"}}
    target.verify_target_environment({"settings": {"device": "cuda"},
                                      "target_environment": intended})
    intended["gpu"]["name"] = "NVIDIA L40S"
    with pytest.raises(ValueError, match="gpu.name"):
        target.verify_target_environment({"settings": {"device": "cuda"},
                                          "target_environment": intended})
