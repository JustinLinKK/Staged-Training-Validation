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
    monkeypatch.setattr(target, "_ptxas_metadata", lambda capability: {})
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


def test_jetson_dpkg_runtime_fallback_is_distinct_from_build_toolkit(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(target, "_torch_build", lambda: "12.6")
    monkeypatch.setattr(target, "_version",
                        lambda *names: "3.6.0" if names == ("triton",) else None)
    monkeypatch.setattr(target, "_ptxas_metadata", lambda capability: {"ptxas": "13.0.88"})
    monkeypatch.setattr(target.shutil, "which", lambda name: "/bin/" + name)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0].endswith("dpkg-query"):
            return SimpleNamespace(stdout=(
                "cuda-cudart-12-6\t12.6.68-1\tii \n"
                "libcudnn9-cuda-12:arm64\t9.3.0.75-1\tii \n"
                "libcublas-12-6\t12.6.3.3-1\tii \n"))
        if command[0].endswith("nvcc"):
            return SimpleNamespace(stdout="Cuda compilation tools, release 13.0, V13.0.88")
        return SimpleNamespace(stdout="0, Orin (nvgpu), 8.7, 540.5.0, GPU-orin\n")

    monkeypatch.setattr(target.subprocess, "run", run)
    before = "torch" in sys.modules
    result = target.collect_target_environment()
    assert result["collection"]["status"] == "ok", result
    assert result["software"]["cuda_runtime"] == "12.6.68"
    assert result["software"]["cudnn"] == "9.3.0.75"
    assert result["software"]["cuda_toolkit"] == "13.0"
    assert result["software"]["triton"] == "3.6.0"
    assert result["software"]["ptxas"] == "13.0.88"
    assert ("torch" in sys.modules) is before


def test_ambiguous_dpkg_runtime_and_development_packages_do_not_invent_runtime(monkeypatch):
    monkeypatch.setattr(target.shutil, "which", lambda name: "/bin/dpkg-query")
    monkeypatch.setattr(target.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=(
        "cuda-cudart-12-6\t12.6.68-1\tii \n"
        "cuda-cudart-12-8\t12.8.90-1\tii \n"
        "libcudnn9-dev-cuda-12\t9.3.0.75-1\tii \n"
        "libcudnn9-cuda-12\t9.3.0.75-1\trc \n")))
    assert target._system_runtime_versions() == {}


def test_selected_ptxas_metadata_uses_version_only(monkeypatch):
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/compiler/ptxas")
    monkeypatch.setenv("TRITON_PTXAS_BLACKWELL_PATH", "/compiler/ptxas-blackwell")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="Cuda compilation tools, release 13.0, V13.0.88")

    monkeypatch.setattr(target.subprocess, "run", run)
    assert target._ptxas_metadata("8.7") == {"ptxas_path": "/compiler/ptxas", "ptxas": "13.0.88"}
    assert target._ptxas_metadata("12.0")["ptxas_path"] == "/compiler/ptxas-blackwell"
    assert calls == [["/compiler/ptxas", "--version"], ["/compiler/ptxas-blackwell", "--version"]]
