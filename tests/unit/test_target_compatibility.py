import json
from copy import deepcopy
from importlib.resources import files
from typing import Any

import jsonschema
import pytest
import yaml

from model_preflight.checks.hardware import (
    load_compatibility_rules,
    run_target_compatibility_checks,
)
from model_preflight.core.enums import Classification


def target(cc: str = "9.0", **software: Any) -> dict[str, Any]:
    return {
        "device": "cuda",
        "gpu": {"compute_capability": cc},
        "platform": {"os": "linux"},
        "software": {
            "driver": "580.100", "cuda_runtime": "12.9", "cublaslt": "12.9.1",
            "transformer_engine": "2.21.0", "cudnn": "9.12", **software,
        },
    }


def feature(name: str, **config: Any) -> dict[str, Any]:
    return {"features": [{
        "name": name, "backend": "transformer_engine", "operation": "training", "config": config,
    }]}


@pytest.mark.parametrize("name,cc", [
    ("NVIDIA A10", "8.6"), ("NVIDIA RTX A5000", "8.6"), ("NVIDIA L40S", "8.9"),
    ("GeForce RTX 4090", "8.9"), ("NVIDIA H100", "9.0"), ("NVIDIA B200", "10.0"),
    ("NVIDIA B300", "10.3"), ("NVIDIA GeForce RTX 5090", "12.0"),
])
def test_intended_model_resolves_capability_without_local_gpu(name, cc, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("local GPU query"))
    environment = target()
    environment["gpu"] = {"name": name}
    before = deepcopy(environment)
    result = run_target_compatibility_checks(environment, {})
    assert result.status.value == "PASS", result.to_dict()
    assert result.evidence["target_environment"]["gpu"]["compute_capability"] == cc
    assert environment == before


@pytest.mark.parametrize("name,cc,expected", [
    ("NVIDIA L40S", "12.0", "FAIL"),
    ("Unreleased Example GPU", "12.0", "INCONCLUSIVE"),
])
def test_model_identity_cannot_be_overridden_by_claimed_capability(name, cc, expected):
    environment = target(cc)
    environment["gpu"]["name"] = name
    result = run_target_compatibility_checks(environment, {})
    assert result.status.value == expected


@pytest.mark.parametrize("name", ["cuda_toolkit", "nvcc"])
def test_compiler_requirement_uses_observed_nvcc_release(name):
    result = run_target_compatibility_checks(target(cuda_toolkit="13.0"), {
        "software": [{"name": name, "phase": "build", "min_version": "12.8"}]})
    assert result.status.value == "PASS"


@pytest.mark.parametrize("cc,name,expected", [
    ("7.0", "bf16", "FAIL"),
    ("7.5", "fp8_per_tensor", "FAIL"),
    ("8.0", "bf16", "PASS"),
    ("8.6", "fp8_per_tensor", "FAIL"),
    ("8.9", "fp8_per_tensor", "PASS"),
    ("8.9", "fp8_block_scaling", "FAIL"),
    ("8.9", "nvfp4", "FAIL"),
    ("9.0", "fp8_block_scaling", "PASS"),
    ("9.0", "mxfp8", "FAIL"),
    ("9.0", "nvfp4", "FAIL"),
    ("10.0", "mxfp8", "PASS"),
    ("10.3", "nvfp4", "PASS"),
    ("12.0", "mxfp8", "FAIL"),
    ("12.0", "nvfp4", "INCONCLUSIVE"),
    ("13.0", "mxfp8", "INCONCLUSIVE"),
])
def test_selected_te_operations_across_architectures(cc: str, name: str, expected: str) -> None:
    result = run_target_compatibility_checks(target(cc), feature(name))
    assert result.status.value == expected
    assert result.evidence["gpu_execution"] is False


@pytest.mark.parametrize("config,expected", [
    ({"rht": False, "stochastic_rounding": False}, "PASS"),
    ({"rht": True, "stochastic_rounding": False}, "FAIL"),
    ({"rht": False, "stochastic_rounding": True}, "FAIL"),
    ({"rht": False}, "INCONCLUSIVE"),
    ({}, "INCONCLUSIVE"),
])
def test_consumer_blackwell_nvfp4_training_recipe(config: dict[str, Any], expected: str) -> None:
    result = run_target_compatibility_checks(target("12.0"), feature("nvfp4", **config))
    assert result.status.value == expected


def test_consumer_nvfp4_forward_is_supported_without_training_options() -> None:
    requirements = feature("nvfp4")
    requirements["features"][0]["operation"] = "forward"
    assert run_target_compatibility_checks(target("12.0"), requirements).status.value == "PASS"


@pytest.mark.parametrize("software,expected", [
    ({"cublaslt": "12.1.2"}, "FAIL"),
    ({"cublaslt": "12.1.3"}, "PASS"),
    ({"cublaslt": None}, "INCONCLUSIVE"),
    ({"transformer_engine": "2.20.0"}, "INCONCLUSIVE"),
    ({"transformer_engine": "2.22.0"}, "INCONCLUSIVE"),
    ({"transformer_engine": None}, "INCONCLUSIVE"),
    ({"cuda_runtime": "12.0"}, "FAIL"),
    ({"cudnn": "9.11"}, "FAIL"),
    ({"cudnn": None}, "INCONCLUSIVE"),
])
def test_te_version_and_library_boundaries(software: dict[str, Any], expected: str) -> None:
    result = run_target_compatibility_checks(target("8.9", **software), feature("fp8_per_tensor"))
    assert result.status.value == expected


def test_block_scaling_requires_cuda_12_9() -> None:
    result = run_target_compatibility_checks(
        target(cuda_runtime="12.8"), feature("fp8_block_scaling"),
    )
    assert result.status.value == "FAIL"


def test_blackwell_te_requires_cuda_12_8() -> None:
    result = run_target_compatibility_checks(
        target("10.0", cuda_runtime="12.7"), feature("mxfp8"),
    )
    assert result.status.value == "FAIL"


@pytest.mark.parametrize("runtime,driver,os,expected", [
    ("12.9", "524.99", "linux", "FAIL"),
    ("12.9", "525.60.12", "linux", "FAIL"),
    ("12.9", "525.60.13", "linux", "PASS"),
    ("12.9", "527.40", "windows", "FAIL"),
    ("12.9", "527.41", "windows", "PASS"),
    ("12.9", "580.100", "linux", "PASS"),
    ("13.0", "579.99", "linux", "FAIL"),
    ("13.0", "580.100", "linux", "PASS"),
    ("14.0", "600.100", "linux", "INCONCLUSIVE"),
])
def test_driver_runtime_families(runtime: str, driver: str, os: str, expected: str) -> None:
    environment = target(cuda_runtime=runtime, driver=driver)
    environment["platform"]["os"] = os
    assert run_target_compatibility_checks(environment, {}).status.value == expected


@pytest.mark.parametrize("environment", [
    None, {}, {"device": "cuda"},
])
def test_missing_metadata_and_collection_errors_are_not_candidate_failures(
    environment: dict[str, Any] | None,
) -> None:
    result = run_target_compatibility_checks(environment, {})
    assert result.status.value == "INCONCLUSIVE"
    assert all(item.classification == Classification.INCONCLUSIVE for item in result.diagnostics)


def test_collection_exception_is_an_infrastructure_error() -> None:
    environment = {"device": "cuda", "collection": {"status": "failed", "reason": "timeout"}}
    result = run_target_compatibility_checks(environment, {})
    assert result.status.value == "INTERNAL_ERROR"
    assert result.diagnostics[0].classification == Classification.CHECKER_ERROR


def test_explicit_cpu_target_is_exempt() -> None:
    assert run_target_compatibility_checks({"device": "cpu"}, None).status.value == "PASS"


def test_selected_requirements_are_required_for_cuda() -> None:
    assert run_target_compatibility_checks(target(), None).status.value == "INCONCLUSIVE"


def test_unused_dtype_and_installed_library_do_not_reject_hardware() -> None:
    environment = target("7.0", transformer_engine="2.21.0", cuda_toolkit="10.0")
    assert run_target_compatibility_checks(environment, {}).status.value == "PASS"


def test_old_system_nvcc_does_not_reject_a_prebuilt_wheel() -> None:
    environment = target(cuda_toolkit="11.0", torch="2.9.0+cu129", torch_cuda_build="12.9")
    requirement = {"software": [{"name": "torch", "min_version": "2.9", "phase": "runtime"}]}
    assert run_target_compatibility_checks(environment, requirement).status.value == "PASS"
    requirement["software"].append({
        "name": "cuda_toolkit", "min_version": "12.8", "phase": "build",
    })
    assert run_target_compatibility_checks(environment, requirement).status.value == "FAIL"


def test_cpu_only_torch_build_is_a_confirmed_mismatch() -> None:
    result = run_target_compatibility_checks(
        target(torch="2.9", torch_cuda_build=None), {"software": [{"name": "torch"}]},
    )
    assert result.status.value == "FAIL"


def test_selected_torch_build_needs_its_own_compatible_driver() -> None:
    environment = target(torch="2.9", torch_cuda_build="13.0", driver="550.0")
    result = run_target_compatibility_checks(environment, {"software": [{"name": "torch"}]})
    assert result.status.value == "FAIL"


@pytest.mark.parametrize("cc,gpu,expected", [
    ("8.9", {"min_compute_capability": "9.0"}, "FAIL"),
    ("9.0", {"min_compute_capability": "9.0"}, "PASS"),
    ("12.0", {"allowed_compute_capabilities": ["10.0", "10.3"]}, "FAIL"),
    ("10.3", {"allowed_compute_capabilities": ["10.0", "10.3"]}, "PASS"),
])
def test_declared_custom_kernel_architecture(cc: str, gpu: dict[str, Any], expected: str) -> None:
    assert run_target_compatibility_checks(target(cc), {"gpu": gpu}).status.value == expected


@pytest.mark.parametrize("cc,inventory,expected", [
    ("8.6", {"complete": True, "cubins": ["sm_80"]}, "PASS"),
    ("8.0", {"complete": True, "cubins": ["sm_86"]}, "FAIL"),
    ("9.0", {"complete": True, "cubins": ["sm_80"]}, "FAIL"),
    ("12.0", {"complete": True, "cubins": ["sm_100"]}, "FAIL"),
    ("10.3", {"complete": True, "cubins": ["sm_100"]}, "PASS"),
    ("10.3", {"complete": True, "cubins": ["sm_100a"]}, "FAIL"),
    ("10.0", {"complete": True, "cubins": ["sm_100a"]}, "PASS"),
    ("12.0", {"complete": False, "cubins": ["sm_100"]}, "INCONCLUSIVE"),
    ("12.0", {"complete": True, "ptx": [{"target": "compute_90", "min_driver": "570"}]}, "PASS"),
    ("12.0", {"complete": True, "ptx": [{"target": "compute_90", "min_driver": "590"}]}, "FAIL"),
    ("12.0", {"complete": True, "ptx": [{"target": "compute_90"}]}, "INCONCLUSIVE"),
    ("12.0", {"complete": True, "ptx": [{"target": "compute_90a", "min_driver": "570"}]}, "FAIL"),
    ("12.0", {"complete": True, "cubins": ["sm_100f"]}, "INCONCLUSIVE"),
])
def test_binary_and_ptx_compatibility(cc: str, inventory: dict[str, Any], expected: str) -> None:
    environment = target(cc)
    environment["binaries"] = inventory
    result = run_target_compatibility_checks(environment, {"binaries": True})
    assert result.status.value == expected


def test_each_selected_kernel_must_be_compatible() -> None:
    environment = target("12.0")
    environment["binaries"] = {"complete": True, "kernels": [
        {"name": "first", "complete": True, "cubins": ["sm_120"]},
        {"name": "second", "complete": True, "cubins": ["sm_100"]},
    ]}
    assert run_target_compatibility_checks(environment, {"binaries": True}).status.value == "FAIL"


def test_no_mutation_and_inspectable_rule_provenance() -> None:
    environment = target()
    requirements = feature("fp8_per_tensor")
    original = deepcopy((environment, requirements))
    run_target_compatibility_checks(environment, requirements)
    assert (environment, requirements) == original
    rules = load_compatibility_rules()
    assert rules["transformer_engine"]["verified_versions"] == ["2.21.0"]
    assert rules["sources"]["cuda_binary"]["url"].startswith("https://docs.nvidia.com/")


@pytest.mark.parametrize("name,cc", [
    ("l40s_48gb", "8.9"), ("h100_80gb", "9.0"), ("b200_180gb", "10.0"),
])
def test_representative_profiles_validate(name: str, cc: str) -> None:
    resources = files("model_preflight.profiles")
    profile = yaml.safe_load(resources.joinpath(f"nvidia/{name}.yaml").read_text())
    schema = json.loads(resources.joinpath("schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(profile)
    assert profile["compute_capability"] == cc


@pytest.mark.parametrize("requirement", [{}, {"software": [{"name": "torch"}]}])
def test_old_driver_with_cuda_compat_needs_deployment_path_evidence(requirement) -> None:
    environment = target(
        driver="550.0", cuda_runtime="13.0", cuda_compat="13.0",
        torch="2.9", torch_cuda_build="13.0",
    )
    result = run_target_compatibility_checks(environment, requirement)
    assert result.status.value == "INCONCLUSIVE"
    assert all(item.classification == Classification.INCONCLUSIVE for item in result.diagnostics)


@pytest.mark.parametrize("name", ["Orin (nvgpu)", "NVIDIA Jetson AGX Orin", "Jetson Orin NX"])
def test_orin_aliases_resolve_without_local_gpu(name):
    environment = target("8.7", cuda_runtime="12.6.68", driver="540.5.0")
    environment["gpu"] = {"name": name}
    result = run_target_compatibility_checks(environment, {})
    assert result.status.value == "PASS", result.to_dict()
    assert result.evidence["target_environment"]["gpu"]["compute_capability"] == "8.7"


@pytest.mark.parametrize("cc,name,expected", [
    ("7.0", "jit", "FAIL"), ("7.5", "jit", "FAIL"), ("8.0", "jit", "PASS"),
    ("8.7", "jit", "PASS"), ("8.9", "jit", "PASS"), ("12.0", "jit", "PASS"),
    ("8.7", "fp8e4nv", "FAIL"), ("8.9", "fp8e4nv", "PASS"),
    ("8.9", "num_ctas_cluster", "FAIL"), ("12.0", "num_ctas_cluster", "PASS"),
    ("8.9", "nvfp4", "INCONCLUSIVE"), ("12.0", "nvfp4", "INCONCLUSIVE"),
])
def test_selected_triton_rules_are_versioned_and_operation_specific(cc, name, expected):
    requirements = {"features": [{"name": name, "backend": "triton", "operation": "forward"}]}
    environment = target(cc, triton="3.6.0", ptxas="13.0.88", cudnn="9.3.0.75",
                         transformer_engine=None)
    result = run_target_compatibility_checks(environment, requirements)
    assert result.status.value == expected, result.to_dict()
    assert result.evidence["gpu_execution"] is False


@pytest.mark.parametrize("versions", [
    {}, {"triton": "3.6.0"}, {"triton": "3.7.0", "ptxas": "13.0.88"},
])
def test_missing_or_unverified_triton_build_metadata_is_coverage(versions):
    requirements = {"features": [{"name": "jit", "backend": "triton", "operation": "forward"}]}
    result = run_target_compatibility_checks(target("8.7", **versions), requirements)
    assert result.status.value == "INCONCLUSIVE"
    assert all(item.classification == Classification.INCONCLUSIVE for item in result.diagnostics)
