"""Metadata-only checks for the selected target, backend and operation.

The caller resolves and validates the submission contract. Metadata is supplied by
an external collector; this module never imports CUDA or substitutes the local GPU.
A PASS covers only the declared requirements and inspected metadata.
"""

from __future__ import annotations

import copy
import json
import re
from importlib.resources import files
from typing import Any, cast

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageName, StageStatus
from model_preflight.core.results import StageResult


def load_compatibility_rules() -> dict[str, Any]:
    return cast(
        dict[str, Any],
        json.loads(
            files("model_preflight.profiles")
            .joinpath("compatibility_rules_v1.json")
            .read_text(encoding="utf-8")
        ),
    )


def _version(value: Any) -> tuple[int, ...] | None:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d+(?:\.\d+)*(?:\+[a-zA-Z0-9_.-]+)?", value
    ):
        return None
    parts = tuple(int(part) for part in value.split("+")[0].split("."))
    return parts + (0,) * max(0, 4 - len(parts))


def gpu_model_key(name: str) -> str:
    name = re.sub(r"^(?:(?:nvidia|tesla|geforce)\s+)+", "", name.strip().lower())
    name = re.sub(r"[\s_-]+", "", name)
    if name in {"orin(nvgpu)", "jetsonorin", "jetsonagxorin", "jetsonorinnx", "jetsonorinnano"}:
        return "orin"
    return re.sub(r"(?:16|24|32|40|48|80|180)gb$", "", name)


def _architecture(value: Any) -> tuple[tuple[int, int], str] | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:sm_|compute_)(\d+)(\d)([a-z]?)", value)
    if match is None:
        return None
    return (int(match[1]), int(match[2])), match[3]


def _compute_capability(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, str) or not re.fullmatch(r"\d+\.\d+", value):
        return None
    major, minor = value.split(".")
    return int(major), int(minor)


def _diagnostic(
    code: str, message: str, *, confirmed: bool = False, **evidence: Any
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=Severity.ERROR if confirmed else Severity.WARNING,
        stage=StageName.HARDWARE.value,
        classification=Classification.CONFIRMED if confirmed else Classification.INCONCLUSIVE,
        message=message,
        evidence=evidence,
    )


def _minimum_version(
    software: dict[str, Any], name: str, minimum: str, rule: dict[str, Any]
) -> list[Diagnostic]:
    actual = _version(software.get(name))
    if actual is None:
        return [_diagnostic("GPU101", f"Target {name} version is unknown.", rule=rule)]
    expected = _version(minimum)
    if expected is not None and actual < expected:
        if name == "driver" and software.get("cuda_compat") is not None:
            return [_diagnostic(
                "GPU106", "Driver floor needs verification of the CUDA forward compatibility path.",
                actual=software[name], minimum=minimum,
                cuda_compat=software["cuda_compat"], rule=rule,
            )]
        return [_diagnostic(
            "GPU102", f"Selected operation requires {name} >= {minimum}.", confirmed=True,
            actual=software[name], minimum=minimum, rule=rule,
        )]
    return []


def _feature_checks(
    feature: dict[str, Any], cc: tuple[int, int] | None,
    software: dict[str, Any], rules: dict[str, Any],
) -> list[Diagnostic]:
    name = feature.get("name")
    backend = feature.get("backend")
    operation = feature.get("operation")
    if backend == "triton":
        triton_rules = rules["triton"]
        rule = {"id": "triton", "source": rules["sources"]["triton"]}
        actual = _version(software.get("triton"))
        if actual not in [_version(value) for value in triton_rules["verified_versions"]]:
            return [_diagnostic(
                "GPU103", "Triton version is outside the verified support matrix.",
                actual=software.get("triton"), feature=feature, rule=rule,
            )]
        constraints = triton_rules["features"].get(name)
        if constraints is None:
            return [_diagnostic(
                "GPU103", "No verified Triton rule for the selected operation.",
                feature=feature, rule=rule,
            )]
        if cc is None:
            return []
        minimum = _compute_capability(constraints.get("minimum_compute_capability"))
        if minimum is not None and cc < minimum:
            return [_diagnostic(
                "GPU104", "Selected Triton operation is unsupported on this GPU.",
                confirmed=True, compute_capability=list(cc), feature=feature, rule=rule,
            )]
        if f"{cc[0]}.{cc[1]}" not in rules["architectures"]:
            return [_diagnostic(
                "GPU103", "Target architecture is outside the verified Triton matrix.",
                feature=feature, compute_capability=list(cc), rule=rule,
            )]
        if name == "jit" and _version(software.get("ptxas")) is None:
            return [_diagnostic(
                "GPU101", "Selected Triton PTXAS version is unknown.", feature=feature, rule=rule,
            )]
        return []
    if backend != "transformer_engine" or operation not in {"training", "inference", "forward"}:
        return [_diagnostic(
            "GPU103", "No verified rule for the selected backend and operation.", feature=feature,
        )]
    te_rules = rules["transformer_engine"]
    rule = {
        "id": f"transformer_engine.{name}",
        "source": rules["sources"]["transformer_engine"],
        "verified_versions": te_rules["verified_versions"],
    }
    version = _version(software.get("transformer_engine"))
    if version not in [_version(item) for item in te_rules["verified_versions"]]:
        return [_diagnostic(
            "GPU103", "Transformer Engine version is outside the verified support matrix.",
            actual=software.get("transformer_engine"), feature=feature, rule=rule,
        )]
    constraints = te_rules["features"].get(name)
    if constraints is None:
        return [_diagnostic(
            "GPU103", "No verified rule for the selected feature.", feature=feature,
        )]
    if cc is None:
        return []  # The essential-metadata check already records this uncertainty.
    # Avoid extrapolating a versioned table to unknown future architectures.
    if f"{cc[0]}.{cc[1]}" not in rules["architectures"]:
        return [_diagnostic(
            "GPU103", "Target architecture is outside the verified feature matrix.",
            feature=feature, compute_capability=list(cc), rule=rule,
        )]
    minimum_cc = constraints.get("minimum_compute_capability")
    majors = constraints.get("compute_capability_majors")
    unsupported = (
        minimum_cc is not None and cc < tuple(map(int, minimum_cc.split(".")))
    ) or (majors is not None and cc[0] not in majors)
    if unsupported:
        return [_diagnostic(
            "GPU104", f"Selected Transformer Engine {name} operation is unsupported on this GPU.",
            confirmed=True, compute_capability=list(cc), feature=feature, rule=rule,
        )]
    minimum_runtime = te_rules[
        "blackwell_minimum_cuda_runtime" if cc[0] in {10, 12} else "minimum_cuda_runtime"
    ]
    diagnostics = _minimum_version(software, "cuda_runtime", minimum_runtime, rule)
    diagnostics.extend(_minimum_version(software, "cudnn", te_rules["minimum_cudnn"], rule))
    if "minimum_cuda_runtime" in constraints:
        diagnostics.extend(_minimum_version(
            software, "cuda_runtime", constraints["minimum_cuda_runtime"], rule,
        ))
    if cc == (8, 9) and "ada_minimum_cublaslt" in constraints:
        diagnostics.extend(_minimum_version(
            software, "cublaslt", constraints["ada_minimum_cublaslt"], rule,
        ))
    disabled = constraints.get("training_disabled_config_on_major_12", [])
    if cc[0] == 12 and operation == "training" and disabled:
        config = feature.get("config", {})
        enabled = [key for key in disabled if config.get(key) is True]
        unknown = [key for key in disabled if not isinstance(config.get(key), bool)]
        if enabled:
            diagnostics.append(_diagnostic(
                "GPU105", "NVFP4 training on 12.x requires disabled recipe options.",
                confirmed=True, enabled_options=enabled, feature=feature, rule=rule,
            ))
        elif unknown:
            diagnostics.append(_diagnostic(
                "GPU101", "NVFP4 training recipe options are not fully declared.",
                missing_options=unknown, feature=feature, rule=rule,
            ))
    return diagnostics


def _binary_checks(
    inventory: dict[str, Any] | None, cc: tuple[int, int] | None,
    software: dict[str, Any], rules: dict[str, Any],
) -> list[Diagnostic]:
    rule = {"id": "cuda_binary", "source": rules["sources"]["cuda_binary"]}
    if not inventory or cc is None:
        return [_diagnostic("GPU101", "Selected CUDA kernel inventory is unknown.", rule=rule)]
    if "kernels" in inventory:
        diagnostics = []
        for kernel in inventory["kernels"]:
            diagnostics.extend(_binary_checks(kernel, cc, software, rules))
        if inventory.get("complete") is not True or not inventory["kernels"]:
            diagnostics.append(_diagnostic(
                "GPU106", "The inventory does not cover every selected CUDA kernel.", rule=rule,
            ))
        return diagnostics
    unknown = False
    for cubin in inventory.get("cubins", []):
        parsed = _architecture(cubin)
        if parsed is None or parsed[1] not in {"", "a"}:
            unknown = True
            continue
        arch, suffix = parsed
        if (suffix == "a" and cc == arch) or (
            not suffix and cc[0] == arch[0] and cc[1] >= arch[1]
        ):
            return []
    driver = _version(software.get("driver"))
    for ptx in inventory.get("ptx", []):
        parsed = _architecture(ptx.get("target"))
        if parsed is None or parsed[1] not in {"", "a"}:
            unknown = True
            continue
        arch, suffix = parsed
        if (suffix == "a" and cc != arch) or (not suffix and cc < arch):
            continue
        minimum_driver = _version(ptx.get("min_driver"))
        if minimum_driver is None or driver is None:
            unknown = True
        elif driver >= minimum_driver:
            return []
    if inventory.get("complete") is not True or unknown:
        return [_diagnostic(
            "GPU106", "CUDA binary compatibility is not established by the supplied inventory.",
            inventory=inventory, rule=rule,
        )]
    return [_diagnostic(
        "GPU107", "Complete selected-kernel inventory contains no compatible cubin or usable PTX.",
        confirmed=True, compute_capability=list(cc), inventory=inventory, rule=rule,
    )]


def run_target_compatibility_checks(
    target_environment: dict[str, Any] | None, requirements: dict[str, Any] | None,
) -> StageResult:
    """Evaluate resolved submission metadata without importing or executing the candidate.

    ``target_environment`` carries device, gpu.compute_capability, platform.os,
    software versions, optional collection status and selected-kernel binaries.
    ``requirements`` carries explicit features, software version bounds and a
    binaries boolean. Build-tool requirements use phase=build. The submission
    contract owns malformed declarations; missing observations remain inconclusive.
    """
    rules = load_compatibility_rules()
    evidence: dict[str, Any] = {
        "ruleset_version": rules["ruleset_version"],
        "sources": rules["sources"],
        "target_environment": target_environment,
        "requirements": requirements,
        "gpu_execution": False,
        "scope": "Declared selected operations and externally supplied target metadata only.",
    }
    target = copy.deepcopy(target_environment or {})
    evidence["target_environment"] = target
    if target.get("device") == "cpu":
        evidence["exempt_reason"] = "Explicit CPU target."
        return StageResult(
            name=StageName.HARDWARE.value, status=StageStatus.PASS, evidence=evidence,
        )
    diagnostics: list[Diagnostic] = []
    collection = target.get("collection", {})
    if collection.get("status") == "failed":
        diagnostics.append(Diagnostic(
            code="GPU108", severity=Severity.ERROR, stage=StageName.HARDWARE.value,
            classification=Classification.CHECKER_ERROR,
            message="Target metadata collection failed; this is an infrastructure error.",
            evidence={"failure_origin": "infrastructure", "collection": collection},
        ))
    elif target.get("device") != "cuda":
        diagnostics.append(_diagnostic("GPU101", "Target device is not explicitly identified."))
    else:
        gpu = target.get("gpu", {})
        if gpu.get("name"):
            model_cc = rules["gpu_models"].get(gpu_model_key(gpu["name"]))
            resolution_source = "bundled NVIDIA model registry; no GPU query"
            if model_cc is None:
                from model_preflight.checks.source.code_quality_db import (
                    lookup_hardware_capabilities,
                )

                merged_cap = lookup_hardware_capabilities(gpu["name"])
                if merged_cap and merged_cap.get("compute_capabilities"):
                    model_cc = str(merged_cap["compute_capabilities"][0])
                    resolution_source = (
                        "merged HWKD + preflight hardware capability database; no GPU query"
                    )
            if model_cc is None:
                diagnostics.append(_diagnostic(
                    "GPU101", "Intended GPU model is outside the verified model registry.",
                    gpu_model=gpu["name"],
                ))
            else:
                if gpu.get("compute_capability") not in {None, model_cc}:
                    diagnostics.append(_diagnostic(
                        "GPU109", "Intended GPU model contradicts the declared compute capability.",
                        confirmed=True, gpu_model=gpu["name"], model_compute_capability=model_cc,
                        declared_compute_capability=gpu["compute_capability"],
                    ))
                gpu["compute_capability"] = model_cc
                evidence["gpu_model_resolution"] = resolution_source
        cc = _compute_capability(gpu.get("compute_capability"))
        if cc is None:
            diagnostics.append(_diagnostic("GPU101", "Target compute capability is unknown."))
        software = target.get("software", {})
        runtime = _version(software.get("cuda_runtime"))
        driver = _version(software.get("driver"))
        target_os = target.get("platform", {}).get("os")
        if runtime is None or driver is None or target_os not in {"linux", "windows"}:
            diagnostics.append(_diagnostic(
                "GPU101", "Target CUDA runtime, driver version and operating system are required.",
                cuda_runtime=software.get("cuda_runtime"), driver=software.get("driver"),
                os=target_os,
            ))
        else:
            driver_rule = rules["cuda_driver"]["minimum_by_runtime_major"].get(str(runtime[0]))
            if driver_rule is None:
                diagnostics.append(_diagnostic(
                    "GPU103", "CUDA runtime family is outside the verified driver rules.",
                    cuda_runtime=software["cuda_runtime"],
                ))
            else:
                diagnostics.extend(_minimum_version(
                    software, "driver", driver_rule[target_os],
                    {"id": "cuda_driver", "source": rules["sources"]["cuda_driver"]},
                ))
        if requirements is None:
            diagnostics.append(_diagnostic(
                "GPU101", "Selected operation requirements are missing.",
            ))
        else:
            gpu_requirement = requirements.get("gpu", {})
            minimum_cc = _compute_capability(gpu_requirement.get("min_compute_capability"))
            allowed_cc = gpu_requirement.get("allowed_compute_capabilities")
            if cc is not None and (
                (minimum_cc is not None and cc < minimum_cc)
                or (allowed_cc is not None and cc not in [
                    _compute_capability(item) for item in allowed_cc
                ])
            ):
                diagnostics.append(_diagnostic(
                    "GPU104", "Target GPU violates the selected-kernel architecture constraint.",
                    confirmed=True, compute_capability=list(cc), requirement=gpu_requirement,
                ))
            for feature in requirements.get("features", []):
                diagnostics.extend(_feature_checks(feature, cc, software, rules))
            for requirement in requirements.get("software", []):
                name = requirement["name"]
                phase = requirement.get("phase", "runtime")
                rule = {"id": "declared_software_requirement", "requirement": requirement}
                if name in {"torch", "pytorch"} and phase == "runtime":
                    if "torch_cuda_build" not in software:
                        diagnostics.append(_diagnostic(
                            "GPU101", "The selected PyTorch CUDA build is unknown.", rule=rule,
                        ))
                    elif software["torch_cuda_build"] is None:
                        diagnostics.append(_diagnostic(
                            "GPU102", "The selected PyTorch build is CPU-only for a CUDA target.",
                            confirmed=True, rule=rule,
                        ))
                    elif _version(software["torch_cuda_build"]) is None:
                        diagnostics.append(_diagnostic(
                            "GPU101", "The PyTorch CUDA build version is unknown.", rule=rule,
                        ))
                    else:
                        build_version = _version(software["torch_cuda_build"])
                        assert build_version is not None
                        build_rule = rules["cuda_driver"]["minimum_by_runtime_major"].get(
                            str(build_version[0]),
                        )
                        if build_rule is None:
                            diagnostics.append(_diagnostic(
                                "GPU103", "PyTorch CUDA build family lacks a verified driver rule.",
                                rule=rule,
                            ))
                        elif target_os in {"linux", "windows"}:
                            diagnostics.extend(_minimum_version(
                                software, "driver", build_rule[target_os], rule,
                            ))
                if name in {"cuda_toolkit", "nvcc"} and phase != "build":
                    diagnostics.append(_diagnostic(
                        "GPU103", "A compiler requirement must explicitly select the build phase.",
                        rule=rule,
                    ))
                    continue
                software_name = {"pytorch": "torch", "nvcc": "cuda_toolkit"}.get(name, name)
                actual = _version(software.get(software_name))
                if actual is None:
                    diagnostics.append(_diagnostic(
                        "GPU101", f"Target {name} version is unknown.", rule=rule,
                    ))
                    continue
                for bound, comparison in (("min_version", "minimum"), ("max_version", "maximum")):
                    expected = _version(requirement.get(bound))
                    if expected is not None and (
                        (comparison == "minimum" and actual < expected)
                        or (comparison == "maximum" and actual > expected)
                    ):
                        diagnostics.append(_diagnostic(
                            "GPU102", f"Target {name} violates the declared {comparison} version.",
                            confirmed=True, actual=software[software_name], rule=rule,
                        ))
            if requirements.get("binaries") is True:
                diagnostics.extend(_binary_checks(target.get("binaries"), cc, software, rules))
    if any(item.classification == Classification.CHECKER_ERROR for item in diagnostics):
        status = StageStatus.INTERNAL_ERROR
    elif any(item.classification == Classification.CONFIRMED for item in diagnostics):
        status = StageStatus.FAIL
    elif diagnostics:
        status = StageStatus.INCONCLUSIVE
    else:
        status = StageStatus.PASS
    return StageResult(
        name=StageName.HARDWARE.value, status=status, diagnostics=diagnostics, evidence=evidence,
    )
