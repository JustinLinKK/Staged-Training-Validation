"""Full public-runner controls for standalone and mixed Triton/PyTorch contracts."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

from model_preflight.engine.runner import PreflightRunner
from model_preflight.engine.startup_policy import resolve_startup_findings
from model_preflight.manifest import load_manifest
from model_preflight.manifest.submission import validate_submission
from model_preflight.reporting.json_report import validate_report
from model_preflight.reporting.text_report import render_text

EXAMPLE = Path(__file__).parents[2] / "examples" / "shared_triton"
spec = importlib.util.spec_from_file_location("triton_example_prepare", EXAMPLE / "prepare.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def manifest_for(tmp_path, kind="triton", change=None):
    pytest.importorskip("triton")
    source = (EXAMPLE / "candidate.py").read_text()
    if change:
        source = change(source)
    (tmp_path / "candidate.py").write_text(source)
    # This is a declared metadata fixture, never a local GPU observation.
    target = {"device": "cuda", "gpu": {"name": "Orin (nvgpu)",
              "compute_capability": "8.7"}, "platform": {"os": "linux"},
              "software": {"driver": "540.5.0", "cuda_runtime": "12.6.68", "torch": "2.11.0",
                           "torch_cuda_build": "12.6", "triton": "3.6.0", "ptxas": "12.6"}}
    return prepare.build_manifest(tmp_path, tmp_path, target, kind)


@pytest.mark.parametrize("kind,case,expected", [
    ("triton", "valid", "PASS_WITH_RISK"),
    ("pytorch", "valid", "PASS_WITH_RISK"),
    ("pytorch", "device_helper", "PASS_WITH_RISK"),
    ("triton", "builtin_helpers", "PASS_WITH_RISK"),
    ("pytorch", "builtin_helpers", "PASS_WITH_RISK"),
    ("pytorch", "paired_add", "PASS_WITH_RISK"),
    ("triton", "forged_builtin", "PASS_INCONCLUSIVE"),
    ("triton", "wrong_output", "FAIL"),
    ("pytorch", "wrong_output", "FAIL"),
    ("triton", "wrong_gradient", "FAIL"),
    ("pytorch", "wrong_gradient", "FAIL"),
    ("triton", "bfloat16_scale", "PASS_WITH_RISK"),
    ("pytorch", "missing_dependency", "BLOCK_INCONCLUSIVE"),
    ("triton", "unsupported_target", "FAIL"),
    ("triton", "bad_block", "FAIL"),
])
def test_public_runner(tmp_path, kind, case, expected):
    changes = {
        "paired_add": lambda source: source.replace(
            "tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
            "tl.arange(0, BLOCK)\n    row = tl.program_id(0) // 2",
        ).replace("X + offsets, offsets < N", "X + row + offsets, offsets == 0").replace(
            "tl.store(Y + offsets, values * 2, offsets < N)",
            "tl.atomic_add(Y + row, tl.sum(values, 0))",
        ).replace("torch.empty_like", "torch.zeros_like").replace(
            "triton.cdiv(x.numel(), 32)", "2 * x.numel()"),
        "device_helper": lambda source: source.replace("values * 2", "scale_values(values)")
        + "\n\n@triton.jit\ndef scale_values(values):\n    return values * 2\n",
        "builtin_helpers": lambda source: source.replace(
            "values * 2", "values * tl.cdiv(4, 2) * tl.sum(tl.full((2,), 1., tl.float32), 0)"
            " / tl.max(tl.full((2,), 2., tl.float32), 0)"),
        "forged_builtin": lambda source: source.replace("values * 2", "values * tl.cdiv(4, 2)")
        + "\n\nimport types\n@triton.jit\ndef forged(x, div):\n"
        "    return (x + div - 1) // div\n"
        "forged = triton.jit(types.FunctionType(\n"
        "    forged.fn.__code__.replace(co_filename=tl.standard.__file__),\n"
        "    vars(tl.standard), 'cdiv'))\n"
        "tl.cdiv = tl.standard.cdiv = forged\n",
        "wrong_output": lambda source: source.replace("values * 2", "values * 3"),
        "wrong_gradient": lambda source: source.replace("return grad * 2", "return grad * 3"),
        "bfloat16_scale": lambda source: source.replace("torch.float32", "torch.bfloat16"),
        "bad_block": lambda source: source.replace(
            "return Scale.apply(x)", "output = torch.empty_like(x)\n"
            "    scale_kernel[(1,)](x, output, 17, BLOCK=24)\n    return output"),
    }
    manifest = manifest_for(tmp_path, kind, changes.get(case))
    if case == "paired_add":
        manifest["submission"]["operators"]["scale"]["inputs"][0]["shape"] = [17]
    if case == "device_helper":
        manifest["submission"]["operators"]["scale"]["triton"]["kernels"].append(
            "candidate:scale_values")
    if case == "bfloat16_scale":
        manifest["submission"]["operators"]["scale"]["inputs"][0]["dtype"] = "bfloat16"
    if case == "missing_dependency":
        manifest["submission"]["dependencies"] = [
            item for item in manifest["submission"]["dependencies"] if item["name"] != "triton"]
    if case == "unsupported_target":
        manifest["submission"]["target_environment"]["gpu"] = {
            "name": "NVIDIA V100", "compute_capability": "7.0"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    report = PreflightRunner(load_manifest(path)).run()
    validate_report(report)
    if destination := os.environ.get("PREFLIGHT_TRITON_RESULTS_DIR"):
        result_path = Path(destination)
        result_path.mkdir(parents=True, exist_ok=True)
        (result_path / f"{kind}-{case}.json").write_text(json.dumps(report.to_dict(), indent=2))
    assert report.overall_status.value == expected, report.to_dict()
    if case == "bad_block":
        assert any(item.code == "TRITON002" for item in report.diagnostics)
        assert next(stage for stage in report.stages if stage.name == "startup").status.value == (
            "SKIPPED")
    if case == "forged_builtin":
        assert any("undeclared Triton kernel" in item.message for item in report.diagnostics)
    if case in {"valid", "device_helper", "builtin_helpers", "bfloat16_scale", "paired_add"}:
        startup = next(stage for stage in report.stages if stage.name == "startup")
        assert startup.evidence["cuda_initialized"] is False
        assert startup.evidence["pipeline_complete"] is True
        receipts = startup.evidence["operators"]
        assert all(item["output_comparison"] == "MATCH" for item in receipts)
        assert any(item["gradient_comparisons"] == [0] for item in receipts)
        if case == "paired_add":
            source = next(stage for stage in report.stages if stage.name == "static_source")
            assert source.evidence["triton"]["kernels"][0]["status"] == "PASS"
            assert all(launch["paired_atomic_add"]["cpu_orders"] == "BOTH_BITWISE_MATCH"
                       for item in receipts for launch in item["kernel_launches"])
        if case == "builtin_helpers":
            calls = [call for receipt in receipts for call in receipt["builtin_helper_calls"]]
            assert {call["helper"] for call in calls} == {
                "triton.language.standard:cdiv", "triton.language.standard:sum",
                "triton.language.standard:max"}
            assert all(call["completed"] for call in calls)
        assert "Triton CPU interpreter" in render_text(report)
        if kind == "pytorch":
            assert startup.evidence["parameters_with_gradients"] == 1
            assert "optimizer_step" in startup.evidence["completed_checks"]


@pytest.mark.parametrize("kind", ["triton", "pytorch"])
def test_mixed_dependencies_and_kernel_sources_are_required(tmp_path, kind):
    manifest = manifest_for(tmp_path, kind)
    result = validate_submission(manifest)
    assert result.status == "PASS", result.issues
    assert "candidate:scale_kernel" in result.resolved["callable_files"]
    manifest["submission"]["operators"]["scale"]["triton"]["kernels"] = ["missing:kernel"]
    assert validate_submission(manifest).category == "contract"


def test_standalone_requires_inputs_only_pipeline(tmp_path):
    manifest = manifest_for(tmp_path)
    manifest["submission"]["pipeline"]["dataset"] = "candidate:dataset"
    assert validate_submission(manifest).category == "contract"


@pytest.mark.parametrize("kind", ["triton", "pytorch"])
def test_triton_operators_require_cuda_target_in_both_submission_kinds(tmp_path, kind):
    manifest = manifest_for(tmp_path, kind)
    manifest["submission"]["settings"]["device"] = "cpu"
    result = validate_submission(manifest)
    assert result.category == "contract"
    assert any(issue.path == "submission.settings.device" for issue in result.issues)


@pytest.mark.parametrize("completed,compared,reference,resolved", [
    (True, True, "candidate:kernel", True),
    (False, True, "candidate:kernel", False),
    (True, False, "candidate:kernel", False),
    (True, True, "candidate:other", False),
])
def test_static_gap_requires_same_kernel_completed_comparison(
    completed, compared, reference, resolved,
):
    from model_preflight.core.diagnostics import Diagnostic
    from model_preflight.core.enums import Classification, Severity

    finding = Diagnostic("TRITON101", Severity.WARNING, "static_source",
                         Classification.INCONCLUSIVE, "unresolved launch",
                         evidence={"kernel": reference})
    receipt = {"contract_sha256": "digest", "pipeline_complete": completed,
               "operators": [{"name": "scale", "implementation": "candidate:implementation",
                              "execution": "TRITON_CPU_INTERPRETER",
                              "output_comparison": "MATCH" if compared else "MISMATCH",
                              "kernel_launches": [{"kernel": "candidate:kernel",
                                                  "completed": True}]}]}
    remaining, resolutions = resolve_startup_findings([finding], receipt, {}, "digest")
    assert bool(resolutions) is resolved
    assert bool(remaining) is not resolved
