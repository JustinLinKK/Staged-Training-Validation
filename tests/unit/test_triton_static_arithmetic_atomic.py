"""Wrapper arithmetic metadata and bounded disjoint atomic address coverage."""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

from model_preflight.checks.source.triton import (
    _Block,
    _Evaluator,
    _Tensor,
    _Unknown,
    analyze_triton,
)
from model_preflight.core.enums import Classification

SOURCE = '''
import torch
import triton
import triton.language as tl

@triton.jit
def kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
    offsets = tl.program_id(0) * B + tl.arange(0, B)
    values = tl.load(X + offsets, offsets < N, other=0)
    tl.atomic_add(Y + offsets, values, offsets < N)

def wrapper(x):
    y = torch.zeros((x.numel(),), dtype=x.dtype, device=x.device)
    kernel[(triton.cdiv(x.numel(), 8),)](x, y, x.numel(), B=8)
    return y

def reference(x):
    return x
'''


def analyze(source=SOURCE, *, size=13, dtype="float32", helpers=()):
    path = Path("/candidate/candidate.py")
    kernels = ["candidate:kernel", *("candidate:" + name for name in helpers)]
    declaration = {"backend": "triton", "implementation": "candidate:wrapper",
                   "cpu_reference": "candidate:reference", "inputs": [
                       {"shape": [size], "dtype": dtype}], "gradient_inputs": [],
                   "triton": {"kernels": kernels}}
    references = [declaration["implementation"], declaration["cpu_reference"], *kernels]
    return analyze_triton({path: ast.parse(source)}, {
        "kind": "triton", "operators": {"operation": declaration},
        "callable_files": dict.fromkeys(references, str(path)),
    })


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("expression", ["x + 0.75", "0.75 + x", "x - 2", "2 - x", "x * 3"])
def test_wrapper_scalar_arithmetic_retains_only_known_result_metadata(dtype, expression):
    evaluator = _Evaluator({})
    evaluator.env["x"] = _Tensor((3, 4), dtype, 40, (1, 3), 2)
    result = evaluator.expression(ast.parse(expression, mode="eval").body)
    assert result == _Tensor((3, 4), dtype, 12, storage_offset=0)


@pytest.mark.parametrize("dtype,expression", [
    ("int32", "x + 0.75"), ("bool", "x + 1"), ("float32", "x + x"),
    ("float32", "x / 2"), ("float32", "x + 9223372036854775808"),
])
def test_unmodeled_wrapper_promotion_and_operations_remain_unknown(dtype, expression):
    evaluator = _Evaluator({})
    evaluator.env["x"] = _Tensor((3,), dtype)
    with pytest.raises(_Unknown, match="tensor arithmetic"):
        evaluator.expression(ast.parse(expression, mode="eval").body)


def test_scalar_arithmetic_does_not_invent_layout_from_input():
    evaluator = _Evaluator({})
    evaluator.env["x"] = _Tensor((3, 4), "float32", 40, (1, 3), 2)
    with pytest.raises(_Unknown, match="stride"):
        evaluator.expression(ast.parse("(x + 0.75).stride()", mode="eval").body)


@pytest.mark.parametrize("dtype", ["int32", "float32"])
def test_disjoint_atomic_addresses_are_checked_for_every_launched_program(dtype):
    before = ("torch" in sys.modules, "triton" in sys.modules)
    result = analyze(dtype=dtype)
    assert result["diagnostics"] == []
    receipt = result["kernels"][0]
    assert receipt["status"] == "PASS"
    assert receipt["atomic_add"] == {
        "active_addresses": 13, "program_coverage": "EXHAUSTIVE_BOUNDED",
        "gpu_concurrency": "NOT_VALIDATED"}
    assert result["memory_safety"] == "NOT_ESTABLISHED"
    assert before == ("torch" in sys.modules, "triton" in sys.modules)


def test_small_atomic_grid_checks_interior_programs_and_masked_tail():
    result = analyze(size=21)
    assert not result["diagnostics"]
    assert result["kernels"][0]["program_ids_sampled"] == [[0], [1], [2]]
    assert result["kernels"][0]["atomic_add"]["active_addresses"] == 21
    interior = SOURCE.replace("Y + offsets", "Y + offsets + (tl.program_id(0) % 2) * 32")
    assert any(d.code == "TRITON005" for d in analyze(interior, size=21)["diagnostics"])


def test_sampled_program_ids_cannot_establish_disjoint_atomic_coverage():
    result = analyze(size=513)
    assert any("every launched program" in item.message for item in result["diagnostics"])
    assert all(item.classification == Classification.INCONCLUSIVE for item in result["diagnostics"])


PAIRED = SOURCE.replace(
    "tl.atomic_add(Y + offsets, values, offsets < N)",
    "tl.atomic_add(Y + tl.program_id(0) // 2, tl.sum(values, 0))",
).replace("torch.zeros((x.numel(),)", "torch.zeros((2,)")


@pytest.mark.parametrize("mask", [
    "", ", mask=tl.program_id(0) < N", ", tl.program_id(0) >= 0",
    ", mask=tl.program_id(0) // 2 < tl.num_programs(axis=0) // 2",
    ", mask=tl.num_programs(2) == 1",
])
def test_two_scalar_writers_require_an_active_order_check(mask):
    result = analyze(PAIRED.replace("tl.sum(values, 0))", f"tl.sum(values, 0){mask})"), size=32)
    assert result["diagnostics"] == []
    receipt = result["kernels"][0]["atomic_add"]
    assert receipt["active_addresses"] == 2
    assert receipt["updates_per_address"] == 2
    assert receipt["order_check"] == "REQUIRES_ACTIVE_VALIDATION"
    assert receipt["gpu_concurrency"] == "NOT_VALIDATED"


def test_offset_first_atomic_retains_output_read_guard():
    source = PAIRED.replace("Y + tl.program_id(0) // 2", "tl.program_id(0) // 2 + Y")
    assert analyze(source, size=32)["kernels"][0]["atomic_add"]["updates_per_address"] == 2
    reads_output = source.replace("tl.sum(values, 0)", "tl.load(Y)")
    assert analyze(reads_output, size=32)["kernels"][0]["status"] == "UNKNOWN"


def test_three_scalar_writers_require_an_active_order_check():
    source = PAIRED.replace("// 2", "// 3").replace(
        "tl.sum(values, 0))", "tl.sum(values, 0), sem='relaxed', scope='gpu')")
    result = analyze(source, size=48)
    assert not result["diagnostics"]
    receipt = result["kernels"][0]["atomic_add"]
    assert receipt["updates_per_address"] == 3
    assert receipt["order_check"] == "REQUIRES_ACTIVE_VALIDATION"
    assert analyze(source.replace("// 3", "// 4"), size=64)["diagnostics"]


@pytest.mark.parametrize("before,after", [
    ("torch.zeros", "torch.empty"), ("torch.zeros", "torch.ones"),
    ("tl.atomic_add", "old = tl.atomic_add"),
    ("tl.sum(values, 0))", "tl.sum(values, 0), scope='cta')"),
    ("tl.sum(values, 0))", "tl.sum(values, 0), mask=tl.program_id(0) < 2)"),
    ("tl.sum(values, 0)", "tl.load(Y)"), ("// 2", "// 3"),
])
def test_unproven_repeated_atomic_coverage_remains_unknown(before, after):
    result = analyze(PAIRED.replace(before, after), size=32)
    assert result["kernels"][0]["status"] == "UNKNOWN"
    assert any("repeated addresses" in item.message for item in result["diagnostics"])


@pytest.mark.parametrize("mask", [
    "1", "True", "tl.load(X) > 0", "tl.num_programs(tl.program_id(0)) > 0",
    "tl.num_programs(0, axis=0) > 0", "tl.num_programs(axis=0, axis=1) > 0",
    "tl.program_id(0) < tl.num_programs(0) - 1",
])
def test_unresolved_or_nonboolean_shared_masks_remain_unknown(mask):
    source = PAIRED.replace("tl.sum(values, 0))", f"tl.sum(values, 0), mask={mask})")
    assert analyze(source, size=32)["kernels"][0]["status"] == "UNKNOWN"


def test_grid_extent_resolves_in_declared_helpers_and_preserves_bounds_checks():
    source = SOURCE.replace("Y + offsets", "Y + offsets + count()")
    source += "\n@triton.jit\ndef count():\n    return tl.num_programs(0)\n"
    assert any(d.code == "TRITON005" for d in analyze(source, helpers=("count",))["diagnostics"])
    invalid = SOURCE.replace("Y + offsets", "Y + offsets + tl.num_programs(3)")
    assert any(d.code == "TRITON001" for d in analyze(invalid)["diagnostics"])


@pytest.mark.parametrize("replacement", ["Y + offsets % 8", "Y + offsets * 0"])
def test_atomic_collisions_within_or_between_programs_remain_unknown(replacement):
    result = analyze(SOURCE.replace("Y + offsets", replacement))
    assert any("repeated addresses" in item.message for item in result["diagnostics"])
    assert all(item.classification == Classification.INCONCLUSIVE for item in result["diagnostics"])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int64"])
@pytest.mark.parametrize("pointer", ["Y + offsets", "offsets + Y"])
def test_unsupported_atomic_dtype_stays_unknown_in_both_pointer_addition_orders(dtype, pointer):
    result = analyze(SOURCE.replace("Y + offsets", pointer), dtype=dtype)
    assert any("supported int32 or float32" in item.message for item in result["diagnostics"])
    assert all(item.classification == Classification.INCONCLUSIVE for item in result["diagnostics"])


@pytest.mark.parametrize("replacement", [
    "tl.atomic_xchg(Y + offsets, values, offsets < N)",
    "tl.atomic_add(Y + offsets, values, values > 0)",
    "tl.atomic_add(Y + offsets, values, Y)",
    "tl.atomic_add(X + offsets, values, offsets < N)",
    "tl.atomic_add(Y + offsets, values, offsets < N, sem='invalid')",
    "tl.atomic_add(Y + offsets, values, offsets < N, mask=False)",
])
def test_unknown_atomic_operations_masks_and_input_bounds_fail_closed(replacement):
    result = analyze(SOURCE.replace("tl.atomic_add(Y + offsets, values, offsets < N)", replacement))
    assert result["diagnostics"]
    assert all(item.classification == Classification.INCONCLUSIVE for item in result["diagnostics"])


@pytest.mark.parametrize("pointer", ["Y + offsets + 13", "Y + offsets - 1"])
def test_active_atomic_out_of_bounds_is_still_confirmed(pointer):
    result = analyze(SOURCE.replace("Y + offsets", pointer))
    assert any(item.code == "TRITON005" and item.classification == Classification.CONFIRMED
               for item in result["diagnostics"])


def test_masked_tail_does_not_count_inactive_out_of_bounds_atomic_addresses():
    result = analyze()
    assert result["diagnostics"] == []
    assert result["kernels"][0]["atomic_add"]["active_addresses"] == 13


def test_multiple_pointer_arguments_do_not_infer_nonaliasing():
    source = SOURCE.replace("def kernel(X, Y, N:", "def kernel(X, Y, Z, N:")
    source = source.replace("tl.atomic_add(Y + offsets, values, offsets < N)",
                            "tl.atomic_add(Y + offsets, values, offsets < N)\n"
                            "    tl.atomic_add(Z + offsets, values, offsets < N)")
    source = source.replace("(x, y, x.numel(), B=8)", "(x, y, y, x.numel(), B=8)")
    result = analyze(source)
    assert any("alias coverage" in item.message for item in result["diagnostics"])


def test_declared_jit_helpers_share_atomic_collision_state():
    source = SOURCE.replace("tl.atomic_add(Y + offsets, values, offsets < N)",
                            "update(Y + offsets, values, offsets < N)")
    source += "\n@triton.jit\ndef update(pointer, value, mask):\n"
    source += "    return tl.atomic_add(pointer, value, mask)\n"
    assert analyze(source, helpers=("update",))["diagnostics"] == []
    source = source.replace("update(Y + offsets, values, offsets < N)",
                            "update(Y + offsets % 8, values, offsets < N)")
    result = analyze(source, helpers=("update",))
    assert any("repeated addresses" in item.message for item in result["diagnostics"])


SIGNEDNESS_SOURCE = '''
import torch
import triton
import triton.language as tl

@triton.jit
def kernel(Y, N):
    if N - 4294967295 < 0:
        THEN
    else:
        ELSE

def wrapper(x):
    y = torch.zeros((1,), dtype=x.dtype, device=x.device)
    kernel[(1,)](y, 2147483648)
    return y

def reference(x):
    return x
'''


@pytest.mark.parametrize("then,otherwise", [
    ("tl.atomic_add(Y, 1.0)", "tl.atomic_add(Y, 1.0)\n        tl.atomic_add(Y, 1.0)"),
    ("tl.store(Y + 1, 0.0)", "tl.atomic_add(Y, 1.0)"),
])
def test_unsigned_runtime_branch_cannot_prove_atomic_coverage_or_bounds_failure(then, otherwise):
    triton = pytest.importorskip("triton")
    if triton.__version__ != "3.6.0":
        pytest.skip("guarded interpreter version")
    from triton.language.semantic import TritonSemantic
    from triton.runtime import interpreter as runtime

    semantic = TritonSemantic(runtime.InterpreterBuilder())
    difference = semantic.sub(semantic.to_tensor(2147483648), semantic.to_tensor(4294967295),
                              sanitize_overflow=False)
    assert not semantic.less_than(difference, semantic.to_tensor(0)).handle.data.item()
    assert 2147483648 - 4294967295 < 0
    source = SIGNEDNESS_SOURCE.replace("THEN", then).replace("ELSE", otherwise)
    result = analyze(source, size=1)
    assert result["kernels"][0]["status"] == "UNKNOWN"
    assert "atomic_add" not in result["kernels"][0]
    assert all(item.classification == Classification.INCONCLUSIVE for item in result["diagnostics"])
    assert any("signed-int32" in item.message for item in result["diagnostics"])


@pytest.mark.parametrize("value", [-2147483649, 2147483648, 4294967296])
def test_out_of_range_runtime_integer_arguments_remain_unknown(value):
    source = SIGNEDNESS_SOURCE.replace("2147483648)", f"{value})")
    source = source.replace("THEN", "tl.atomic_add(Y, 1.0)")
    source = source.replace("ELSE", "tl.atomic_add(Y, 1.0)")
    result = analyze(source, size=1)
    assert result["kernels"][0]["status"] == "UNKNOWN"
    assert any("runtime integer arguments" in item.message for item in result["diagnostics"])


@pytest.mark.parametrize("value", [-2147483648, 0, 2147483647])
def test_supported_int32_runtime_branch_keeps_exact_atomic_effects(value):
    source = SIGNEDNESS_SOURCE.replace("2147483648)", f"{value})")
    source = source.replace("N - 4294967295 < 0", "N < 0")
    safe = "tl.atomic_add(Y, 1.0)"
    collision = safe + "\n        " + safe
    source = source.replace("THEN", safe if value < 0 else collision)
    source = source.replace("ELSE", collision if value < 0 else safe)
    result = analyze(source, size=1)
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"
    assert result["kernels"][0]["atomic_add"]["active_addresses"] == 1


@pytest.mark.parametrize("expression", [
    "n - 4294967295", "4294967295 - n", "n < 2147483648", "n // 2147483648",
])
@pytest.mark.parametrize("values", [(1,), None])
def test_large_scalar_operands_do_not_get_python_integer_semantics_in_typed_operations(
    expression, values,
):
    evaluator = _Evaluator({})
    evaluator.env["n"] = _Block((), values, "int32")
    with pytest.raises(_Unknown, match="signed-int32"):
        evaluator.expression(ast.parse(expression, mode="eval").body)


@pytest.mark.parametrize("expression", ["-n", "~n", "not n"])
def test_unary_operations_cannot_launder_out_of_range_typed_integer_values(expression):
    evaluator = _Evaluator({})
    evaluator.env["n"] = _Block((), (2147483648,), "int32")
    with pytest.raises(_Unknown, match="signed-int32"):
        evaluator.expression(ast.parse(expression, mode="eval").body)


def test_pure_python_constexpr_integer_arithmetic_is_unchanged():
    evaluator = _Evaluator({})
    assert evaluator.expression(ast.parse("2147483648 - 4294967295 < 0", mode="eval").body)


def test_large_constexpr_launch_arguments_keep_python_integer_semantics():
    source = SIGNEDNESS_SOURCE.replace("def kernel(Y, N):", "def kernel(Y, N: tl.constexpr):")
    source = source.replace("THEN", "tl.atomic_add(Y, 1.0)")
    source = source.replace("ELSE", "tl.store(Y + 1, 0.0)")
    result = analyze(source, size=1)
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"


def test_wrong_wrapper_result_remains_a_runtime_candidate_failure(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    triton = pytest.importorskip("triton")
    if triton.__version__ != "3.6.0":
        pytest.skip("guarded interpreter version")
    from model_preflight.execution.submission_operators import build_operators
    from model_preflight.execution.triton_runtime import (
        TritonContractError,
        triton_operator_context,
    )

    source = SOURCE.replace("    return y", "    return y + 0.75")
    assert analyze(source)["diagnostics"] == []
    path = tmp_path / "candidate.py"
    path.write_text(source)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialized"))
    spec = importlib.util.spec_from_file_location("static_atomic_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    declaration = {"backend": "triton", "implementation": "candidate:wrapper",
                   "cpu_reference": "candidate:reference", "inputs": [
                       {"shape": [13], "dtype": "float32"}], "gradient_inputs": [],
                   "triton": {"kernels": ["candidate:kernel"]}}
    functions = {"operator:operation": module.wrapper, "reference:operation": module.reference,
                 "kernel:candidate:kernel": module.kernel}
    evidence = {}
    operation = build_operators({"operation": declaration}, functions, evidence,
                                mode="cpu_reference")["operation"]
    with (
        triton_operator_context({"operation": declaration}, functions, evidence),
        pytest.raises(TritonContractError, match="differs from CPU reference"),
    ):
        operation(torch.arange(13, dtype=torch.float32))
