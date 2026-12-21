"""Bounded constant-range loops retain runtime induction and coverage limits."""

import ast
from pathlib import Path

import pytest

from model_preflight.checks.source.triton import (
    _Block,
    _Evaluator,
    _Ref,
    _Returned,
    _Tensor,
    _Unknown,
    analyze_triton,
)
from model_preflight.core.enums import Classification


def evaluate(source, *, env=None, globals_=None, program=None, budget=None):
    evaluator = _Evaluator(globals_ or {}, program=program, budget=budget)
    evaluator.env.update(env or {})
    evaluator.statements(ast.parse(source).body)
    return evaluator


@pytest.mark.parametrize("bounds,expected,last", [
    ("0", 0, -1), ("4", 6, 3), ("2, 5", 9, 4), ("5, -1, -2", 9, 1),
])
def test_constant_ranges_preserve_zero_positive_and_negative_step_semantics(bounds, expected, last):
    evaluator = evaluate(f"total = 0\ni = -1\nfor i in range({bounds}):\n    total += i")
    assert evaluator.env["total"] == expected
    assert evaluator.env["i"] == last


def test_nested_ranges_and_for_else_follow_sequential_state():
    evaluator = evaluate("""
total = 0
for i in range(2):
    for j in range(3):
        total += i + j
else:
    total += 10
""")
    assert evaluator.env["total"] == 19


def test_zero_trip_body_is_not_evaluated_or_bound():
    evaluator = evaluate("for i in range(0):\n    unsupported()")
    assert "i" not in evaluator.env


def test_return_stops_loop_and_does_not_execute_else():
    with pytest.raises(_Returned) as raised:
        evaluate("for i in range(3):\n    return i\nelse:\n    unsupported()")
    assert raised.value.value == 0


def test_kernel_range_index_stays_a_runtime_int32_block():
    evaluator = evaluate("for i in range(3):\n    seen = i", program=(0, 0, 0),
                         env={"seen": _Block((), (0,), "int32")})
    assert evaluator.env["seen"] == _Block((), (2,), "int32")
    assert "i" not in evaluator.env


@pytest.mark.parametrize("source", [
    "total = 0\nfor i in range(2):\n    total += 1",
    "for i in range(2):\n    pass\nelse:\n    pass",
    "for i in range(2):\n    return i",
    "for i in range(2):\n    carried = 3",
])
def test_unmodeled_kernel_loop_carries_and_effects_remain_unknown(source):
    with pytest.raises(_Unknown):
        evaluate(source, program=(0, 0, 0), env={"carried": _Block((), (0,), "int32")})


def test_kernel_loop_temporaries_are_not_exported_as_constexpr():
    evaluator = evaluate("for i in range(2):\n    temporary = 3", program=(0, 0, 0))
    assert "temporary" not in evaluator.env


def test_kernel_loop_locals_do_not_acquire_undeclared_loop_carry():
    with pytest.raises(_Unknown, match="unresolved name temporary"):
        evaluate("""
for i in range(2):
    if i == 0:
        temporary = 3
    else:
        temporary = temporary + 1
""", program=(0, 0, 0))


@pytest.mark.parametrize("source", [
    "for i in range(n):\n    pass",
    "for i in range(1.0):\n    pass",
    "for i in range(True):\n    pass",
    "for i in range(0, 2, 0):\n    pass",
    "for i in range(stop=2):\n    pass",
    "for i in (1, 2):\n    pass",
    "for i, j in range(2):\n    pass",
    "for i in range(2):\n    break",
    "for i in range(2):\n    continue",
    "for i in range(2):\n    x[0] = 1",
    "for i in range(2):\n    x += 1",
])
def test_dynamic_bounds_and_unmodeled_loop_effects_remain_unknown(source):
    with pytest.raises(_Unknown):
        evaluate(source, env={"n": _Block((), None, "int32"), "x": _Tensor((2,), "float32")})


def test_even_resolved_runtime_integer_bounds_are_not_constexpr():
    with pytest.raises(_Unknown, match="constant range"):
        evaluate("for i in range(n):\n    pass", env={"n": _Block((), (2,), "int32")})


@pytest.mark.parametrize("source", [
    "for i in range(10001):\n    pass",
    "for i in range(100):\n    for j in range(100):\n        pass",
])
def test_loop_iteration_overhead_consumes_existing_expression_budget(source):
    with pytest.raises(_Unknown, match="budget"):
        evaluate(source)


def test_loop_and_prior_evaluator_work_share_budget():
    with pytest.raises(_Unknown, match="budget"):
        evaluate("for i in range(2):\n    pass", budget=[9997])


@pytest.mark.parametrize("bounds", [
    "2147483647, 2147483648", "2147483640, 2147483647, 8", "2147483647, -1, -2147483648",
])
def test_kernel_integer_induction_overflow_remains_unknown(bounds):
    with pytest.raises(_Unknown, match="induction overflow"):
        evaluate(f"for i in range({bounds}):\n    pass", program=(0, 0, 0))


def test_shadowed_range_is_not_treated_as_builtin():
    with pytest.raises(_Unknown, match="constant range"):
        evaluate("for i in range(2):\n    pass", globals_={"range": _Ref("candidate.range")})


def test_constant_language_cdiv_resolves_loop_bound():
    evaluator = evaluate("for i in range(tl.cdiv(33, 16)):\n    pass",
                         globals_={"tl": _Ref("triton.language")})
    assert evaluator.env["i"] == 2


@pytest.mark.parametrize("divisor", ["0", "-2"])
def test_nonpositive_cdiv_divisors_remain_unknown(divisor):
    with pytest.raises(_Unknown):
        evaluate(f"for i in range(tl.cdiv(33, {divisor})):\n    pass",
                 globals_={"tl": _Ref("triton.language")})


def test_language_cdiv_does_not_launder_runtime_integer_into_constexpr():
    with pytest.raises(_Unknown, match="compile-time"):
        evaluate("for i in range(tl.cdiv(n, 16)):\n    pass",
                 env={"n": _Block((), (33,), "int32")},
                 globals_={"tl": _Ref("triton.language")})


def test_shadowed_language_cdiv_is_not_treated_as_triton():
    with pytest.raises(_Unknown, match="outside static coverage"):
        evaluate("for i in range(tl.cdiv(33, 16)):\n    pass",
                 globals_={"tl": _Ref("candidate")})


SOURCE = '''
import torch
import triton
import triton.language as tl

@triton.jit
def kernel(X, Y, O, K: tl.constexpr, B: tl.constexpr):
    rows = tl.arange(0, B)
    columns = tl.arange(0, B)
    acc = tl.full((B, B), 0, tl.float32)
    for start in range(tl.cdiv(K, B)):
        contraction = start * B + tl.arange(0, B)
        left = tl.load(X + rows[:, None] * K + contraction[None, :])
        right = tl.load(Y + contraction[:, None] * B + columns[None, :])
        acc += tl.dot(left, right, input_precision="ieee")
    tl.store(O + rows[:, None] * B + columns[None, :], acc)

def wrapper(x, y):
    output = torch.empty((16, 16), dtype=x.dtype, device=x.device)
    kernel[(1,)](x, y, output, x.shape[1], B=16)
    return output

def reference(x, y):
    return x @ y
'''


def analyze(source=SOURCE):
    path = Path("/candidate/candidate.py")
    declaration = {"backend": "triton", "implementation": "candidate:wrapper",
                   "cpu_reference": "candidate:reference", "inputs": [
                       {"shape": [16, 32], "dtype": "float32", "layout": {
                           "stride": [32, 1], "storage_size": 512, "storage_offset": 0}},
                       {"shape": [32, 16], "dtype": "float32", "layout": {
                           "stride": [16, 1], "storage_size": 512, "storage_offset": 0}},
                   ], "gradient_inputs": [], "triton": {"kernels": ["candidate:kernel"]}}
    return analyze_triton({path: ast.parse(source)}, {
        "kind": "triton", "operators": {"operation": declaration},
        "callable_files": dict.fromkeys([
            "candidate:wrapper", "candidate:reference", "candidate:kernel"], str(path)),
    })


def test_two_tile_matmul_loop_resolves_with_bounded_accumulation():
    result = analyze()
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"
    assert result["memory_safety"] == "NOT_ESTABLISHED"
    assert result["gpu_execution"] is False


def test_later_loop_iteration_retains_proven_out_of_bounds_failure():
    result = analyze(SOURCE.replace("range(tl.cdiv(K, B))", "range(3)"))
    assert any(item.code == "TRITON005" and item.classification == Classification.CONFIRMED
               for item in result["diagnostics"])


def test_kernel_loop_index_does_not_become_arange_constexpr():
    source = SOURCE.replace("contraction = start * B + tl.arange(0, B)",
                            "contraction = tl.arange(0, start + 16)")
    result = analyze(source)
    assert any(item.code == "TRITON002" and item.classification == Classification.CONFIRMED
               for item in result["diagnostics"])


def test_kernel_loop_accumulator_shape_change_remains_unknown():
    source = SOURCE.replace('acc += tl.dot(left, right, input_precision="ieee")',
                            'acc = tl.full((B,), 0, tl.float32)')
    result = analyze(source)
    assert result["kernels"][0]["status"] == "UNKNOWN"
    assert any("type changes" in item.message for item in result["diagnostics"])


def test_atomic_collision_between_loop_iterations_remains_unknown():
    source = SOURCE.replace('acc += tl.dot(left, right, input_precision="ieee")',
                            'tl.atomic_add(O, 1.0)')
    result = analyze(source)
    assert result["kernels"][0]["status"] == "UNKNOWN"
    assert any("concurrency" in item.message for item in result["diagnostics"])
