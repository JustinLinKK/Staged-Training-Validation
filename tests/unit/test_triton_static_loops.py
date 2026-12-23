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


def evaluate(source, *, env=None, globals_=None, program=None, grid=None, budget=None):
    evaluator = _Evaluator(globals_ or {}, program=program, budget=budget)
    evaluator.grid = grid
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


@pytest.mark.parametrize("iterator", ["range(3)", "tl.range(3)", "tl.range(0, 3, step=1)"])
def test_kernel_range_index_stays_a_runtime_int32_block(iterator):
    evaluator = evaluate(f"for i in {iterator}:\n    seen = i", program=(0, 0, 0),
                         globals_={"tl": _Ref("triton.language")},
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


@pytest.mark.parametrize("bounds,last", [
    ("tl.program_id(2), 6, tl.num_programs(2)", 4),
    ("arg1=tl.program_id(axis=2), arg2=6, step=tl.num_programs(axis=2)", 4),
    ("tl.num_programs(2)", 2), ("0, 5, tl.program_id(2)", 4),
    ("5, tl.program_id(2), -2", 3), ("tl.num_programs(2), tl.program_id(2)", 0),
])
def test_grid_intrinsic_loop_bounds_preserve_runtime_induction(bounds, last):
    evaluator = evaluate(f"for i in tl.range({bounds}):\n    seen = i",
                         program=(0, 0, 1), grid=(1, 1, 3),
                         env={"seen": _Block((), (0,), "int32")},
                         globals_={"tl": _Ref("triton.language")})
    assert evaluator.env["seen"] == _Block((), (last,), "int32")
    assert "i" not in evaluator.env


@pytest.mark.parametrize("iterator", [
    "tl.range(runtime, 3)", "tl.range(0, 3, runtime)",
    "tl.range(tl.program_id(2) + 1, 3)", "tl.range(0, 3, -tl.num_programs(2))",
    "tl.range(0, 3, tl.program_id(2))", "tl.static_range(tl.program_id(2), 3)",
    "tl.static_range(0, 3, tl.num_programs(2))",
    "range(tl.program_id(2), 3)", "range(0, 3, tl.num_programs(2))",
])
def test_opaque_runtime_and_static_grid_bounds_remain_unknown(iterator):
    with pytest.raises(_Unknown):
        evaluate(f"for i in {iterator}:\n    pass", program=(0, 0, 0), grid=(1, 1, 1),
                 env={"runtime": _Block((), (1,), "int32")},
                 globals_={"tl": _Ref("triton.language")})


def test_unresolved_grid_loop_bound_remains_unknown():
    with pytest.raises(_Unknown):
        evaluate("for i in tl.range(tl.num_programs(2)):\n    pass", program=(0, 0, 0),
                 globals_={"tl": _Ref("triton.language")})


@pytest.mark.parametrize("bound,message", [
    ("tl.program_id(2), 2147483647, tl.num_programs(2)", "induction overflow"),
    ("tl.program_id(2), 10001", "budget"),
])
def test_grid_loop_bounds_preserve_overflow_and_expression_budget(bound, message):
    with pytest.raises(_Unknown, match=message):
        evaluate(f"for i in tl.range({bound}):\n    pass", program=(0, 0, 1),
                 grid=(1, 1, 2147483647), globals_={"tl": _Ref("triton.language")})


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


@pytest.mark.parametrize("arguments", ["33, 16", "33, div=16", "x=33, div=16", "div=16, x=33"])
def test_constant_language_cdiv_resolves_loop_bound(arguments):
    evaluator = evaluate(f"for i in range(tl.cdiv({arguments})):\n    pass",
                         globals_={"tl": _Ref("triton.language")})
    assert evaluator.env["i"] == 2


@pytest.mark.parametrize("divisor", ["0", "-2"])
@pytest.mark.parametrize("arguments", ["33, {divisor}", "33, div={divisor}", "x=33, div={divisor}"])
def test_nonpositive_cdiv_divisors_remain_unknown(divisor, arguments):
    with pytest.raises(_Unknown):
        evaluate(f"for i in range(tl.cdiv({arguments.format(divisor=divisor)})):\n    pass",
                 globals_={"tl": _Ref("triton.language")})


@pytest.mark.parametrize("arguments", ["n, 16", "n, div=16", "x=n, div=16", "x=33, div=n"])
@pytest.mark.parametrize("values", [(33,), None])
def test_language_cdiv_does_not_launder_runtime_integer_into_constexpr(arguments, values):
    with pytest.raises(_Unknown, match="compile-time"):
        evaluate(f"for i in range(tl.cdiv({arguments})):\n    pass",
                 env={"n": _Block((), values, "int32")},
                 globals_={"tl": _Ref("triton.language")})


@pytest.mark.parametrize("arguments", [
    "", "33", "x=33", "div=16", "33, 16, 1", "33, 16, div=16", "33, x=33, div=16",
    "x=33, x=34, div=16", "x=33, div=16, div=16", "x=33, divisor=16", "x=33, div=16, extra=1",
    "x=33, **options", "x=missing, div=16", "x=33.0, div=16", "x=33, div=16.0",
    "x=True, div=16", "x=33, div=True",
])
def test_language_cdiv_invalid_or_unresolved_arguments_remain_unknown(arguments):
    with pytest.raises(_Unknown):
        evaluate(f"for i in range(tl.cdiv({arguments})):\n    pass",
                 globals_={"tl": _Ref("triton.language")})


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize("arguments", ["33, 16", "33, div=16", "x=33, div=16"])
def test_shadowed_language_cdiv_is_not_treated_as_triton(scope, arguments):
    options = {"env" if scope == "local" else "globals_": {"tl": _Ref("candidate")}}
    with pytest.raises(_Unknown, match="outside static coverage"):
        evaluate(f"for i in range(tl.cdiv({arguments})):\n    pass", **options)


@pytest.mark.parametrize("bounds,expected,last", [
    ("0", 0, -1), ("4", 6, 3), ("2, 5", 9, 4), ("5, -1, -2", 9, 1),
    ("2147483647, 2147483649", 4294967295, 2147483648),
])
def test_static_range_unrolls_constexpr_scalars_in_the_kernel_scope(bounds, expected, last):
    evaluator = evaluate(f"total = 0\ni = -1\nfor i in tl.static_range({bounds}):\n    total += i",
                         program=(0, 0, 0), globals_={"tl": _Ref("triton.language")})
    assert evaluator.env["total"] == expected
    assert evaluator.env["i"] == last


def test_static_range_indices_support_nested_constexpr_bounds_and_block_shapes():
    evaluator = evaluate("""
total = 0
for i in tl.static_range(2):
    for j in tl.static_range(i + 1):
        total += j
    block = tl.arange(0, 16 * (i + 1))
""", program=(0, 0, 0), globals_={"tl": _Ref("triton.language")})
    assert evaluator.env["total"] == 1
    assert evaluator.env["block"].shape == (32,)
    assert evaluator.env["i"] == evaluator.env["j"] == 1


def test_static_range_empty_body_does_not_create_a_binding():
    evaluator = evaluate("for i in tl.static_range(0):\n    unsupported()",
                         program=(0, 0, 0), globals_={"tl": _Ref("triton.language")})
    assert "i" not in evaluator.env


@pytest.mark.parametrize("source", [
    "for i in tl.static_range(n):\n    pass",
    "for i in tl.static_range(known):\n    pass",
    "for i in tl.static_range(1.0):\n    pass",
    "for i in tl.static_range(True):\n    pass",
    "for i in tl.static_range(0, 2, 0):\n    pass",
    "for i in tl.static_range(2, step=0):\n    pass",
    "for i in tl.static_range():\n    pass",
    "for i in tl.static_range(1, 2, 3, 4):\n    pass",
    "for i, j in tl.static_range(2):\n    pass",
    "for i in tl.static_range(2):\n    break",
    "for i in tl.static_range(2):\n    continue",
    "for i in tl.static_range(2):\n    return i",
    "for i in tl.static_range(2):\n    pass\nelse:\n    pass",
])
def test_static_range_invalid_or_unresolved_constructs_remain_unknown(source):
    with pytest.raises(_Unknown):
        evaluate(source, program=(0, 0, 0),
                 env={"n": _Block((), None, "int32"), "known": _Block((), (2,), "int32")},
                 globals_={"tl": _Ref("triton.language")})


@pytest.mark.parametrize("source,budget", [
    ("for i in tl.static_range(10001):\n    pass", [0]),
    ("for i in tl.static_range(100):\n    for j in tl.static_range(100):\n        pass", [0]),
    ("for i in tl.static_range(2):\n    pass", [9996]),
])
def test_static_range_preserves_the_shared_iteration_budget(source, budget):
    with pytest.raises(_Unknown, match="budget"):
        evaluate(source, program=(0, 0, 0), budget=budget,
                 globals_={"tl": _Ref("triton.language")})


@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize("iterator", ["tl.range", "tl.static_range"])
def test_shadowed_static_range_is_not_treated_as_triton(scope, iterator):
    options = {"env" if scope == "local" else "globals_": {"tl": _Ref("candidate")}}
    with pytest.raises(_Unknown, match="constant range"):
        evaluate(f"for i in {iterator}(2):\n    pass", program=(0, 0, 0), **options)


@pytest.mark.parametrize("iterator", ["tl.range", "tl.static_range"])
def test_static_range_cannot_execute_in_a_host_wrapper(iterator):
    with pytest.raises(_Unknown, match="Triton kernel"):
        evaluate(f"for i in {iterator}(2):\n    pass",
                 globals_={"tl": _Ref("triton.language")})


@pytest.mark.parametrize("iterator", ["tl.range", "tl.static_range"])
@pytest.mark.parametrize("bounds", [
    "arg2=3", "2, arg1=3", "0, 3, 1, step=2", "3, step=0",
    "3, unsupported_hint=1", "3, **options", "runtime", "arg1=runtime", "arg1=missing",
])
def test_language_range_keywords_require_unique_resolved_bounds(iterator, bounds):
    with pytest.raises(_Unknown):
        evaluate(f"for i in {iterator}({bounds}):\n    pass", program=(0, 0, 0),
                 globals_={"tl": _Ref("triton.language")},
                 env={"runtime": _Block((), (3,), "int32")})


def test_static_range_keywords_retain_constexpr_and_negative_step_semantics():
    evaluator = evaluate("""
total = 0
for i in tl.static_range(arg1=5, arg2=-1, step=-2):
    total += i
""", program=(0, 0, 0), globals_={"tl": _Ref("triton.language")})
    assert evaluator.env["total"] == 9
    assert evaluator.env["i"] == 1


@pytest.mark.parametrize("hint", [
    "num_stages=-1", "num_stages=2147483648", "num_stages=True", "num_stages=2.0",
    "num_stages=runtime", "loop_unroll_factor=-1", "loop_unroll_factor=2147483648",
    "loop_unroll_factor=False", "loop_unroll_factor=runtime", "flatten=0", "flatten=runtime",
    "disallow_acc_multi_buffer=1", "disable_licm='yes'", "num_stages=None",
    "warp_specialize=False", "num_stages=2, num_stages=3",
    "num_stages=tl.program_id(0)",
])
def test_range_hints_fail_closed_for_invalid_or_unresolved_values(hint):
    with pytest.raises(_Unknown):
        evaluate(f"for i in tl.range(3, {hint}):\n    pass", program=(0, 0, 0),
                 globals_={"tl": _Ref("triton.language")},
                 env={"runtime": _Block((), (2,), "int32")})


@pytest.mark.parametrize("hint", ["num_stages=2", "loop_unroll_factor=2", "flatten=False",
                                  "disallow_acc_multi_buffer=True", "disable_licm=True"])
def test_static_range_rejects_runtime_loop_hints(hint):
    with pytest.raises(_Unknown):
        evaluate(f"for i in tl.static_range(3, {hint}):\n    pass", program=(0, 0, 0),
                 globals_={"tl": _Ref("triton.language")})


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


@pytest.mark.parametrize("iterator", [
    "range(tl.cdiv(K, B))", "tl.static_range(tl.cdiv(K, B))", "tl.range(tl.cdiv(K, B))",
    "tl.range(0, tl.cdiv(K, B), step=1)", "tl.static_range(0, tl.cdiv(K, B), step=1)",
    "tl.static_range(arg1=tl.cdiv(K, B))",
    "tl.range(tl.cdiv(x=K, div=B))", "tl.range(0, tl.cdiv(K, div=B), num_stages=2)",
    "tl.static_range(tl.cdiv(div=B, x=K))", "range(tl.cdiv(K, div=B))",
    "tl.range(tl.program_id(2), tl.cdiv(K, B))",
    "tl.range(0, tl.cdiv(K, B), tl.num_programs(2))",
    "tl.range(tl.program_id(2), tl.cdiv(K, B), step=tl.num_programs(2), num_stages=2)",
    "tl.range(tl.program_id(axis=2), tl.cdiv(K, div=B), step=tl.num_programs(axis=2))",
])
def test_two_tile_matmul_loop_resolves_with_bounded_accumulation(iterator):
    result = analyze(SOURCE.replace("range(tl.cdiv(K, B))", iterator))
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"
    assert result["memory_safety"] == "NOT_ESTABLISHED"
    assert result["gpu_execution"] is False


@pytest.mark.parametrize("hints", [
    "num_stages=2", "loop_unroll_factor=2", "flatten=False",
    "disallow_acc_multi_buffer=True, disable_licm=True",
    "num_stages=0, loop_unroll_factor=1, flatten=True",
])
def test_range_hints_preserve_matmul_shape_and_runtime_induction(hints):
    source = SOURCE.replace("range(tl.cdiv(K, B))", f"tl.range(tl.cdiv(K, B), {hints})")
    result = analyze(source)
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"
    result = analyze(source.replace("contraction = start * B + tl.arange(0, B)",
                                    "contraction = tl.arange(0, start + 16)"))
    assert any(item.code == "TRITON002" and item.classification == Classification.CONFIRMED
               for item in result["diagnostics"])


@pytest.mark.parametrize("iterator", ["range", "tl.range", "tl.static_range"])
@pytest.mark.parametrize("bound", ["3", "tl.cdiv(K + B, div=B)", "tl.cdiv(x=K + B, div=B)"])
def test_later_loop_iteration_retains_proven_out_of_bounds_failure(iterator, bound):
    result = analyze(SOURCE.replace("range(tl.cdiv(K, B))", f"{iterator}({bound})"))
    assert any(item.code == "TRITON005" and item.classification == Classification.CONFIRMED
               for item in result["diagnostics"])


def test_grid_intrinsic_loop_bound_retains_later_out_of_bounds_failure():
    source = SOURCE.replace("range(tl.cdiv(K, B))",
                            "tl.range(tl.program_id(2), 3, tl.num_programs(2))")
    result = analyze(source)
    assert any(item.code == "TRITON005" and item.classification == Classification.CONFIRMED
               for item in result["diagnostics"])


def test_imported_static_range_alias_retains_loop_support():
    source = SOURCE.replace("import triton.language as tl",
                            "import triton.language as tl\n"
                            "from triton.language import static_range")
    result = analyze(source.replace("range(tl.cdiv(K, B))", "static_range(tl.cdiv(K, B))"))
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"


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
