import pytest
import torch

from model_preflight.execution.submission_operators import (
    OperatorCoverageIncomplete,
    build_operators,
    finish_operator_checks,
)
from model_preflight.execution.triton_runtime import TritonContractError, triton_operator_context

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")
pytestmark = pytest.mark.skipif(triton.__version__ != "3.6.0", reason="guarded interpreter version")


def _add_kernel(X, Y, N, REPEAT: tl.constexpr, OOB: tl.constexpr,
                MUTATE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + i, i < N, other=0)
    target = Y + i
    if REPEAT:
        target = Y + i % BLOCK
    if OOB:
        target = Y + i + N
    if MUTATE:
        target = X + i
    tl.atomic_add(target, value * 2, i < N)


def _run(monkeypatch, *, repeat=False, oob=False, mutate=False, wrong=False,
         dtype=torch.float32):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialized"))
    kernel = triton.jit(_add_kernel)

    def implementation(value):
        output = torch.zeros_like(value)
        kernel[(2,)](value, output, value.numel(), REPEAT=repeat, OOB=oob,
                     MUTATE=mutate, BLOCK=8)
        return output + 1 if wrong else output

    declaration = {"backend": "triton", "implementation": "candidate:implementation",
                   "cpu_reference": "candidate:reference", "inputs": [
                       {"shape": [13], "dtype": str(dtype).removeprefix("torch.")}],
                   "gradient_inputs": [], "triton": {"kernels": ["candidate:kernel"]}}
    functions = {"operator:op": implementation, "reference:op": lambda x: x * 2,
                 "kernel:candidate:kernel": kernel}
    evidence = {}
    operation = build_operators({"op": declaration}, functions, evidence,
                                mode="cpu_reference")["op"]
    value = torch.arange(13, dtype=dtype)
    with triton_operator_context({"op": declaration}, functions, evidence):
        result = operation(value)
        finish_operator_checks({"op": declaration}, evidence)
    torch.testing.assert_close(result, value * 2)
    assert not torch.cuda.is_initialized()
    return evidence


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_disjoint_atomic_add_has_output_and_bounds_evidence(monkeypatch, dtype):
    evidence = _run(monkeypatch, dtype=dtype)
    receipt = evidence["operators"][0]
    assert receipt["output_comparison"] == "MATCH"
    assert sum(item["active_addresses"] for item in receipt["atomic_operations"]) == 13
    assert all(item["gpu_concurrency"] == "NOT_VALIDATED"
               for item in receipt["atomic_operations"])


def test_repeated_atomic_targets_remain_inconclusive(monkeypatch):
    with pytest.raises(OperatorCoverageIncomplete, match="repeated output addresses"):
        _run(monkeypatch, repeat=True)


def _pair_sum(X, Y, B: tl.constexpr):
    pid = tl.program_id(0)
    partial = tl.load(X + pid * B)
    tl.atomic_add(Y + pid // 2, partial)


def _masked_pair(X, Y, B: tl.constexpr):
    pid = tl.program_id(0)
    tl.atomic_add(Y + pid // 2, tl.load(X + pid * B), mask=pid < B, sem="release")


def _grid_masked_pair(X, Y, B: tl.constexpr):
    pid = tl.program_id(0)
    tl.atomic_add(Y + pid // 2, tl.load(X + pid * B), mask=pid < tl.num_programs(axis=0))


def _offset_first_pair(X, Y, B: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // 2
    tl.atomic_add(row + Y, tl.load(X + pid * B))


def _incomplete_pair(X, Y, B: tl.constexpr):
    pid = tl.program_id(0)
    tl.atomic_add(Y + pid // 2, tl.load(X + pid * B), pid < 2)


def _capture_old(X, Y, B: tl.constexpr):
    pid = tl.program_id(0)
    old = tl.atomic_add(Y + pid // 2, tl.load(X + pid))
    tl.store(Y + 2 + pid, old)


def _three_writers(X, Y, B: tl.constexpr):
    pid = tl.program_id(0)
    tl.atomic_add(Y + pid // 3, tl.load(X + pid), sem="relaxed", scope="gpu")


def _sum_launch(monkeypatch, *, kernel_fn=_pair_sum, programs=4, initial=0, wrong=False,
                alias=False, sensitive=False):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialized"))
    kernel = triton.jit(kernel_fn)

    def implementation(x):
        y = torch.zeros(6 if kernel_fn is _capture_old else 2, dtype=x.dtype)
        if initial is None:
            y = torch.empty_like(y).zero_()
        elif initial:
            y.fill_(initial)
        kernel[(programs,)](y if alias else x, y, B=0 if alias else 4)
        return y + 1 if wrong else y

    declaration = {"backend": "triton", "implementation": "candidate:implementation",
                   "cpu_reference": "candidate:reference", "inputs": [
                       {"shape": [16], "dtype": "float32"}],
                   "gradient_inputs": [], "triton": {"kernels": ["candidate:kernel"]}}

    def reference(x):
        if kernel_fn is _three_writers:
            return x[:6].view(2, 3).sum(1)
        return x[::4].view(2, 2).sum(1)

    functions = {"operator:op": implementation, "reference:op": reference,
                 "kernel:candidate:kernel": kernel}
    evidence = {}
    operation = build_operators({"op": declaration}, functions, evidence,
                                mode="cpu_reference")["op"]
    with triton_operator_context({"op": declaration}, functions, evidence):
        values = torch.arange(16, dtype=torch.float32) - 6
        if sensitive:
            values[:3] = torch.tensor([2.0**26, -(2.0**26), 1.0])
        operation(values)
        finish_operator_checks({"op": declaration}, evidence)
    return evidence["operators"][0]


@pytest.mark.parametrize("kernel", [_pair_sum, _masked_pair, _grid_masked_pair, _offset_first_pair])
def test_paired_scalar_updates_require_both_orders_and_reference(monkeypatch, kernel):
    receipt = _sum_launch(monkeypatch, kernel_fn=kernel)
    assert receipt["output_comparison"] == "MATCH"
    assert receipt["kernel_launches"][0]["paired_atomic_add"] == {
        "addresses": 2, "updates_per_address": 2, "initial_value": 0,
        "cpu_orders": "BOTH_BITWISE_MATCH", "gpu_concurrency": "NOT_VALIDATED"}
    with pytest.raises(TritonContractError, match="differs from CPU reference"):
        _sum_launch(monkeypatch, kernel_fn=kernel, wrong=True)


def test_three_writers_require_all_six_orders_to_match(monkeypatch):
    receipt = _sum_launch(monkeypatch, kernel_fn=_three_writers, programs=6)
    proof = receipt["kernel_launches"][0]["bounded_atomic_add"]
    assert proof["cpu_orders"] == "ALL_SIX_BITWISE_MATCH"
    assert proof["gpu_concurrency"] == "NOT_VALIDATED"
    with pytest.raises(OperatorCoverageIncomplete, match="order is not proven"):
        _sum_launch(monkeypatch, kernel_fn=_three_writers, programs=6, sensitive=True)


@pytest.mark.parametrize("options", [
    {"initial": 1}, {"initial": None}, {"programs": 3}, {"kernel_fn": _capture_old},
    {"kernel_fn": _three_writers}, {"kernel_fn": _incomplete_pair}, {"alias": True},
])
def test_unproven_atomic_sums_remain_inconclusive(monkeypatch, options):
    with pytest.raises(OperatorCoverageIncomplete, match="atomic_add"):
        _sum_launch(monkeypatch, **options)


@pytest.mark.parametrize("option, message", [("oob", "storage bounds"),
                                             ("mutate", "mutate their inputs"),
                                             ("wrong", "differs from CPU reference")])
def test_atomic_candidate_bugs_are_rejected(monkeypatch, option, message):
    with pytest.raises(TritonContractError, match=message):
        _run(monkeypatch, **{option: True})
