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


@pytest.mark.parametrize("option, message", [("oob", "storage bounds"),
                                             ("mutate", "mutate their inputs"),
                                             ("wrong", "differs from CPU reference")])
def test_atomic_candidate_bugs_are_rejected(monkeypatch, option, message):
    with pytest.raises(TritonContractError, match=message):
        _run(monkeypatch, **{option: True})
