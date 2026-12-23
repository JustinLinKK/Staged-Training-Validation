import copy

import pytest
import torch

from model_preflight.execution.submission_operators import (
    OperatorCoverageIncomplete,
    build_operators,
    finish_operator_checks,
)
from model_preflight.execution.triton_runtime import (
    TritonContractError,
    _copy_inputs,
    triton_operator_context,
)

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")
pytestmark = pytest.mark.skipif(triton.__version__ != "3.6.0", reason="guarded interpreter version")


def _double_kernel(X, Y, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets * STRIDE, offsets < N, other=0)
    tl.store(Y + offsets, values * 2, offsets < N)


def _grid_stride_kernel(X, Y, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    for i in tl.range(tl.program_id(0), N, step=tl.num_programs(0)):
        tl.store(Y + i, tl.load(X + i * STRIDE) * 2)


def _vector_range_kernel(X, Y, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    for i in tl.range(tl.arange(0, 1), N):
        tl.store(Y + i, tl.load(X + i * STRIDE) * 2)


def _double_device(values):
    return values * 2


def _device_helper_kernel(X, Y, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets * STRIDE, offsets < N, other=0)
    tl.store(Y + offsets, _double_device(values), offsets < N)


def _builtin_helper_kernel(X, Y, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets * STRIDE, offsets < N, other=0)
    tl.store(Y + offsets, values * tl.cdiv(4, 2), offsets < N)


def _unmasked_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + offsets)
    tl.store(Y + offsets, values, offsets < N)


def _mutating_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + offsets, offsets < N, other=0)
    tl.store(X + offsets, values + 1, offsets < N)
    tl.store(Y + offsets, values * 2, offsets < N)


def _atomic_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    tl.atomic_xchg(Y + offsets, 1.0, offsets < N)


def _dot_kernel(X, Y, OUTPUT, PRECISION: tl.constexpr):
    i = tl.arange(0, 16)
    offsets = i[:, None] * 16 + i[None, :]
    left = tl.load(X + offsets)
    right = tl.load(Y + offsets)
    result = tl.dot(left, right, input_precision=PRECISION)
    tl.store(OUTPUT + offsets, result)


@pytest.fixture(autouse=True)
def cpu_interpreter(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert not torch.cuda.is_initialized()
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA must not initialize"))
    yield
    assert not torch.cuda.is_initialized()


@pytest.fixture
def declaration():
    return {"implementation": "kernels:operation", "cpu_reference": "reference:operation",
            "backend": "triton", "inputs": [{"shape": [None], "dtype": "float32"}],
            "gradient_inputs": [], "metadata": {"output_like": 0},
            "triton": {"kernels": ["kernels:double"], "rtol": 1e-4, "atol": 1e-5}}


def setup_operator(declaration, kernel=None, reference=lambda value: value * 2,
                   differentiable=False, backward_multiplier=2):
    kernel = triton.jit(_double_kernel) if kernel is None else kernel

    def operation(value):
        output = torch.empty_like(value, memory_format=torch.contiguous_format)
        kernel[(triton.cdiv(value.numel(), 16),)](
            value, output, value.numel(), STRIDE=value.stride(0), BLOCK=16)
        return output

    if differentiable:
        class ActualBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return operation(value)

            @staticmethod
            def backward(ctx, gradient):
                result = operation(gradient)
                return result * (backward_multiplier / 2)

        implementation = ActualBackward.apply
    else:
        implementation = operation
    functions = {"operator:custom": implementation, "reference:custom": reference,
                 "kernel:kernels:double": kernel}
    evidence = {}
    operators = build_operators({"custom": declaration}, functions, evidence, mode="cpu_reference")
    return operators["custom"], functions, evidence


def test_grid_stride_range_accepts_only_integer_scalars_and_restores_interpreter(declaration):
    original = tl.range
    value = torch.arange(19, dtype=torch.float32)
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_grid_stride_kernel))
    with triton_operator_context({"custom": declaration}, functions, evidence):
        torch.testing.assert_close(operation(value), value * 2)
        finish_operator_checks({"custom": declaration}, evidence)
    assert tl.range is original
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_vector_range_kernel))
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="range"),
    ):
        operation(value)
    assert tl.range is original


def test_masked_tail_preserves_strided_input_storage_and_original_backward(declaration):
    declaration["gradient_inputs"] = [0]
    operation, functions, evidence = setup_operator(declaration, differentiable=True)
    base = torch.arange(25, dtype=torch.float32, requires_grad=True)
    value = base[3:23:2]
    before = base.detach().clone()
    with triton_operator_context({"custom": declaration}, functions, evidence):
        result = operation(value)
        result.sum().backward()
        finish_operator_checks({"custom": declaration}, evidence)
    torch.testing.assert_close(base.detach(), before)
    expected = torch.zeros_like(base)
    expected[3:23:2] = 2
    torch.testing.assert_close(base.grad, expected)
    receipt = evidence["operators"][0]
    assert receipt["gradient_comparisons"] == [0]
    assert receipt["inputs"][0]["storage_offset"] == 3
    assert receipt["inputs"][0]["stride"] == [2]
    assert len(receipt["kernel_launches"]) == 2
    assert all(item["completed"] for item in receipt["kernel_launches"])
    assert receipt["cuda_equivalence"] == "NOT_ESTABLISHED"


def test_storage_copy_preserves_aliases_and_offsets():
    base = torch.arange(20, dtype=torch.float32)
    copied = _copy_inputs((base[2::2], base[3:8]), connect=False)
    assert copied[0].untyped_storage().data_ptr() == copied[1].untyped_storage().data_ptr()
    assert copied[0].untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    assert copied[0].storage_offset() == 2 and copied[0].stride() == (2,)


def test_unmasked_out_of_bounds_is_rejected_before_native_read(declaration):
    kernel = triton.jit(_unmasked_kernel)
    operation, functions, evidence = setup_operator(declaration, kernel=kernel)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(TritonContractError, match="storage bounds"),
    ):
        operation(torch.ones(5))


def test_raw_interpreter_input_mutation_is_rejected_and_caller_is_protected(declaration):
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_mutating_kernel))
    value = torch.ones(5)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(TritonContractError, match="must not mutate"),
    ):
        operation(value)
    torch.testing.assert_close(value, torch.ones(5))


def test_numerical_mismatch_is_candidate_failure(declaration):
    operation, functions, evidence = setup_operator(declaration, reference=lambda value: value * 3)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(TritonContractError, match="output differs"),
    ):
        operation(torch.ones(5))


def test_actual_backward_mismatch_is_candidate_failure(declaration):
    declaration["gradient_inputs"] = [0]
    operation, functions, evidence = setup_operator(declaration, differentiable=True,
                                                   backward_multiplier=3)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(TritonContractError, match="gradient differs"),
    ):
        operation(torch.ones(5, requires_grad=True)).sum().backward()


@pytest.mark.parametrize("precision", [None, "ieee", "tf32", "tf32x3"])
@pytest.mark.parametrize("wrong", [False, True])
def test_bfloat16_dot_uses_real_triton_semantic_dispatch(precision, wrong):
    kernel = triton.jit(_dot_kernel)

    def implementation(left, right):
        output = torch.empty_like(left)
        kernel[(1,)](left, right, output, PRECISION=precision)
        return output + 1 if wrong else output

    def reference(left, right):
        return (left.float() @ right.float()).to(left.dtype)

    declaration = {"backend": "triton", "implementation": "candidate:implementation",
                   "cpu_reference": "candidate:reference", "inputs": [
                       {"shape": [16, 16], "dtype": "bfloat16"},
                       {"shape": [16, 16], "dtype": "bfloat16"}],
                   "gradient_inputs": [], "triton": {"kernels": ["candidate:dot"]}}
    functions = {"operator:op": implementation, "reference:op": reference,
                 "kernel:candidate:dot": kernel}
    evidence = {}
    operation = build_operators({"op": declaration}, functions, evidence,
                                mode="cpu_reference")["op"]
    left = ((torch.arange(256).reshape(16, 16) % 17 - 8) / 8).to(torch.bfloat16)
    right = left.flip(0).contiguous()
    with triton_operator_context({"op": declaration}, functions, evidence):
        if wrong:
            with pytest.raises(TritonContractError, match="differs from CPU reference"):
                operation(left, right)
        else:
            torch.testing.assert_close(operation(left, right), reference(left, right))
            finish_operator_checks({"op": declaration}, evidence)
            assert evidence["operators"][0]["output_comparison"] == "MATCH"


def test_missing_backward_is_coverage_and_no_grad_validation_does_not_claim_it(declaration):
    declaration["gradient_inputs"] = [0]
    operation, functions, evidence = setup_operator(declaration, differentiable=True)
    with triton_operator_context({"custom": declaration}, functions, evidence):
        operation(torch.ones(5, requires_grad=True))
        with torch.no_grad():
            operation(torch.ones(5))
        with pytest.raises(OperatorCoverageIncomplete, match="backward was not exercised"):
            finish_operator_checks({"custom": declaration}, evidence)


def test_unlaunched_declared_kernel_remains_incomplete(declaration):
    operation, functions, evidence = setup_operator(declaration)
    declaration["triton"]["kernels"].append("kernels:unused")
    functions["kernel:kernels:unused"] = triton.jit(_unmasked_kernel)
    with triton_operator_context({"custom": declaration}, functions, evidence):
        operation(torch.ones(5))
        with pytest.raises(OperatorCoverageIncomplete, match="functions were not executed"):
            finish_operator_checks({"custom": declaration}, evidence)


def test_declared_jit_device_helper_counts_only_completed_calls(declaration, monkeypatch):
    helper = triton.jit(_double_device)
    monkeypatch.setitem(_device_helper_kernel.__globals__, "_double_device", helper)
    declaration["gradient_inputs"] = [0]
    declaration["triton"]["kernels"].append("kernels:helper")
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_device_helper_kernel), differentiable=True)
    functions["kernel:kernels:helper"] = helper
    value = torch.arange(5, dtype=torch.float32, requires_grad=True)
    with triton_operator_context({"custom": declaration}, functions, evidence):
        result = operation(value)
        result.sum().backward()
        finish_operator_checks({"custom": declaration}, evidence)
    torch.testing.assert_close(result, value * 2)
    torch.testing.assert_close(value.grad, torch.full_like(value, 2))
    receipt = evidence["operators"][0]
    assert receipt["gradient_comparisons"] == [0]
    assert [item["kernel"] for item in receipt["kernel_launches"]] == [
        "kernels:double", "kernels:double"]
    assert receipt["device_function_calls"] == [
        {"kernel": "kernels:helper", "completed": True, "phase": phase}
        for phase in ("forward", "backward")]
    for call in receipt["device_function_calls"]:
        call["completed"] = False
    with pytest.raises(OperatorCoverageIncomplete, match="kernels:helper"):
        finish_operator_checks({"custom": declaration}, evidence)


@pytest.fixture
def builtin_helper(monkeypatch):
    from model_preflight.execution import triton_runtime

    # The test module may import Triton before the per-test interpreter setting.
    helper = triton.jit(tl.standard.cdiv.fn)
    monkeypatch.setattr(tl.standard, "cdiv", helper)
    monkeypatch.setattr(tl, "cdiv", helper)
    monkeypatch.setattr(triton_runtime, "_BUILTIN_HELPERS", None)
    triton_runtime._prepare_builtin_helpers()
    return helper


def test_builtin_helpers_record_actual_calls_separately(declaration, builtin_helper):
    declaration["gradient_inputs"] = [0]
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_builtin_helper_kernel), differentiable=True)
    value = torch.arange(5, dtype=torch.float32, requires_grad=True)
    with triton_operator_context({"custom": declaration}, functions, evidence):
        operation(value).sum().backward()
        finish_operator_checks({"custom": declaration}, evidence)
    torch.testing.assert_close(value.grad, torch.full_like(value, 2))
    receipt = evidence["operators"][0]
    calls = receipt["builtin_helper_calls"]
    assert [call["helper"] for call in calls] == ["triton.language.standard:cdiv"] * 2
    assert [call["phase"] for call in calls] == ["forward", "backward"]
    assert all(call["completed"] and call["enclosing_kernel"] == "kernels:double"
               and call["version"] == "3.6.0" for call in calls)
    assert "device_function_calls" not in receipt
    declaration["triton"]["kernels"].append("kernels:unobserved")
    with pytest.raises(OperatorCoverageIncomplete, match="kernels:unobserved"):
        finish_operator_checks({"custom": declaration}, evidence)


@pytest.mark.parametrize("forged", [False, True])
def test_undeclared_candidate_helpers_cannot_impersonate_builtins(
    declaration, builtin_helper, monkeypatch, forged,
):
    helper = triton.jit(_double_device)
    if forged:
        monkeypatch.setattr(helper.fn, "__module__", "triton.language.standard")
        monkeypatch.setattr(helper.fn, "__code__", helper.fn.__code__.replace(
            co_filename=builtin_helper.fn.__code__.co_filename))
    monkeypatch.setitem(_device_helper_kernel.__globals__, "_double_device", helper)
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_device_helper_kernel))
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="undeclared Triton kernel"),
    ):
        operation(torch.ones(5))
    assert "builtin_helper_calls" not in evidence["operators"][0]


@pytest.mark.parametrize("mutation", ["function", "code"])
def test_captured_builtin_mutation_is_rejected(
    declaration, builtin_helper, monkeypatch, mutation,
):
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_builtin_helper_kernel))
    if mutation == "function":
        monkeypatch.setattr(builtin_helper, "fn", _double_device)
    else:
        monkeypatch.setattr(builtin_helper.fn, "__code__", builtin_helper.fn.__code__.replace(
            co_name="changed"))
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="builtin helper changed"),
    ):
        operation(torch.ones(5))


@pytest.mark.parametrize("reference", [False, True])
def test_builtin_calls_require_active_candidate_kernel(declaration, builtin_helper, reference):
    operation, functions, evidence = setup_operator(declaration)
    if reference:
        functions["reference:custom"] = lambda value: value * builtin_helper(4, 2)
        operation = build_operators({"custom": declaration}, functions, evidence,
                                    mode="cpu_reference")["custom"]
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="active declared kernel"),
    ):
        if reference:
            operation(torch.ones(5))
        else:
            builtin_helper(4, 2)


def test_failed_builtin_call_stays_incomplete_and_instrumentation_is_restored(
    declaration, builtin_helper, monkeypatch,
):
    from triton.runtime.interpreter import InterpretedFunction

    original = InterpretedFunction.__call__

    def fail(function, *args, **kwargs):
        if function is builtin_helper:
            raise NotImplementedError("builtin test failure")
        return original(function, *args, **kwargs)

    monkeypatch.setattr(InterpretedFunction, "__call__", fail)
    operation, functions, evidence = setup_operator(
        declaration, kernel=triton.jit(_builtin_helper_kernel))
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="builtin test failure"),
    ):
        operation(torch.ones(5))
    assert evidence["operators"][0]["builtin_helper_calls"][0]["completed"] is False
    assert InterpretedFunction.__call__ is fail


def test_atomics_fail_as_coverage_before_native_operation(declaration):
    operation, functions, evidence = setup_operator(declaration, kernel=triton.jit(_atomic_kernel))
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="atomics"),
    ):
        operation(torch.ones(5))


def test_interpreter_patches_are_restored_after_failure(declaration):
    from triton.runtime.interpreter import InterpreterBuilder

    original = InterpreterBuilder.create_masked_load
    operation, functions, evidence = setup_operator(declaration, reference=lambda value: value * 3)
    with (
        pytest.raises(TritonContractError),
        triton_operator_context({"custom": declaration}, functions, evidence),
    ):
        assert InterpreterBuilder.create_masked_load is not original
        operation(torch.ones(5))
    assert InterpreterBuilder.create_masked_load is original


def test_operator_cannot_run_outside_worker_context(declaration):
    operation, _, _ = setup_operator(declaration)
    with pytest.raises(OperatorCoverageIncomplete, match="guarded worker context"):
        operation(torch.ones(5))


def test_autotune_requires_unique_pinned_real_config_and_never_benchmarks(declaration, monkeypatch):
    from triton.runtime.autotuner import Autotuner

    kernel = triton.autotune(configs=[triton.Config({}, num_warps=4),
                                     triton.Config({}, num_warps=8)], key=["N"])(
                                         triton.jit(_double_kernel))
    monkeypatch.setattr(Autotuner, "_bench", lambda *a, **kw: pytest.fail("must not benchmark"))
    operation, functions, evidence = setup_operator(declaration, kernel=kernel)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="pinned config"),
    ):
        operation(torch.ones(5))
    declaration["triton"]["configurations"] = {"kernels:double": {"num_warps": 8}}
    with triton_operator_context({"custom": declaration}, functions, evidence):
        operation(torch.ones(5))
    launch = evidence["operators"][-1]["kernel_launches"][0]
    assert launch["configuration"]["num_warps"] == 8
    assert len(kernel.configs) == 2
    invalid = copy.deepcopy(declaration)
    invalid["triton"]["configurations"]["kernels:double"]["num_warps"] = 16
    with (
        triton_operator_context({"custom": invalid}, functions, {}),
        pytest.raises(OperatorCoverageIncomplete, match="select one declared config"),
    ):
        operation(torch.ones(5))


def test_mixed_pytorch_model_retains_surrounding_nonlinear_autograd(declaration):
    declaration["gradient_inputs"] = [0]
    operation, functions, evidence = setup_operator(declaration, differentiable=True)

    class MixedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.4))

        def forward(self, value):
            transformed = value.square() * self.scale + 0.1
            return operation(transformed).sin().square().sum()

    model = MixedModel()
    value = torch.linspace(-1, 1, 13)
    expected_scale = model.scale.detach().clone().requires_grad_()
    expected_loss = ((value.square() * expected_scale + 0.1) * 2).sin().square().sum()
    expected_loss.backward()
    with triton_operator_context({"custom": declaration}, functions, evidence):
        loss = model(value)
        loss.backward()
        finish_operator_checks({"custom": declaration}, evidence)
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(model.scale.grad, expected_scale.grad)
    assert evidence["operators"][0]["gradient_comparisons"] == [0]
    assert evidence["operators"][0]["kernel_launches"][1]["phase"] == "backward"


def test_heuristic_is_preserved_and_checked_against_pinned_configuration(declaration):
    kernel = triton.heuristics({"BLOCK": lambda args: triton.next_power_of_2(args["N"])})(
        triton.jit(_double_kernel))
    declaration["triton"]["configurations"] = {"kernels:double": {"BLOCK": 8}}
    operation, functions, evidence = setup_operator(declaration, kernel=kernel)
    with triton_operator_context({"custom": declaration}, functions, evidence):
        operation(torch.ones(5))
    assert evidence["operators"][0]["kernel_launches"][0]["configuration"]["BLOCK"] == 8
    declaration["triton"]["configurations"]["kernels:double"]["BLOCK"] = 16
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(TritonContractError, match="configuration differs"),
    ):
        operation(torch.ones(5))


def test_no_grad_only_calls_cannot_fulfill_declared_backward(declaration):
    declaration["gradient_inputs"] = [0]
    operation, functions, evidence = setup_operator(declaration, differentiable=True)
    with triton_operator_context({"custom": declaration}, functions, evidence), torch.no_grad():
        operation(torch.ones(5))
        with pytest.raises(OperatorCoverageIncomplete, match="backward was not exercised"):
            finish_operator_checks({"custom": declaration}, evidence)


def test_bfloat16_supported_arithmetic_preserves_dtype(declaration):
    declaration["inputs"][0]["dtype"] = "bfloat16"
    operation, functions, evidence = setup_operator(declaration)
    with triton_operator_context({"custom": declaration}, functions, evidence):
        result = operation(torch.ones(5, dtype=torch.bfloat16))
        finish_operator_checks({"custom": declaration}, evidence)
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result, torch.full((5,), 2.0, dtype=torch.bfloat16))


def test_input_copy_keeps_unrelated_empty_storage_distinct():
    first, second = torch.empty(0), torch.empty(0)
    copied = _copy_inputs((first, second, first[:]), connect=False)
    assert copied[0].untyped_storage()._cdata != copied[1].untyped_storage()._cdata
    assert copied[0].untyped_storage()._cdata == copied[2].untyped_storage()._cdata


def test_zero_grid_does_not_claim_kernel_execution(declaration):
    operation, functions, evidence = setup_operator(declaration)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="no kernel programs"),
    ):
        operation(torch.ones(0))


def test_unknown_pinned_option_is_not_silently_ignored(declaration):
    declaration["triton"]["configurations"] = {"kernels:double": {"typo": 8}}
    operation, functions, evidence = setup_operator(declaration)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(OperatorCoverageIncomplete, match="unsupported Triton launch option"),
    ):
        operation(torch.ones(5))


def test_byte_guard_checks_store_alignment_and_ignores_masked_lanes():
    import numpy as np
    from triton.runtime.interpreter import TensorHandle

    from model_preflight.execution.triton_runtime import _InterpreterSession

    session = object.__new__(_InterpreterSession)
    session.bounds = [(1024, 1040)]
    session.input_bounds = {}
    session.receipt = None
    pointers = TensorHandle(np.array([1024, 1036, 99999], dtype=np.uint64),
                            tl.pointer_type(tl.float32))
    mask = TensorHandle(np.array([True, True, False]), tl.int1)
    session.memory_access(pointers, mask, store=True)
    mask.data[-1] = True
    with pytest.raises(TritonContractError, match="store.*storage bounds"):
        session.memory_access(pointers, mask, store=True)
    pointers.data[-1] = 1025
    with pytest.raises(TritonContractError, match="misaligned"):
        session.memory_access(pointers, mask, store=False)


def test_reference_noop_mutation_is_rejected_by_version_counter(declaration):
    def mutate(value):
        value.add_(0)
        return value * 2

    operation, functions, evidence = setup_operator(declaration, reference=mutate)
    with (
        triton_operator_context({"custom": declaration}, functions, evidence),
        pytest.raises(TritonContractError, match="CPU references must not mutate"),
    ):
        operation(torch.ones(5))


def test_standalone_outputs_must_be_the_checked_operator_results(declaration):
    from model_preflight.execution.triton_runtime import validate_triton_entrypoint_outputs

    operation, functions, evidence = setup_operator(declaration)
    with triton_operator_context({"custom": declaration}, functions, evidence):
        result = operation(torch.ones(5))
        validate_triton_entrypoint_outputs({"custom": result})
        with pytest.raises(TritonContractError, match="not returned by its declared operator"):
            validate_triton_entrypoint_outputs({"custom": result.clone()})
        result.add_(1)
        with pytest.raises(TritonContractError, match="entrypoint output differs"):
            validate_triton_entrypoint_outputs({"custom": result})
