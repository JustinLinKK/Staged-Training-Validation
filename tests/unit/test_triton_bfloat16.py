import numpy as np
import pytest
import torch

from model_preflight.execution.submission_operators import OperatorCoverageIncomplete
from model_preflight.execution.triton_bfloat16 import (
    bfloat16_interpreter,
    decode_bfloat16,
    encode_bfloat16,
)

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")
runtime = pytest.importorskip("triton.runtime.interpreter")
ir = pytest.importorskip("triton._C.libtriton.ir")
pytestmark = pytest.mark.skipif(triton.__version__ != "3.6.0", reason="guarded interpreter version")


def test_all_finite_bfloat16_patterns_roundtrip_exactly():
    bits = np.arange(65536, dtype=np.uint16)
    finite = bits[(bits & 0x7f80) != 0x7f80]
    actual = decode_bfloat16(finite)
    expected = torch.from_numpy(finite).view(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(encode_bfloat16(actual), finite)


def test_round_to_nearest_even_matches_torch_on_ties_and_random_float_bits():
    rng = np.random.default_rng(1729)
    bits = rng.integers(0, 2**32, size=100000, dtype=np.uint32)
    edges = np.array([0, 0x80000000, 0x00008000, 0x00018000, 0x3f808000,
                      0x3f818000, 0xbf808000, 0xbf818000, 0x7f7fffff,
                      0x7f800000, 0xff800000], dtype=np.uint32)
    values = np.concatenate([bits, edges]).view(np.float32)
    finite_or_inf = values[~np.isnan(values)]
    expected = torch.from_numpy(finite_or_inf).to(torch.bfloat16).view(torch.uint16).numpy()
    np.testing.assert_array_equal(encode_bfloat16(finite_or_inf), expected)


def test_nan_never_turns_into_infinity():
    values = np.array([0x7f800001, 0x7fffffff, 0xff800001], dtype=np.uint32).view(np.float32)
    assert np.isnan(decode_bfloat16(encode_bfloat16(values))).all()


def test_truncation_preserves_signed_high_bits():
    bits = np.array([0x3f818001, 0xbf818001, 0x00008001], dtype=np.uint32)
    np.testing.assert_array_equal(encode_bfloat16(bits.view(np.float32), truncate=True),
                                  (bits >> 16).astype(np.uint16))


@pytest.mark.parametrize("operation", [np.add, np.subtract, np.multiply])
def test_bfloat16_arithmetic_rounds_each_result(operation):
    x = torch.tensor([1.0078125, -1.5, 0.333984375], dtype=torch.bfloat16)
    y = torch.tensor([0.00390625, 0.3359375, 2.015625], dtype=torch.bfloat16)
    left = runtime.TensorHandle(x.view(torch.uint16).numpy(), tl.bfloat16)
    right = runtime.TensorHandle(y.view(torch.uint16).numpy(), tl.bfloat16)
    expected = {np.add: torch.add, np.subtract: torch.sub, np.multiply: torch.mul}[operation](x, y)
    with bfloat16_interpreter(runtime):
        result = runtime.InterpreterBuilder().binary_op(left, right, operation)
    assert result.dtype == tl.bfloat16
    np.testing.assert_array_equal(result.data, expected.view(torch.uint16).numpy())


def test_cast_rounding_and_patch_cleanup():
    original = runtime.InterpreterBuilder.cast_impl
    values = np.array([1.00390625, 1.01171875], dtype=np.float32)
    source = runtime.TensorHandle(values, tl.float32)
    with bfloat16_interpreter(runtime):
        builder = runtime.InterpreterBuilder()
        rounded = builder.cast_impl(source, tl.bfloat16)
        truncated = builder.create_fp_to_fp(source, tl.bfloat16, ir.ROUNDING_MODE.RTZ)
        decoded = builder.cast_impl(rounded, tl.float32)
    assert runtime.InterpreterBuilder.cast_impl is original
    np.testing.assert_array_equal(rounded.data, encode_bfloat16(values))
    np.testing.assert_array_equal(truncated.data, encode_bfloat16(values, truncate=True))
    np.testing.assert_array_equal(decoded.data, decode_bfloat16(rounded.data))


def test_small_integer_casts_preserve_bfloat16_rounding():
    values = np.array([0, 2, 257, -257, 2**24], dtype=np.int32)
    with bfloat16_interpreter(runtime):
        builder = runtime.InterpreterBuilder()
        result = builder.cast_impl(runtime.TensorHandle(values, tl.int32), tl.bfloat16)
        with pytest.raises(OperatorCoverageIncomplete, match="exact float32 range"):
            builder.cast_impl(runtime.TensorHandle(np.array([2**24 + 1]), tl.int64), tl.bfloat16)
    expected = torch.from_numpy(values).to(torch.bfloat16).view(torch.uint16).numpy()
    np.testing.assert_array_equal(result.data, expected)


def test_uncovered_bfloat16_ops_fail_closed():
    value = runtime.TensorHandle(encode_bfloat16([1.5]), tl.bfloat16)
    with bfloat16_interpreter(runtime):
        builder = runtime.InterpreterBuilder()
        with pytest.raises(OperatorCoverageIncomplete, match="precise FP32 accumulation"):
            builder.create_dot(value, value, value, "ieee", 0)
        with pytest.raises(OperatorCoverageIncomplete, match="explicit float32"):
            builder.cast_impl(value, tl.float16)
        with pytest.raises(OperatorCoverageIncomplete, match="limited to"):
            builder.binary_op(value, value, np.divide)
        tensor = tl.tensor(value, tl.bfloat16)
        with pytest.raises(OperatorCoverageIncomplete, match="reduction or scan"):
            runtime.ReduceOps(0, None, False).apply(tensor)


def test_python_scalar_conversions_do_not_use_bfloat16_storage_bits():
    tensor = tl.tensor(runtime.TensorHandle(encode_bfloat16([-0.0]), tl.bfloat16), tl.bfloat16)
    scope = runtime._LangPatchScope()
    try:
        with bfloat16_interpreter(runtime):
            runtime._patch_lang_tensor(tl.tensor, scope)
            with pytest.raises(OperatorCoverageIncomplete, match="negative-zero"):
                bool(tensor)
            positive_zero = tl.tensor(runtime.TensorHandle(
                encode_bfloat16([0.0]), tl.bfloat16), tl.bfloat16)
            assert not bool(positive_zero)
            with pytest.raises(OperatorCoverageIncomplete, match="index conversion"):
                tensor.__index__()
    finally:
        scope.restore()


def test_bfloat16_block_nan_padding_is_not_replaced_with_zero():
    pointer = runtime.TensorHandle(np.array([0], dtype=np.uint64), tl.pointer_type(tl.bfloat16))
    block = runtime.BlockPointerHandle(pointer, [], [], [], [], [])
    with (
        bfloat16_interpreter(runtime),
        pytest.raises(OperatorCoverageIncomplete, match="NaN padding"),
    ):
        runtime.InterpreterBuilder().create_tensor_pointer_load(
            block, (), ir.PADDING_OPTION.PAD_NAN, None, None, False)


@pytest.mark.parametrize("batch", [(), (2,)])
@pytest.mark.parametrize("precision", ["ieee", "tf32", "tf32x3", ir.INPUT_PRECISION.IEEE,
                                      ir.INPUT_PRECISION.TF32, ir.INPUT_PRECISION.TF32x3])
def test_bfloat16_dot_keeps_exact_inputs_and_fp32_accumulation(batch, precision):
    generator = torch.Generator().manual_seed(1729)
    left = torch.randn((*batch, 16, 32), generator=generator).to(torch.bfloat16)
    right = torch.randn((*batch, 32, 16), generator=generator).to(torch.bfloat16)
    accumulator = torch.full((*batch, 16, 16), 0.123456, dtype=torch.float32)
    expected = left.float() @ right.float() + accumulator
    with bfloat16_interpreter(runtime):
        result = runtime.InterpreterBuilder().create_dot(
            runtime.TensorHandle(left.view(torch.uint16).numpy(), tl.bfloat16),
            runtime.TensorHandle(right.view(torch.uint16).numpy(), tl.bfloat16),
            runtime.TensorHandle(accumulator.numpy(), tl.float32), precision, 0)
    assert result.dtype == tl.float32
    torch.testing.assert_close(torch.from_numpy(result.data), expected, rtol=1e-6, atol=1e-6)
    assert not torch.equal(expected, expected.to(torch.bfloat16).float())


@pytest.mark.parametrize("precision,imprecise", [("unsupported", 0), ("ieee", 1)])
def test_bfloat16_dot_does_not_ignore_declared_precision(precision, imprecise):
    operand = runtime.TensorHandle(encode_bfloat16(np.ones((16, 16))), tl.bfloat16)
    accumulator = runtime.TensorHandle(np.zeros((16, 16), dtype=np.float32), tl.float32)
    with (
        bfloat16_interpreter(runtime),
        pytest.raises(OperatorCoverageIncomplete, match="precise FP32 accumulation"),
    ):
        runtime.InterpreterBuilder().create_dot(operand, operand, accumulator, precision, imprecise)


def test_bfloat16_dot_rejects_work_above_its_bound():
    operand = runtime.TensorHandle(encode_bfloat16(np.ones((128, 128))), tl.bfloat16)
    accumulator = runtime.TensorHandle(np.zeros((128, 128), dtype=np.float32), tl.float32)
    with (
        bfloat16_interpreter(runtime),
        pytest.raises(OperatorCoverageIncomplete, match="work budget"),
    ):
        runtime.InterpreterBuilder().create_dot(operand, operand, accumulator, "ieee", 0)


def test_float16_dot_is_unchanged_by_bfloat16_adapter():
    operand = runtime.TensorHandle(np.full((16, 16), 0.25, dtype=np.float16), tl.float16)
    accumulator = runtime.TensorHandle(np.zeros((16, 16), dtype=np.float32), tl.float32)
    builder = runtime.InterpreterBuilder()
    expected = builder.create_dot(operand, operand, accumulator, "ieee", 0)
    with bfloat16_interpreter(runtime):
        actual = builder.create_dot(operand, operand, accumulator, "ieee", 0)
    np.testing.assert_array_equal(actual.data, expected.data)
