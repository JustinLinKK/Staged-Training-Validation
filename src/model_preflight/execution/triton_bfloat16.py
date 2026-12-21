"""Bounded BF16 storage and arithmetic for the pinned CPU interpreter.

BF16 values retain their 16-bit representation. Supported arithmetic rounds at
each BF16 result; it never replaces the submitted kernel with an FP32 kernel.
Native lowering, device subnormal handling and GPU numerics remain unverified.
"""

from __future__ import annotations

import inspect
from contextlib import ExitStack, contextmanager
from functools import wraps
from typing import Any
from unittest.mock import patch

from model_preflight.execution.submission_operators import OperatorCoverageIncomplete


def decode_bfloat16(bits: Any) -> Any:
    import numpy as np

    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def encode_bfloat16(values: Any, *, truncate: bool = False) -> Any:
    import numpy as np

    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    nan = ((bits & 0x7f800000) == 0x7f800000) & ((bits & 0x007fffff) != 0)
    rounded = bits if truncate else bits + np.uint32(0x7fff) + ((bits >> 16) & 1)
    result = (rounded >> 16).astype(np.uint16)
    # Never round a NaN payload to infinity. The checker rejects nonfinite output.
    return np.where(nan, np.uint16(0x7fc0), result).astype(np.uint16)


@contextmanager
def bfloat16_interpreter(runtime: Any) -> Any:
    """Patch only known BF16 operations and reject uncovered BF16 primitives."""
    import numpy as np
    import triton.language as tl  # type: ignore[import-untyped]
    from triton._C.libtriton import ir  # type: ignore[import-untyped]

    def contains(value: Any) -> bool:
        if isinstance(value, (tuple, list)):
            return any(contains(item) for item in value)
        if isinstance(value, dict):
            return any(contains(item) for item in value.values())
        if isinstance(value, tl.tensor):
            value = value.handle
        return isinstance(value, runtime.TensorHandle) and value.dtype.scalar == tl.bfloat16

    original_cast = runtime.InterpreterBuilder.cast_impl
    original_convert = runtime.InterpreterBuilder.create_fp_to_fp
    original_binary = runtime.InterpreterBuilder.binary_op
    original_tensor_patch = runtime._patch_lang_tensor
    original_block_load = runtime.InterpreterBuilder.create_tensor_pointer_load
    original_dot = runtime.InterpreterBuilder.create_dot

    def convert(builder: Any, source: Any, destination: Any, rounding: Any = None) -> Any:
        src, dst = source.dtype.scalar, destination.scalar
        if tl.bfloat16 not in {src, dst}:
            return original_convert(builder, source, destination, rounding)
        if src == dst:
            return source.clone()
        if dst == tl.bfloat16 and src.is_int():
            if (source.data > 2**24).any() or (source.data < -(2**24)).any():
                raise OperatorCoverageIncomplete("BF16 integer cast exceeds exact float32 range")
            return runtime.TensorHandle(encode_bfloat16(source.data), dst)
        if {src, dst} != {tl.bfloat16, tl.float32}:
            raise OperatorCoverageIncomplete("BF16 casts require explicit float32 conversion")
        if rounding not in {None, ir.ROUNDING_MODE.RTNE, ir.ROUNDING_MODE.RTZ}:
            raise OperatorCoverageIncomplete("BF16 rounding mode is outside CPU coverage")
        data = (decode_bfloat16(source.data) if src == tl.bfloat16 else
                encode_bfloat16(source.data, truncate=rounding == ir.ROUNDING_MODE.RTZ))
        return runtime.TensorHandle(data, dst)

    def cast(builder: Any, source: Any, destination: Any) -> Any:
        if tl.bfloat16 in {source.dtype.scalar, destination.scalar}:
            return convert(builder, source, destination)
        return original_cast(builder, source, destination)

    def binary(builder: Any, left: Any, right: Any, operation: Any) -> Any:
        if not contains((left, right)):
            return original_binary(builder, left, right, operation)
        if (left.dtype.scalar != tl.bfloat16 or right.dtype.scalar != tl.bfloat16
                or operation not in {np.add, np.subtract, np.multiply}):
            raise OperatorCoverageIncomplete(
                "BF16 arithmetic is limited to add, subtract and multiply")
        result = operation(decode_bfloat16(left.data), decode_bfloat16(right.data))
        return runtime.TensorHandle(encode_bfloat16(result), tl.bfloat16)

    def constant(builder: Any, value: Any) -> Any:
        if float(np.float32(value)) != float(value):
            raise OperatorCoverageIncomplete("BF16 scalar constant requires exact float32 value")
        return runtime.TensorHandle(encode_bfloat16([value]), tl.bfloat16)

    def tensor_patch(tensor: Any, scope: Any) -> Any:
        result = original_tensor_patch(tensor, scope)
        original_bool = tensor.__bool__

        def boolean(value: Any) -> bool:
            if contains(value) and value.handle.data.size == 1:
                if value.handle.data.item() == 0x8000:
                    raise OperatorCoverageIncomplete(
                        "BF16 negative-zero scalar boolean conversion is outside CPU coverage")
                return bool(decode_bfloat16(value.handle.data).item())
            return bool(original_bool(value))

        scope.set_attr(tensor, "__bool__", boolean)
        scope.set_attr(tensor, "__index__", guarded(tensor.__index__, "Python index conversion"))
        return result

    def block_load(builder: Any, pointer: Any, boundary: Any, padding: Any,
                   *args: Any, **kwargs: Any) -> Any:
        if (pointer.base.get_element_ty() == tl.bfloat16
                and padding == ir.PADDING_OPTION.PAD_NAN):
            raise OperatorCoverageIncomplete(
                "BF16 block-pointer NaN padding is outside CPU coverage")
        return original_block_load(builder, pointer, boundary, padding, *args, **kwargs)

    def dot(builder: Any, left: Any, right: Any, accumulator: Any,
            input_precision: Any, max_num_imprecise_acc: Any) -> Any:
        if not contains((left, right, accumulator)):
            return original_dot(builder, left, right, accumulator,
                                input_precision, max_num_imprecise_acc)
        if (left.dtype.scalar != tl.bfloat16 or right.dtype.scalar != tl.bfloat16
                or accumulator.dtype.scalar != tl.float32
                or input_precision not in {"ieee", "tf32", "tf32x3", ir.INPUT_PRECISION.IEEE,
                                           ir.INPUT_PRECISION.TF32, ir.INPUT_PRECISION.TF32x3}
                or max_num_imprecise_acc != 0):
            raise OperatorCoverageIncomplete(
                "BF16 dot requires BF16 operands and precise FP32 accumulation")
        if (left.data.ndim not in {2, 3} or right.data.ndim != left.data.ndim
                or accumulator.data.ndim != left.data.ndim
                or left.data.shape[:-2] != right.data.shape[:-2]
                or left.data.shape[-1] != right.data.shape[-2]
                or accumulator.data.shape != (*left.data.shape[:-1], right.data.shape[-1])):
            raise OperatorCoverageIncomplete("BF16 dot shape is outside CPU coverage")
        if left.data.size * right.data.shape[-1] > 1_048_576:
            raise OperatorCoverageIncomplete("BF16 dot exceeds bounded CPU work budget")
        # Triton 3.6.0 ignores input_precision for BF16 operands, including the
        # default TF32 setting. Decoding is exact and the accumulator stays FP32;
        # native accumulation order and rounding are not established here.
        lhs = runtime.TensorHandle(decode_bfloat16(left.data), tl.float32)
        rhs = runtime.TensorHandle(decode_bfloat16(right.data), tl.float32)
        return original_dot(builder, lhs, rhs, accumulator,
                            input_precision, max_num_imprecise_acc)

    safe = {
        "cast_impl", "create_fp_to_fp", "create_fp_ext", "create_fp_trunc", "binary_op",
        "create_fadd", "create_fsub", "create_fmul", "create_masked_load", "create_load",
        "create_masked_store", "create_store", "create_bitcast", "create_reshape", "create_trans",
        "create_gather", "create_expand_dims", "create_broadcast", "create_cat", "create_join",
        "create_split", "create_splat", "create_unsplat", "create_select", "ternary_op",
        "create_tensor_pointer_load", "create_tensor_pointer_store", "create_dot",
    }

    def guarded(function: Any, name: str) -> Any:
        @wraps(function)
        def checked(*args: Any, **kwargs: Any) -> Any:
            if contains((args, kwargs)):
                raise OperatorCoverageIncomplete(f"BF16 {name} is outside CPU coverage")
            return function(*args, **kwargs)
        return checked

    original_ternary = runtime.InterpreterBuilder.ternary_op

    def ternary(builder: Any, first: Any, second: Any, third: Any, operation: Any) -> Any:
        if contains((first, second, third)) and operation is not np.where:
            raise OperatorCoverageIncomplete("BF16 ternary arithmetic is outside CPU coverage")
        return original_ternary(builder, first, second, third, operation)

    with ExitStack() as stack:
        for name, function in inspect.getmembers(runtime.InterpreterBuilder, inspect.isfunction):
            if (name.startswith("create_") or name in {"unary_op", "binary_op", "ternary_op"}) \
                    and name not in safe:
                stack.enter_context(patch.object(runtime.InterpreterBuilder, name,
                                                 guarded(function, name)))
        stack.enter_context(patch.object(runtime.InterpreterBuilder, "cast_impl", cast))
        stack.enter_context(patch.object(runtime.InterpreterBuilder, "create_fp_to_fp", convert))
        stack.enter_context(patch.object(runtime.InterpreterBuilder, "binary_op", binary))
        stack.enter_context(patch.object(runtime.InterpreterBuilder, "create_dot", dot))
        stack.enter_context(patch.object(runtime.InterpreterBuilder, "ternary_op", ternary))
        stack.enter_context(patch.object(runtime.InterpreterBuilder, "get_bf16", constant,
                                         create=True))
        stack.enter_context(patch.object(runtime, "_patch_lang_tensor", tensor_patch))
        stack.enter_context(patch.object(runtime.InterpreterBuilder, "create_tensor_pointer_load",
                                         block_load))
        stack.enter_context(patch.object(runtime.ReduceScanOpInterface, "apply",
            guarded(runtime.ReduceScanOpInterface.apply, "reduction or scan")))
        yield
