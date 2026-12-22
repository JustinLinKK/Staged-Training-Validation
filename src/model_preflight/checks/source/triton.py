"""Import-free, bounded evaluation of declared Triton launch and block shapes.

Only straight-line code and resolved constant branches are evaluated. Unknown
calls or control flow stop that path; sampled program IDs can establish a defect,
but cannot certify memory safety or GPU numerical equivalence.
"""

from __future__ import annotations

import ast
import itertools
import math
import operator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageName

_MAX_VALUES = 4096
_MAX_ATOMIC_PROGRAMS = 64
_ATOMIC_SEMANTICS = {"acquire", "release", "acq_rel", "relaxed"}
_LAUNCH_OPTIONS = {"num_warps", "num_stages", "num_ctas", "maxnreg", "enable_fp_fusion",
                   "launch_cooperative_grid", "extern_libs", "debug", "warp_size", "ptx_version",
                   "ptx_options", "ir_override", "enable_reflect_ftz", "launch_pdl",
                   "supported_fp8_dtypes", "deprecated_fp8_dot_operand_dtypes",
                   "default_dot_input_precision", "allowed_dot_input_precisions",
                   "max_num_imprecise_acc_default", "backend_name", "sanitize_overflow",
                   "arch", "instrumentation_mode", "warmup", "stream"}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
           ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
           ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}


class _Unknown(Exception):
    pass


class _Returned(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _Invalid(Exception):
    def __init__(self, code: str, message: str, node: ast.AST) -> None:
        self.code, self.message, self.node = code, message, node


@dataclass(frozen=True)
class _Ref:
    name: str


@dataclass(frozen=True)
class _Autograd:
    name: str
    forward: ast.FunctionDef


@dataclass(frozen=True)
class _Context:
    pass


@dataclass(frozen=True)
class _Tensor:
    shape: tuple[int | None, ...]
    dtype: str
    allocation: int | None = None
    stride: tuple[int, ...] | None = None
    storage_offset: int | None = None
    zero_initialized: bool = False


@dataclass(frozen=True)
class _Block:
    shape: tuple[int, ...]
    values: tuple[Any, ...] | None = None
    dtype: str = ""
    pointer: bool = False
    allocation: int | None = None
    origin: str | None = None


def _scalar(value: Any) -> Any:
    if isinstance(value, _Block):
        if value.shape or value.values is None:
            raise _Unknown("a scalar value is not statically resolved")
        return value.values[0]
    return value


def _integer(value: Any) -> int:
    value = _scalar(value)
    if type(value) is not int or abs(value) > 2**63:
        raise _Unknown("an integer value is not statically resolved")
    return value


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride, size = [], 1
    for dimension in reversed(shape):
        stride.append(size)
        size *= max(dimension, 1)
    return tuple(reversed(stride))


def _is_contiguous(tensor: _Tensor) -> bool:
    if any(size is None for size in tensor.shape) or tensor.stride is None:
        raise _Unknown("tensor contiguity is not resolved")
    if 0 in tensor.shape:
        return True
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride), strict=True):
        if size != 1 and stride != expected:
            return False
        assert size is not None
        expected *= size
    return True


def _broadcast(left: tuple[int, ...], right: tuple[int, ...], node: ast.AST) -> tuple[int, ...]:
    size = max(len(left), len(right))
    result = []
    for a, b in zip((1,) * (size - len(left)) + left,
                    (1,) * (size - len(right)) + right, strict=True):
        if a != b and a != 1 and b != 1:
            raise _Invalid("TRITON003", f"Triton block shapes {left} and {right} cannot broadcast.",
                           node)
        result.append(max(a, b))
    return tuple(result)


def _values(block: _Block, shape: tuple[int, ...]) -> tuple[Any, ...] | None:
    if block.values is None or math.prod(shape) > _MAX_VALUES:
        return None
    result = []
    for index in itertools.product(*(range(size) for size in shape)):
        offset = 0
        for coordinate, size in zip(index[len(shape) - len(block.shape):], block.shape,
                                    strict=True):
            offset = offset * size + (0 if size == 1 else coordinate)
        result.append(block.values[offset])
    return tuple(result)


def _block(value: Any) -> _Block:
    if isinstance(value, _Block):
        return value
    if type(value) not in {int, float, bool}:
        raise _Unknown("a block operand is not resolved")
    return _Block((), (value,))


def paired_atomic_output(function: ast.FunctionDef) -> str | None:
    """Recognize a straight-line reduction ending in one unused, GPU-scope add."""
    last = function.body[-1]
    if not isinstance(last, ast.Expr) or not isinstance(last.value, ast.Call):
        return None
    call = last.value
    if (not isinstance(call.func, ast.Attribute) or call.func.attr != "atomic_add"
            or not isinstance(call.func.value, ast.Name) or len(call.args) not in (2, 3)
            or any(isinstance(arg, ast.Starred) for arg in call.args)):
        return None
    for kw in call.keywords:
        if kw.arg == "mask" and len(call.args) == 2:
            continue
        if not isinstance(kw.value, ast.Constant) or not (
            kw.arg == "scope" and kw.value.value == "gpu"
            or kw.arg == "sem" and kw.value.value in _ATOMIC_SEMANTICS
        ):
            return None
    pointer = call.args[0]
    parameters = {a.arg for a in function.args.args}
    if isinstance(pointer, ast.BinOp) and isinstance(pointer.op, ast.Add):
        left = pointer.left
        pointer = left if isinstance(left, ast.Name) and left.id in parameters else pointer.right
    if not isinstance(pointer, ast.Name) or pointer.id not in parameters:
        return None
    for statement in function.body:
        if statement is not last and not (
            isinstance(statement, ast.Assign) and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            return None
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and node.id == pointer.id and node is not pointer:
                return None
            if not isinstance(node, ast.Call) or node is call:
                continue
            if not isinstance(node.func, ast.Attribute) or not (
                node.func.attr == "to" or (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == call.func.value.id
                    and node.func.attr in {"program_id", "num_programs", "arange", "load", "sum"}
                )
            ):
                return None
    return pointer.id


class _Evaluator:
    def __init__(self, globals_: dict[str, Any], *, launch: Any = None,
                 program: tuple[int, ...] | None = None, calls: Any = None,
                 budget: list[int] | None = None, depth: int = 0,
                 atomic_state: dict[str, Any] | None = None) -> None:
        self.globals = globals_
        self.launch = launch
        self.program = program
        self.grid: tuple[int, ...] | None = None
        self.env: dict[str, Any] = {}
        self.calls = calls
        self.budget = budget if budget is not None else [0]
        self.depth = depth
        self.memory_unproven = False
        self.features: set[str] = set()
        self.atomic_state = atomic_state if atomic_state is not None else {
            "complete": False, "origin": None, "targets": set()}

    def expression(self, node: ast.AST) -> Any:
        self.budget[0] += 1
        if self.budget[0] > 10000:
            raise _Unknown("static expression budget exceeded")
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in self.globals:
                return self.globals[node.id]
            if node.id in {"len", "min", "max", "int", "float", "range"}:
                return _Ref(node.id)
            raise _Unknown(f"unresolved name {node.id}")
        if isinstance(node, ast.Attribute):
            base = self.expression(node.value)
            if isinstance(base, _Ref):
                return _Ref(base.name + "." + node.attr)
            if isinstance(base, _Autograd) and node.attr == "apply":
                return base
            if isinstance(base, _Tensor) and node.attr == "shape":
                return base.shape
            if isinstance(base, _Tensor) and node.attr == "ndim":
                return len(base.shape)
            if isinstance(base, _Tensor) and node.attr == "T":
                return _Tensor(tuple(reversed(base.shape)), base.dtype, base.allocation,
                               tuple(reversed(base.stride)) if base.stride is not None else None,
                               base.storage_offset)
            if isinstance(base, (_Tensor, _Block)) and node.attr == "dtype":
                return _Ref("triton.language." + base.dtype)
            if isinstance(base, _Tensor) and node.attr == "device":
                return "declared_device"
            if isinstance(base, _Block) and node.attr == "T" and len(base.shape) == 2:
                return _Block(tuple(reversed(base.shape)), dtype=base.dtype)
            raise _Unknown(f"unresolved attribute {node.attr}")
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self.expression(value) for value in node.elts)
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                raise _Unknown("dictionary expansion is outside static coverage")
            return {self.expression(key): self.expression(value)
                    for key, value in zip(node.keys, node.values, strict=True) if key is not None}
        if isinstance(node, ast.Lambda):
            return (node, dict(self.env))
        if isinstance(node, ast.Subscript):
            value = self.expression(node.value)
            if isinstance(value, _Tensor):
                if any(size is None for size in value.shape) or value.stride is None:
                    raise _Unknown("tensor slice layout is not resolved")
                slices = (list(node.slice.elts) if isinstance(node.slice, ast.Tuple)
                          else [node.slice])
                consumed = sum(not isinstance(item, ast.Constant) or item.value is not None
                               for item in slices)
                if any(isinstance(item, ast.Constant) and item.value is Ellipsis
                       for item in slices):
                    raise _Unknown("tensor ellipsis indexing is outside static coverage")
                if consumed > len(value.shape):
                    raise _Unknown("tensor slice dimensions exceed its rank")
                slices.extend(ast.Slice() for _ in range(len(value.shape) - consumed))
                shape, stride, dimension = [], [], 0
                offset = value.storage_offset
                for item in slices:
                    if isinstance(item, ast.Constant) and item.value is None:
                        shape.append(1)
                        stride.append(value.stride[dimension] * _integer(value.shape[dimension])
                                      if dimension < len(value.shape) else 1)
                        continue
                    size, step = value.shape[dimension], value.stride[dimension]
                    assert size is not None
                    if isinstance(item, ast.Slice):
                        parts = [None if part is None else _integer(self.expression(part))
                                 for part in (item.lower, item.upper, item.step)]
                        if parts[2] is not None and parts[2] <= 0:
                            raise _Unknown("tensor slicing requires a positive step")
                        start, stop, increment = slice(*parts).indices(size)
                        shape.append(len(range(start, stop, increment)))
                        stride.append(step * increment)
                        offset = None if offset is None else offset + start * step
                    else:
                        index = _integer(self.expression(item))
                        if not -size <= index < size:
                            raise _Unknown("tensor slice index is out of range")
                        offset = None if offset is None else offset + (index % size) * step
                    dimension += 1
                return _Tensor(tuple(shape), value.dtype, value.allocation, tuple(stride), offset)
            if isinstance(value, _Block):
                slices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                shape, index = [], 0
                for item in slices:
                    if isinstance(item, ast.Constant) and item.value is None:
                        shape.append(1)
                    elif isinstance(item, ast.Slice) and not any(
                        (item.lower, item.upper, item.step)
                    ) and index < len(value.shape):
                        shape.append(value.shape[index])
                        index += 1
                    else:
                        raise _Unknown("block indexing is outside static coverage")
                shape.extend(value.shape[index:])
                return _Block(tuple(shape), value.values, value.dtype,
                              value.pointer, value.allocation, value.origin)
            index = self.expression(node.slice)
            if isinstance(value, (tuple, dict)) and isinstance(index, (int, str)):
                try:
                    return value[index]
                except (IndexError, KeyError, TypeError):
                    raise _Unknown("unresolved metadata subscript") from None
            raise _Unknown("unresolved subscript")
        if isinstance(node, ast.UnaryOp):
            operand = self.expression(node.operand)
            if isinstance(operand, _Block) and operand.dtype == "int32" and any(
                type(value) is int and not -(2**31) <= value < 2**31
                for value in operand.values or ()
            ):
                raise _Unknown("typed integer operands are outside signed-int32 coverage")
            if isinstance(operand, _Block) and isinstance(node.op, ast.USub):
                if operand.pointer:
                    raise _Unknown("pointer negation is outside static coverage")
                values = None
                if operand.dtype == "int32" and operand.values is not None:
                    negated = tuple(-value for value in operand.values)
                    if all(type(value) is int and -(2**31) <= value < 2**31
                           for value in negated):
                        values = negated
                return _Block(operand.shape, values, operand.dtype)
            if isinstance(operand, _Block) and (operand.pointer or operand.dtype != "int32"):
                raise _Unknown("typed unary arithmetic is outside exact lane-value coverage")
            value = _scalar(operand)
            if type(value) not in {int, bool, float}:
                raise _Unknown("unresolved unary operand")
            if isinstance(node.op, ast.USub):
                result = -value
            elif isinstance(node.op, ast.Not):
                result = not value
            elif isinstance(node.op, ast.Invert):
                result = ~value
            else:
                raise _Unknown("unary operation is outside exact lane-value coverage")
            if isinstance(operand, _Block):
                return _Block((), (result,) if -(2**31) <= result < 2**31 else None,
                              "int1" if isinstance(node.op, ast.Not) else "int32")
            return result
        if isinstance(node, ast.BinOp):
            return self.binary(self.expression(node.left), self.expression(node.right),
                               node.op, node)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return self.binary(self.expression(node.left), self.expression(node.comparators[0]),
                               node.ops[0], node)
        if isinstance(node, ast.IfExp):
            test = _scalar(self.expression(node.test))
            if type(test) is not bool:
                raise _Unknown("conditional expression is not resolved")
            return self.expression(node.body if test else node.orelse)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Subscript) and self.launch is not None:
                return self.launch(self, node)
            return self.call(node)
        raise _Unknown(f"{type(node).__name__} is outside bounded static coverage")

    def binary(self, left: Any, right: Any, op: ast.AST, node: ast.AST) -> Any:
        function = _BINARY.get(type(op))
        if function is None:
            raise _Unknown("arithmetic operation is outside static coverage")
        if isinstance(left, _Tensor) or isinstance(right, _Tensor):
            tensor, scalar = (left, right) if isinstance(left, _Tensor) else (right, left)
            if (not isinstance(op, (ast.Add, ast.Sub, ast.Mult))
                    or tensor.dtype not in {"float16", "bfloat16", "float32", "float64"}
                    or type(scalar) not in {int, float} or not math.isfinite(scalar)
                    or type(scalar) is int and not -(2**63) <= scalar < 2**63):
                raise _Unknown("wrapper tensor arithmetic requires a floating tensor and scalar")
            sizes = tuple(size for size in tensor.shape if size is not None)
            allocation = math.prod(sizes) if len(sizes) == len(tensor.shape) else None
            return _Tensor(tensor.shape, tensor.dtype, allocation, storage_offset=0)
        a, b = _block(left), _block(right)
        if a.pointer and b.pointer:
            raise _Unknown("pointer-to-pointer arithmetic is outside static coverage")
        pointer = a if a.pointer else b if b.pointer else None
        if pointer and not (isinstance(op, ast.Add) or isinstance(op, ast.Sub) and a.pointer):
            raise _Unknown("pointer operation is outside static coverage")
        shape = _broadcast(a.shape, b.shape, node)
        typed = isinstance(left, _Block) or isinstance(right, _Block)
        if typed and any(
            type(value) is int and not -(2**31) <= value < 2**31
            for block in (a, b) for value in block.values or ()
        ):
            raise _Unknown("typed integer operands are outside signed-int32 coverage")
        if isinstance(op, ast.Div) and (isinstance(left, _Block) or isinstance(right, _Block)):
            # True division's shape is known, but Python floats do not prove Triton lane values.
            return _Block(shape)
        av, bv = _values(a, shape), _values(b, shape)
        result = None
        if typed and av is not None and bv is not None and (
            any(isinstance(value, _Block) and not value.pointer and value.dtype != "int32"
                for value in (left, right))
            or any(type(value) not in {int, bool} for value in (*av, *bv))
            or isinstance(op, (ast.FloorDiv, ast.Mod)) and any(value < 0 for value in (*av, *bv))
        ):
            # Python integers do not model narrow overflow, floating rounding or
            # Triton's signed division/remainder. Retain only the block shape.
            av = bv = None
        if av is not None and bv is not None:
            try:
                result = tuple(function(x, y) for x, y in zip(av, bv, strict=True))
            except (ArithmeticError, TypeError, ValueError):
                raise _Unknown("arithmetic values could not be resolved") from None
            if any(type(item) is int and abs(item) > 2**63 for item in result):
                raise _Unknown("integer overflow semantics are outside static coverage")
            if typed and any(
                type(item) is int and not -(2**31) <= item < 2**31 for item in result
            ):
                result = None
        dtype = (pointer.dtype if pointer else "int1" if isinstance(op, ast.cmpop)
                 else a.dtype or b.dtype)
        block = _Block(shape, result, dtype, pointer is not None,
                       pointer.allocation if pointer else None, pointer.origin if pointer else None)
        return result[0] if (not shape and result is not None and pointer is None
                             and not isinstance(left, _Block)
                             and not isinstance(right, _Block)) else block

    def keywords(self, node: ast.Call) -> dict[str, Any]:
        if any(keyword.arg is None for keyword in node.keywords):
            raise _Unknown("expanded call keywords are outside static coverage")
        return {keyword.arg: self.expression(keyword.value) for keyword in node.keywords
                if keyword.arg is not None}

    def arguments(self, node: ast.Call) -> list[Any]:
        arguments: list[Any] = []
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                values = self.expression(argument.value)
                if not isinstance(values, tuple) or len(values) > 128:
                    raise _Unknown("expanded arguments require bounded resolved tuples")
                arguments.extend(values)
            else:
                arguments.append(self.expression(argument))
            if len(arguments) > 128:
                raise _Unknown("expanded argument budget exceeded")
        return arguments

    def call(self, node: ast.Call) -> Any:
        if isinstance(node.func, ast.Attribute):
            try:
                owner = self.expression(node.func.value)
            except _Unknown:
                owner = None
            if isinstance(owner, _Context) and node.func.attr == "save_for_backward":
                if node.keywords or not all(isinstance(value, _Tensor)
                                            for value in self.arguments(node)):
                    raise _Unknown("autograd context saves require resolved tensor arguments")
                return None
            if isinstance(owner, _Tensor) and node.func.attr in {
                "numel", "size", "stride", "storage_offset", "dim", "is_contiguous",
            }:
                args = [self.expression(arg) for arg in node.args]
                if node.keywords or len(args) > (1 if node.func.attr in {"size", "stride"} else 0):
                    raise _Unknown("tensor metadata signature is outside static coverage")
                if node.func.attr == "size":
                    return owner.shape[_integer(args[0])] if args else owner.shape
                if node.func.attr == "stride":
                    if owner.stride is None:
                        raise _Unknown("tensor stride is not declared or statically resolved")
                    return owner.stride[_integer(args[0])] if args else owner.stride
                if node.func.attr == "storage_offset":
                    if owner.storage_offset is None:
                        raise _Unknown("tensor storage offset is not statically resolved")
                    return owner.storage_offset
                if node.func.attr == "dim":
                    return len(owner.shape)
                if node.func.attr == "is_contiguous":
                    return _is_contiguous(owner)
                if any(size is None for size in owner.shape):
                    raise _Unknown("tensor element count is not resolved")
                return math.prod(owner.shape)
            if isinstance(owner, _Tensor) and node.func.attr in {
                "transpose", "permute", "t", "contiguous", "view", "reshape",
            }:
                args = self.arguments(node)
                if node.keywords:
                    raise _Unknown("tensor layout transform keywords are outside static coverage")
                operation = node.func.attr
                rank = len(owner.shape)
                if operation in {"transpose", "permute", "t"}:
                    if operation == "transpose" and len(args) == 2:
                        dimensions = [_integer(value) for value in args]
                        if any(not -rank <= value < rank for value in dimensions):
                            raise _Unknown("tensor transpose dimensions are out of range")
                        order = list(range(rank))
                        first, second = (value % rank for value in dimensions)
                        order[first], order[second] = order[second], order[first]
                    elif operation == "permute":
                        raw_dimensions = (args[0] if len(args) == 1 and isinstance(args[0], tuple)
                                          else args)
                        dimensions = [_integer(value) for value in raw_dimensions]
                        if (len(dimensions) != rank
                                or any(not -rank <= value < rank for value in dimensions)
                                or len({value % rank for value in dimensions}) != rank):
                            raise _Unknown("tensor permutation dimensions are invalid")
                        order = [value % rank for value in dimensions]
                    elif operation == "t" and not args and rank <= 2:
                        order = list(reversed(range(rank)))
                    else:
                        raise _Unknown("tensor layout transform signature is not resolved")
                    return _Tensor(tuple(owner.shape[index] for index in order), owner.dtype,
                                   owner.allocation, tuple(owner.stride[index] for index in order)
                                   if owner.stride is not None else None, owner.storage_offset)
                if operation == "contiguous" and not args:
                    if _is_contiguous(owner):
                        return owner
                    shape = tuple(_integer(size) for size in owner.shape)
                    return _Tensor(shape, owner.dtype, math.prod(shape),
                                   _contiguous_stride(shape), 0)
                if operation in {"view", "reshape"} and _is_contiguous(owner):
                    raw_dimensions = (args[0] if len(args) == 1 and isinstance(args[0], tuple)
                                      else args)
                    shape = tuple(_integer(size) for size in raw_dimensions)
                    if (any(size < 0 for size in shape)
                            or math.prod(shape) != math.prod(
                                _integer(size) for size in owner.shape)):
                        raise _Unknown("tensor reshape requires resolved equal element counts")
                    if 0 in shape and shape == owner.shape:
                        return owner
                    if owner.stride != _contiguous_stride(
                        tuple(_integer(size) for size in owner.shape)
                    ):
                        raise _Unknown("reshape of noncanonical singleton strides is not resolved")
                    return _Tensor(shape, owner.dtype, owner.allocation, _contiguous_stride(shape),
                                   owner.storage_offset)
                raise _Unknown("tensor layout transform is not statically resolved")
            if isinstance(owner, _Block) and node.func.attr in {"to", "trans"}:
                if node.func.attr == "to" and len(node.args) == 1 and not node.keywords:
                    dtype = self.expression(node.args[0])
                    if isinstance(dtype, _Ref) and dtype.name.startswith("triton.language."):
                        if dtype.name == "triton.language.float8e4nv":
                            self.features.add("fp8e4nv")
                        # Casts retain shape, but lose concrete values to avoid guessing overflow.
                        return _Block(owner.shape, dtype=dtype.name.rsplit(".", 1)[-1])
                raise _Unknown("block conversion is outside static coverage")
        reference = self.expression(node.func)
        if isinstance(reference, _Autograd) and self.calls is not None:
            if (not isinstance(node.func, ast.Attribute) or node.func.attr != "apply"
                    or not isinstance(node.func.value, ast.Name)
                    or node.func.value.id != reference.name.rsplit(".", 1)[-1]
                    or node.func.value.id in self.env
                    or self.globals.get(node.func.value.id) is not reference):
                raise _Unknown("autograd forwarding requires a direct unshadowed Class.apply call")
            return self.calls(self, reference, self.arguments(node), self.keywords(node))
        if not isinstance(reference, _Ref):
            raise _Unknown("dynamic function calls are outside static coverage")
        name = reference.name
        args = self.arguments(node)
        kwargs = self.keywords(node)
        if name == "float" and len(args) == 1 and not kwargs and args[0] in {"inf", "-inf"}:
            return float(args[0])
        if name == "triton.language.cdiv" and kwargs:
            parameters = ("x", "div")
            if (len(args) + len(kwargs) != 2 or len(kwargs) != len(node.keywords)
                    or kwargs.keys() != set(parameters[len(args):])):
                raise _Unknown("cdiv requires unique x and div arguments")
            args += [kwargs[key] for key in parameters[len(args):]]
            kwargs = {}
        if name in {"triton.cdiv", "triton.language.cdiv", "triton.next_power_of_2"} and not kwargs:
            if name == "triton.language.cdiv" and any(isinstance(value, _Block) for value in args):
                raise _Unknown("cdiv requires compile-time integer operands")
            values = [_integer(value) for value in args]
            if name.endswith("cdiv") and len(values) == 2 and values[1] > 0:
                return (values[0] + values[1] - 1) // values[1]
            if name.endswith("next_power_of_2") and len(values) == 1 and values[0] > 0:
                return 1 << (values[0] - 1).bit_length()
        if name == "len" and len(args) == 1 and isinstance(args[0], (tuple, dict)):
            return len(args[0])
        if name.startswith("torch.") and name.rsplit(".", 1)[-1] in {
            "empty", "zeros", "ones", "rand", "randn", "empty_like", "zeros_like",
        }:
            if kwargs.keys() - {"dtype", "device", "requires_grad", "pin_memory", "memory_format"}:
                raise _Unknown("wrapper allocation options are outside static coverage")
            memory_format = kwargs.get("memory_format")
            if memory_format is not None and memory_format not in {
                _Ref("torch.contiguous_format"), _Ref("torch.preserve_format"),
            }:
                raise _Unknown("wrapper allocation memory format is outside static coverage")
            if name.endswith("_like") and len(args) == 1 and isinstance(args[0], _Tensor):
                tensor = args[0]
                dtype = kwargs.get("dtype", _Ref("torch." + tensor.dtype))
                if not isinstance(dtype, _Ref):
                    raise _Unknown("wrapper allocation dtype is not resolved")
                if None in tensor.shape:
                    # An unknown capacity still permits independent checks of launch constants.
                    return _Tensor(tensor.shape, dtype.name.rsplit(".", 1)[-1], storage_offset=0)
                shape = tuple(_integer(size) for size in tensor.shape)
                stride = None
                if memory_format == _Ref("torch.contiguous_format"):
                    stride = _contiguous_stride(shape)
                elif tensor.stride is not None:
                    dense, expected = True, 1
                    for size, step in sorted(zip(shape, tensor.stride, strict=True),
                                             key=lambda pair: pair[1]):
                        if size > 1:
                            dense = dense and step == expected
                            expected *= size
                    stride = tensor.stride if dense or 0 in shape else None
                return _Tensor(shape, dtype.name.rsplit(".", 1)[-1], math.prod(shape), stride, 0,
                               zero_initialized=name == "torch.zeros_like")
            if memory_format is not None:
                raise _Unknown("wrapper allocation memory format is outside static coverage")
            shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else tuple(args)
            if not all(type(size) is int and size >= 0 for size in shape):
                raise _Unknown("wrapper allocation dimensions are not resolved")
            dtype = kwargs.get("dtype", _Ref("torch.float32"))
            if not isinstance(dtype, _Ref):
                raise _Unknown("wrapper allocation dtype is not resolved")
            return _Tensor(shape, dtype.name.rsplit(".", 1)[-1], math.prod(shape),
                           _contiguous_stride(shape), 0, zero_initialized=name == "torch.zeros")
        if not name.startswith("triton.language."):
            if self.calls is not None:
                return self.calls(self, reference, args, kwargs)
            raise _Unknown(f"call {name} is outside static coverage")
        operation = name.removeprefix("triton.language.")
        if operation in {"program_id", "num_programs"}:
            if len(args) + len(node.keywords) != 1 or kwargs.keys() - {"axis"}:
                raise _Unknown(f"{operation} requires one axis")
            axis = args[0] if args else kwargs["axis"]
            if type(axis) is not int:
                raise _Unknown(f"{operation} requires a compile-time integer axis")
            if axis not in {0, 1, 2}:
                raise _Invalid("TRITON001", f"{operation} axis must be 0, 1 or 2.", node)
            coordinates = self.program if operation == "program_id" else self.grid
            if operation == "num_programs" and (coordinates is None or coordinates[axis] >= 2**31):
                raise _Unknown("num_programs requires a resolved int32 grid size")
            return _Block((), (coordinates[axis],) if coordinates is not None else None, "int32")
        if operation == "arange" and len(args) == 2 and not kwargs:
            if any(isinstance(value, _Block) for value in args):
                if any(isinstance(value, _Block) and value.values == (1,) for value in args):
                    raise _Unknown("integer-one specialization is outside constexpr coverage")
                raise _Invalid("TRITON002", "arange endpoints must be compile-time constants.",
                               node)
            start, end = map(_integer, args)
            size = end - start
            if (start < 0 or end < 0 or start >= 2**32 or end >= 2**32
                    or size <= 0 or size & (size - 1) or size > 1048576):
                raise _Invalid("TRITON002", "arange requires int32 endpoints and a positive "
                               "power-of-two extent no larger than 1048576.", node)
            return _Block((size,), tuple(range(start, end)) if size <= _MAX_VALUES else None,
                          "int32")
        if operation in {"zeros", "full"} and args:
            shape = tuple(_integer(size) for size in args[0])
            if any(size <= 0 or size & (size - 1) for size in shape) or math.prod(shape) > 1048576:
                raise _Invalid("TRITON002", "block dimensions must be positive powers of two "
                               "within the Triton element limit.", node)
            value = kwargs.get("value", args[1] if operation == "full" and len(args) > 1 else 0)
            position = 2 if operation == "full" else 1
            dtype = kwargs.get("dtype", args[position] if len(args) > position else _Ref(""))
            dtype_name = dtype.name.rsplit(".", 1)[-1] if isinstance(dtype, _Ref) else ""
            limits = {"int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767),
                      "uint16": (0, 65535), "int32": (-(2**31), 2**31 - 1),
                      "uint32": (0, 2**32 - 1), "int64": (-(2**63), 2**63 - 1),
                      "uint64": (0, 2**64 - 1), "float16": (-2048, 2048),
                      "bfloat16": (-256, 256), "float32": (-(2**24), 2**24),
                      "float64": (-(2**53), 2**53)}
            bounds = limits.get(dtype_name)
            exact = (type(value) is int and bounds is not None and bounds[0] <= value <= bounds[1])
            return _Block(shape, (value,) * math.prod(shape)
                          if exact and math.prod(shape) <= _MAX_VALUES else None, dtype_name)
        if operation in {"load", "store", "atomic_add"} and args:
            pointer = _block(args[0])
            if not pointer.pointer:
                raise _Unknown("memory operation pointer is not resolved")
            if operation == "atomic_add" and (
                pointer.dtype not in {"int32", "float32"} or not 2 <= len(args) <= 3
                or len(args) == 3 and "mask" in kwargs
                or kwargs.keys() - {"mask", "sem", "scope"}
                or kwargs.get("sem") is not None and kwargs["sem"] not in _ATOMIC_SEMANTICS
                or kwargs.get("scope") not in {None, "gpu", "cta", "sys"}
                or _block(args[1]).pointer
            ):
                raise _Unknown("static atomic_add requires supported int32 or float32 arguments")
            if any(key in kwargs for key in {"boundary_check", "padding_option"}):
                raise _Unknown("block-pointer boundary semantics are outside static coverage")
            mask_index = 1 if operation == "load" else 2
            mask = kwargs.get("mask", args[mask_index] if len(args) > mask_index else True)
            if operation == "atomic_add" and _block(mask).pointer:
                raise _Unknown("atomic_add pointer masks are outside static coverage")
            shape = _broadcast(pointer.shape, _block(mask).shape, node)
            if shape != pointer.shape:
                raise _Invalid("TRITON003", "memory mask cannot broadcast to the pointer shape.",
                               node)
            if (operation != "load" and len(args) > 1
                    and _broadcast(pointer.shape, _block(args[1]).shape, node) != pointer.shape):
                raise _Invalid("TRITON003", "stored value cannot broadcast to pointer shape.",
                               node)
            offsets, masks = _values(pointer, shape), _values(_block(mask), shape)
            if pointer.allocation is not None and offsets is not None and masks is not None:
                if any(bool(enabled) and (offset < 0 or offset >= pointer.allocation)
                       for offset, enabled in zip(offsets, masks, strict=True)):
                    raise _Invalid("TRITON005", "an active memory lane exceeds a statically "
                                   "resolved wrapper allocation.", node)
            else:
                self.memory_unproven = True
            if operation == "atomic_add":
                if (not self.atomic_state["complete"] or pointer.origin is None
                        or pointer.allocation is None or offsets is None or masks is None):
                    raise _Unknown("atomic_add needs bounds, masks and every launched program")
                if self.atomic_state["origin"] not in {None, pointer.origin}:
                    raise _Unknown("atomic_add with multiple pointers needs alias coverage")
                if (pointer.origin == self.atomic_state.get("paired")
                        and (len(args) == 3 or "mask" in kwargs)
                        and (not isinstance(mask, _Block) or mask.dtype != "int1"
                             or any(type(enabled) is not bool for enabled in masks))):
                    raise _Unknown("shared atomic_add needs a resolved boolean mask")
                targets = [offset for offset, enabled in zip(offsets, masks, strict=True)
                           if enabled]
                previous = self.atomic_state["targets"]
                if len(set(targets)) != len(targets) or previous.intersection(targets):
                    if pointer.shape or pointer.origin != self.atomic_state.get("paired"):
                        raise _Unknown("atomic_add repeated addresses need concurrency validation")
                    repeated = self.atomic_state["repeated"]
                    repeated[targets[0]] = repeated.get(targets[0], 1) + 1
                if len(previous) + len(targets) > 65536:
                    raise _Unknown("atomic_add exceeds bounded address coverage")
                self.atomic_state["origin"] = pointer.origin
                previous.update(targets)
            return _Block(pointer.shape, dtype=pointer.dtype)
        if operation in {"sum", "max", "min", "argmax", "argmin"} and args:
            block = _block(args[0])
            selected_axis = kwargs.get("axis", args[1] if len(args) > 1 else None)
            if selected_axis is None:
                shape = (1,) * len(block.shape) if kwargs.get("keep_dims") is True else ()
                return _Block(shape, dtype=block.dtype)
            axis = _integer(selected_axis)
            if not -len(block.shape) <= axis < len(block.shape):
                raise _Invalid("TRITON003", "reduction axis is outside the block rank.", node)
            axis %= len(block.shape)
            shape = block.shape[:axis] + block.shape[axis + 1:]
            if kwargs.get("keep_dims") is True:
                shape = block.shape[:axis] + (1,) + block.shape[axis + 1:]
            return _Block(shape, dtype=block.dtype)
        if operation == "dot" and len(args) >= 2:
            left, right = _block(args[0]), _block(args[1])
            if (len(left.shape) not in {2, 3} or len(left.shape) != len(right.shape)
                    or left.shape[-1] != right.shape[-2]
                    or len(left.shape) == 3 and left.shape[0] != right.shape[0]):
                raise _Invalid("TRITON004", "dot requires compatible rank-two or rank-three "
                               "blocks with matching contraction dimensions.", node)
            shape = left.shape[:-1] + (right.shape[-1],)
            accumulator = kwargs.get("acc", args[2] if len(args) > 2 else None)
            if accumulator is not None and _block(accumulator).shape != shape:
                raise _Invalid("TRITON004", "dot accumulator shape differs from the result.", node)
            return _Block(shape, dtype="float32")
        if (operation in {"exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "sin", "cos"}
                and len(args) == 1):
            return _Block(_block(args[0]).shape, dtype=_block(args[0]).dtype)
        if operation in {"maximum", "minimum"} and len(args) == 2:
            return _Block(_broadcast(_block(args[0]).shape, _block(args[1]).shape, node))
        if operation == "where" and len(args) == 3:
            shape = _broadcast(_block(args[0]).shape, _block(args[1]).shape, node)
            return _Block(_broadcast(shape, _block(args[2]).shape, node))
        raise _Unknown(f"{name} is outside bounded static coverage")

    def statements(self, body: list[ast.stmt]) -> Any:
        for statement in body:
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = (statement.targets if isinstance(statement, ast.Assign)
                           else [statement.target])
                if statement.value is None or any(
                    not isinstance(target, (ast.Name, ast.Tuple)) for target in targets
                ):
                    raise _Unknown("assignment target is outside static coverage")
                value = self.expression(statement.value)
                for target in targets:
                    if isinstance(target, ast.Name):
                        self.env[target.id] = value
                    elif (isinstance(target, ast.Tuple) and isinstance(value, tuple)
                          and len(target.elts) == len(value)
                          and all(isinstance(item, ast.Name) for item in target.elts)):
                        for item, selected in zip(target.elts, value, strict=True):
                            assert isinstance(item, ast.Name)
                            self.env[item.id] = selected
                    else:
                        raise _Unknown("tuple assignment requires resolved matching values")
            elif isinstance(statement, ast.AugAssign):
                if (not isinstance(statement.target, ast.Name)
                        or statement.target.id not in self.env):
                    raise _Unknown("augmented assignment requires a local scalar or block")
                value = self.env[statement.target.id]
                if not isinstance(value, _Block) and type(value) not in {int, float, bool}:
                    raise _Unknown("augmented assignment requires a local scalar or block")
                self.env[statement.target.id] = self.binary(
                    value, self.expression(statement.value), statement.op, statement)
            elif isinstance(statement, ast.For):
                iterator = statement.iter
                if (not isinstance(statement.target, ast.Name)
                        or not isinstance(iterator, ast.Call) or len(iterator.args) > 3):
                    raise _Unknown("for loops require a resolved constant range")
                reference = self.expression(iterator.func)
                static = reference == _Ref("triton.language.static_range")
                language_range = static or reference == _Ref("triton.language.range")
                if reference != _Ref("range") and not language_range:
                    raise _Unknown("for loops require a resolved constant range")
                if language_range and self.program is None:
                    raise _Unknown("language range requires a Triton kernel")
                if not language_range and (iterator.keywords or not iterator.args):
                    raise _Unknown("for loops require a resolved constant range")
                runtime_loop = self.program is not None and not static

                def loop_bound(argument: ast.AST, step: bool = False,
                               runtime: bool = runtime_loop and language_range) -> Any:
                    value = self.expression(argument)
                    if (runtime and isinstance(value, _Block)
                            and isinstance(argument, ast.Call)
                            and self.expression(argument.func) in {
                                _Ref("triton.language.program_id"),
                                _Ref("triton.language.num_programs")}):
                        if value.shape or value.dtype != "int32" or value.pointer:
                            raise _Unknown("grid loop bounds require resolved int32 scalars")
                        value = _integer(value)
                        if step and value <= 0:
                            raise _Unknown("runtime for range step requires a positive int32")
                    return value

                bounds = [loop_bound(argument, index == 2)
                          for index, argument in enumerate(iterator.args)]
                if language_range:
                    names = ("arg1", "arg2", "step")
                    hints = (() if static else ("num_stages", "loop_unroll_factor", "flatten",
                                                "disallow_acc_multi_buffer", "disable_licm"))
                    options = dict(zip(names, bounds, strict=False))
                    for keyword in iterator.keywords:
                        if keyword.arg not in names + hints or keyword.arg in options:
                            raise _Unknown("for range arguments are outside static coverage")
                        value = (loop_bound(keyword.value, keyword.arg == "step")
                                 if keyword.arg in names else self.expression(keyword.value))
                        if keyword.arg in {"num_stages", "loop_unroll_factor"}:
                            if type(value) is not int or not 0 <= value < 2**31:
                                raise _Unknown("for range hint requires a nonnegative int32")
                        elif keyword.arg in hints and type(value) is not bool:
                            raise _Unknown("for range hint requires a resolved Boolean")
                        options[keyword.arg] = value
                    if "arg1" not in options:
                        raise _Unknown("for range arguments are outside static coverage")
                    bounds = ([options["arg1"], options["arg2"]] if "arg2" in options
                              else [0, options["arg1"]]) + [options.get("step", 1)]
                if any(type(value) is not int for value in bounds):
                    raise _Unknown("for loops require a resolved constant range")
                try:
                    indices = range(*(_integer(value) for value in bounds))
                    count = len(indices)
                except (ValueError, OverflowError):
                    raise _Unknown("for range bounds are outside static coverage") from None
                if count > 10000 - self.budget[0]:
                    raise _Unknown("static expression budget exceeded")
                if runtime_loop and any(
                    not -(2**31) <= value < 2**31 for value in (
                        indices.start, indices.stop, abs(indices.step),
                        indices[-1] + indices.step if count else indices.start)
                ):
                    raise _Unknown("for induction overflow is outside static coverage")
                previous_names = set(self.env)
                carried = {}
                if self.program is not None and (statement.orelse or any(
                    isinstance(node, ast.Return) for node in ast.walk(statement)
                )):
                    raise _Unknown("kernel for/else and loop returns are outside coverage")
                if runtime_loop:
                    assigned = {node.id for child in statement.body for node in ast.walk(child)
                                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
                    carried = {name: self.env[name] for name in assigned & previous_names
                               if name != statement.target.id}
                    if any(not isinstance(value, _Block) for value in carried.values()):
                        raise _Unknown("kernel loop-carried scalars are outside static coverage")
                for index in indices:
                    self.budget[0] += 1
                    if self.budget[0] > 10000:
                        raise _Unknown("static expression budget exceeded")
                    if runtime_loop:
                        for name in self.env.keys() - previous_names:
                            self.env.pop(name)
                    self.env[statement.target.id] = (
                        _Block((), (index,), "int32") if runtime_loop else index)
                    self.statements(statement.body)
                    for name, initial in carried.items():
                        current = self.env.get(name)
                        if (not isinstance(current, _Block)
                                or (current.shape, current.dtype, current.pointer)
                                != (initial.shape, initial.dtype, initial.pointer)):
                            raise _Unknown("kernel loop-carried block type changes are unresolved")
                if runtime_loop:
                    for name in (self.env.keys() - previous_names) | {statement.target.id}:
                        self.env.pop(name, None)
                self.statements(statement.orelse)
            elif isinstance(statement, ast.Expr):
                self.expression(statement.value)
            elif isinstance(statement, ast.Return):
                raise _Returned(self.expression(statement.value)
                                if statement.value is not None else None)
            elif isinstance(statement, ast.If):
                test = _scalar(self.expression(statement.test))
                if type(test) is not bool:
                    raise _Unknown("runtime-dependent branch is outside static coverage")
                self.statements(statement.body if test else statement.orelse)
            elif not isinstance(statement, ast.Pass):
                raise _Unknown(
                    f"{type(statement).__name__} is outside static control-flow coverage")
        return None


def _module(tree: ast.Module, name: str) -> tuple[dict[str, Any], dict[str, ast.FunctionDef]]:
    values: dict[str, Any] = {}
    functions: dict[str, ast.FunctionDef] = {}

    def definition_safe(node: ast.AST) -> bool:
        if isinstance(node, ast.Lambda):
            return not (node.args.defaults or node.args.kw_defaults)
        if isinstance(node, ast.Call):
            try:
                function = _Evaluator(values).expression(node.func)
            except _Unknown:
                return False
            if not isinstance(function, _Ref) or function.name not in {
                "triton.jit", "triton.autotune", "triton.heuristics", "triton.Config",
            }:
                return False
        return all(definition_safe(child) for child in ast.iter_child_nodes(node))

    def definition_effects(function: ast.FunctionDef) -> list[ast.AST]:
        arguments = [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]
        if function.args.vararg is not None:
            arguments.append(function.args.vararg)
        if function.args.kwarg is not None:
            arguments.append(function.args.kwarg)
        return [*function.decorator_list, *function.args.defaults,
                *(default for default in function.args.kw_defaults if default is not None),
                *(argument.annotation for argument in arguments if argument.annotation is not None),
                *([function.returns] if function.returns is not None else [])]

    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if (alias.asname or alias.name.split(".")[0]) in values:
                    raise _Unknown("rebound import prevents stable Triton resolution")
                values[alias.asname or alias.name.split(".")[0]] = _Ref(
                    alias.name if alias.asname else alias.name.split(".")[0])
        elif isinstance(statement, ast.ImportFrom) and not statement.level:
            for alias in statement.names:
                if alias.name == "*":
                    raise _Unknown("wildcard imports prevent stable Triton name resolution")
                if (alias.asname or alias.name) in values:
                    raise _Unknown("rebound import prevents stable Triton resolution")
                values[alias.asname or alias.name] = _Ref(f"{statement.module}.{alias.name}")
        elif isinstance(statement, ast.FunctionDef):
            if statement.name in values:
                raise _Unknown("rebound function names prevent stable Triton resolution")
            effects = definition_effects(statement)
            if not all(definition_safe(effect) for effect in effects):
                raise _Unknown("function definition effects are outside static coverage")
            for decorator in statement.decorator_list:
                function = _Evaluator(values).expression(
                    decorator.func if isinstance(decorator, ast.Call) else decorator)
                if not isinstance(function, _Ref) or function.name not in {
                    "triton.jit", "triton.autotune", "triton.heuristics",
                }:
                    raise _Unknown("unknown decorator prevents stable Triton resolution")
            functions[statement.name] = statement
            values[statement.name] = _Ref(name + "." + statement.name)
        elif (isinstance(statement, ast.ClassDef) and not statement.decorator_list
              and not statement.keywords and len(statement.bases) == 1):
            evaluator = _Evaluator(values)
            base = evaluator.expression(statement.bases[0])
            if (base not in {_Ref("torch.nn.Module"), _Ref("torch.autograd.Function")}
                    or statement.name in values
                    or any(not isinstance(child, (ast.FunctionDef, ast.Pass))
                           and not (isinstance(child, ast.Expr)
                                    and isinstance(child.value, ast.Constant))
                           for child in statement.body)
                    or any(isinstance(child, ast.FunctionDef) and child.decorator_list
                           and not ("staticmethod" not in values
                                    and len(child.decorator_list) == 1
                                    and isinstance(child.decorator_list[0], ast.Name)
                                    and child.decorator_list[0].id == "staticmethod")
                           for child in statement.body)):
                raise _Unknown("class initialization is outside static coverage")
            for child in statement.body:
                if isinstance(child, ast.FunctionDef) and not all(
                    definition_safe(effect) for effect in definition_effects(child)
                ):
                    raise _Unknown("class function defaults are outside static coverage")
            values[statement.name] = _Ref(name + "." + statement.name)
            methods = {child.name: child for child in statement.body
                       if isinstance(child, ast.FunctionDef)}
            forward = methods.get("forward")
            if (base == _Ref("torch.autograd.Function") and forward is not None
                    and set(methods).issubset({"forward", "backward"})
                    and len(methods) == sum(isinstance(child, ast.FunctionDef)
                                           for child in statement.body)
                    and len(forward.decorator_list) == 1
                    and isinstance(forward.decorator_list[0], ast.Name)
                    and forward.decorator_list[0].id == "staticmethod"):
                values[statement.name] = _Autograd(name + "." + statement.name, forward)
        elif isinstance(statement, ast.Assign) and all(
            isinstance(target, ast.Name) and target.id not in values for target in statement.targets
        ):
            try:
                value = ast.literal_eval(statement.value)
            except (ValueError, TypeError):
                if not isinstance(statement.value, (ast.Name, ast.Attribute)):
                    raise _Unknown("module initialization is outside static coverage") from None
                value = _Evaluator(values).expression(statement.value)
            for target in statement.targets:
                assert isinstance(target, ast.Name)
                values[target.id] = value
        elif not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)):
            raise _Unknown("module initialization is outside static coverage")
    return values, functions


def analyze_triton(trees: dict[Path, ast.Module], submission: dict[str, Any]) -> dict[str, Any]:
    """Analyze hash-pinned declarations; callers retain all unrelated CUDA findings."""
    declarations = {name: value for name, value in submission.get("operators", {}).items()
                    if value.get("backend") == "triton"}
    diagnostics: list[Diagnostic] = []
    kernels: list[dict[str, Any]] = []
    handled: set[str] = set()
    features = {"jit"} if declarations else set()
    modules: dict[str, tuple[Path, dict[str, Any], dict[str, ast.FunctionDef]]] = {}

    def locate(reference: str) -> tuple[Path, dict[str, Any], ast.FunctionDef]:
        module_name, function = reference.split(":", 1)
        if module_name not in modules:
            path = Path(submission.get("callable_files", {}).get(reference, ""))
            if path not in trees:
                raise _Unknown(f"{reference} has no resolved declared source")
            values, functions = _module(trees[path], module_name)
            modules[module_name] = path, values, functions
        path, values, functions = modules[module_name]
        if function not in functions:
            raise _Unknown(f"{reference} is not a direct module function")
        return path, values, functions[function]

    def report(code: str, message: str, path: Path | None, node: ast.AST | None,
               reference: str, *, confirmed: bool = False) -> None:
        diagnostics.append(Diagnostic(
            code=code, severity=Severity.ERROR if confirmed else Severity.WARNING,
            stage=StageName.STATIC_SOURCE.value,
            classification=Classification.CONFIRMED if confirmed else Classification.INCONCLUSIVE,
            message=message, file=str(path) if path else None, line=getattr(node, "lineno", None),
            evidence={"backend": "triton_static", "kernel": reference,
                      "candidate_imported": False, "gpu_execution": False,
                      "pipeline_scope": "shared_pipeline"},
        ))

    for operator_name, declaration in declarations.items():
        configuration = declaration.get("triton", {})
        references = configuration.get("kernels", [])
        seen: set[str] = set()
        path: Path | None = None
        wrapper: ast.FunctionDef | None = None

        def call(evaluator: _Evaluator, selected: _Ref | _Autograd, arguments: list[Any],
                 keywords: dict[str, Any], *, references: list[str] = references,
                 seen: set[str] = seen, operator_name: str = operator_name) -> Any:
            if evaluator.depth >= 16:
                raise _Unknown("static call-depth budget exceeded")
            module_name, name = selected.name.rsplit(".", 1)
            if isinstance(selected, _Autograd):
                if keywords or module_name not in modules or evaluator.program is not None:
                    raise _Unknown("autograd apply requires resolved positional arguments")
                call_path, globals_, _ = modules[module_name]
                function = selected.forward
                arguments = [_Context(), *arguments]
                reference = None
            else:
                reference = module_name + ":" + name
                call_path, globals_, function = locate(reference)
            if (function.args.posonlyargs or function.args.kwonlyargs or function.args.vararg
                    or function.args.kwarg):
                raise _Unknown("forwarded function signature is outside static coverage")
            child = _Evaluator(globals_, launch=evaluator.launch, program=evaluator.program,
                               calls=call, budget=evaluator.budget, depth=evaluator.depth + 1,
                               atomic_state=evaluator.atomic_state)
            child.grid = evaluator.grid
            device_function = False
            if not isinstance(selected, _Autograd) and function.decorator_list:
                if (len(function.decorator_list) != 1
                        or child.expression(function.decorator_list[0]) != _Ref("triton.jit")
                        or reference not in references or evaluator.program is None):
                    raise _Unknown("forwarded decorators require a declared plain jit helper")
                device_function = True
            elif evaluator.program is not None:
                raise _Unknown("kernel helpers require an explicitly declared jit function")
            parameters = function.args.args
            if len(arguments) > len(parameters):
                raise _Unknown("forwarded call argument count is not resolved")
            bound = {parameter.arg: value for parameter, value in
                     zip(parameters, arguments, strict=False)}
            names = {parameter.arg for parameter in parameters}
            for key, value in keywords.items():
                if key not in names or key in bound:
                    raise _Unknown("forwarded call keyword binding is not resolved")
                bound[key] = value
            defaults = parameters[len(parameters) - len(function.args.defaults):]
            for parameter, default in zip(defaults, function.args.defaults, strict=True):
                if parameter.arg not in bound:
                    bound[parameter.arg] = child.expression(default)
            if names != bound.keys():
                raise _Unknown("forwarded call omits required arguments")
            child.env = bound
            result = None
            try:
                child.statements(function.body)
            except _Returned as returned:
                result = returned.value
            finally:
                evaluator.features.update(child.features)
                evaluator.memory_unproven |= child.memory_unproven
            if device_function:
                assert reference is not None
                seen.add(reference)
                kernels.append({"operator": operator_name, "kernel": reference,
                                "file": str(call_path), "line": function.lineno,
                                "status": "PASS", "kind": "device_function",
                                "candidate_imported": False, "gpu_execution": False,
                                "memory_safety": "NOT_ESTABLISHED"})
            return result

        def launch(evaluator: _Evaluator, node: ast.Call, *,
                   references: list[str] = references, seen: set[str] = seen,
                   operator_name: str = operator_name,
                   configuration: dict[str, Any] = configuration) -> None:
            assert isinstance(node.func, ast.Subscript)
            selected = evaluator.expression(node.func.value)
            if not isinstance(selected, _Ref):
                raise _Unknown("kernel launch target is not resolved")
            reference = selected.name.rsplit(".", 1)
            kernel_ref = ":".join(reference)
            if kernel_ref not in references:
                raise _Unknown("launch target is not among the declared Triton kernels")
            kernel_path, globals_, function = locate(kernel_ref)
            seen.add(kernel_ref)
            handled.add(str(kernel_path))
            receipt: dict[str, Any] = {"operator": operator_name, "kernel": kernel_ref,
                                      "file": str(kernel_path), "line": function.lineno,
                                      "status": "UNKNOWN", "candidate_imported": False,
                                      "gpu_execution": False}
            kernels.append(receipt)
            try:
                kernel = _Evaluator(globals_, calls=call, budget=evaluator.budget,
                                    depth=evaluator.depth)
                decorators = []
                heuristics = []
                for decorator in function.decorator_list:
                    base = decorator.func if isinstance(decorator, ast.Call) else decorator
                    resolved = kernel.expression(base)
                    if not isinstance(resolved, _Ref):
                        raise _Unknown("kernel decorator is not resolved")
                    decorators.append(resolved.name)
                    if resolved.name == "triton.heuristics" and isinstance(decorator, ast.Call):
                        if len(decorator.args) != 1 or decorator.keywords:
                            raise _Unknown("heuristics declaration is outside static coverage")
                        heuristics.append(kernel.expression(decorator.args[0]))
                if "triton.jit" not in decorators or any(name not in {
                    "triton.jit", "triton.heuristics", "triton.autotune",
                } for name in decorators):
                    raise _Unknown("only jit, heuristics and pinned autotune are covered")
                pinned = configuration.get("configurations", {}).get(kernel_ref, {})
                if "triton.autotune" in decorators and not pinned:
                    raise _Unknown("autotune configuration must be explicitly pinned")
                arguments = evaluator.arguments(node)
                keywords = evaluator.keywords(node)
                for key, value in pinned.items():
                    if key in keywords and keywords[key] != value:
                        raise _Unknown("launch and pinned configuration disagree")
                    keywords[key] = value
                if function.args.posonlyargs or function.args.kwonlyargs or function.args.vararg \
                        or function.args.kwarg:
                    raise _Unknown("kernel signature is outside static coverage")
                parameters = function.args.args
                if len(arguments) > len(parameters):
                    raise _Invalid("TRITON001", "launch supplies too many kernel arguments.", node)
                bound = {parameter.arg: value for parameter, value in
                         zip(parameters, arguments, strict=False)}
                names = {parameter.arg for parameter in parameters}
                for key, value in keywords.items():
                    if key in names:
                        if key in bound:
                            raise _Invalid("TRITON001", f"launch binds {key} twice.", node)
                        bound[key] = value
                    elif key not in _LAUNCH_OPTIONS:
                        raise _Invalid("TRITON001", f"unknown kernel launch keyword {key}.", node)
                if set(keywords) & {"ir_override", "arch", "backend_name", "extern_libs",
                                    "supported_fp8_dtypes", "deprecated_fp8_dot_operand_dtypes"}:
                    raise _Unknown("compiler overrides require separate target coverage")
                default_parameters = parameters[len(parameters) - len(function.args.defaults):]
                for parameter, default in zip(
                    default_parameters, function.args.defaults, strict=True,
                ):
                    if parameter.arg not in bound:
                        bound[parameter.arg] = kernel.expression(default)
                for mapping in heuristics:
                    if not isinstance(mapping, dict):
                        raise _Unknown("heuristics must be a literal mapping")
                    for key, value in mapping.items():
                        if not (isinstance(value, tuple) and isinstance(value[0], ast.Lambda)):
                            raise _Unknown("heuristics require bounded lambda expressions")
                        lambda_, closure = value
                        if len(lambda_.args.args) != 1:
                            raise _Unknown("heuristic lambda signature is not resolved")
                        kernel.env = {**closure, lambda_.args.args[0].arg: bound}
                        bound[key] = kernel.expression(lambda_.body)
                missing = names - bound.keys()
                if missing:
                    raise _Invalid("TRITON001",
                                   f"launch omits kernel arguments: {sorted(missing)}.", node)
                for option in ("num_warps", "num_ctas"):
                    if option in keywords:
                        value = _integer(keywords[option])
                        if value <= 0 or value & (value - 1):
                            raise _Invalid("TRITON001",
                                           f"{option} must be a positive power of two.", node)
                        if option == "num_ctas" and value > 1:
                            features.add("num_ctas_cluster")
                grid = evaluator.expression(node.func.slice)
                if (isinstance(grid, tuple) and len(grid) == 2
                        and isinstance(grid[0], ast.Lambda)):
                    lambda_, closure = grid
                    if len(lambda_.args.args) != 1:
                        raise _Unknown("grid lambda signature is not resolved")
                    grid_evaluator = _Evaluator(evaluator.globals, calls=call,
                                                budget=evaluator.budget, depth=evaluator.depth)
                    grid_evaluator.env = {
                        **closure, lambda_.args.args[0].arg: {**bound, **keywords}}
                    grid = grid_evaluator.expression(lambda_.body)
                if not isinstance(grid, tuple) or not 1 <= len(grid) <= 3:
                    raise _Unknown("launch grid is not a resolved tuple of one to three dimensions")
                grid = tuple(_integer(value) for value in grid)
                if any(value < 0 for value in grid):
                    raise _Invalid("TRITON001", "launch grid dimensions cannot be negative.", node)
                if any(value == 0 for value in grid):
                    raise _Unknown("empty launch does not exercise the declared kernel")
                receipt["grid"] = list(grid)
                kernel.grid = grid + (1,) * (3 - len(grid))
                receipt["constexpr"] = {}
                constant_names = set()
                for parameter in parameters:
                    if parameter.annotation is not None:
                        annotation = kernel.expression(parameter.annotation)
                        if (isinstance(annotation, _Ref)
                                and annotation.name == "triton.language.constexpr"):
                            constant_names.add(parameter.arg)
                            value = bound[parameter.arg]
                            if type(value) not in {int, bool, float, str, type(None)}:
                                raise _Unknown("constexpr argument is not resolved")
                            receipt["constexpr"][parameter.arg] = value
                # A disjointness claim needs every program, including the interior.
                exhaustive = math.prod(grid) <= _MAX_ATOMIC_PROGRAMS and any(
                    isinstance(item, ast.Attribute) and item.attr == "atomic_add"
                    for item in ast.walk(function))
                program_ids = list(itertools.product(*(
                    range(size) if exhaustive else (0,) if size == 1 else (0, size - 1)
                    for size in grid)))
                output = paired_atomic_output(function) if exhaustive else None
                tensor = bound.get(output) if output is not None else None
                if (isinstance(tensor, _Tensor) and tensor.zero_initialized
                        and tensor.dtype == "float32" and tensor.allocation is not None
                        and sum(item is tensor for item in bound.values()) == 1
                        and tensor.allocation > 0
                        and len(program_ids) in (2 * tensor.allocation, 3 * tensor.allocation)):
                    kernel.atomic_state.update(paired=output, repeated={},
                                               writers=len(program_ids) // tensor.allocation)
                kernel.atomic_state["complete"] = len(program_ids) == math.prod(grid)
                receipt["program_ids_sampled"] = [list(value) for value in program_ids]
                receipt["memory_safety"] = "NOT_ESTABLISHED"
                for program_id in program_ids:
                    kernel.program = program_id + (0,) * (3 - len(program_id))
                    kernel.env = {}
                    for key, value in bound.items():
                        if isinstance(value, _Tensor):
                            value = _Block((), (value.storage_offset,)
                                           if value.storage_offset is not None else None,
                                           value.dtype, True, value.allocation, key)
                        elif key not in constant_names and type(value) in {int, float, bool}:
                            if type(value) is int and not -(2**31) <= value < 2**31:
                                raise _Unknown("runtime integer arguments are outside signed-int32 "
                                               "coverage")
                            value = _Block((), (value,), "int32" if type(value) is int else "")
                        kernel.env[key] = value
                    with suppress(_Returned):
                        kernel.statements(function.body)
                if kernel.atomic_state["origin"] is not None:
                    repeated = kernel.atomic_state.get("repeated")
                    if repeated and (
                        repeated.keys() != kernel.atomic_state["targets"]
                        or set(repeated.values()) != {kernel.atomic_state["writers"]}
                        or sum(repeated.values()) != len(program_ids)
                    ):
                        raise _Unknown("atomic_add repeated addresses need concurrency validation")
                    receipt["atomic_add"] = {
                        "active_addresses": len(kernel.atomic_state["targets"]),
                        "program_coverage": "EXHAUSTIVE_BOUNDED",
                        "gpu_concurrency": "NOT_VALIDATED"}
                    if repeated:
                        receipt["atomic_add"].update(
                            updates_per_address=kernel.atomic_state["writers"],
                            order_check="REQUIRES_ACTIVE_VALIDATION")
                receipt["status"] = "PASS"
            except _Invalid as exc:
                receipt["status"] = "FAIL"
                report(exc.code, exc.message, kernel_path, exc.node, kernel_ref, confirmed=True)
            except (_Unknown, TypeError, ValueError, IndexError, KeyError, ArithmeticError) as exc:
                receipt["coverage_limit"] = str(exc)
                report("TRITON101", str(exc), kernel_path, function, kernel_ref)
            features.update(kernel.features)

        try:
            path, globals_, wrapper = locate(declaration["implementation"])
            handled.add(str(path))
            if wrapper.decorator_list or wrapper.args.posonlyargs or wrapper.args.kwonlyargs \
                    or wrapper.args.vararg or wrapper.args.kwarg:
                raise _Unknown("operator wrapper signature is outside static coverage")
            inputs = declaration.get("inputs", [])
            if len(wrapper.args.args) != len(inputs):
                raise _Unknown("operator wrapper inputs do not resolve to its signature")
            evaluator = _Evaluator(globals_, launch=launch, calls=call)
            for parameter, value in zip(wrapper.args.args, inputs, strict=True):
                layout = value.get("layout", {})
                evaluator.env[parameter.arg] = _Tensor(
                    tuple(value["shape"]), value["dtype"], layout.get("storage_size"),
                    tuple(layout["stride"]) if "stride" in layout else None,
                    layout.get("storage_offset"))
            with suppress(_Returned):
                evaluator.statements(wrapper.body)
            handled.add(str(path))
        except _Invalid as exc:
            report(exc.code, exc.message, path, exc.node,
                   declaration["implementation"], confirmed=True)
        except (_Unknown, TypeError, ValueError, IndexError, KeyError, ArithmeticError) as exc:
            report("TRITON101", str(exc), path, wrapper, declaration["implementation"])
        for reference in references:
            if reference not in seen:
                try:
                    kernel_path, _, _ = locate(reference)
                    handled.add(str(kernel_path))
                except (_Unknown, TypeError, ValueError, IndexError, KeyError, ArithmeticError):
                    pass
                report("TRITON101", "declared Triton kernel launch was not statically resolved",
                       None, None, reference)
    return {"diagnostics": diagnostics, "kernels": kernels,
            "handled_import_paths": sorted(handled), "candidate_imported": False,
            "gpu_execution": False, "memory_safety": "NOT_ESTABLISHED",
            "requirements": {"features": [{"name": name, "backend": "triton",
                                             "operation": "forward"} for name in sorted(features)]}}
