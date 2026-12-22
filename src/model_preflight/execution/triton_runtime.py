"""Bounded Triton 3.6.0 CPU interpretation inside the isolated startup worker.

Keep ``triton_operator_context`` open across preparation, forward, backward and
``finish_operator_checks``. It patches interpreter internals only for that scope;
this module never sets interpreter environment variables or initializes CUDA.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import math
import os
import textwrap
import weakref
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from importlib.metadata import distribution
from pathlib import Path
from typing import Any
from unittest.mock import patch

from model_preflight.execution.submission_operators import OperatorCoverageIncomplete


class TritonContractError(ValueError):
    """An executed candidate violated a numerical or memory contract."""


class TritonInterpreterInfrastructureError(RuntimeError):
    """The checker could not install its supported interpreter instrumentation."""


_ACTIVE: ContextVar[Any] = ContextVar("preflight_triton_session", default=None)
_BUILTIN_HELPERS: dict[int, dict[str, Any]] | None = None


def _prepare_builtin_helpers() -> dict[int, dict[str, Any]]:
    global _BUILTIN_HELPERS
    if _BUILTIN_HELPERS is not None:
        return _BUILTIN_HELPERS
    import triton  # type: ignore[import-untyped]
    from triton.language import standard  # type: ignore[import-untyped]
    from triton.runtime.interpreter import InterpretedFunction  # type: ignore[import-untyped]

    if triton.__version__ != "3.6.0":
        raise OperatorCoverageIncomplete("guarded Triton interpretation requires version 3.6.0")
    source = Path(str(distribution("triton").locate_file("triton/language/standard.py"))).resolve()
    if Path(standard.__file__).resolve() != source:
        raise OperatorCoverageIncomplete("Triton builtin helpers are outside the installed package")
    helpers = {}
    for name, function in vars(standard).items():
        if not isinstance(function, InterpretedFunction):
            continue
        original = function.fn
        if (original.__globals__ is not vars(standard)
                or Path(original.__code__.co_filename).resolve() != source):
            continue
        helpers[id(function)] = {
            "function": function, "original": original, "code": original.__code__,
            "rewriter": function.rewriter, "helper": f"triton.language.standard:{name}",
            "source": str(source), "version": triton.__version__,
        }
    _BUILTIN_HELPERS = helpers
    return helpers


def _leaf(function: Any) -> Any:
    from triton.runtime.autotuner import Autotuner, Heuristics  # type: ignore[import-untyped]

    while isinstance(function, (Autotuner, Heuristics)):
        function = function.fn
    return function


def _storage_bytes(value: Any) -> Any:
    import torch

    storage = value.untyped_storage()
    return torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))


def _copy_inputs(args: tuple[Any, ...], *, connect: bool) -> list[Any]:
    import torch

    class CopyEdge(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, original: Any, copied: Any) -> Any:
            return copied

        @staticmethod
        def backward(ctx: Any, gradient: Any) -> tuple[Any, None]:
            return gradient, None

    storages: dict[int, Any] = {}
    values = []
    for value in args:
        storage = value.untyped_storage()
        key = storage._cdata
        if key not in storages:
            storages[key] = _storage_bytes(value).clone().untyped_storage()
        copied = torch.empty(0, dtype=value.dtype).set_(
            storages[key], value.storage_offset(), value.size(), value.stride())
        if torch.is_grad_enabled() and value.requires_grad:
            copied = (CopyEdge.apply(value, copied) if connect  # type: ignore[no-untyped-call]
                      else copied.requires_grad_())
        values.append(copied)
    return values


def _input_state(value: Any) -> tuple[Any, ...]:
    return (value._version, value.shape, value.stride(), value.storage_offset(),
            value.untyped_storage().data_ptr(), value.dtype)


def _check_output(result: Any, args: tuple[Any, ...], declaration: dict[str, Any]) -> None:
    import torch

    if (type(result) not in {torch.Tensor, torch.nn.Parameter}
            or result.device.type != "cpu" or result.layout != torch.strided):
        raise TritonContractError("Triton operators must return one real strided CPU tensor")
    if not torch.isfinite(result).all().item():
        raise TritonContractError("Triton operator produced nonfinite values")
    if "metadata" in declaration:
        expected = args[declaration["metadata"]["output_like"]]
        if result.shape != expected.shape or result.dtype != expected.dtype:
            raise TritonContractError("Triton operator violates its declared metadata rule")


def _compare(actual: Any, expected: Any, declaration: dict[str, Any], label: str) -> None:
    import torch

    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or actual.device != expected.device):
        raise TritonContractError(f"Triton {label} metadata differs from CPU reference")
    if not torch.isfinite(actual).all().item() or not torch.isfinite(expected).all().item():
        raise TritonContractError(f"Triton {label} contains nonfinite values")
    options = declaration["triton"]
    try:
        torch.testing.assert_close(actual, expected, rtol=options.get("rtol", 1e-4),
                                   atol=options.get("atol", 1e-5), check_stride=False)
    except AssertionError as exc:
        raise TritonContractError(f"Triton {label} differs from CPU reference: {exc}") from exc


class _PairedAdd:
    """Witness two or three independent FP32 additions to each zeroed output element."""

    def __init__(self, output: Any) -> None:
        self.output = output
        self.terms: dict[int, list[float]] = {}
        self.repeated = False
        self.valid = True

    @staticmethod
    def output_name(function: Any) -> str | None:
        if "atomic_add" not in function.__code__.co_names:
            return None
        from model_preflight.checks.source.triton import paired_atomic_output

        try:
            definition = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        except (OSError, TypeError, SyntaxError, IndexError):
            return None
        if not isinstance(definition, ast.FunctionDef):
            return None
        return paired_atomic_output(definition)

    @classmethod
    def prepare(cls, output: Any,
                zeroed: weakref.WeakValueDictionary[int, Any]) -> _PairedAdd | None:
        import torch

        from model_preflight.checks.source.triton import _MAX_ATOMIC_PROGRAMS

        if (type(output) is not torch.Tensor or output.device.type != "cpu"
                or zeroed.pop(id(output), None) is not output
                or output.dtype != torch.float32 or output.layout != torch.strided
                or not output.is_contiguous() or not 0 < output.numel() <= _MAX_ATOMIC_PROGRAMS // 2
                or torch.count_nonzero(output).item()):
            return None
        return cls(output)

    def record(self, address: int, value: float) -> bool:
        offset = address - self.output.data_ptr()
        if not self.valid or not 0 <= offset < self.output.numel() * 4 or not math.isfinite(value):
            return False
        terms = self.terms.setdefault(offset // 4, [])
        if len(terms) >= 3:
            return False
        self.repeated |= bool(terms)
        terms.append(value)
        return True

    def verify(self, launch: dict[str, Any]) -> None:
        import torch

        from model_preflight.checks.source.triton import _MAX_ATOMIC_PROGRAMS

        count = self.output.numel()
        programs = math.prod(launch["grid"])
        writers, remainder = divmod(programs, count)
        if (not self.valid or programs > _MAX_ATOMIC_PROGRAMS or remainder or writers not in {2, 3}
                or any(len(self.terms.get(i, [])) != writers for i in range(count))):
            raise OperatorCoverageIncomplete(
                "Triton atomic_add requires two or three independent writers")
        terms = self.output.new_tensor([self.terms[i] for i in range(count)]).unbind(1)
        actual = self.output.reshape(-1).view(torch.int32)
        for order in itertools.permutations(terms):
            total = torch.zeros_like(order[0])
            for term in order:
                total = total + term
            if not torch.isfinite(total).all() or not torch.equal(total.view(torch.int32), actual):
                raise OperatorCoverageIncomplete("Triton atomic_add order is not proven invariant")
        launch["paired_atomic_add" if writers == 2 else "bounded_atomic_add"] = {
            "addresses": count, "updates_per_address": writers, "initial_value": 0,
            "cpu_orders": "BOTH_BITWISE_MATCH" if writers == 2 else "ALL_SIX_BITWISE_MATCH",
            "gpu_concurrency": "NOT_VALIDATED"}


class _InterpreterSession:
    def __init__(self, declarations: dict[str, Any], functions: dict[str, Any],
                 evidence: dict[str, Any]) -> None:
        import triton
        from triton.runtime.interpreter import InterpretedFunction

        if triton.__version__ != "3.6.0":
            raise OperatorCoverageIncomplete("guarded Triton interpretation requires version 3.6.0")
        if os.environ.get("TRITON_INTERPRET") != "1":
            raise OperatorCoverageIncomplete("TRITON_INTERPRET=1 must precede candidate imports")
        self.builtin_helpers = _prepare_builtin_helpers()
        self.declarations = declarations
        self.receipt: dict[str, Any] | None = None
        self.reference_execution = False
        self.bounds: list[tuple[int, int]] = []
        self.launch: dict[str, Any] | None = None
        self.paired: _PairedAdd | None = None
        self.pair_outputs: dict[Any, str] = {}
        self.zeroed: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
        self.outputs: dict[str, list[Any]] = {}
        self.input_bounds: dict[int, list[tuple[int, int]]] = {}
        self.kernels: dict[Any, str] = {}
        for declaration in declarations.values():
            for reference in declaration["triton"]["kernels"]:
                function = functions.get("kernel:" + reference)
                if function is None or not isinstance(_leaf(function), InterpretedFunction):
                    raise OperatorCoverageIncomplete(
                        f"declared Triton kernel {reference} is not an interpreted function")
                leaf = _leaf(function)
                if leaf in self.kernels and self.kernels[leaf] != reference:
                    raise OperatorCoverageIncomplete("Triton kernel aliases are not supported")
                self.kernels[leaf] = reference
                output = _PairedAdd.output_name(leaf.fn)
                if output is not None:
                    self.pair_outputs[leaf] = output
        evidence["triton_interpreter"] = {
            "version": triton.__version__, "execution": "CPU_INTERPRETER",
            "cuda_execution": "NOT_RUN", "cuda_equivalence": "NOT_ESTABLISHED",
            "memory_guard": "CPU_STORAGE_BYTE_BOUNDS",
            "bfloat16": "BF16_STORAGE_WITH_BOUNDED_ROUNDED_ARITHMETIC",
            "atomics": "DISJOINT_INT32_FLOAT32_OR_VERIFIED_PAIRED_FLOAT32_ADD",
            "device_precision_and_concurrency": "NOT_VALIDATED",
        }

    @contextmanager
    def observe_zero_outputs(self, declaration: dict[str, Any]) -> Any:
        if not any(self.kernels[fn] in declaration["triton"]["kernels"]
                   for fn in self.pair_outputs):
            yield
            return
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        # An empty allocation can coincidentally contain zeros. Require the actual
        # tensor returned by a zero factory in this operator invocation.
        zeroed = self.zeroed

        class ObserveZeros(TorchDispatchMode):  # type: ignore[no-untyped-call]
            def __torch_dispatch__(self, func: Any, types: Any, args: Any = (),
                                   kwargs: Any = None) -> Any:
                result = func(*args, **(kwargs or {}))
                if func in {torch.ops.aten.zeros.default, torch.ops.aten.zeros_like.default}:
                    zeroed[id(result)] = result
                return result

        try:
            with ObserveZeros():  # type: ignore[no-untyped-call]
                yield
        finally:
            zeroed.clear()

    def kernel(self, function: Any) -> tuple[str, dict[str, Any]]:
        if self.reference_execution:
            raise OperatorCoverageIncomplete("CPU references cannot launch Triton kernels")
        reference = self.kernels.get(_leaf(function))
        if reference is None or self.receipt is None:
            raise OperatorCoverageIncomplete("an undeclared Triton kernel was executed")
        declaration = self.declarations[self.receipt["name"]]
        if reference not in declaration["triton"]["kernels"]:
            raise OperatorCoverageIncomplete("Triton kernel is not declared for this operator")
        return reference, declaration["triton"].get("configurations", {}).get(reference, {})

    def register_storages(self, values: Any) -> None:
        import torch

        if isinstance(values, dict):
            for value in values.values():
                self.register_storages(value)
        elif isinstance(values, (tuple, list)):
            for value in values:
                self.register_storages(value)
        elif isinstance(values, torch.Tensor):
            if values.device.type != "cpu" or values.layout != torch.strided:
                raise OperatorCoverageIncomplete(
                    "Triton launch requires strided CPU tensor storage")
            storage = values.untyped_storage()
            self.bounds.append((storage.data_ptr(), storage.data_ptr() + storage.nbytes()))
        elif hasattr(values, "data_ptr") or hasattr(values, "base"):
            raise OperatorCoverageIncomplete(
                "Triton tensor wrappers and descriptors are unsupported")

    def memory_access(self, pointers: Any, mask: Any, *, store: bool) -> None:
        import numpy as np
        import triton.language as tl
        from triton.runtime.interpreter import _get_np_dtype

        scalar = pointers.dtype.scalar
        if (not isinstance(scalar, tl.pointer_type)
                or isinstance(scalar.element_ty, tl.pointer_type)):
            raise OperatorCoverageIncomplete("indirect Triton pointers are unsupported")
        element = scalar.element_ty
        if str(element).startswith("fp8"):
            raise OperatorCoverageIncomplete(f"Triton interpreter dtype {element} is unsupported")
        width = np.dtype(_get_np_dtype(element)).itemsize
        addresses, masks = np.broadcast_arrays(pointers.data, mask.data)
        active = addresses[masks.astype(bool)]
        if not active.size:
            return
        valid = np.zeros(active.shape, dtype=bool)
        for low, high in self.bounds:
            if high - low >= width:
                valid |= (active >= low) & (active <= high - width)
        if not valid.all() or (active % width != 0).any():
            operation = "store" if store else "load"
            raise TritonContractError(
                f"Triton {operation} exceeds known CPU storage bounds or is misaligned")
        if store:
            for low, high in self.input_bounds.get(id(self.receipt), []):
                if ((active >= low) & (active < high)).any():
                    raise TritonContractError("Triton implementations must not mutate their inputs")
        elif self.paired is not None:
            # A contribution must not read the evolving output, even through an alias.
            inputs = self.input_bounds.get(id(self.receipt), [])
            if not any(((active >= lo) & (active <= hi - width)).all() for lo, hi in inputs):
                self.paired.valid = False

    @contextmanager
    def instrumentation(self) -> Any:
        from triton.runtime import interpreter as runtime  # type: ignore[import-untyped]
        from triton.runtime.autotuner import Autotuner
        from triton.runtime.errors import InterpreterError  # type: ignore[import-untyped]

        original_run = runtime.InterpretedFunction.run
        original_call = runtime.InterpretedFunction.__call__
        original_init = runtime.GridExecutor._init_args_hst
        original_load = runtime.InterpreterBuilder.create_masked_load
        original_store = runtime.InterpreterBuilder.create_masked_store
        original_grid = runtime.InterpreterBuilder.set_grid_dim
        original_atomic = runtime.InterpreterBuilder.create_atomic_rmw
        original_lang_core = runtime._patch_lang_core
        original_autotune = Autotuner.run
        session = self
        atomic_targets: dict[int, set[int]] = {}

        def interpret(function: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return function(*args, **kwargs)
            except InterpreterError as exc:
                cause: BaseException | None = exc
                while cause is not None:
                    if isinstance(cause, (TritonContractError, OperatorCoverageIncomplete)):
                        raise cause from exc
                    if isinstance(cause, NotImplementedError):
                        raise OperatorCoverageIncomplete(str(cause)) from exc
                    cause = cause.__cause__
                raise

        def run(function: Any, *args: Any, **kwargs: Any) -> Any:
            reference, pinned = session.kernel(function)
            assert session.receipt is not None
            bound = inspect.signature(function.fn).bind_partial(
                *args, **{key: value for key, value in kwargs.items() if key in function.arg_names})
            for key, value in pinned.items():
                if key not in function.arg_names and key not in {
                    "num_warps", "num_stages", "num_ctas", "maxnreg", "enable_fp_fusion",
                }:
                    raise OperatorCoverageIncomplete(f"unsupported Triton launch option {key}")
                actual = bound.arguments.get(key, kwargs.get(key, value))
                if actual != value:
                    raise TritonContractError(f"Triton launch configuration differs for {key}")
                if key not in bound.arguments:
                    kwargs[key] = value
            if kwargs.get("warmup"):
                raise OperatorCoverageIncomplete("Triton warmup is not numerical execution")
            launch: dict[str, Any] = {
                "kernel": reference, "configuration": {}, "completed": False,
                "phase": "backward" if session.receipt.get("backward_started") else "forward"}
            atomic_targets[id(launch)] = set()
            for key, value in {**bound.arguments, **kwargs}.items():
                if key not in {"grid", "warmup"} and isinstance(value, (str, bool, int, float)):
                    launch["configuration"][key] = value
            session.receipt["kernel_launches"].append(launch)
            previous = session.bounds, session.launch, session.paired
            session.bounds, session.launch = [], launch
            try:
                output_name = session.pair_outputs.get(function)
                session.paired = None
                if output_name is not None:
                    output = bound.arguments.get(output_name)
                    session.paired = _PairedAdd.prepare(output, session.zeroed)
                result = interpret(original_run, function, *args, **kwargs)
                if session.paired is not None and session.paired.repeated:
                    session.paired.verify(launch)
                launch["completed"] = True
                return result
            finally:
                atomic_targets.pop(id(launch), None)
                session.bounds, session.launch, session.paired = previous

        def device_call(function: Any, *args: Any, **kwargs: Any) -> Any:
            builtin = session.builtin_helpers.get(id(function))
            if builtin is not None:
                if (function is not builtin["function"] or function.fn is not builtin["original"]
                        or function.fn.__code__ is not builtin["code"]
                        or function.rewriter is not builtin["rewriter"]
                        or function.rewriter.fn is not builtin["original"]):
                    raise OperatorCoverageIncomplete("a trusted Triton builtin helper changed")
                if (session.reference_execution or session.receipt is None
                        or session.launch is None):
                    raise OperatorCoverageIncomplete(
                        "Triton builtin helpers require an active declared kernel launch")
                call = {key: builtin[key] for key in ("helper", "source", "version")}
                call["enclosing_kernel"] = session.launch["kernel"]
                calls = session.receipt.setdefault("builtin_helper_calls", [])
            else:
                reference, _ = session.kernel(function)
                assert session.receipt is not None
                call = {"kernel": reference}
                calls = session.receipt.setdefault("device_function_calls", [])
            call.update(completed=False,
                        phase="backward" if session.receipt.get("backward_started") else "forward")
            calls.append(call)
            result = interpret(original_call, function, *args, **kwargs)
            call["completed"] = True
            return result

        def init_args(executor: Any, args: Any, kwargs: Any) -> Any:
            session.register_storages((args, kwargs))
            result = original_init(executor, args, kwargs)
            session.register_storages(result)
            return result

        def load(builder: Any, pointers: Any, mask: Any, *args: Any, **kwargs: Any) -> Any:
            session.memory_access(pointers, mask, store=False)
            return original_load(builder, pointers, mask, *args, **kwargs)

        def store(builder: Any, pointers: Any, value: Any, mask: Any,
                  *args: Any, **kwargs: Any) -> Any:
            session.memory_access(pointers, mask, store=True)
            if session.paired is not None:
                session.paired.valid = False
            return original_store(builder, pointers, value, mask, *args, **kwargs)

        def patch_lang_core(lang: Any, scope: Any) -> None:
            import numpy as np

            original_lang_core(lang, scope)
            original_range = lang.range

            def scalar(value: Any) -> Any:
                if not isinstance(value, lang.tensor):
                    return value
                # Triton 3.6 stores grid scalars in one-element arrays. NumPy 2.4
                # rejects int(array), even for these scalar tensor handles.
                data = value.handle.data
                if (value.type.is_block() or value.dtype != lang.int32
                        or data.dtype != np.int32 or data.size != 1):
                    raise OperatorCoverageIncomplete("tl.range requires scalar int32 bounds")
                return data.item()

            def runtime_range(arg1: Any, arg2: Any = None, step: Any = None, **kw: Any) -> Any:
                stride = scalar(step)
                if isinstance(step, lang.tensor) and stride <= 0:
                    raise OperatorCoverageIncomplete("tl.range requires positive runtime steps")
                return original_range(scalar(arg1), scalar(arg2), stride, **kw)

            scope.set_attr(lang, "range", runtime_range)

        def grid(builder: Any, *dimensions: Any) -> Any:
            if session.launch is not None:
                session.launch["grid"] = [int(value) for value in dimensions]
                if any(value <= 0 for value in dimensions):
                    raise OperatorCoverageIncomplete(
                        "Triton launch grid executes no kernel programs")
            return original_grid(builder, *dimensions)

        def atomic_add(builder: Any, operation: Any, pointers: Any, value: Any,
                       mask: Any, semantics: Any, scope: Any) -> Any:
            import numpy as np
            import triton.language as tl
            from triton._C.libtriton import ir  # type: ignore[import-untyped]

            if (operation not in {ir.ATOMIC_OP.ADD, ir.ATOMIC_OP.FADD}
                    or value.dtype.scalar not in {tl.int32, tl.float32}
                    or session.launch is None or session.receipt is None):
                raise OperatorCoverageIncomplete(
                    "Triton atomics require a declared int32 or float32 atomic_add launch")
            session.memory_access(pointers, mask, store=True)
            addresses, masks = np.broadcast_arrays(pointers.data, mask.data)
            active = addresses[masks.astype(bool)]
            targets = {int(address) for address in active.flat}
            previous = atomic_targets[id(session.launch)]
            pair = session.paired
            if pair is not None:
                pair.valid = (pair.valid and operation == ir.ATOMIC_OP.FADD
                              and scope == ir.MEM_SYNC_SCOPE.GPU and addresses.size == 1
                              # Comparison handles can retain the operand's Triton dtype.
                              and masks.dtype == np.bool_
                              and active.size == 1 and value.data.size == 1
                              and pair.record(int(active.item()), float(value.data.item())))
            if (len(targets) != active.size
                    or previous.intersection(targets) and (pair is None or not pair.valid)):
                raise OperatorCoverageIncomplete(
                    "Triton atomic_add repeated output addresses require concurrency validation")
            if len(previous) + len(targets) > 65536:
                raise OperatorCoverageIncomplete("Triton atomic_add exceeds bounded address budget")
            previous.update(targets)
            result = original_atomic(builder, operation, pointers, value, mask, semantics, scope)
            session.receipt.setdefault("atomic_operations", []).append({
                "operation": "atomic_add", "dtype": str(value.dtype.scalar),
                "active_addresses": len(targets), "semantics": str(semantics),
                "scope": str(scope), "gpu_concurrency": "NOT_VALIDATED"})
            return result

        def autotune(function: Any, *args: Any, **kwargs: Any) -> Any:
            _, pinned = session.kernel(function)
            if len(function.configs) > 1 and not pinned:
                raise OperatorCoverageIncomplete(
                    "multi-config Triton autotune requires a pinned config")
            matches = [config for config in function.configs
                       if all(config.all_kwargs().get(key) == value
                              for key, value in pinned.items())]
            if len(matches) != 1:
                raise OperatorCoverageIncomplete(
                    "pinned Triton config must select one declared config")
            if matches[0].ir_override is not None:
                raise OperatorCoverageIncomplete("Triton IR overrides cannot be CPU interpreted")
            configs = function.configs
            function.configs = matches
            try:
                return original_autotune(function, *args, **kwargs)
            finally:
                function.configs = configs

        def unsupported(*args: Any, **kwargs: Any) -> Any:
            raise OperatorCoverageIncomplete(
                "Triton atomics, descriptors, indirect pointers and external assembly "
                "are unsupported")

        with ExitStack() as stack:
            for owner, name, replacement in [
                (runtime.InterpretedFunction, "run", run),
                (runtime.InterpretedFunction, "__call__", device_call),
                (runtime.GridExecutor, "_init_args_hst", init_args),
                (runtime, "_patch_lang_core", patch_lang_core),
                (runtime.InterpreterBuilder, "create_masked_load", load),
                (runtime.InterpreterBuilder, "create_masked_store", store),
                (runtime.InterpreterBuilder, "set_grid_dim", grid),
                (runtime.InterpreterBuilder, "create_atomic_rmw", atomic_add),
                (Autotuner, "run", autotune),
            ]:
                stack.enter_context(patch.object(owner, name, replacement))
            for name in ("create_atomic_cas", "create_int_to_ptr",
                         "create_make_tensor_descriptor", "create_descriptor_load",
                         "create_descriptor_store", "create_descriptor_gather",
                         "create_descriptor_scatter", "create_inline_asm",
                         "create_extern_elementwise"):
                stack.enter_context(patch.object(runtime.InterpreterBuilder, name, unsupported))
            from model_preflight.execution.triton_bfloat16 import bfloat16_interpreter

            stack.enter_context(bfloat16_interpreter(runtime))
            yield


@contextmanager
def triton_operator_context(declarations: dict[str, Any], selected_functions: dict[str, Any],
                            evidence: dict[str, Any]) -> Any:
    """Install worker-scoped guards through real forward and backward execution."""
    declarations = {name: value for name, value in declarations.items()
                    if value.get("backend") == "triton"}
    if not declarations:
        yield
        return
    if _ACTIVE.get() is not None:
        raise TritonInterpreterInfrastructureError(
            "nested Triton interpreter sessions are unsupported")
    try:
        session = _InterpreterSession(declarations, selected_functions, evidence)
    except ImportError as exc:
        raise OperatorCoverageIncomplete("Triton interpreter is unavailable") from exc
    token = _ACTIVE.set(session)
    try:
        with session.instrumentation():
            yield
    finally:
        _ACTIVE.reset(token)


def build_triton_operator(name: str, declaration: dict[str, Any], implementation: Any,
                          reference: Any, receipts: list[Any]) -> Any:
    from model_preflight.execution.submission_operators import _inputs

    def execute(*args: Any) -> Any:
        import torch

        session = _ACTIVE.get()
        if session is None:
            raise OperatorCoverageIncomplete("Triton execution requires its guarded worker context")
        _inputs(declaration, args, abstract=False)
        receipt = {
            "name": name, "implementation": declaration["implementation"],
            "cpu_reference": declaration["cpu_reference"], "execution": "TRITON_CPU_INTERPRETER",
            "implementation_execution": "CPU_INTERPRETER", "cuda_execution": "NOT_RUN",
            "cuda_equivalence": "NOT_ESTABLISHED", "numerical_execution": False,
            "grad_enabled": torch.is_grad_enabled(), "kernel_launches": [],
            "required_input_gradients": list(declaration["gradient_inputs"]),
            "observed_input_gradients": [], "gradient_comparisons": [],
            "inputs": [{"shape": list(value.shape), "dtype": str(value.dtype),
                        "stride": list(value.stride()), "storage_offset": value.storage_offset(),
                        "requires_grad": value.requires_grad} for value in args],
        }
        receipts.append(receipt)
        actual_inputs = _copy_inputs(args, connect=True)
        reference_inputs = _copy_inputs(args, connect=False)
        session.input_bounds[id(receipt)] = [
            (value.untyped_storage().data_ptr(),
             value.untyped_storage().data_ptr() + value.untyped_storage().nbytes())
            for value in actual_inputs]
        snapshots = [(_storage_bytes(value).clone(), _input_state(value))
                     for value in actual_inputs]
        reference_snapshots = [(_storage_bytes(value).clone(), _input_state(value))
                               for value in reference_inputs]
        previous = session.receipt
        session.receipt = receipt
        try:
            with session.observe_zero_outputs(declaration):
                result = implementation(*actual_inputs)
            for value, (before, state) in zip(actual_inputs, snapshots, strict=True):
                if _input_state(value) != state or not torch.equal(_storage_bytes(value), before):
                    raise TritonContractError("Triton implementations must not mutate their inputs")
            _check_output(result, args, declaration)
            session.reference_execution = True
            try:
                expected = reference(*reference_inputs)
            finally:
                session.reference_execution = False
            for value, (before, state) in zip(reference_inputs, reference_snapshots, strict=True):
                if _input_state(value) != state or not torch.equal(_storage_bytes(value), before):
                    raise TritonContractError("CPU references must not mutate their inputs")
            _check_output(expected, args, declaration)
            _compare(result, expected, declaration, "output")
        finally:
            session.receipt = previous
        receipt["numerical_execution"] = True
        receipt["output_comparison"] = "MATCH"
        receipt["output"] = {"shape": list(result.shape), "dtype": str(result.dtype)}
        required = declaration["gradient_inputs"] if torch.is_grad_enabled() else []
        gradients: dict[int, Any] = {}
        if required:
            if (not result.requires_grad or not expected.requires_grad
                    or any(not actual_inputs[index].requires_grad for index in required)):
                raise OperatorCoverageIncomplete(
                    "declared Triton gradients require an ordinary autograd graph")

            def output_gradient(gradient: Any) -> None:
                session.receipt = receipt
                receipt["backward_started"] = True
                session.reference_execution = True
                try:
                    values = torch.autograd.grad(
                        expected, [reference_inputs[index] for index in required],
                        gradient, retain_graph=True, allow_unused=True)
                finally:
                    session.reference_execution = False
                for value, (before, state) in zip(
                    reference_inputs, reference_snapshots, strict=True,
                ):
                    if (_input_state(value) != state
                            or not torch.equal(_storage_bytes(value), before)):
                        raise TritonContractError(
                            "CPU reference backward must not mutate its inputs")
                for index, value in zip(required, values, strict=True):
                    if value is None:
                        raise TritonContractError("CPU reference omitted a declared input gradient")
                    gradients[index] = value

            result.register_hook(output_gradient)
            for index in required:
                def input_gradient(gradient: Any, _index: int = index) -> None:
                    if _index not in gradients:
                        raise OperatorCoverageIncomplete(
                            "Triton input gradient has no observed output VJP")
                    _compare(gradient, gradients[_index], declaration, "gradient")
                    if _index not in receipt["observed_input_gradients"]:
                        receipt["observed_input_gradients"].append(_index)
                        receipt["gradient_comparisons"].append(_index)
                    for value, (before, state) in zip(actual_inputs, snapshots, strict=True):
                        if (_input_state(value) != state
                                or not torch.equal(_storage_bytes(value), before)):
                            raise TritonContractError("Triton backward must not mutate its inputs")

                actual_inputs[index].register_hook(input_gradient)
        session.outputs.setdefault(name, []).append((result, result.detach().clone()))
        return result

    return execute


def validate_triton_entrypoint_outputs(outputs: Any) -> None:
    """Require standalone entrypoints to return the operator results actually checked."""
    session = _ACTIVE.get()
    if session is None:
        raise OperatorCoverageIncomplete("Triton execution requires its guarded worker context")
    for name, declaration in session.declarations.items():
        matches = [snapshot for value, snapshot in session.outputs.get(name, [])
                   if value is outputs.get(name)]
        if not matches:
            raise TritonContractError(
                f"standalone output {name} was not returned by its declared operator")
        _compare(outputs[name], matches[-1], declaration, "entrypoint output")
