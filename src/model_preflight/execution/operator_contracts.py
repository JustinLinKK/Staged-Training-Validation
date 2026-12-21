"""Checker-owned metadata contracts, scoped to one abstract worker invocation."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeAlias
from unittest.mock import PropertyMock, patch


class ContractViolation(Exception):
    pass


def cuda_environment_unavailable(exception: BaseException) -> bool:
    if isinstance(exception, ModuleNotFoundError):
        return (exception.name or "").split(".")[0] in {
            "flash_attn", "bitsandbytes", "transformer_engine", "triton",
        }
    message = str(exception).lower()
    return isinstance(exception, (RuntimeError, AssertionError, ImportError, OSError)) and any(
        term in message for term in (
            "torch not compiled with cuda enabled", "found no nvidia driver",
            "pytorch is not linked with support for cuda devices",
            "no cuda gpus are available", "cuda driver version is insufficient",
            "libcudart.so", "libcuda.so", "cuda_home environment variable is not set",
        )
    )


def _fixture_batch_sizes(data: Any, batch_sizes: Any) -> tuple[int, ...]:
    import torch
    from torch.utils._python_dispatch import _disable_current_modes

    values = getattr(batch_sizes, "_preflight_cpu_value", None)
    if values is None:
        raise NotImplementedError("packed sequence requires exact CPU fixture batch sizes")
    if (batch_sizes.device.type != "cpu" or batch_sizes.dtype != torch.int64
            or batch_sizes.ndim != 1):
        raise ContractViolation("packed batch_sizes must be a CPU int64 vector")
    with _disable_current_modes():
        sizes = tuple(values.tolist())
    if (not sizes or sizes[-1] <= 0 or any(a < b for a, b in zip(sizes, sizes[1:], strict=False))
            or sum(sizes) != data.shape[0]):
        raise ContractViolation("packed batch_sizes must be positive, nonincreasing and match data")
    return sizes


@contextmanager
def fixture_value_contracts(used: list[str]) -> Iterator[None]:
    """Propagate exact integer fixture values on CPU, never model numerics.

    Only deterministic integer operations are evaluated. Unsupported aliases or
    writes fail closed so a later shape cannot use stale fixture values.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
    from torch.utils._pytree import tree_flatten, tree_map

    supported = {
        "aten.detach.default", "aten.alias.default", "aten.clone.default",
        "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default",
        "aten.slice.Tensor", "aten.select.int", "aten.unsqueeze.default",
        "aten.squeeze.dim", "aten.squeeze.default", "aten.transpose.int",
        "aten.permute.default", "aten.expand.default", "aten._to_copy.default",
        "aten.ne.Scalar", "aten.eq.Scalar", "aten.lt.Scalar", "aten.ge.Scalar",
        "aten.gt.Scalar", "aten.le.Scalar",
        "aten.bitwise_and.Tensor", "aten.bitwise_not.default",
        "aten.sum.dim_IntList", "aten.clamp_min.default", "aten.remainder.Scalar",
        "aten.cat.default", "aten.constant_pad_nd.default", "aten.sort.default",
        "aten.index.Tensor", "aten.index_select.default", "aten.nonzero.default",
        "aten.sub_.Tensor", "aten.copy_.default",
    }

    def value(tensor: Any) -> Any:
        return getattr(tensor, "_preflight_cpu_value", None)

    def fake_value(cpu: Any, reference: Any, device: Any = None) -> Any:
        output: Any = torch.empty_strided(cpu.shape, cpu.stride(), dtype=cpu.dtype,
                                         device=device or reference.device)
        output._preflight_cpu_value = cpu
        return output

    def sparse_value(indices: Any, values: Any, size: Any, device: Any,
                     coalesced: bool | None = None) -> Any:
        # Zero values are used only to ask native CPU COO code for index
        # validation/coalescing. Numerical values never leave FakeTensor mode.
        with _disable_current_modes():
            proxy = torch.sparse_coo_tensor(
                indices, torch.zeros(values.shape, dtype=values.dtype, device="cpu"), size,
                is_coalesced=coalesced, check_invariants=True, device="cpu")
            metadata = torch.sparse_coo_tensor(
                torch.empty(indices.shape, dtype=torch.int64, device="meta"),
                torch.empty(values.shape, dtype=values.dtype, device="meta"), size,
                is_coalesced=proxy.is_coalesced(), device="meta",
                requires_grad=torch.is_grad_enabled() and values.requires_grad)
            output: Any = FakeTensor(values.fake_mode, metadata, device)
            output._preflight_cpu_indices = proxy._indices()
            output._preflight_fixture_nnz = indices.shape[1]
        return output

    class FixtureValues(TorchDispatchMode):  # type: ignore[no-untyped-call]
        def __init__(self) -> None:
            super().__init__()  # type: ignore[no-untyped-call]

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (),
                               kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            name = str(func)
            flat, _ = tree_flatten((args, kwargs))
            tensors = [t for t in flat if isinstance(t, torch.Tensor)]
            tracked = [t for t in tensors if value(t) is not None]
            sparse: list[Any] = [t for t in tensors if getattr(t, "_preflight_cpu_indices", None)
                                 is not None]
            if sparse and func._schema.is_mutable:
                raise NotImplementedError("mutation of fixture COO metadata is unsupported")
            if sparse and name in {"aten.detach.default", "aten.alias.default"}:
                output = func(*args, **kwargs)
                output._preflight_cpu_indices = sparse[0]._preflight_cpu_indices
                output._preflight_fixture_nnz = sparse[0]._preflight_fixture_nnz
                return output
            if name in {"aten.indices.default", "aten._indices.default"}:
                indices = getattr(args[0], "_preflight_cpu_indices", None)
                if indices is not None:
                    output = func(*args, **kwargs)
                    output._preflight_cpu_value = indices
                    output._preflight_value_readonly = True
                    return output
            if name == "aten._sparse_coo_tensor_with_dims_and_tensors.default":
                indices = value(args[3])
                if indices is not None:
                    if args[0] != 2 or args[1] != 0 or kwargs.get("pin_memory"):
                        raise NotImplementedError("fixture COO requires two sparse dimensions")
                    if kwargs.get("dtype", args[4].dtype) != args[4].dtype:
                        raise NotImplementedError("fixture COO dtype conversion is unsupported")
                    output = sparse_value(indices, args[4], args[2],
                                          torch.device(kwargs.get("device", args[4].device)),
                                          kwargs.get("is_coalesced"))
                    used.append("fixture-values:validated-coo-indices")
                    return output
            if name == "aten._coalesce.default":
                indices = getattr(args[0], "_preflight_cpu_indices", None)
                if indices is not None:
                    with _disable_current_modes():
                        proxy = torch.sparse_coo_tensor(
                            indices, torch.zeros(args[0]._nnz(), device="cpu"),
                            args[0].shape, check_invariants=True, device="cpu").coalesce()
                        coalesced_indices, nnz = proxy.indices(), proxy._nnz()
                    values = torch.empty(nnz, dtype=args[0].dtype,
                                         device=args[0].device,
                                         requires_grad=torch.is_grad_enabled()
                                         and args[0].requires_grad)
                    return sparse_value(coalesced_indices, values, args[0].shape,
                                        args[0].device, True)
            if name == "aten._local_scalar_dense.default" and tracked:
                with _disable_current_modes():
                    result = func(value(args[0]))
                used.append("fixture-values:integer-scalar-guard")
                return result
            if name == "aten.index_select.default" and value(args[2]) is not None:
                with _disable_current_modes():
                    indices = value(args[2])
                    invalid = ((indices < 0) | (indices >= args[0].shape[args[1]])).any().item()
                if invalid:
                    raise ContractViolation("fixture index_select index is out of bounds")
            if name in {"aten._pack_padded_sequence.default",
                        "aten._pad_packed_sequence.default"} and value(args[1]) is not None:
                if args[1].device.type != "cpu":
                    raise ContractViolation("packed sequence lengths/batch_sizes must be on CPU")
                if name == "aten._pack_padded_sequence.default" and args[0].ndim < 2:
                    raise ContractViolation("packed input must have at least two dimensions")
                if name == "aten._pad_packed_sequence.default":
                    _fixture_batch_sizes(args[0], args[1])
                with _disable_current_modes():
                    if name == "aten._pack_padded_sequence.default":
                        shape = (*args[0].shape[:2], 1 if args[0].numel() else 0)
                        proxy = torch.empty(shape, dtype=args[0].dtype, device="cpu")
                    else:
                        proxy = torch.empty((args[0].shape[0], 1), dtype=args[0].dtype,
                                            device="cpu")
                    data, integers = func(proxy, value(args[1]), *args[2:], **kwargs)
                shape = ((*data.shape[:-1], *args[0].shape[2:])
                         if name == "aten._pack_padded_sequence.default" else
                         (*data.shape[:-1], *args[0].shape[1:]))
                used.append(f"fixture-values:{name}")
                transposed = name == "aten._pad_packed_sequence.default" and args[2]
                allocation_shape = (shape[1], shape[0], *shape[2:]) if transposed else shape
                output = torch.empty(allocation_shape, dtype=args[0].dtype,
                                     device=args[0].device,
                                     requires_grad=torch.is_grad_enabled()
                                     and args[0].requires_grad)
                return (output.transpose(0, 1) if transposed else output,
                        fake_value(integers, args[1]))
            if tracked and name == "aten.index.Tensor" and value(args[0]) is None:
                # Replace only known boolean masks by their exact CPU nonzero
                # indices. The floating-point tensor remains wholly abstract.
                indices = []
                dimension = 0
                for index in args[1]:
                    if index is not None and index.dtype == torch.bool:
                        if value(index) is None:
                            return func(*args, **kwargs)
                        if index.ndim == 0:
                            raise NotImplementedError(
                                "scalar boolean fixture indexing is unsupported")
                        if tuple(index.shape) != tuple(
                            args[0].shape[dimension:dimension + index.ndim]
                        ):
                            raise ContractViolation("boolean index shape does not match tensor")
                        with _disable_current_modes():
                            coordinates = value(index).nonzero(as_tuple=True)
                        indices.extend(fake_value(c, index) for c in coordinates)
                        dimension += index.ndim
                    else:
                        if index is not None and value(index) is not None:
                            with _disable_current_modes():
                                extent = args[0].shape[dimension]
                                invalid = ((value(index) < -extent)
                                           | (value(index) >= extent)).any().item()
                            if invalid:
                                raise ContractViolation("fixture index is out of bounds")
                        indices.append(index)
                        dimension += 1
                used.append("fixture-values:boolean-index")
                return func(args[0], indices, **kwargs)
            if tracked and name in supported and all(value(t) is not None for t in tensors):
                if name == "aten.sort.default" and args[0].device.type != "cpu":
                    raise NotImplementedError(
                        "fixture sort indices require CPU execution; CUDA tie order is unverified")
                if func._schema.is_mutable and getattr(
                    args[0], "_preflight_value_readonly", False
                ):
                    raise NotImplementedError(
                        "mutation of integer CPU fixture values is unsupported")
                cpu_args = tree_map(lambda t: value(t) if isinstance(t, torch.Tensor) else t,
                                    args)
                cpu_kwargs = tree_map(lambda t: value(t) if isinstance(t, torch.Tensor) else t,
                                      kwargs)
                if "device" in cpu_kwargs:
                    cpu_kwargs["device"] = torch.device("cpu")
                with _disable_current_modes():
                    cpu_output = func(*cpu_args, **cpu_kwargs)
                if name in {"aten.nonzero.default", "aten.index.Tensor"}:
                    output = fake_value(cpu_output, args[0])
                else:
                    output = func(*args, **kwargs)
                    flat_output, _ = tree_flatten(output)
                    flat_cpu, _ = tree_flatten(cpu_output)
                    for result, cpu in zip(flat_output, flat_cpu, strict=True):
                        if (isinstance(result, FakeTensor) and not result.dtype.is_floating_point
                                and not result.dtype.is_complex):
                            tracked_result: Any = result
                            tracked_result._preflight_cpu_value = cpu
                            tracked_result._preflight_value_readonly = (
                                any(r.alias_info is not None for r in func._schema.returns)
                                and any(getattr(t, "_preflight_value_readonly", False)
                                        for t in tracked)
                            )
                used.append(f"fixture-values:{name}")
                return output
            if tracked and (func._schema.is_mutable or any(
                result.alias_info is not None for result in func._schema.returns
            )):
                raise NotImplementedError(f"unsupported fixture-value alias or mutation: {name}")
            return func(*args, **kwargs)

    original_invert = torch.nn.utils.rnn.invert_permutation
    original_pad = torch._VF._pad_packed_sequence

    def invert_permutation(permutation: Any) -> Any:
        if value(permutation) is None:
            return original_invert(permutation)
        with _disable_current_modes():
            cpu = value(permutation)
            if not torch.equal(cpu.sort().values, torch.arange(cpu.numel(), device="cpu")):
                raise NotImplementedError("fixture indices are not a permutation")
            result = original_invert(cpu)
        return fake_value(result, permutation)

    def pad_packed_sequence(*args: Any, **kwargs: Any) -> Any:
        if isinstance(args[0], FakeTensor) and value(args[1]) is not None:
            # This CompositeImplicitAutograd entry reads batch_sizes in C++
            # before Python dispatch, so intercept its public native binding.
            return FixtureValues().__torch_dispatch__(
                torch.ops.aten._pad_packed_sequence.default, (), args, kwargs)
        return original_pad(*args, **kwargs)

    with FixtureValues(), patch.object(torch.nn.utils.rnn, "invert_permutation",
                                       invert_permutation), \
            patch.object(torch._VF, "_pad_packed_sequence", pad_packed_sequence):
        yield


@contextmanager
def abstract_contracts(used: list[str] | None = None) -> Iterator[list[str]]:
    """No numerical reference is supplied: contract outputs are metadata only.

    Source: Dao-AILab/flash-attention, flash_attn_interface.py, flash_attn_func.
    Restrict to its basic dense Q/K/V interface; unsupported extensions stay unknown.
    """
    import torch
    from torch._subclasses import fake_tensor
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.utils._python_dispatch import TorchDispatchMode

    if not hasattr(fake_tensor, "init_gpu_context") or not hasattr(
        fake_tensor.FakeTensorMode, "avoid_device_init"
    ):
        raise NotImplementedError("target-device metadata tracing unsupported by this PyTorch")
    if used is None:
        used = []

    original_flatten = torch.nn.RNNBase.flatten_parameters
    original_gru = torch._VF.gru
    original_sparse_mm = torch.sparse.mm
    original_generator = torch.Generator
    generators_by_pointer: dict[int, Any] = {}

    if TYPE_CHECKING:
        GeneratorMeta: TypeAlias = type
    else:
        GeneratorMeta = type(original_generator)

    class GeneratorType(GeneratorMeta):
        def __instancecheck__(cls, instance: Any) -> bool:
            return isinstance(instance, original_generator)

    class MetadataGenerator(torch.Generator, metaclass=GeneratorType):
        _logical_device: Any

        def __new__(cls, device: Any = "cpu") -> Any:
            logical = torch.device(device)
            if logical.type != "cuda":
                return original_generator(device=logical)
            if torch.__version__.split("+")[0] != "2.11.0" or torch.version.hip is not None:
                raise NotImplementedError("CUDA generator metadata requires PyTorch 2.11.0")
            if logical.index not in {None, 0} or torch._guards.detect_fake_mode() is None:
                raise NotImplementedError("CUDA generator metadata requires FakeTensor cuda:0")
            constructor: Any = original_generator.__new__
            value = constructor(cls, device="cpu")
            value._logical_device = torch.device("cuda:0")
            pointer = getattr(value, "_cdata", None)
            if type(pointer) is not int:
                raise NotImplementedError(
                    "CUDA generator metadata cannot track this PyTorch binding")
            generators_by_pointer[pointer] = value
            return value

        @property
        def device(self) -> Any:
            return self._logical_device

        @device.setter
        def device(self, value: Any) -> None:
            raise AttributeError("generator device is read-only")

        def unavailable(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError("CUDA generator state and random values are not modeled")

        seed = initial_seed = get_state = set_state = unavailable
        get_offset = set_offset = clone_state = unavailable
        graphsafe_get_state = graphsafe_set_state = unavailable

    class GeneratorOperations(TorchDispatchMode):  # type: ignore[no-untyped-call]
        def __init__(self) -> None:
            super().__init__()  # type: ignore[no-untyped-call]

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (),
                               kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            generators = [value for value in [*args, *kwargs.values()]
                          if isinstance(value, original_generator)
                          and getattr(value, "_cdata", None) in generators_by_pointer]
            if generators:
                if func != torch.ops.aten.randperm.generator:
                    raise NotImplementedError(
                        "CUDA generator metadata only supports torch.randperm")
                device = torch.device(kwargs.get("device") or "cpu")
                if args[0] != 0 and (device.type != "cuda" or device.index not in {None, 0}):
                    raise ContractViolation("randperm output and generator devices must match")
                dtype = kwargs.get("dtype") or torch.int64
                limits = {torch.int64: 2**63, torch.float16: 2**11 + 1,
                          torch.float32: 2**24 + 1, torch.float64: 2**53 + 1}
                if (dtype not in {*limits, torch.bfloat16}
                        or kwargs.get("layout") not in {None, torch.strided}
                        or kwargs.get("pin_memory")):
                    raise NotImplementedError("unsupported CUDA randperm metadata options")
                # PyTorch 2.11 Randperm.cu excludes BF16 after the empty-output
                # shortcut; TensorFactories.h also checks exact float integers.
                if args[0] > 0 and dtype == torch.bfloat16:
                    raise ContractViolation(
                        "PyTorch 2.11.0 CUDA randperm does not support bfloat16")
                if args[0] > limits.get(dtype, 0):
                    raise ContractViolation("randperm size exceeds the output dtype's exact range")
                assert used is not None
                used.append("torch.Generator:randperm-metadata")
            return func(*args, **kwargs)

    def sparse_mm(*args: Any, **kwargs: Any) -> Any:
        if not any(isinstance(value, FakeTensor) for value in [*args, *kwargs.values()]):
            return original_sparse_mm(*args, **kwargs)
        if len(args) != 2 or kwargs or not all(isinstance(t, FakeTensor) for t in args):
            raise NotImplementedError("sparse metadata requires two positional FakeTensor inputs")
        left, right = args
        if left.layout != torch.sparse_coo or right.layout != torch.strided:
            raise NotImplementedError("sparse metadata only supports COO times dense")
        if getattr(left, "_preflight_fixture_nnz", None) != left._nnz():
            raise NotImplementedError("sparse metadata requires a validated CPU COO fixture")
        indices = getattr(left, "_preflight_cpu_indices", None)
        if indices is not None:
            from torch.utils._python_dispatch import _disable_current_modes

            with _disable_current_modes():
                torch.sparse_coo_tensor(
                    indices, torch.zeros(left._nnz(), device="cpu"), left.shape,
                    is_coalesced=left.is_coalesced(), check_invariants=True, device="cpu")
        if (left.ndim != 2 or left.sparse_dim() != 2 or right.ndim != 2
                or left.shape[1] != right.shape[0]):
            raise ContractViolation("sparse.mm expects compatible rank-2 COO and dense matrices")
        if left.device.type != "cuda" or left.device != right.device:
            raise ContractViolation("sparse.mm inputs must share the target CUDA device")
        dtypes = [value.dtype for value in args]
        if torch.is_autocast_enabled("cuda"):
            dtypes = [torch.get_autocast_dtype("cuda") if dtype in {
                torch.float16, torch.bfloat16, torch.float32,
            } else dtype for dtype in dtypes]
        if dtypes[0] != dtypes[1]:
            raise ContractViolation("sparse.mm input dtypes do not match")
        # PyTorch v2.11.0 SparseBlasLegacy.cpp dispatches only floating and
        # complex types for nonempty COO. Empty matrices bypass that kernel.
        if torch.__version__.split("+")[0] != "2.11.0" or torch.version.hip is not None:
            raise NotImplementedError("sparse CUDA metadata contract requires PyTorch 2.11.0")
        if dtypes[0] not in {torch.float32, torch.float64, torch.complex64, torch.complex128}:
            if left._nnz() > 0:
                raise ContractViolation(
                    f"PyTorch 2.11.0 CUDA COO sparse.mm does not support {dtypes[0]}")
            if dtypes[0] not in {torch.float16, torch.bfloat16}:
                raise NotImplementedError("unsupported empty sparse matrix dtype")
        assert used is not None
        used.append("torch.sparse.mm:coo-dense-metadata-pytorch-2.11.0")
        return torch.empty((left.shape[0], right.shape[1]), device=left.device, dtype=dtypes[0],
                           requires_grad=torch.is_grad_enabled() and
                           (left.requires_grad or right.requires_grad))

    def flatten_parameters(module: Any) -> Any:
        weights = module._flat_weights
        if (isinstance(module, torch.nn.GRU)
                and any(isinstance(weight, FakeTensor) for weight in weights)):
            if not all(isinstance(weight, FakeTensor) for weight in weights):
                raise NotImplementedError("mixed real/fake recurrent parameters")
            assert used is not None
            used.append("torch.nn.GRU.flatten_parameters:fake-storage-noop")
            return None
        return original_flatten(module)

    def gru(*args: Any, **kwargs: Any) -> Any:
        if args and isinstance(args[0], FakeTensor):
            packed = len(args) == 9 and isinstance(args[3], (list, tuple))
            hidden_index, weight_index = (2, 3) if packed else (1, 2)
            if len(args) != 9 or kwargs or not isinstance(args[weight_index], (list, tuple)):
                raise NotImplementedError("unsupported GRU metadata signature")
            try:
                from torch._decomp.decompositions import gru_impl, gru_impl_data
            except ImportError as error:
                raise NotImplementedError(
                    "GRU decomposition unavailable in this PyTorch") from error
            assert used is not None
            implementation = gru_impl_data if packed else gru_impl
            if packed:
                sizes = _fixture_batch_sizes(args[0], args[1])
                args = (args[0], sizes, *args[2:])
            used.append(f"torch._decomp.decompositions.{implementation.__name__}:metadata")
            if args[0].device.type == "cuda" and torch.is_autocast_enabled("cuda"):
                if torch.__version__.split("+")[0] != "2.11.0" or torch.version.hip is not None:
                    raise NotImplementedError("GRU CUDA autocast metadata requires PyTorch 2.11.0")
                if torch.backends.cudnn.enabled and not torch.backends.cudnn.is_available():  # type: ignore[no-untyped-call]
                    raise NotImplementedError("GRU CUDA autocast requires known cuDNN availability")
                if torch.backends.cudnn.enabled and any(
                    weight.dtype != args[weight_index][0].dtype for weight in args[weight_index]
                ):
                    raise ContractViolation("GRU weight scalar types do not match")
                # PyTorch 2.11 AutocastRNN.cpp hard-codes Half for cuDNN;
                # the native fused cell otherwise follows the autocast dtype.
                dtype = (torch.float16 if torch.backends.cudnn.enabled
                         else torch.get_autocast_dtype("cuda"))

                def cast(value: Any) -> Any:
                    return value.to(dtype) if value.dtype in {
                        torch.float16, torch.bfloat16, torch.float32,
                    } else value

                converted = list(args)
                converted[0] = cast(args[0])
                converted[hidden_index] = cast(args[hidden_index])
                converted[weight_index] = [cast(weight) for weight in args[weight_index]]
                args = tuple(converted)
            if args[0].device.type == "cuda":
                if any(value.dtype != args[0].dtype for value in
                       [args[hidden_index], *args[weight_index]]):
                    raise ContractViolation(
                        "GRU input, hidden state and parameter dtypes must match")
                with torch.autocast("cuda", enabled=False):
                    return implementation(*args)
            return implementation(*args)
        return original_gru(*args, **kwargs)

    def flash_attn_func(
        q: Any, k: Any, v: Any, dropout_p: float = 0.0,
        softmax_scale: float | None = None, causal: bool = False,
        window_size: tuple[int, int] = (-1, -1), softcap: float = 0.0,
        alibi_slopes: Any = None, deterministic: bool = False,
        return_attn_probs: bool = False,
    ) -> Any:
        if not all(isinstance(t, FakeTensor) for t in (q, k, v)):
            raise NotImplementedError("FlashAttention contract requires FakeTensors")
        if window_size != (-1, -1) or softcap or alibi_slopes is not None or return_attn_probs:
            raise NotImplementedError("unsupported FlashAttention contract options")
        if not all(t.ndim == 4 for t in (q, k, v)):
            raise ContractViolation("FlashAttention expects rank-4 Q, K and V")
        if (q.shape[0] != k.shape[0] or k.shape != v.shape
                or q.shape[3] != k.shape[3] or k.shape[2] <= 0
                or q.shape[2] % k.shape[2] != 0):
            raise ContractViolation("FlashAttention Q/K/V shapes are incompatible")
        if q.dtype not in (torch.float16, torch.bfloat16) or not q.dtype == k.dtype == v.dtype:
            raise ContractViolation("FlashAttention requires matching fp16 or bf16 Q/K/V")
        if q.device.type != "cuda" or not q.device == k.device == v.device:
            raise ContractViolation("FlashAttention requires Q/K/V on the same CUDA device")
        if not 0 <= dropout_p < 1:
            raise ContractViolation("FlashAttention dropout_p must be in [0, 1)")
        used.append("flash_attn.flash_attn_func:dense-metadata-v1")
        return torch.empty_like(q, requires_grad=torch.is_grad_enabled() and
                                any(t.requires_grad for t in (q, k, v)))

    def flash_attn_qkvpacked_func(qkv: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(qkv, FakeTensor):
            raise NotImplementedError("FlashAttention contract requires FakeTensors")
        if qkv.ndim != 5 or qkv.shape[2] != 3:
            raise ContractViolation("packed QKV must have shape [batch, sequence, 3, heads, dim]")
        used.append("flash_attn.flash_attn_qkvpacked_func:packed-metadata-v1")
        return flash_attn_func(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], *args, **kwargs)

    def flash_attn_kvpacked_func(q: Any, kv: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(kv, FakeTensor):
            raise NotImplementedError("FlashAttention contract requires FakeTensors")
        if kv.ndim != 5 or kv.shape[2] != 2:
            raise ContractViolation("packed KV must have shape [batch, sequence, 2, heads, dim]")
        used.append("flash_attn.flash_attn_kvpacked_func:packed-metadata-v1")
        return flash_attn_func(q, kv[:, :, 0], kv[:, :, 1], *args, **kwargs)

    def unknown(name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        assert used is not None
        used.append("flash_attn:metadata-import")
        if name == "flash_attn_func":
            return flash_attn_func
        if name == "flash_attn_qkvpacked_func":
            return flash_attn_qkvpacked_func
        if name == "flash_attn_kvpacked_func":
            return flash_attn_kvpacked_func
        raise NotImplementedError(f"no trusted FlashAttention contract for {name}")

    module = ModuleType("flash_attn")
    module.__path__ = []
    module.__spec__ = ModuleSpec("flash_attn", loader=None, is_package=True)
    module.__getattr__ = unknown  # type: ignore[method-assign]
    # The override applies only while fake execution is active. Real CPU checks
    # retain real imports and the actual availability result.
    with patch.dict(sys.modules, {"flash_attn": module,
                                  "flash_attn.flash_attn_interface": module}), \
            patch.object(torch.cuda, "is_available", return_value=True), \
            patch.object(torch.nn.RNNBase, "flatten_parameters", flatten_parameters), \
            patch.object(torch._VF, "gru", gru), \
            patch.object(torch.sparse, "mm", sparse_mm), \
            patch.object(torch, "Generator", MetadataGenerator), GeneratorOperations(), \
            fixture_value_contracts(used), \
            patch.object(fake_tensor.FakeTensorMode, "avoid_device_init",
                         new_callable=PropertyMock, return_value=True), \
            patch.object(fake_tensor, "init_gpu_context", return_value=None), \
            patch.object(torch.cuda, "_lazy_init", side_effect=NotImplementedError(
                "real CUDA initialization is forbidden during metadata tracing"
            )):
        yield used
