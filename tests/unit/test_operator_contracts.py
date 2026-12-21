import sys

import pytest
import torch

from model_preflight.execution.operator_contracts import (
    ContractViolation,
    abstract_contracts,
    cuda_environment_unavailable,
)
from model_preflight.execution.torch_compat import create_fake_tensor_mode


def test_contract_preserves_shape_device_and_restores_environment():
    available = torch.cuda.is_available
    original = sys.modules.get('flash_attn')
    initialized = torch.cuda.is_initialized()
    with create_fake_tensor_mode(), abstract_contracts() as used:
        from flash_attn import flash_attn_func

        q = torch.empty(2, 5, 4, 16, device='cuda', dtype=torch.float16)
        kv = torch.empty(2, 7, 2, 16, device='cuda', dtype=torch.float16)
        output = flash_attn_func(q, kv, kv)
        # Scalar constants in BatchNorm must not trigger real CUDA constant folding.
        with torch.device('cuda'):
            normalization = torch.nn.BatchNorm2d(4)
        assert normalization.num_batches_tracked.device.type == 'cuda'
        assert output.shape == q.shape and output.device == q.device
        assert 'flash_attn.flash_attn_func:dense-metadata-v1' in used
        assert torch.cuda.is_initialized() == initialized
    assert torch.cuda.is_available is available
    assert sys.modules.get('flash_attn') is original


def test_contract_rejects_mismatched_heads_and_leaves_unknown_options_unknown():
    with create_fake_tensor_mode(), abstract_contracts():
        from flash_attn import flash_attn_func

        q = torch.empty(2, 5, 3, 16, device='cuda', dtype=torch.float16)
        k = torch.empty(2, 5, 2, 16, device='cuda', dtype=torch.float16)
        with pytest.raises(ContractViolation):
            flash_attn_func(q, k, k)
        with pytest.raises(NotImplementedError):
            flash_attn_func(q, q, q, return_attn_probs=True)


def test_contract_cannot_fabricate_real_numerical_results():
    q = torch.zeros(2, 5, 2, 16)
    with abstract_contracts():
        from flash_attn import flash_attn_func

        with pytest.raises(NotImplementedError, match='FakeTensors'):
            flash_attn_func(q, q, q)


def test_cuda_generator_only_supplies_randperm_metadata_and_restores_type():
    original = torch.Generator
    cpu_generator = original().manual_seed(2026)
    with create_fake_tensor_mode(), abstract_contracts() as used:
        assert isinstance(cpu_generator, torch.Generator)
        generator = torch.Generator(device='cuda').manual_seed(2026)
        assert generator.device == torch.device('cuda:0')
        output = torch.randperm(7, device='cuda', generator=generator)
        assert output.shape == (7,) and output.dtype == torch.int64
        assert output.device.type == 'cuda'
        assert 'torch.Generator:randperm-metadata' in used
        with pytest.raises(ContractViolation, match='devices must match'):
            torch.randperm(7, device='cpu', generator=generator)
        assert torch.randperm(0, device='cpu', generator=generator).shape == (0,)
        assert torch.randperm(
            0, device='cuda', generator=generator, dtype=torch.bfloat16).shape == (0,)
        with pytest.raises(ContractViolation, match='bfloat16'):
            torch.randperm(7, device='cuda', generator=generator, dtype=torch.bfloat16)
        with pytest.raises(ContractViolation, match='exact range'):
            torch.randperm(2050, device='cuda', generator=generator, dtype=torch.float16)
        with pytest.raises(NotImplementedError, match='only supports'):
            torch.rand(7, device='cuda', generator=generator)
        with pytest.raises(NotImplementedError, match='state'):
            generator.get_state()
        with pytest.raises(NotImplementedError, match='cuda:0'):
            torch.Generator(device='cuda:1')
    assert torch.Generator is original and not torch.cuda.is_initialized()
    assert torch.equal(torch.randperm(7, generator=cpu_generator),
                       torch.randperm(7, generator=original().manual_seed(2026)))
    with abstract_contracts(), pytest.raises(NotImplementedError, match='FakeTensor'):
        torch.Generator(device='cuda')


@pytest.mark.parametrize(('exception', 'unavailable'), [
    (ModuleNotFoundError('missing flash', name='flash_attn'), True),
    (ModuleNotFoundError('missing user helper', name='my_helpers'), False),
    (RuntimeError('Found no NVIDIA driver on your system'), True),
    (RuntimeError('CUDA error: device-side assert triggered'), False),
    (AssertionError('Torch not compiled with CUDA enabled'), True),
    (RuntimeError('PyTorch is not linked with support for cuda devices'), True),
])
def test_missing_cuda_is_distinct_from_candidate_errors(exception, unavailable):
    assert cuda_environment_unavailable(exception) is unavailable


def test_unsupported_torch_metadata_api_uses_cpu_fallback(monkeypatch):
    from torch._subclasses import fake_tensor

    from model_preflight.core.results import StageResult
    from model_preflight.execution import worker_main
    from model_preflight.execution.subprocess_runner import SubprocessRunner
    from model_preflight.execution.worker_protocol import WorkerRequest
    from model_preflight.manifest.models import ExecutionConfig

    monkeypatch.delattr(fake_tensor, 'init_gpu_context')
    monkeypatch.setattr(worker_main, '_abstract_cpu_stage', lambda *_: {'backend': 'meta'})
    runner = SubprocessRunner(ExecutionConfig())
    backends = []

    def execute(request, timeout, backend, operation):
        backends.append(backend)
        payload = request.to_dict()
        if backend is not None:
            payload['_abstract_backend'] = backend
        response = worker_main._run(payload)
        return StageResult.from_dict({'name': request.stage, **response.to_dict()})

    monkeypatch.setattr(runner, '_run_once', execute)
    result = runner.run(WorkerRequest('abstract_forward', {
        'candidate': {}, 'task': {}, 'execution': {},
    }), 30)
    assert backends == [None, 'meta']
    assert result.status.value == 'PASS'
    assert result.evidence['backend'] == 'meta'
    assert result.evidence['target_branch_status'] == 'UNKNOWN'
    assert 'unsupported by this PyTorch' in result.evidence['target_branch_reason']


@pytest.mark.parametrize('batch_first,bidirectional,bias,layers', [
    (True, False, True, 1), (False, True, False, 2),
])
def test_dense_gru_uses_pytorch_decomposition_without_initializing_cuda(
    batch_first, bidirectional, bias, layers,
):
    original = torch._VF.gru
    flatten = torch.nn.RNNBase.flatten_parameters
    initialized = torch.cuda.is_initialized()
    with create_fake_tensor_mode(), abstract_contracts() as used, torch.device('cuda'):
        model = torch.nn.GRU(4, 5, batch_first=batch_first, bidirectional=bidirectional,
                             bias=bias, num_layers=layers)
        shape = (2, 3, 4) if batch_first else (3, 2, 4)
        output, hidden = model(torch.zeros(shape))
        directions = 2 if bidirectional else 1
        assert output.shape == (*shape[:2], 5 * directions)
        assert hidden.shape == (layers * directions, 2, 5)
        assert 'torch._decomp.decompositions.gru_impl:metadata' in used
        with pytest.raises(RuntimeError, match='input.size'):
            model(torch.zeros(*shape[:2], 7))
    assert torch._VF.gru is original
    assert torch.nn.RNNBase.flatten_parameters is flatten
    assert torch.cuda.is_initialized() == initialized


def test_gru_contract_leaves_real_cpu_execution_unchanged():
    model = torch.nn.GRU(4, 5, batch_first=True)
    value = torch.randn(2, 3, 4)
    expected = model(value)
    with abstract_contracts() as used:
        observed = model(value)
    assert used == []
    torch.testing.assert_close(observed, expected)


@pytest.mark.parametrize('cudnn', [False, True])
@pytest.mark.parametrize('amp', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_gru_autocast_metadata_matches_native_backend_dtype(monkeypatch, cudnn, amp, dtype):
    initialized = torch.cuda.is_initialized()
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, 'enabled', cudnn)
    monkeypatch.setattr(torch.backends.cudnn, 'is_available', lambda: True)
    with create_fake_tensor_mode(), abstract_contracts(), torch.device('cuda'):
        model = torch.nn.GRU(4, 5, batch_first=True, dtype=dtype)
        with torch.autocast('cuda', dtype=amp):
            output, hidden = model(torch.ones(2, 3, 4, dtype=dtype))
        expected = dtype if dtype == torch.float64 else torch.float16 if cudnn else amp
        assert output.dtype == hidden.dtype == expected
    assert torch.cuda.is_initialized() == initialized


@pytest.mark.parametrize('cudnn,amp,dtype,reject', [
    (True, None, torch.float32, True), (False, None, torch.float32, True),
    (True, torch.float16, torch.float32, True),
    (False, torch.float16, torch.float32, False),
    (False, torch.float16, torch.float64, True),
])
def test_gru_rejects_mixed_dtypes_unless_native_autocast_reconciles_them(
    monkeypatch, cudnn, amp, dtype, reject,
):
    monkeypatch.setattr(torch.backends.cudnn, 'enabled', cudnn)
    monkeypatch.setattr(torch.backends.cudnn, 'is_available', lambda: True)
    with create_fake_tensor_mode(), abstract_contracts(), torch.device('cuda'):
        model = torch.nn.GRU(4, 5, batch_first=True, dtype=dtype)
        model.bias_ih_l0 = torch.nn.Parameter(model.bias_ih_l0.to(torch.float16))
        value = torch.ones(2, 3, 4, dtype=dtype)
        with torch.autocast('cuda', dtype=amp or torch.float16, enabled=amp is not None):
            if reject:
                with pytest.raises(ContractViolation, match='types'):
                    model(value)
            else:
                assert model(value)[0].dtype == amp


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('empty', [False, True])
def test_sparse_fixture_metadata_matches_cuda_dtype_support(dtype, empty):
    from model_preflight.execution.torch_compat import fake_fixture_batch

    value = torch.zeros(2, 3) if empty else torch.eye(2, 3)
    sparse = value.to(dtype).to_sparse().coalesce()
    nnz = sparse._nnz()
    original = torch.sparse.mm
    initialized = torch.cuda.is_initialized()
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts() as used:
        left = fake_fixture_batch(sparse, mode, 'cuda:0')
        assert left._nnz() == nnz
        right = torch.empty(3, 4, device='cuda:0', dtype=dtype)
        if not empty and dtype in {torch.float16, torch.bfloat16}:
            with pytest.raises(ContractViolation, match='does not support'):
                torch.sparse.mm(left, right)
        else:
            output = torch.sparse.mm(left, right)
            assert output.shape == (2, 4) and output.dtype == dtype
            assert used == ['torch.sparse.mm:coo-dense-metadata-pytorch-2.11.0']
        with pytest.raises(ContractViolation, match='compatible rank-2'):
            torch.sparse.mm(left, torch.empty(5, 4, device='cuda:0', dtype=dtype))
    assert torch.sparse.mm is original
    assert torch.cuda.is_initialized() == initialized


def test_sparse_contract_does_not_replace_cpu_or_unobserved_sparse_inputs():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    sparse = torch.eye(2, 3).to_sparse().coalesce()
    right = torch.ones(3, 4)
    expected = torch.sparse.mm(sparse, right)
    with abstract_contracts() as used:
        torch.testing.assert_close(torch.sparse.mm(sparse, right), expected)
    assert used == []
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts():
        left = fake_fixture_batch(sparse, mode, 'cuda:0')
        del left._preflight_fixture_nnz
        with pytest.raises(NotImplementedError, match='validated CPU COO fixture'):
            torch.sparse.mm(left, torch.empty(3, 4, device='cuda:0'))


def test_metadata_contracts_preserve_autograd_branch_flags():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    sparse = torch.eye(2, 3).to_sparse().coalesce()
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts():
        from flash_attn import flash_attn_func

        left = fake_fixture_batch(sparse, mode, 'cuda:0')
        right = torch.empty(3, 4, device='cuda:0', requires_grad=True)
        q = torch.empty(2, 5, 2, 16, device='cuda', dtype=torch.float16)
        k = torch.empty_like(q, requires_grad=True)
        assert torch.sparse.mm(left, right).requires_grad
        assert flash_attn_func(q, k, q).requires_grad
        with torch.no_grad():
            assert not torch.sparse.mm(left, right).requires_grad
            assert not flash_attn_func(q, k, q).requires_grad


def test_sparse_fixture_checks_actual_indices():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    sparse = torch.sparse_coo_tensor(torch.tensor([[2], [0]]), torch.ones(1), (2, 3),
                                     check_invariants=False)
    mode = create_fake_tensor_mode()
    with mode, pytest.raises(RuntimeError, match='inconsistent with indices'):
        fake_fixture_batch(sparse, mode, 'cuda:0')


@pytest.mark.parametrize('tokens', [
    [[1, 2, 0], [3, 0, 0]], [[1, 2, 3], [4, 5, 6]], [[0, 0, 0], [2, 0, 0]],
])
@pytest.mark.parametrize('batch_first,bidirectional,layers', [(True, False, 1), (False, True, 2)])
def test_fixture_packed_gru_matches_cpu_metadata_and_actual_lengths(
    tokens, batch_first, bidirectional, layers, monkeypatch,
):
    from model_preflight.execution.torch_compat import fake_fixture_batch, fixture_value_guards

    token_ids = torch.tensor(tokens)
    cpu_lengths = token_ids.ne(0).sum(1).clamp_min(1)
    inputs = torch.randn((2, 3, 4) if batch_first else (3, 2, 4), requires_grad=True)
    model = torch.nn.GRU(4, 5, batch_first=batch_first,
                         bidirectional=bidirectional, num_layers=layers)
    packed = torch.nn.utils.rnn.pack_padded_sequence(
        inputs, cpu_lengths, batch_first=batch_first, enforce_sorted=False)
    cpu_output, cpu_hidden = model(packed)
    cpu_padded, cpu_returned_lengths = torch.nn.utils.rnn.pad_packed_sequence(
        cpu_output, batch_first=batch_first, total_length=3)
    guards = fixture_value_guards({'tokens': token_ids})
    assert guards[0]['component'] == 'integer_values'
    assert guards != fixture_value_guards({'tokens': token_ids + 1})
    monkeypatch.setattr(torch._C, '_cuda_init', lambda: pytest.fail('real CUDA initialization'))
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts() as used, torch.device('cuda'):
        fake_ids = fake_fixture_batch(token_ids, mode, 'cuda:0')
        lengths = fake_ids.ne(0).sum(1).clamp_min(1).cpu()
        fake_input = fake_fixture_batch(inputs, mode, 'cuda:0')
        fake_packed = torch.nn.utils.rnn.pack_padded_sequence(
            fake_input, lengths, batch_first=batch_first, enforce_sorted=False)
        fake_model = torch.nn.GRU(4, 5, batch_first=batch_first,
                                  bidirectional=bidirectional, num_layers=layers)
        fake_output, fake_hidden = fake_model(fake_packed)
        padded, returned_lengths = torch.nn.utils.rnn.pad_packed_sequence(
            fake_output, batch_first=batch_first, total_length=3)
        assert fake_packed.data.shape == packed.data.shape
        assert fake_output.data.shape == cpu_output.data.shape
        assert fake_hidden.shape == cpu_hidden.shape
        assert padded.shape == cpu_padded.shape and padded.stride() == cpu_padded.stride()
        assert padded.requires_grad == cpu_padded.requires_grad
        observed = returned_lengths._preflight_cpu_value
        assert 'torch._decomp.decompositions.gru_impl_data:metadata' in used
    torch.testing.assert_close(observed, cpu_returned_lengths)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('lengths', [[0, 1], [-1, 1], [1], [1, 2]])
def test_packed_fixture_rejects_native_invalid_lengths(lengths):
    from model_preflight.execution.torch_compat import fake_fixture_batch

    values = torch.tensor(lengths)
    with pytest.raises(RuntimeError):
        torch.nn.utils.rnn.pack_padded_sequence(torch.empty(2, 3, 4), values, batch_first=True)
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts(), pytest.raises(RuntimeError):
        fake_lengths = fake_fixture_batch(values, mode, 'cpu')
        torch.nn.utils.rnn.pack_padded_sequence(
            torch.empty(2, 3, 4, device='cuda'), fake_lengths, batch_first=True)


@pytest.mark.parametrize('coordinates', [
    [[0, 0, 1, 1], [0, 2, 1, 3]], [[0, 1], [0, 1]], [[0, 0, 1], [2, 2, 3]],
])
def test_filtered_sparse_fixture_matches_cpu_indices_and_coalescing(coordinates, monkeypatch):
    from model_preflight.execution.torch_compat import fake_fixture_batch

    real = torch.sparse_coo_tensor(torch.tensor(coordinates), torch.ones(len(coordinates[0])),
                                   (2, 4)).coalesce()
    indices = real.indices()
    mask = indices[1] >= 2
    expected_indices = indices[:, mask].clone()
    expected_indices[1] -= 2
    expected = torch.sparse_coo_tensor(expected_indices, real.values()[mask], (2, 2)).coalesce()
    expected_nnz = expected._nnz()
    monkeypatch.setattr(torch._C, '_cuda_init', lambda: pytest.fail('real CUDA initialization'))
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts(), torch.device('cuda'):
        fake = fake_fixture_batch(real, mode, 'cuda:0')
        fake_indices = fake.indices()
        fake_mask = fake_indices[1] >= 2
        selected = fake_indices[:, fake_mask].clone()
        selected[1] -= 2
        result = torch.sparse_coo_tensor(selected, fake.values()[fake_mask], (2, 2)).coalesce()
        assert result._nnz() == expected_nnz
        observed = result._preflight_cpu_indices
        output = torch.sparse.mm(result, torch.empty(2, 3))
        assert output.shape == (2, 3)
    torch.testing.assert_close(observed, expected.indices())
    assert not torch.cuda.is_initialized()


def test_fixture_masks_cannot_validate_model_dependent_or_float_values():
    from torch._subclasses.fake_tensor import DynamicOutputShapeException

    from model_preflight.execution.torch_compat import fake_fixture_batch

    source = torch.tensor([1, 0, 2])
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts():
        fixture = fake_fixture_batch(source, mode, 'cuda:0')
        weights = torch.empty(3, device='cuda')
        for mask in (weights > 0, fixture.float() > 0, (weights * fixture) > 0):
            with pytest.raises(DynamicOutputShapeException):
                weights[mask]


def test_fixture_integer_alias_mutations_fail_closed_and_clones_preserve_values():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    source = torch.tensor([[1, 2], [3, 4]])
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts():
        fixture = fake_fixture_batch(source, mode, 'cuda:0')
        with pytest.raises(NotImplementedError, match='mutation'):
            fixture[0].sub_(1)
        with pytest.raises(NotImplementedError, match='alias or mutation'):
            fixture.as_strided((2,), (1,))
        cloned = fixture.clone()
        cloned[0].sub_(1)
        observed = cloned._preflight_cpu_value
        with pytest.raises(NotImplementedError, match='alias or mutation'):
            cloned.add_(1)
    torch.testing.assert_close(source, torch.tensor([[1, 2], [3, 4]]))
    torch.testing.assert_close(observed, torch.tensor([[0, 1], [3, 4]]))


def test_filtered_sparse_fixture_rejects_invalid_indices_and_mask_shape():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    indices = torch.tensor([[0, 1], [0, 4]])
    mask = torch.tensor([True, False, True])
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts():
        fake_indices = fake_fixture_batch(indices, mode, 'cuda:0')
        with pytest.raises(RuntimeError, match='inconsistent with indices'):
            torch.sparse_coo_tensor(fake_indices, torch.empty(2, device='cuda'), (2, 3))
        with pytest.raises(ContractViolation, match='boolean index shape'):
            torch.empty(2, device='cuda')[fake_fixture_batch(mask, mode, 'cuda:0')]


@pytest.mark.parametrize('sizes', [[1, 2], [2, 0], [], [2, 2]])
def test_packed_fixture_rejects_invalid_batch_sizes_before_native_padding(sizes):
    from model_preflight.execution.torch_compat import fake_fixture_batch

    batch_sizes = torch.tensor(sizes, dtype=torch.int64)
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts(), pytest.raises(ContractViolation, match='batch_sizes'):
        packed = torch.nn.utils.rnn.PackedSequence(
            torch.empty(3, 4, device='cuda'), fake_fixture_batch(batch_sizes, mode, 'cpu'))
        torch.nn.utils.rnn.pad_packed_sequence(packed)


def test_fixture_scalar_boolean_index_is_not_confused_with_integer_index():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    mask = torch.tensor(True)
    indices = torch.tensor([3])
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts():
        fake_mask = fake_fixture_batch(mask, mode, 'cuda:0')
        assert torch.empty(2, 4, device='cuda')[fake_mask].shape == (1, 2, 4)
        with pytest.raises(NotImplementedError, match='scalar boolean'):
            torch.ops.aten.index.Tensor(torch.empty(2, 4, device='cuda'), [fake_mask])
        with pytest.raises(ContractViolation, match='out of bounds'):
            torch.empty(2, 4, device='cuda')[fake_fixture_batch(indices, mode, 'cuda:0')]


def test_unsorted_packed_fixture_rejects_more_lengths_than_batch_rows():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    lengths = torch.tensor([2, 1, 1])
    with pytest.raises(IndexError):
        torch.nn.utils.rnn.pack_padded_sequence(
            torch.empty(2, 3, 4), lengths, batch_first=True, enforce_sorted=False)
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts(), pytest.raises(ContractViolation, match='out of bounds'):
        torch.nn.utils.rnn.pack_padded_sequence(
            torch.empty(2, 3, 4, device='cuda'), fake_fixture_batch(lengths, mode, 'cpu'),
            batch_first=True, enforce_sorted=False)


def test_integer_fixture_sort_does_not_choose_cuda_tie_order():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    values = torch.tensor([2, 2, 1])
    expected = values.sort(descending=True)
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts():
        fake = fake_fixture_batch(values, mode, 'cuda:0')
        with pytest.raises(NotImplementedError, match='CUDA tie order'):
            fake.sort(descending=True)
        observed = fake.cpu().sort(descending=True).indices._preflight_cpu_value
    torch.testing.assert_close(observed, expected.indices)


def test_packed_fixture_preserves_native_input_rank_requirement():
    from model_preflight.execution.torch_compat import fake_fixture_batch

    lengths = torch.tensor([2])
    with pytest.raises(IndexError):
        torch.nn.utils.rnn.pack_padded_sequence(torch.empty(2), lengths)
    mode = create_fake_tensor_mode()
    with mode, abstract_contracts(), pytest.raises(ContractViolation, match='two dimensions'):
        torch.nn.utils.rnn.pack_padded_sequence(
            torch.empty(2, device='cuda'), fake_fixture_batch(lengths, mode, 'cpu'))
