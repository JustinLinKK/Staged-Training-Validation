import pytest
import torch

from model_preflight.core.enums import Classification
from model_preflight.execution import worker_main


@torch.jit.script
def _scripted_projection(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return value.matmul(weight) + 1


@pytest.fixture(autouse=True)
def forbid_cuda_initialization(monkeypatch):
    attempts = []

    def forbidden():
        attempts.append(True)
        raise AssertionError('CUDA initialization is forbidden')

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(torch._C, '_cuda_init', forbidden)
    assert not torch.cuda.is_initialized()
    yield
    assert not attempts and not torch.cuda.is_initialized()


def _adapter(width, observed):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(width, 2))

        def forward(self, value):
            assert isinstance(_scripted_projection, torch.jit.ScriptFunction)
            observed.append(torch._C._get_graph_executor_optimize())
            output = _scripted_projection(value, self.weight)
            for _ in range(3):
                output = output + _scripted_projection(value, self.weight)
            observed.append((tuple(output.shape), output.device.type))
            return output

    class Adapter:
        def build_model(self, context):
            return Model()

        def build_train_batch(self, scenario, device):
            return torch.ones(scenario['batch_size'], 3, device=device)

        def training_step(self, model, batch, context):
            return model(batch).mean()

    return Adapter()


@pytest.mark.parametrize('initial_optimization', [False, True])
def test_scripted_metadata_preserves_function_and_restores_optimization(
    monkeypatch, initial_optimization,
):
    script = _scripted_projection
    observed = []
    monkeypatch.setattr(worker_main, '_load', lambda _: _adapter(3, observed))
    with torch.jit.optimized_execution(initial_optimization):
        expected = torch.full((2, 2), 4.)
        torch.testing.assert_close(script(torch.ones(2, 3), torch.ones(3, 2)), expected)
        result = worker_main._abstract_fake_stage(
            {'candidate': {}, 'task': {}, 'execution': {}}, {'batch_size': 2}, 'cuda')
        assert observed == [False, ((2, 2), 'cuda')]
        assert result['logical_device'] == 'cuda'
        assert result['loss']['shape'] == []
        assert result['precision']['output_dtypes'] == ['torch.float32']
        assert torch._C._get_graph_executor_optimize() is initial_optimization
        assert _scripted_projection is script
        torch.testing.assert_close(script(torch.ones(2, 3), torch.ones(3, 2)), expected)


@pytest.mark.parametrize('initial_optimization', [False, True])
def test_scripted_shape_failure_matches_cpu_and_restores_optimization(
    monkeypatch, initial_optimization,
):
    observed = []
    monkeypatch.setattr(worker_main, '_load', lambda _: _adapter(4, observed))
    with torch.jit.optimized_execution(initial_optimization):
        with pytest.raises(RuntimeError, match='shapes cannot be multiplied'):
            _scripted_projection(torch.ones(2, 3), torch.ones(4, 2))
        with pytest.raises(worker_main.CandidateRaised) as error:
            worker_main._abstract_fake_stage(
                {'candidate': {}, 'task': {}, 'execution': {}}, {'batch_size': 2}, 'cuda')
        diagnostic = worker_main._raised_diagnostic('abstract_forward', error.value, {})
        assert diagnostic.classification is Classification.CONFIRMED
        assert diagnostic.code == 'SHP002'
        assert observed == [False]
        assert torch._C._get_graph_executor_optimize() is initial_optimization
        assert isinstance(_scripted_projection, torch.jit.ScriptFunction)
