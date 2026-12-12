from model_preflight.core.enums import StageStatus
from model_preflight.core.results import StageResult
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.manifest.models import ExecutionConfig


def test_fallback_workers_share_the_original_wall_time_budget(monkeypatch):
    runner = SubprocessRunner(ExecutionConfig())
    clock = [0.0]
    calls = []
    monkeypatch.setattr('model_preflight.execution.subprocess_runner.time.monotonic',
                        lambda: clock[0])

    def execute(request, timeout, backend, operation):
        calls.append((timeout, backend))
        clock[0] += 3
        return StageResult(
            name=request.stage, status=StageStatus.INCONCLUSIVE,
            evidence={'_abstract_fallback': 'meta' if backend is None else 'fake_cpu',
                      'target_branch_status': 'UNKNOWN'},
        )

    monkeypatch.setattr(runner, '_run_once', execute)
    result = runner.run(WorkerRequest('abstract_forward', {'execution': {}}), 5)
    assert calls == [(5, None), (2, 'meta')]
    assert result.status is StageStatus.INCONCLUSIVE
    assert result.diagnostics[0].code == 'CHK002'
    assert result.evidence['target_branch_status'] == 'UNKNOWN'
    assert len(result.evidence['abstract_fallback_attempts']) == 2
    assert result.duration_seconds == 6


def test_unauthorized_real_cpu_retry_is_a_protocol_error(monkeypatch):
    runner = SubprocessRunner(ExecutionConfig())
    calls = []

    def execute(request, *args):
        calls.append(request)
        return StageResult(
            name=request.stage, status=StageStatus.INCONCLUSIVE,
            evidence={'_abstract_fallback': 'real_cpu',
                      'fallback_operation': 'aten.nonzero.default'},
        )

    monkeypatch.setattr(runner, '_run_once', execute)
    result = runner.run(WorkerRequest('abstract_forward', {'execution': {
        'data_dependent_shapes': [{'operation': 'aten.nonzero.default',
                                   'metadata_path': 'model.forward'}],
    }}), 5)
    assert len(calls) == 1
    assert result.status is StageStatus.INTERNAL_ERROR
    assert result.diagnostics[0].code == 'CHK003'
