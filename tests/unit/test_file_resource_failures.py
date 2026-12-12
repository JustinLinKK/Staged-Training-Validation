import errno
from pathlib import Path

import pytest
from test_startup_runner import startup_runner as startup_runner
from test_workflow_execution import CPU_SOURCE, cpu_contract

from model_preflight.core.enums import StageStatus
from model_preflight.execution.startup_pipeline import _file_resource_failure
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.manifest.models import ExecutionConfig

LIMIT = 1_000_000


def run_file_workflow(tmp_path, suffix, limit=LIMIT):
    fit = "    model['mean'] = float(batch['target'].mean())\n"
    source = CPU_SOURCE.replace('import csv', 'import csv\nimport errno')
    assert source.count(fit) == 1
    source = source.replace(fit, fit + suffix)
    manifest = cpu_contract(tmp_path, source)
    manifest['execution']['maximum_output_bytes'] = limit
    return SubprocessRunner(ExecutionConfig(maximum_cpu_memory_mb=8192,
                                            maximum_output_bytes=limit)).run(
        WorkerRequest('startup', manifest), 45)


@pytest.mark.parametrize('propagation', [
    '',
    '    except OSError:\n        raise\n',
    ("    except OSError as error:\n"
     "        raise RuntimeError('checkpoint write failed') from error\n"),
    "    except OSError:\n        raise RuntimeError('checkpoint write failed') from None\n",
    ("    except OSError as error:\n"
     "        raise OSError(errno.EFBIG, 'wrapped write failure') from error\n"),
])
def test_real_fsize_limit_and_propagation_are_inconclusive(
    tmp_path, propagation, request,
):
    operation = ("    with open(context['paths']['output_dir'] + '/model.bin', 'wb') as handle:\n"
                 f"        handle.write(b'x' * {LIMIT + 1})\n")
    if propagation:
        operation = '    try:\n' + ''.join('    ' + line for line in operation.splitlines(True))
    result = run_file_workflow(tmp_path, operation + propagation)
    assert result.status is StageStatus.INTERNAL_ERROR, result.to_dict()
    assert result.diagnostics[0].code == 'INFRA003'
    assert result.diagnostics[0].classification.value == 'checker_error'
    assert result.evidence['category'] == 'infra'
    assert result.evidence['resource_error']['errno'] == errno.EFBIG
    assert result.evidence['resource_error']['observed_rlimit_fsize_bytes'] == [LIMIT, LIMIT]
    assert not (tmp_path / 'outputs' / 'model.bin').exists()
    runner, _, _, startup, _ = request.getfixturevalue('startup_runner')
    startup.status = result.status
    startup.diagnostics[:] = result.diagnostics
    startup.evidence.update(category='infra', pipeline_complete=False,
                            resource_error=result.evidence['resource_error'])
    report = runner.run()
    assert report.overall_status.value == 'PASS_INCONCLUSIVE'
    assert report.gpu_submission_recommended
    assert not report.coverage['startup']['certificate']
    assert report.coverage['infrastructure_errors']
    assert report.coverage['startup']['outcome_category'] == 'checker_infrastructure_error'
    assert any(stage.status is StageStatus.INTERNAL_ERROR for stage in report.stages)


def test_finite_larger_file_budget_allows_same_workflow(tmp_path):
    result = run_file_workflow(tmp_path,
        "    with open(context['paths']['output_dir'] + '/model.bin', 'wb') as handle:\n"
        f"        handle.write(b'x' * {LIMIT + 1})\n", limit=2 * LIMIT)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['scope'] == 'bounded_startup'
    assert result.evidence['pipeline_complete'] is True
    assert {'fit', 'predict'} <= set(result.evidence['completed_checks'])
    assert 'resource_error' not in result.evidence
    assert not (tmp_path / 'outputs' / 'model.bin').exists()


@pytest.mark.skipif(not Path('/dev/full').exists(), reason='requires Linux /dev/full')
def test_real_storage_exhaustion_is_inconclusive(tmp_path):
    result = run_file_workflow(tmp_path,
        "    with open('/dev/full', 'wb') as handle:\n        handle.write(b'x')\n")
    assert result.status is StageStatus.INTERNAL_ERROR, result.to_dict()
    assert result.evidence['resource_error']['errno'] == errno.ENOSPC


@pytest.mark.parametrize('code', [errno.EFBIG, errno.ENOSPC, errno.EDQUOT])
def test_ambiguous_resource_errno_is_conservatively_inconclusive(tmp_path, code):
    suffix = f"    raise OSError({code}, 'candidate raised resource errno')\n"
    result = run_file_workflow(tmp_path, suffix)
    assert result.status is StageStatus.INTERNAL_ERROR, result.to_dict()
    assert result.diagnostics[0].code == 'INFRA003'
    assert result.evidence['resource_error']['errno'] == code


@pytest.mark.parametrize('statement', [
    "raise OSError('File too large')",
    "raise OSError(errno.EINVAL, 'invalid candidate argument')",
    "raise ValueError('candidate invalid output')",
])
def test_unrelated_candidate_errors_remain_failures(tmp_path, statement):
    result = run_file_workflow(tmp_path, '    ' + statement + '\n')
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert 'resource_error' not in result.evidence


def test_exception_cause_cycle_is_bounded():
    error = ValueError('unrelated failure')
    error.__cause__ = error
    assert _file_resource_failure(error) is None
