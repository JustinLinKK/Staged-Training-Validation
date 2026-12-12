"""Normal API orchestration; mocked workers never execute archived candidates."""

import copy
import hashlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_neural_pilot_composition import observations
from test_submission import submitted as submitted

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, OverallStatus, Severity, StageStatus
from model_preflight.core.policies import workflow_decision
from model_preflight.core.results import StageResult
from model_preflight.execution import neural_workflow_api as api
from model_preflight.execution.startup_pipeline import required_checks
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.execution.workflow import required_workflow_checks
from model_preflight.manifest.models import ExecutionConfig
from model_preflight.manifest.submission import submission_hash, validate_submission


def neural_contract(submitted):
    submission = submitted['submission']
    root = Path(submitted['candidate']['root'])
    for name in ('preparation.py', 'remaining.py'):
        path = root / name
        path.write_text("raise RuntimeError('validation must not execute this source')\n")
        submission['code_files'].append({
            'path': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    submission['settings']['cpu_execute_full_workflow'] = True
    for role in ('validation_dataset', 'validation_predict', 'validation_metric'):
        submission['pipeline'][role] = 'candidate:' + role
    submission['workflow'] = {'native_program': {
        'kind': 'neural_training', 'loader': {'path': 'candidate.py', 'symbol': '_stage'},
        'preparation_program': {'path': 'preparation.py'}, 'program': {'path': 'remaining.py'}}}
    return submitted


def test_formal_neural_binding_resolves_pinned_paths_without_import(submitted):
    checked = validate_submission(neural_contract(submitted))
    assert checked.status == 'PASS', checked.issues
    binding = checked.resolved['workflow']['native_program']
    assert all(Path(binding[role]['path']).is_absolute()
               for role in ('loader', 'preparation_program', 'program'))
    assert checked.contract_sha256 == submission_hash(checked.resolved)
    assert validate_submission({**submitted, 'submission': checked.resolved}).resolved \
        == checked.resolved


@pytest.mark.parametrize('mutation', ['undeclared', 'escape', 'same_program', 'wrong_kind',
                                    'receipt', 'fidelity_driver', 'missing_binding',
                                    'missing_validation'])
def test_formal_neural_binding_rejects_unbound_or_candidate_evidence(submitted, mutation):
    neural_contract(submitted)
    contract = submitted['submission']
    binding = contract['workflow']['native_program']
    if mutation == 'undeclared':
        contract['code_files'].pop()
    elif mutation == 'escape':
        external = Path(submitted['candidate']['root']).parent / 'external_preparation.py'
        external.write_text('pass\n')
        contract['code_files'].append({
            'path': str(external), 'sha256': hashlib.sha256(external.read_bytes()).hexdigest()})
        binding['preparation_program']['path'] = str(external)
    elif mutation == 'same_program':
        binding['preparation_program']['path'] = binding['program']['path']
    elif mutation == 'wrong_kind':
        contract['kind'] = submitted['candidate']['kind'] = 'cpu'
    elif mutation == 'missing_binding':
        del contract['workflow']
    elif mutation == 'missing_validation':
        for role in ('validation_dataset', 'validation_predict', 'validation_metric'):
            del contract['pipeline'][role]
    else:
        binding[mutation] = 'candidate-supplied.json'
    assert (validate_submission(submitted).status == 'PASS') is (mutation == 'missing_binding')


def host_phases(monkeypatch):
    profile, grammar, observed, target = observations()
    binding = {'kind': 'neural_training', 'loader': {'path': 'loader', 'symbol': '_stage'},
               'preparation_program': {'path': 'preparation'}, 'program': {'path': 'remaining'}}
    submission = {'kind': 'pytorch', 'settings': {'cpu_execute_full_workflow': True,
                  'precision': 'fp32', 'device': 'cuda'}, 'workflow': {'native_program': binding},
                  'pipeline': {'validation_dataset': 'loader:validation_dataset',
                               'validation_predict': 'loader:validation_predict',
                               'validation_metric': 'loader:validation_metric'}}
    request = WorkerRequest('startup', {'resolved_submission': submission,
                                        'submission_contract_sha256': 'contract'}, {})
    identity = {'contract_sha256': 'contract', 'target': {'profile': 'declared GPU'},
                'resources': {name: {'path': name + '.csv', 'sha256': name + '-sha'}
                              for name in ('labels', 'test', 'schema')}}
    target['resource_hashes'] = {item['path']: item['sha256']
                                 for item in identity['resources'].values()}
    original = {'status': 'PASS', 'source_hashes': profile.source_hashes}
    monkeypatch.setattr(api, 'extract_split_program_profile', lambda _value: profile)
    monkeypatch.setattr(api, 'prove_original_split', lambda *_args: original)
    monkeypatch.setattr(api, 'prove_batch_grammar', lambda *_args: grammar)
    clock = [0.0]
    monkeypatch.setattr(api.time, 'monotonic', lambda: clock[0])

    def snapshot(_request, deadline):
        clock[0] += 1
        api._remaining(deadline)
        return copy.deepcopy(identity)

    monkeypatch.setattr(api, '_identity', snapshot)
    monkeypatch.setattr(api.os, 'readlink', lambda path: f'{Path(path).name}:[1]')
    evidence = {'contract_sha256': 'contract', 'cuda_execution': 'NOT_RUN',
                'cuda_initialized': False, 'isolation': {
                    'backend': 'bubblewrap', 'gpu_devices': [], 'network': 'isolated',
                    'inputs': 'read_only', 'writes': 'private',
                    'namespaces': {name: f'{name}:[2]' for name in ('mnt', 'pid', 'net', 'user')}}}
    startup = {**copy.deepcopy(evidence), 'scope': 'declared_cpu_startup',
               'pipeline_complete': True,
               'required_checks': required_checks('pytorch', submission['pipeline']),
               'completed_checks': required_checks('pytorch', submission['pipeline']),
               'workflow': {'status': 'INCONCLUSIVE'}}
    observed.update({'contract_sha256': 'contract', 'source_hashes': profile.source_hashes,
                     'program_executions': [{'completed': True}, {'completed': True}],
                     'output': {'sha256': 'observed-output'}})
    private = {'contract_sha256': 'contract', 'binding': binding, 'execute_full_native': True}
    native = {'contract_sha256': 'contract', 'native_execution_status': 'PASS',
              'private_request': private, 'private_request_sha256': api._digest(private),
              'original_source_equivalence': original, 'native_observations': observed,
              'rng_boundaries': [{'boundary': name} for name in
                                ('preparation_return', 'model_construction', 'suffix_entry')]}
    stages = [StageResult('startup', StageStatus.PASS, evidence=startup), StageResult(
        'startup', StageStatus.PASS, evidence={**copy.deepcopy(evidence),
                                             'native_neural_workflow': native}), StageResult(
        'startup', StageStatus.PASS, evidence={**copy.deepcopy(evidence),
                                             'target_batch_software_check': target})]
    calls = []

    def run_once(phase_request, timeout, backend=None, operation=None):
        index = len(calls)
        calls.append((copy.deepcopy(phase_request), timeout))
        clock[0] += 10 * (index + 1)
        return copy.deepcopy(stages[index])

    return request, SimpleNamespace(_run_once=run_once), stages, calls, identity, clock


def test_explicit_audit_uses_fresh_phases_under_one_shared_deadline(monkeypatch):
    request, fake, _stages, calls, _identity, _clock = host_phases(monkeypatch)
    runner = SubprocessRunner(ExecutionConfig())
    monkeypatch.setattr(runner, '_run_once', fake._run_once)
    result = api.run_neural_workflow(runner, request, 900)
    assert result.status is StageStatus.PASS
    assert [call[1] for call in calls] == [898, 886, 864]
    assert result.duration_seconds == 67
    assert calls[0][0].scenario == {}
    assert set(calls[1][0].scenario) == {'_neural_native_workflow'}
    assert set(calls[2][0].scenario) == {'_neural_target_probe'}
    assert calls[2][0].scenario['_neural_target_probe']['validation_batch_size'] == 128
    workflow = result.evidence['workflow']
    assert workflow['status'] == 'PASS' and workflow['static_resolutions'] == []
    expected = required_workflow_checks(
        'pytorch', request.manifest['resolved_submission']['pipeline'])
    status, _ = workflow_decision([result], [], workflow, 'contract', expected, [], gpu_target=True)
    assert status is OverallStatus.PASS_WITH_RISK
    status, _ = workflow_decision([result], [], workflow, 'contract', expected,
                                 ['source shape UNKNOWN'], gpu_target=True)
    assert status is OverallStatus.INCONCLUSIVE


@pytest.mark.parametrize('role', [0, 1, 2])
def test_intermediate_infrastructure_failure_stops_later_admissions(monkeypatch, role):
    request, runner, stages, calls, _identity, _clock = host_phases(monkeypatch)
    stages[role].status = StageStatus.INTERNAL_ERROR
    stages[role].diagnostics = [Diagnostic('INFRA003', Severity.ERROR, 'startup',
                                          Classification.CHECKER_ERROR, 'worker unavailable')]
    result = api.run_neural_workflow(runner, request, 900)
    assert result.status is StageStatus.INTERNAL_ERROR and len(calls) == role + 1
    assert result.diagnostics[0].classification is Classification.CHECKER_ERROR
    assert result.evidence.get('workflow', {}).get('status') != 'PASS'
    assert len(result.evidence['neural_workflow_phases']) == role + 1


@pytest.mark.parametrize('mutation', ['missing_target_batch', 'missing_tail_population',
                                    'wrong_source', 'missing_output', 'missing_rng',
                                    'missing_fold', 'different_resource', 'observer_error',
                                    'passing_status_with_unresolved_diagnostic'])
def test_incomplete_native_or_target_evidence_stays_unresolved(monkeypatch, mutation):
    request, runner, stages, _calls, _identity, _clock = host_phases(monkeypatch)
    native = stages[1].evidence['native_neural_workflow']
    observed = native['native_observations']
    target = stages[2].evidence['target_batch_software_check']
    if mutation == 'missing_target_batch':
        target['batch_bindings'].pop('validation')
    elif mutation == 'missing_tail_population':
        observed['folds'][0]['construction']['dataset_rows'].pop('valid_loader')
    elif mutation == 'wrong_source':
        native['original_source_equivalence'] = {'status': 'PASS', 'source_hashes': {}}
    elif mutation == 'missing_output':
        observed['output'] = {}
    elif mutation == 'missing_rng':
        native['rng_boundaries'].pop()
    elif mutation == 'missing_fold':
        observed['folds'].pop()
    elif mutation == 'different_resource':
        target['resource_hashes']['labels.csv'] = 'changed'
    elif mutation == 'observer_error':
        observed['native_execution_status'] = 'INCONCLUSIVE'
    else:
        stages[2].diagnostics = [Diagnostic('RUN002', Severity.WARNING, 'startup',
                                          Classification.INCONCLUSIVE, 'unobserved target path')]
    result = api.run_neural_workflow(runner, request, 900)
    assert result.status is StageStatus.INCONCLUSIVE
    assert result.evidence['workflow']['status'] == 'INCONCLUSIVE'
    assert all(item.classification is Classification.INCONCLUSIVE for item in result.diagnostics)


def test_late_identity_mutation_cannot_certify_completed_phases(monkeypatch):
    request, runner, _stages, calls, identity, _clock = host_phases(monkeypatch)
    snapshot = api._identity

    def changing(phase_request, deadline):
        if len(calls) == 3:
            identity['late_mutation'] = 'resource or checker bytes changed'
        return snapshot(phase_request, deadline)

    monkeypatch.setattr(api, '_identity', changing)
    result = api.run_neural_workflow(runner, request, 900)
    assert result.status is StageStatus.INCONCLUSIVE
    assert 'changed after target' in result.diagnostics[0].message
    assert len(result.evidence['neural_workflow_phases']) == 3
    assert result.evidence['workflow']['status'] == 'INCONCLUSIVE'


def test_shared_deadline_expiry_preserves_partial_evidence(monkeypatch):
    request, runner, _stages, calls, _identity, _clock = host_phases(monkeypatch)
    result = api.run_neural_workflow(runner, request, 20)
    assert result.status is StageStatus.INCONCLUSIVE
    assert len(calls) == 2 and calls[1][1] == 6
    assert result.diagnostics[0].code == 'CHK002'
    assert len(result.evidence['neural_workflow_phases']) == 2


@pytest.mark.parametrize('mutation', [None, 'setup', 'bare_fail', 'cuda_initialized'])
def test_only_bound_reproduced_candidate_failure_is_fail(monkeypatch, mutation):
    request, runner, stages, calls, _identity, _clock = host_phases(monkeypatch)
    failure = stages[1]
    failure.status = StageStatus.FAIL
    failure.evidence['category'] = 'software'
    failure.diagnostics = [Diagnostic('RUN001', Severity.ERROR, 'startup',
                                      Classification.CONFIRMED, 'native candidate raised')]
    if mutation == 'setup':
        failure.evidence['category'] = 'setup'
    elif mutation == 'bare_fail':
        failure.diagnostics.clear()
    elif mutation == 'cuda_initialized':
        failure.evidence['cuda_initialized'] = True
    result = api.run_neural_workflow(runner, request, 900)
    assert result.status is (StageStatus.FAIL if mutation is None else StageStatus.INCONCLUSIVE)
    assert len(calls) == 2 and result.evidence.get('workflow', {}).get('status') != 'PASS'


def test_host_identity_reads_current_bytes_and_complete_directory_inventory(submitted, tmp_path):
    neural_contract(submitted)
    directory = tmp_path / 'data'
    directory.mkdir()
    (directory / 'empty').mkdir()
    data = directory / 'values.csv'
    data.write_text('feature,label\n1,0\n')
    submitted['submission']['resources'] = [
        {'name': 'input', 'kind': 'dataset', 'path': str(directory)}]
    checked = validate_submission(submitted)
    assert checked.status == 'PASS', checked.issues
    request = WorkerRequest('startup', {'resolved_submission': checked.resolved,
                                       'submission_contract_sha256': checked.contract_sha256}, {})
    identity = api._identity(request, float('inf'))
    assert identity['resources']['input']['directories'] == ['empty']
    data.write_text('feature,label\n2,0\n')
    assert api._identity(request, float('inf')) != identity
    data.write_text('feature,label\n1,0\n')
    (directory / 'extra').mkdir()
    assert api._identity(request, float('inf')) != identity
    source = Path(checked.resolved['code_files'][0]['path'])
    source.write_text('changed source\n')
    with pytest.raises(ValueError, match='pinned source changed'):
        api._identity(request, float('inf'))


def test_missing_full_flag_keeps_ordinary_single_worker_path(monkeypatch):
    request, fake, _stages, calls, _identity, _clock = host_phases(monkeypatch)
    request.manifest['resolved_submission']['settings']['cpu_execute_full_workflow'] = False
    runner = SubprocessRunner(ExecutionConfig())
    monkeypatch.setattr(runner, '_run_once', fake._run_once)
    result = runner.run(request, 900)
    assert result.status is StageStatus.PASS and len(calls) == 1
    assert 'neural_workflow_phases' not in result.evidence


def test_worker_failure_records_loaded_torch_state_without_discovery(monkeypatch, tmp_path):
    import torch

    from model_preflight.execution import startup_pipeline

    submission = {'code_root': '.', 'kind': 'pytorch', 'pipeline': {},
                  'paths': {'output_dir': str(tmp_path / 'output'),
                            'scratch_dir': str(tmp_path / 'scratch')},
                  'settings': {'device': 'cpu', 'precision': 'fp32', 'train_batch_size': 1}}
    monkeypatch.setattr(torch.cuda, 'is_available',
                        lambda: pytest.fail('host must not discover devices'))
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(startup_pipeline, '_isolation', lambda: {})
    monkeypatch.setattr(startup_pipeline, '_resolved', lambda value: (submission, 'digest'))
    monkeypatch.setattr(startup_pipeline, 'pipeline_context', lambda *args, **kwargs: {
        'device': 'cpu', 'precision': 'fp32', 'batch_size': 1,
        'reduced_workload': True, 'parameters': {}})
    monkeypatch.setattr(startup_pipeline, 'inspect_workflow_sources',
                        lambda value: {'status': 'INCONCLUSIVE'})
    monkeypatch.setattr(startup_pipeline, '_source_imports', lambda value: nullcontext())

    def fail_candidate(*args, **kwargs):
        raise startup_pipeline.StartupFailure('RUN001', 'reproduced candidate failure')

    monkeypatch.setattr(startup_pipeline, 'prepare_pipeline', fail_candidate)
    result = startup_pipeline.run_startup({'resolved_submission': submission,
                                          'submission_contract_sha256': 'digest'}, {})
    assert result.status == 'FAIL' and result.evidence['cuda_initialized'] is False
    assert result.evidence['category'] == 'software'


def test_host_api_import_does_not_import_torch():
    process = subprocess.run([sys.executable, '-c', '''
import sys
class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('host imported torch')
sys.meta_path.insert(0, BlockTorch())
from model_preflight.execution import neural_workflow_api
assert 'torch' not in sys.modules
'''], capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize('as_directory', [False, True])
def test_nonregular_resource_is_rejected_without_opening_it(submitted, tmp_path, as_directory):
    neural_contract(submitted)
    checked = validate_submission(submitted)
    assert checked.status == 'PASS', checked.issues
    directory = tmp_path / 'data'
    directory.mkdir()
    fifo = directory / 'unbound_pipe'
    os.mkfifo(fifo)
    checked.resolved['resources'] = [{'name': 'input', 'kind': 'metadata',
                                     'path': str(directory if as_directory else fifo)}]
    request = WorkerRequest('startup', {'resolved_submission': checked.resolved,
        'submission_contract_sha256': submission_hash(checked.resolved)}, {})
    with pytest.raises(ValueError, match='regular file'):
        api._identity(request, float('inf'))


def test_prepared_archive_pilot_preserves_source_settings_and_exact_split_relation():
    import yaml

    from model_preflight.manifest import load_manifest

    if os.environ.get('MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS') != '1':
        pytest.skip('private archive API fixtures require MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS=1')
    root = Path('/mnt/d/MLEvolve/preflight_current_1000/contracts')
    node = '3d1cb2ec8aef494696c54df3c76a03f6'
    previous = root / 'astra_quest_feature_v1' / node
    current = root / 'revision61_neural_api_v1' / node
    required = [previous / 'manifest.yaml', current / 'manifest.yaml',
                current / 'workflow_reconstruction.json']
    if not all(path.is_file() for path in required):
        pytest.skip(f'private archived API fixtures are unavailable: {required}')
    old = yaml.safe_load((previous / 'manifest.yaml').read_text())
    new = yaml.safe_load((current / 'manifest.yaml').read_text())
    restored = copy.deepcopy(new)
    restored['candidate']['root'] = old['candidate']['root']
    restored['submission']['paths'] = old['submission']['paths']
    del restored['submission']['settings']['cpu_execute_full_workflow']
    del restored['submission']['workflow']
    assert restored == old and new['execution']['cpu_timeout_seconds'] == 900
    for item in new['submission']['code_files']:
        assert (previous / item['path']).read_bytes() == (current / item['path']).read_bytes()
    receipt = json.loads((current / 'workflow_reconstruction.json').read_text())
    for name, digest in receipt['artifact_hashes'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    checked = validate_submission(load_manifest(current / 'manifest.yaml'))
    assert checked.status == 'PASS', checked.issues
    profile = api.extract_split_program_profile(checked.resolved)
    assert api.prove_original_split(checked.resolved, profile)['status'] == 'PASS'
    assert api.prove_batch_grammar(checked.resolved, profile)['status'] == 'PASS'
