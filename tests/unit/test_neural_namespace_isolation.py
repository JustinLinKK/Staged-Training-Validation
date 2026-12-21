"""Namespace identities must match the worker producer and differ from the host."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_neural_workflow_api import host_phases

from model_preflight.core.enums import StageStatus
from model_preflight.core.results import StageResult
from model_preflight.execution import neural_pilot_composition as composition
from model_preflight.execution import neural_workflow_api as api
from model_preflight.execution import startup_pipeline
from model_preflight.execution.subprocess_runner import _startup_command
from model_preflight.execution.worker_protocol import WorkerRequest


@pytest.fixture(params=['api', 'private'])
def consumer(request):
    def check(evidence):
        if request.param == 'api':
            api._isolated(StageResult('startup', StageStatus.PASS, evidence=evidence), 'contract')
        else:
            composition._isolated(evidence, 'contract')

    return check


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.setattr('os.readlink', lambda path: f'{Path(path).name}:[1]')
    return {'contract_sha256': 'contract', 'cuda_execution': 'NOT_RUN',
            'cuda_initialized': False, 'isolation': {
                'backend': 'bubblewrap', 'gpu_devices': [], 'network': 'isolated',
                'inputs': 'read_only', 'writes': 'private', 'namespaces': {
                    name: f'{name}:[2]' for name in ('mnt', 'pid', 'net', 'user')}}}


def test_actual_producer_namespace_strings_are_accepted(consumer, evidence, monkeypatch):
    monkeypatch.setenv('MODEL_PREFLIGHT_CPU_ISOLATED', '1')
    monkeypatch.setenv('MODEL_PREFLIGHT_HOST_NAMESPACES', json.dumps({
        name: f'{name}:[1]' for name in ('mnt', 'pid', 'net', 'user')}))
    monkeypatch.setattr('os.readlink', lambda path: f'{Path(path).name}:[2]')
    monkeypatch.setattr(Path, 'glob', lambda _self, _pattern: iter(()))
    evidence['isolation'] = startup_pipeline._isolation()
    monkeypatch.setattr('os.readlink', lambda path: f'{Path(path).name}:[1]')
    consumer(evidence)


def test_real_bubblewrap_receipt_is_accepted_without_candidate_execution(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_PREFLIGHT_ISOLATION', 'bubblewrap')
    workdir, private = tmp_path / 'contract', tmp_path / 'private'
    workdir.mkdir()
    private.mkdir()
    output, scratch = workdir / 'output', workdir / 'scratch'
    output.mkdir()
    scratch.mkdir()
    submission = {'paths': {'workdir': str(workdir), 'output_dir': str(output),
                            'scratch_dir': str(scratch)},
                  'worker': {'python_executable': sys.executable},
                  'code_files': [], 'resources': []}
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
    command, _ = _startup_command(
        WorkerRequest('startup', {'resolved_submission': submission}), private, environment)
    command[-2:] = ['-c', '''
import json
import sys
from model_preflight.execution.startup_pipeline import _isolation
assert 'torch' not in sys.modules
print(json.dumps(_isolation()))
''']
    process = subprocess.run(command, env=environment, capture_output=True, text=True,
                             timeout=30, check=False)
    assert process.returncode == 0, process.stderr
    isolation = json.loads(process.stdout)
    evidence = {'contract_sha256': 'contract', 'cuda_execution': 'NOT_RUN',
                'cuda_initialized': False, 'isolation': isolation}
    api._isolated(StageResult('startup', StageStatus.PASS, evidence=evidence), 'contract')
    composition._isolated(evidence, 'contract')
    for name in ('mnt', 'pid', 'net', 'user'):
        assert isolation['namespaces'][name] != os.readlink(f'/proc/self/ns/{name}')


@pytest.mark.parametrize('name', ['mnt', 'pid', 'net', 'user'])
def test_missing_or_host_equal_namespace_is_rejected(consumer, evidence, name):
    missing = copy.deepcopy(evidence)
    missing['isolation']['namespaces'].pop(name)
    with pytest.raises(ValueError, match='isolation evidence does not establish host separation'):
        consumer(missing)
    evidence['isolation']['namespaces'][name] = f'{name}:[1]'
    with pytest.raises(ValueError, match='host separation'):
        consumer(evidence)


@pytest.mark.parametrize('value', [True, 2, 'pid:[2]', 'mnt:2', 'mnt:[0]',
                                 'mnt:[-2]', 'mnt:[2]\n', 'mnt:[２]'])
def test_legacy_boolean_and_malformed_identity_are_rejected(consumer, evidence, value):
    evidence['isolation']['namespaces']['mnt'] = value
    with pytest.raises(ValueError, match='isolation evidence does not establish host separation'):
        consumer(evidence)


@pytest.mark.parametrize('namespaces', [None, [], {}, {
    name: f'{name}:[2]' for name in ('mnt', 'pid', 'net', 'user', 'ipc')}])
def test_namespace_map_requires_exact_expected_names(consumer, evidence, namespaces):
    evidence['isolation']['namespaces'] = namespaces
    with pytest.raises(ValueError, match='isolation evidence does not establish host separation'):
        consumer(evidence)


@pytest.mark.parametrize('failure', ['malformed', 'unavailable'])
def test_host_identity_must_be_available_and_valid(consumer, evidence, monkeypatch, failure):
    def readlink(_path):
        if failure == 'unavailable':
            raise OSError('namespace unavailable')
        return 'namespace-isolated'

    monkeypatch.setattr('os.readlink', readlink)
    with pytest.raises((ValueError, OSError)):
        consumer(evidence)


@pytest.mark.parametrize('key,value', [('backend', 'none'), ('gpu_devices', ['/dev/dxg']),
                                     ('network', 'host'), ('inputs', 'writable'),
                                     ('writes', 'host')])
def test_valid_namespaces_do_not_replace_other_sandbox_guards(consumer, evidence, key, value):
    evidence['isolation'][key] = value
    with pytest.raises(ValueError, match='isolation evidence does not establish host separation'):
        consumer(evidence)


@pytest.mark.parametrize('key,value', [('contract_sha256', 'other'),
                                     ('cuda_execution', 'RUN'), ('cuda_initialized', True)])
def test_contract_and_cuda_guards_remain_required(consumer, evidence, key, value):
    evidence[key] = value
    with pytest.raises(ValueError, match='CPU.*evidence|CPU execution'):
        consumer(evidence)


@pytest.mark.parametrize('role', [0, 1, 2])
def test_api_host_equal_phase_is_inconclusive_and_stops_following_phases(monkeypatch, role):
    request, runner, stages, calls, _identity, _clock = host_phases(monkeypatch)
    stages[role].evidence['isolation']['namespaces']['mnt'] = 'mnt:[1]'
    result = api.run_neural_workflow(runner, request, 900)
    assert result.status is StageStatus.INCONCLUSIVE
    assert result.evidence['workflow']['status'] == 'INCONCLUSIVE'
    assert result.diagnostics[0].code == 'WFL001'
    assert len(calls) == role + 1
