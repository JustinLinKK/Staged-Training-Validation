"""Mocked coordinator boundaries only; no subprocess or archive execution."""

import copy
import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, OverallStatus, Severity, StageStatus
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.execution.neural_pilot_composition import load_receipts

RUNNER = Path('/home/justin/MLEvolve/records/2026-12-08_preflight_1000/'
              'run_revision61_nn_full_pilot_v2.py')
if os.environ.get('MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS') != '1':
    pytest.skip('private archive coordinator requires MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS=1',
                allow_module_level=True)
if not RUNNER.is_file():
    pytest.skip(f'private archived coordinator is unavailable: {RUNNER}', allow_module_level=True)
spec = importlib.util.spec_from_file_location('neural_private_coordinator', RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture(tmp_path):
    identity = {'contract_sha256': 'contract', 'manifest_sha256': 'manifest'}
    calls = []
    producer = {'path': str(RUNNER), 'sha256': runner.sha(RUNNER)}
    callbacks = {role: (lambda role=role: calls.append(role) or {'role': role})
                 for role in runner.ROLES}
    return identity, calls, callbacks, dict.fromkeys(runner.ROLES, producer)


def test_four_phases_run_once_and_emit_consumable_parent_envelope(tmp_path):
    identity, calls, callbacks, producers = fixture(tmp_path)
    index = runner.run_phases(tmp_path, identity, lambda: copy.deepcopy(identity),
                              callbacks, producers, 900)
    path = tmp_path / 'host_index.json'
    records, evidence = load_receipts(path, runner.sha(path), identity)
    assert calls == list(runner.ROLES) and index['status'] == 'COMPLETE'
    assert list(records) == list(runner.ROLES)
    assert evidence['run_id'] == index['run_id']
    assert index['budget']['sequential_worker_seconds'] == 3615
    assert all(phase['identity_before'] == phase['identity_after'] == identity
               for phase in index['phases'].values())


@pytest.mark.parametrize('when', ['before', 'after'])
def test_changed_identity_never_becomes_a_completed_phase(tmp_path, when):
    identity, calls, callbacks, producers = fixture(tmp_path)
    captures = 0

    def capture():
        nonlocal captures
        captures += 1
        return {'changed': True} if when == 'before' or captures == 2 else identity

    index = runner.run_phases(tmp_path, identity, capture, callbacks, producers, 900)
    assert index['status'] == 'INCOMPLETE'
    assert list(index['phases']) == ['default']
    assert index['phases']['default']['exit_code'] is None
    assert 'artifact' not in index['phases']['default']
    assert calls == ([] if when == 'before' else ['default'])


def test_interruption_preserves_completed_artifacts_and_stops_later_work(tmp_path):
    identity, calls, callbacks, producers = fixture(tmp_path)

    def interrupted():
        raise TimeoutError('synthetic native timeout')

    callbacks['native'] = interrupted
    index = runner.run_phases(tmp_path, identity, lambda: identity, callbacks, producers, 900)
    assert index['status'] == 'INCOMPLETE' and calls == ['default']
    assert json.loads((tmp_path / 'default.json').read_text()) == {'role': 'default'}
    assert index['phases']['native']['exit_code'] is None
    assert not (tmp_path / 'target.json').exists()
    with pytest.raises(ValueError, match='incomplete'):
        path = tmp_path / 'host_index.json'
        load_receipts(path, runner.sha(path), identity)


def test_fidelity_sandbox_cannot_write_host_envelope(tmp_path):
    manifest = tmp_path / 'contract' / 'manifest.yaml'
    work = tmp_path / 'output' / 'fidelity_worker'
    submission = {'paths': {'output_dir': '/private/output', 'scratch_dir': '/private/scratch'},
                  'worker': {'python_executable': '/logical/.venv/bin/python'}}
    command = runner.fidelity_command(manifest, submission, work, RUNNER)
    position = command.index('--bind')
    assert command[position + 1:position + 3] == [str(work), str(work)]
    assert str(work.parent) not in command
    assert all(flag in command for flag in ('--unshare-net', '--unshare-pid', '--unshare-user'))
    assert command[command.index('--dev') + 1] == '/dev'
    assert command[-4:] == ['/logical/.venv/bin/python', str(RUNNER), str(manifest),
                            str(work / 'fidelity.json')]


def test_changed_fidelity_producer_is_rejected_before_spawn(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, 'FIDELITY_SHA', 'wrong')
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *_args, **_kwargs: calls.append('spawn'))
    with pytest.raises(ValueError, match='identity changed'):
        runner.run_fidelity(tmp_path / 'manifest.yaml', {}, tmp_path, 1)
    assert not calls


def test_fidelity_timeout_reaps_only_its_fresh_process_group(tmp_path, monkeypatch):
    waits, signals, launches = [], [], []

    def wait(*, timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise subprocess.TimeoutExpired('synthetic', timeout)
        return -15

    def spawn(command, **kwargs):
        launches.append(kwargs)
        return SimpleNamespace(pid=12345, wait=wait)

    monkeypatch.setattr(runner.subprocess, 'Popen', spawn)
    monkeypatch.setattr(runner, 'terminate_process_group', lambda pid: signals.append(pid))
    monkeypatch.setattr(runner, 'kill_process_group', lambda _pid: pytest.fail('unexpected kill'))
    submission = {'paths': {'output_dir': '/out', 'scratch_dir': '/scratch'},
                  'worker': {'python_executable': '/logical/python'}}
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run_fidelity(tmp_path / 'manifest.yaml', submission, tmp_path, 1)
    assert signals == [12345] and waits == [1, 2]
    assert launches[0]['start_new_session'] is True
    assert launches[0]['env']['CUDA_VISIBLE_DEVICES'] == ''


def test_incomplete_without_default_evidence_is_inconclusive(tmp_path):
    manifest = SimpleNamespace(candidate=SimpleNamespace(id='synthetic', root=tmp_path),
                               to_dict=lambda: {})
    report = runner.incomplete_report(manifest, {'interruption': 'missing dependency'}, tmp_path,
                                      {'manifest_sha256': 'manifest'})
    assert report.overall_status is OverallStatus.INCONCLUSIVE
    assert report.coverage['workflow_certificate'] is False
    assert report.gpu_submission_recommended is False


@pytest.mark.parametrize('changed', [False, True])
def test_partial_native_failure_requires_unchanged_host_phase_pins(tmp_path, changed):
    identity, _calls, callbacks, producers = fixture(tmp_path)
    manifest = SimpleNamespace(candidate=SimpleNamespace(id='synthetic', root=tmp_path),
                               to_dict=lambda: {})
    default = PreflightReport('synthetic', 'candidate', '61', OverallStatus.INCONCLUSIVE,
                               False, {}, [], [])
    native = StageResult('startup', StageStatus.FAIL, diagnostics=[Diagnostic(
        'RUN001', Severity.ERROR, 'startup', Classification.CONFIRMED, 'native candidate failed')],
        evidence={'contract_sha256': 'contract'})
    callbacks['default'] = default.to_dict
    callbacks['native'] = native.to_dict

    def interrupted():
        raise TimeoutError('target interrupted')

    callbacks['target'] = interrupted
    index = runner.run_phases(tmp_path, identity, lambda: identity, callbacks, producers, 900)
    if changed:
        index['phases']['native']['identity_before'] = {'contract_sha256': 'different'}
    report = runner.incomplete_report(manifest, index, tmp_path, identity)
    assert report.overall_status is (OverallStatus.INCONCLUSIVE if changed else OverallStatus.FAIL)
    assert report.coverage['workflow_certificate'] is False


def test_unindexed_default_failure_is_not_candidate_evidence(tmp_path):
    manifest = SimpleNamespace(candidate=SimpleNamespace(id='synthetic', root=tmp_path),
                               to_dict=lambda: {})
    report = PreflightReport('synthetic', 'candidate', '61', OverallStatus.FAIL, False, {}, [], [])
    (tmp_path / 'default.json').write_text(json.dumps(report.to_dict()))
    result = runner.incomplete_report(manifest, {}, tmp_path, {'manifest_sha256': 'manifest'})
    assert result.overall_status is OverallStatus.INCONCLUSIVE
