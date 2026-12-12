import signal
import sys
from types import SimpleNamespace

import pytest
import torch
from test_file_resource_failures import LIMIT, run_file_workflow

from model_preflight.core.enums import StageStatus
from model_preflight.execution import file_resource
from model_preflight.execution.file_resource import TorchFileLimitObserver

SAVE = (
    "    destination = context['paths']['output_dir'] + '/checkpoint.pt'\n"
    "    torch.save({'weight': torch.zeros(1000001, dtype=torch.uint8)}, destination)\n"
)


def test_real_torch_save_limit_has_authenticated_write_evidence(tmp_path):
    result = run_file_workflow(tmp_path, SAVE)
    assert result.status is StageStatus.INTERNAL_ERROR, result.to_dict()
    assert result.diagnostics[0].code == 'INFRA003'
    assert result.evidence['category'] == 'infra'
    evidence = result.evidence['resource_error']
    assert evidence['signal'] == 'SIGXFSZ'
    assert evidence['file_bytes'] == LIMIT
    assert evidence['requested_storage_bytes'] == LIMIT + 1
    assert evidence['observed_rlimit_fsize_bytes'] == [LIMIT, LIMIT]
    assert evidence['writer_source'].endswith('/torch/serialization.py')
    assert len(evidence['writer_source_sha256']) == 64
    assert evidence['exception_type'] == 'RuntimeError'
    assert evidence['signal_delivery'] in {'cleanup_entry', 'record_write'}


def test_same_torch_save_succeeds_with_sufficient_finite_budget(tmp_path):
    result = run_file_workflow(tmp_path, SAVE, limit=2 * LIMIT)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert 'resource_error' not in result.evidence


@pytest.mark.parametrize('suffix', [
    "    raise RuntimeError('basic_ios::clear: iostream error')\n",
    "    raise RuntimeError('unexpected pos 704 vs 598')\n",
    ("    import signal\n"
     "    signal.raise_signal(signal.SIGXFSZ)\n"
     "    raise RuntimeError('unrelated candidate failure')\n"),
    ("    with open(context['paths']['output_dir'] + '/full.bin', 'wb') as handle:\n"
     "        handle.write(b'x' * 1000000)\n"
     "    raise RuntimeError('unrelated candidate failure')\n"),
])
def test_messages_manual_signal_and_unrelated_full_file_do_not_classify(tmp_path, suffix):
    result = run_file_workflow(tmp_path, suffix)
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert 'resource_error' not in result.evidence


@pytest.mark.parametrize('inside_handler', [False, True])
def test_handled_torch_exhaustion_cannot_mask_later_candidate_failure(tmp_path, inside_handler):
    suffix = '    try:\n' + ''.join('    ' + line for line in SAVE.splitlines(True))
    suffix += '    except RuntimeError:\n'
    suffix += ('        raise RuntimeError("later candidate failure")\n' if inside_handler else
               '        pass\n    raise RuntimeError("later candidate failure")\n')
    result = run_file_workflow(tmp_path, suffix)
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert 'resource_error' not in result.evidence


@pytest.mark.parametrize('mutation', [
    "os.unlink(destination)",
    "os.replace(destination, destination + '.moved')",
    "resource.setrlimit(resource.RLIMIT_FSIZE, (999999, 999999))",
    "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)",
])
def test_cleanup_after_same_native_failure_remains_infrastructure(tmp_path, mutation):
    suffix = '    import os, resource, signal\n    try:\n'
    suffix += ''.join('    ' + line for line in SAVE.splitlines(True))
    suffix += '    except RuntimeError:\n        ' + mutation + '\n        raise\n'
    result = run_file_workflow(tmp_path, suffix)
    assert result.status is StageStatus.INTERNAL_ERROR, result.to_dict()
    evidence = result.evidence['resource_error']
    assert evidence['signal'] == 'SIGXFSZ'
    assert not all(evidence['post_error_confirmation'].values())


def test_finally_cleanup_preserves_captured_resource_failure(tmp_path):
    suffix = '    import os\n    try:\n'
    suffix += ''.join('    ' + line for line in SAVE.splitlines(True))
    suffix += '    finally:\n        os.unlink(destination)\n'
    result = run_file_workflow(tmp_path, suffix)
    assert result.status is StageStatus.INTERNAL_ERROR, result.to_dict()
    evidence = result.evidence['resource_error']
    assert evidence['signal'] == 'SIGXFSZ'
    assert evidence['post_error_confirmation']['destination_unchanged'] is False


def test_changed_writer_cannot_use_native_exception_message(tmp_path):
    suffix = '''
    def fake_save(*args, **kwargs):
        raise RuntimeError('basic_ios::clear: iostream error')
    torch.save = fake_save
    torch.save(None, context['paths']['output_dir'] + '/checkpoint.pt')
'''
    result = run_file_workflow(tmp_path, suffix)
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert 'resource_error' not in result.evidence


def observer(tmp_path):
    return TorchFileLimitObserver(torch, {'paths': {'output_dir': str(tmp_path)}}, LIMIT)


def test_installed_writer_source_and_class_closure_are_authenticated(tmp_path):
    observed = observer(tmp_path)
    assert observed.ready
    assert observed._trusted()
    assert any(values for _, values in observed.closures)


def test_deferred_capture_rejects_foreign_cleanup_traceback(tmp_path):
    observed = observer(tmp_path)
    assert observed.ready
    try:
        raise RuntimeError('unrelated error outside installed save')
    except RuntimeError as error:
        original = error
    caller = SimpleNamespace(f_code=observed.save_code)
    context = object.__new__(observed.writer_context_type)
    arguments = (RuntimeError, original, original.__traceback__)
    # The tuple has a foreign traceback, never the native save -> _save chain.
    frame = SimpleNamespace(f_code=observed.exit_code, f_back=caller, f_lasti=0,
                            f_locals={'self': context, 'args': arguments})
    observed._capture(frame)
    assert observed.events == []


def test_changed_owned_function_is_rejected(tmp_path, monkeypatch):
    observed = observer(tmp_path)
    assert observed.ready
    monkeypatch.setattr(torch.serialization, '_save', lambda *args: None)
    assert not observed._trusted()


def test_missing_record_is_rejected(tmp_path, monkeypatch):
    original = file_resource.importlib.metadata.distribution

    class MissingRecord:
        files = []

    monkeypatch.setattr(file_resource.importlib.metadata, 'distribution',
                        lambda name: MissingRecord() if name == 'torch' else original(name))
    assert not observer(tmp_path).ready


@pytest.mark.parametrize('previous_kind', ['ignore', 'default', 'callable'])
def test_previous_signal_semantics_are_preserved(tmp_path, monkeypatch, previous_kind):
    calls = []

    def previous(number, frame):
        calls.append((number, frame))

    handler = {'value': {'ignore': signal.SIG_IGN, 'default': signal.SIG_DFL,
                         'callable': previous}[previous_kind]}
    prior = handler['value']
    monkeypatch.setattr(file_resource, 'getrlimit', lambda number: (LIMIT, LIMIT))
    monkeypatch.setattr(file_resource, '_getsignal', lambda number: handler['value'])
    monkeypatch.setattr(file_resource, '_signal',
                        lambda number, value: handler.update(value=value))
    observed = observer(tmp_path)
    with observed:
        if previous_kind == 'default':
            assert not observed.active
        else:
            observed._signal(signal.SIGXFSZ, sys._getframe())
            assert observed.active
            assert observed.events == []
    assert handler['value'] is prior
    assert len(calls) == (1 if previous_kind == 'callable' else 0)


def test_handler_replacement_is_not_overwritten_or_accepted(tmp_path, monkeypatch):
    handler = {'value': signal.SIG_IGN}
    monkeypatch.setattr(file_resource, 'getrlimit', lambda number: (LIMIT, LIMIT))
    monkeypatch.setattr(file_resource, '_getsignal', lambda number: handler['value'])
    monkeypatch.setattr(file_resource, '_signal',
                        lambda number, value: handler.update(value=value))
    observed = observer(tmp_path)
    with observed:
        handler['value'] = signal.SIG_DFL
    assert not observed.integrity
    assert handler['value'] is signal.SIG_DFL
    assert observed.failure(RuntimeError('unrelated')) is None
