import hashlib
import sys

import pytest

from model_preflight.execution.startup_pipeline import PipelineRaised, PipelineState, _operation


@pytest.mark.parametrize('raises', [False, True])
def test_operation_preserves_prior_local_trace_and_restores_it(tmp_path, raises):
    path = tmp_path / 'candidate.py'
    path.write_text('def hook():\n    value = 1\n'
                    + ('    raise ValueError("candidate failure")\n' if raises else
                       '    return value\n'))
    namespace = {}
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    state = PipelineState({'code_files': [{'path': str(path),
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]}, {})
    events = []

    def observer(frame, event, arg):
        if frame.f_code.co_filename != str(path):
            return None
        events.append(event)
        frame.f_trace_lines = False
        return local

    def local(frame, event, arg):
        events.append(event)
        frame.f_trace_lines = False
        return local

    previous = sys.gettrace()
    sys.settrace(observer)
    try:
        if raises:
            with pytest.raises(PipelineRaised) as caught:
                _operation(state, 'model', namespace['hook'])
            assert isinstance(caught.value.original, ValueError)
        else:
            assert _operation(state, 'model', namespace['hook']) == 1
            assert state.evidence['source_execution'][str(path)] == [2, 3]
        assert events[0] == 'call' and events[-1] == 'return'
        assert 'line' in events
        assert state.evidence['source_trace_complete'] is True
        assert sys.gettrace() is observer
    finally:
        sys.settrace(previous)


def test_operation_cannot_certify_trace_disabled_by_candidate(tmp_path):
    path = tmp_path / 'candidate.py'
    path.write_text('import sys\ndef hook():\n    sys.settrace(None)\n    return 1\n')
    namespace = {}
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    state = PipelineState({'code_files': [{'path': str(path),
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]}, {})
    previous = sys.gettrace()
    assert _operation(state, 'model', namespace['hook']) == 1
    assert state.evidence['source_trace_complete'] is False
    assert sys.gettrace() is previous
