from pathlib import Path

import pytest

from model_preflight.api import check


def _manifest(
    tmp_path: Path,
    source: str,
    timeout: float = 4.0,
    *,
    allow_real_cpu_abstract_fallback: bool = False,
) -> Path:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "adapter.py").write_text(source, encoding="utf-8")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text(
        f"""
schema_version: 1
candidate: {{id: isolation, root: ./candidate, adapter: adapter:CandidateAdapter}}
task: {{name: test}}
scenarios: {{train_batch_sizes: [1], test_last_batch: false, run_validation: false}}
target: {{profile: nvidia/a10_24gb}}
execution:
  cpu_timeout_seconds: {timeout}
  allow_real_cpu_abstract_fallback: {str(allow_real_cpu_abstract_fallback).lower()}
  maximum_cpu_memory_mb: 4096
""",
        encoding="utf-8",
    )
    return manifest


def test_timeout_is_inconclusive(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        """
import time
time.sleep(30)
class CandidateAdapter:
    pass
""",
        timeout=1.0,
    )
    report = check(manifest, only={"construction"})
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert not report.gpu_submission_recommended
    assert report.stages[0].status.value == "INCONCLUSIVE"
    assert report.diagnostics[0].code == "CHK002"


def test_worker_crash_is_internal_error(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        """
import os
os._exit(17)
""",
    )
    report = check(manifest, only={"construction"})
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert not report.gpu_submission_recommended
    assert report.stages[0].status.value == "INTERNAL_ERROR"
    assert report.diagnostics[0].code == "CHK003"


def test_configured_real_cpu_abstract_fallback(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        """
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 1)
    def forward(self, value):
        if value.is_meta or type(value).__name__ == "FakeTensor":
            raise NotImplementedError("no abstract kernel")
        return self.layer(value)

class CandidateAdapter:
    def build_model(self, context):
        return Model()
    def build_optimizer(self, model, context):
        return torch.optim.SGD(model.parameters(), lr=0.1)
    def build_train_batch(self, scenario, device):
        return torch.randn(scenario["batch_size"], 4, device=device), None
    def training_step(self, model, batch, context):
        return model(batch[0]).mean()
""",
        allow_real_cpu_abstract_fallback=True,
    )
    report = check(manifest, only={"abstract_forward"})
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE", report.to_dict()
    assert not report.gpu_submission_recommended
    assert report.stages[0].status.value == "PASS"
    scenario = report.stages[0].evidence["scenarios"][0]
    assert scenario["backend"] == "real_cpu_fallback"


@pytest.mark.parametrize('pollution', ['module', 'native_registration'])
@pytest.mark.parametrize('authorized', [False, True])
def test_abstract_fallback_discards_import_pollution(tmp_path, pollution, authorized):
    registration = (
        'assert not hasattr(torch, "_preflight_import_marker"), "module state leaked"\n'
        'torch._preflight_import_marker = True\n'
        if pollution == 'module' else
        'library = torch.library.Library("preflight_isolation_test", "DEF")\n'
        'library.define("identity(Tensor value) -> Tensor")\n'
        'torch._preflight_test_library = library\n'
    )
    manifest = _manifest(tmp_path, '''
import os
import resource
import torch
from torch import nn
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert not torch.cuda.is_initialized()
assert resource.getrlimit(resource.RLIMIT_AS)[0] == 4096 * 1024 * 1024
assert resource.getrlimit(resource.RLIMIT_FSIZE)[0] == 1000000
print('import_pid=' + str(os.getpid()), flush=True)
''' + registration + '''
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 1)
    def forward(self, value):
        if value.is_meta or type(value).__name__ == 'FakeTensor':
            raise NotImplementedError('original unsupported metadata operation')
        return self.layer(value)

class CandidateAdapter:
    def build_model(self, context):
        return Model()
    def build_optimizer(self, model, context):
        return torch.optim.SGD(model.parameters(), lr=0.1)
    def build_train_batch(self, scenario, device):
        return torch.ones(scenario['batch_size'], 4, device=device), None
    def training_step(self, model, batch, context):
        return model(batch[0]).mean()
''', allow_real_cpu_abstract_fallback=authorized)
    report = check(manifest, only={'abstract_forward'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report
    assert not report.gpu_submission_recommended
    assert report.stages[0].status.value == ('PASS' if authorized else 'INCONCLUSIVE')
    evidence = report.stages[0].evidence['scenarios'][0]
    assert evidence['target_branch_status'] == 'UNKNOWN'
    assert 'original unsupported metadata operation' in evidence['target_branch_reason']
    attempts = evidence['abstract_fallback_attempts']
    assert attempts[0]['diagnostics'][0]['exception_type'] == 'NotImplementedError'
    assert 'original unsupported metadata operation' in attempts[0]['diagnostics'][0]['stack_trace']
    outputs = [attempt['evidence']['captured_stdout'] for attempt in attempts]
    outputs.append(evidence['captured_stdout'])
    pids = [output.split('import_pid=')[1].splitlines()[0] for output in outputs]
    assert len(pids) == len(set(pids)) == (4 if authorized else 3)
    assert report.coverage['target_metadata']['status'] == 'UNKNOWN'
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'
    if authorized:
        assert evidence['backend'] == 'real_cpu_fallback'
    else:
        assert 'backend' not in evidence
