from pathlib import Path

import pytest
import yaml

from model_preflight import check
from model_preflight.engine.registry import STAGE_ORDER
from model_preflight.reporting.json_report import write_json
from model_preflight.reporting.text_report import render_text

SOURCE = '''
import torch
from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 1)
    def forward(self, x):
        if torch.cuda.is_available():
            x = x[:, :2]
        return self.layer(x)

class CandidateAdapter:
    def build_model(self, context):
        return Model()
    def build_optimizer(self, model, context):
        return torch.optim.SGD(model.parameters(), lr=0.1)
    def build_train_batch(self, scenario, device):
        return torch.ones(scenario['batch_size'], 4, device=device), None
    def training_step(self, model, batch, context):
        return model(batch[0]).mean()
    build_validation_batch = build_train_batch
    def validation_step(self, model, batch, context):
        return model(batch[0])
'''


def manifest(tmp_path: Path, source: str = SOURCE) -> Path:
    root = tmp_path / 'candidate'
    root.mkdir()
    (root / 'candidate.py').write_text(source)
    path = tmp_path / 'preflight.yaml'
    path.write_text(yaml.safe_dump({
        'schema_version': 1,
        'candidate': {'id': 'cuda-test', 'root': str(root),
                      'adapter': 'candidate:CandidateAdapter'},
        'task': {'name': 'test'},
        'scenarios': {'train_batch_sizes': [2], 'input_shapes': {'normal': [4]}},
        'execution': {'maximum_cpu_memory_mb': 4096, 'cpu_timeout_seconds': 30},
        'target': {'profile': 'nvidia/a10_24gb'},
    }))
    return path


def test_target_branch_bug_is_caught_without_gpu(tmp_path):
    report = check(manifest(tmp_path), only={'abstract_forward', 'cpu_training'})
    stages = {s.name: s for s in report.stages}
    assert stages['cpu_training'].status.value == 'PASS'
    assert stages['abstract_forward'].status.value == 'FAIL', report.to_dict()
    assert any(d.code == 'SHP002' for d in report.diagnostics)
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


@pytest.mark.parametrize('sizes,invalid_batch', [([1, 4], 4), ([4], 1), ([1, 4], None)])
def test_validation_checks_largest_and_partial_batches(tmp_path, sizes, invalid_batch):
    source = SOURCE.replace('self.layer = nn.Linear(4, 1)', 'self.layer = nn.Embedding(4, 1)')
    source = source.replace('if torch.cuda.is_available():\n            x = x[:, :2]\n'
                            '        return self.layer(x)', 'return self.layer(x)')
    source = source.replace('build_validation_batch = build_train_batch',
                            'def build_validation_batch(self, scenario, device):\n'
                            "        index = 4 if scenario['batch_size'] == "
                            f"{invalid_batch!r} else 0\n"
                            "        return torch.full((scenario['batch_size'],), index, "
                            "dtype=torch.int64, device=device), None")
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['scenarios']['train_batch_sizes'] = sizes
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'validation'})
    assert report.overall_status.value == (
        'BLOCK_INCONCLUSIVE' if invalid_batch is None else 'FAIL'), report.to_dict()
    assert not report.gpu_submission_recommended
    assert report.stages[0].status.value == ('PASS' if invalid_batch is None else 'FAIL')
    if invalid_batch is not None:
        assert any(d.scenario['batch_size'] == invalid_batch for d in report.diagnostics)


def test_lazy_validation_materializes_parameters_with_training_scenario(tmp_path):
    source = SOURCE.replace('nn.Linear(4, 1)', 'nn.LazyLinear(1)').replace(
        'if torch.cuda.is_available():\n            x = x[:, :2]\n', '')
    source = source.replace('    def build_train_batch(self, scenario, device):\n',
                            '    def build_train_batch(self, scenario, device):\n'
                            "        assert scenario['mode'] == 'train'\n")
    source = source.replace('    build_validation_batch = build_train_batch',
                            '    def build_validation_batch(self, scenario, device):\n'
                            "        return torch.ones("
                            "scenario['batch_size'], 4, device=device), None")
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['cpu_model_initialization'] = True
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'validation'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert report.stages[0].status.value == 'PASS'


@pytest.mark.parametrize('precision', ['fp16', 'bf16'])
@pytest.mark.parametrize('bug', [False, True])
def test_declared_target_autocast_checks_actual_metadata_dtypes(tmp_path, precision, bug):
    source = SOURCE.replace('self.layer = nn.Linear(4, 1)',
                            'self.layer = nn.Linear(4, 1)\n        self.head = nn.Linear(1, 1)')
    source = source.replace('if torch.cuda.is_available():\n            x = x[:, :2]\n'
                            '        return self.layer(x)',
                            'x = self.layer(x)\n'
                            '        if x.dtype in (torch.float16, torch.bfloat16):\n'
                            f'            x = x[:, :{0 if bug else 1}]\n'
                            '        return self.head(x)')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['target_autocast'] = True
    raw['scenarios']['precision'] = [precision]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == (
        'FAIL' if bug else 'BLOCK_INCONCLUSIVE'), report.to_dict()
    assert next(s for s in report.stages if s.name == 'cpu_training').status.value == 'PASS'
    if not bug:
        abstract = next(s for s in report.stages if s.name == 'abstract_forward')
        observed = abstract.evidence['scenarios'][0]['precision']
        assert observed['autocast_enabled'] is True
        assert observed['parameter_dtypes'] == ['torch.float32']
        assert observed['output_dtypes'] == [
            'torch.float16' if precision == 'fp16' else 'torch.bfloat16']
    else:
        assert any(d.code == 'SHP002' for d in report.diagnostics)
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


@pytest.mark.parametrize('precision', ['fp32', 'fp16', 'bf16'])
def test_cpu_sparse_fixture_checks_cuda_precision_without_gpu(tmp_path, precision):
    source = SOURCE.replace('self.layer = nn.Linear(4, 1)',
                            'self.weight = nn.Parameter(torch.ones(4, 1))')
    source = source.replace('if torch.cuda.is_available():\n            x = x[:, :2]\n'
                            '        return self.layer(x)',
                            'return torch.sparse.mm(x, self.weight)')
    source = source.replace("torch.ones(scenario['batch_size'], 4, device=device), None",
                            "torch.ones(scenario['batch_size'], 4, "
                            "device=device).to_sparse(), None")
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution'].update(cpu_fixture_initialization=True, target_autocast=True)
    raw['scenarios']['precision'] = [precision]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == (
        'BLOCK_INCONCLUSIVE' if precision == 'fp32' else 'FAIL'), report.to_dict()
    assert next(s for s in report.stages if s.name == 'cpu_training').status.value == 'PASS'
    if precision == 'fp32':
        evidence = next(s for s in report.stages if s.name == 'abstract_forward').evidence[
            'scenarios'][0]
        assert evidence['fixture_initialization'] == 'real_cpu'
        assert evidence['batch']['items'][0]['nnz'] == 8
    else:
        assert any('does not support' in d.message for d in report.diagnostics)
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


@pytest.mark.parametrize('autocast,precisions,extra_effect,expected', [
    (False, ['fp32', 'fp16', 'bf16'], False, 'INCONCLUSIVE'),
    (True, ['fp16'], False, 'PASS'),
    (True, ['fp32', 'fp16'], False, 'PASS'),
    (True, ['fp32', 'fp16', 'bf16'], False, 'PASS'),
    (True, ['fp32', 'fp16', 'bf16'], True, 'INCONCLUSIVE'),
])
def test_precision_only_warning_needs_complete_declared_amp_coverage(
    tmp_path, autocast, precisions, extra_effect, expected,
):
    helper = '''
def select_precision(requested):
    precision = requested if requested in {'fp16', 'bf16', 'fp32'} else 'fp32'
    if precision != 'fp32' and not torch.cuda.is_available():
        precision = 'fp32'
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        precision = 'fp32'
    return {'precision': precision}
'''
    if extra_effect:
        helper = helper.replace("return {'precision': precision}",
                                "state = torch.ones(1)\n    return {'precision': precision}")
    source = SOURCE.replace('if torch.cuda.is_available():\n            x = x[:, :2]', 'x = x')
    path = manifest(tmp_path, source + helper)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['target_autocast'] = autocast
    raw['scenarios']['precision'] = precisions
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'static_source', 'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert not report.gpu_submission_recommended
    diagnostic = next(d for d in report.diagnostics if d.code == 'GPU003')
    source_stage = next(stage for stage in report.stages if stage.name == 'static_source')
    resolution = source_stage.evidence.get('precision_selection_coverage', {})
    assert ((diagnostic.to_dict() in resolution.get('original_findings', []))
            == (expected == 'PASS'))
    if expected == 'PASS':
        assert resolution['resolution'] == 'target_autocast_metadata'
        assert resolution['checked_precisions'] == precisions
        assert diagnostic.to_dict() in resolution['original_findings']
    assert report.gpu_check_required is True
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


@pytest.mark.parametrize('target_bug', [False, True])
def test_declared_cpu_initialization_checks_lazy_model_on_logical_cuda(tmp_path, target_bug):
    source = SOURCE.replace('nn.Linear(4, 1)', 'nn.LazyLinear(1)')
    if not target_bug:
        source = source.replace('x = x[:, :2]', 'x = x')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['cpu_model_initialization'] = True
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == (
        'FAIL' if target_bug else 'BLOCK_INCONCLUSIVE'), report.to_dict()
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'
    if target_bug:
        assert any(d.code == 'SHP002' for d in report.diagnostics)
    else:
        abstract = next(s for s in report.stages if s.name == 'abstract_forward')
        assert abstract.evidence['scenarios'][0]['model_initialization'] == 'real_cpu'
        assert report.coverage['target_metadata']['status'] == 'PASS'


def test_lazy_model_keeps_normal_batch_feature_width_for_partial_batch(tmp_path):
    source = SOURCE.replace('nn.Linear(4, 1)', 'nn.LazyLinear(1)')
    source = source.replace('if torch.cuda.is_available():\n            x = x[:, :2]',
                            'x = torch.cat([x, torch.ones(x.shape[0], x.shape[0], '
                            'device=x.device)], dim=1)')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['cpu_model_initialization'] = True
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'construction', 'cpu_training', 'memory'})
    assert report.overall_status.value == 'FAIL', report.to_dict()
    construction = next(s for s in report.stages if s.name == 'construction')
    assert construction.evidence['parameter_count'] == 7
    assert 'uninitialized_parameter_tensors' not in construction.evidence
    training = next(s for s in report.stages if s.name == 'cpu_training')
    assert [s['status'] for s in training.evidence['scenarios']] == ['PASS', 'FAIL']
    assert any(d.code == 'SHP002' for d in report.diagnostics)


def test_declared_metadata_reaches_model_factory_and_fixture(tmp_path):
    source = SOURCE.replace('return Model()', "return nn.Linear(4, context['n_targets'])")
    source = source.replace("torch.ones(scenario['batch_size'], 4, device=device), None",
                            "torch.ones(scenario['batch_size'], 4, device=device), "
                            "torch.zeros(scenario['batch_size'], "
                            "scenario['n_targets'], device=device)")
    source = source.replace('return model(batch[0]).mean()',
                            'return torch.nn.functional.mse_loss(model(batch[0]), batch[1])')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['scenarios']['parameters'] = {'n_targets': 3}
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'construction', 'data_contract', 'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert all(stage.status.value == 'PASS' for stage in report.stages)
    assert report.normalized_manifest['scenarios']['parameters'] == {'n_targets': 3}


def test_import_failure_does_not_hide_source_shape_bug(tmp_path):
    source = 'import missing_cuda_extension\n' + SOURCE
    report = check(manifest(tmp_path, source), only=set(STAGE_ORDER))
    assert report.overall_status.value == 'FAIL'
    assert report.coverage['source_shapes']['status'] == 'FAIL'
    assert all(s.status.value == 'SKIPPED' for s in report.stages
               if s.name in {'construction', 'cpu_training', 'abstract_forward'})
    assert any(d.code == 'SHP002' and d.evidence.get('candidate_imported') is False
               for d in report.diagnostics)


def test_cpu_passes_remain_visible_with_cuda_unknown(tmp_path):
    source = SOURCE.replace('x = x[:, :2]', 'x = x')
    report = check(manifest(tmp_path, source), only=set(STAGE_ORDER))
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE'
    assert not report.gpu_submission_recommended
    assert report.coverage['stages']['cpu_training'] == 'PASS'
    assert report.coverage['source_shapes']['status'] == 'PASS'
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'
    write_json(report, tmp_path / 'report.json')
    assert 'Source shapes: PASS' in render_text(report)


def test_flash_import_contract_exposes_downstream_shape_bug(tmp_path):
    source = SOURCE.replace('import torch', 'import torch\nfrom flash_attn import flash_attn_func')
    source = source.replace('if torch.cuda.is_available():\n            x = x[:, :2]',
                            'x = x.reshape(x.shape[0], 1, 1, 4).half()\n'
                            '        x = flash_attn_func(x, x, x).flatten(1)')
    source = source.replace('nn.Linear(4, 1)', 'nn.Linear(3, 1, dtype=torch.float16)')
    path = manifest(tmp_path, source)
    report = check(path, only={'abstract_forward'})
    assert report.overall_status.value == 'FAIL', report.to_dict()
    assert any(d.code == 'SHP002' for d in report.diagnostics)


@pytest.mark.parametrize('packed', ['qkv', 'kv'])
def test_packed_flash_contract_checks_shape_and_dtype_without_cuda(tmp_path, packed):
    name = f'flash_attn_{packed}packed_func'
    source = SOURCE.replace('import torch', f'import torch\nfrom flash_attn import {name}')
    call = ('flash_attn_qkvpacked_func(torch.stack([x, x, x], dim=2))'
            if packed == 'qkv' else 'flash_attn_kvpacked_func(x, torch.stack([x, x], dim=2))')
    source = source.replace('if torch.cuda.is_available():\n            x = x[:, :2]',
                            'x = x.reshape(x.shape[0], 1, 1, 4).half()\n'
                            f'        x = {call}.flatten(1)')
    source = source.replace('nn.Linear(4, 1)', 'nn.Linear(4, 1, dtype=torch.float16)')
    report = check(manifest(tmp_path, source), only={'abstract_forward'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert report.stages[0].status.value == 'PASS'
    evidence = report.stages[0].evidence['scenarios'][0]
    assert any(name in contract for contract in evidence['operator_contracts'])
    assert evidence['precision']['output_dtypes'] == ['torch.float16']
    assert report.coverage['precision']['target_numerics'] == 'NOT_RUN'
    (tmp_path / 'candidate/candidate.py').write_text(source.replace('.half()', '.float()'))
    report = check(tmp_path / 'preflight.yaml', only={'abstract_forward'})
    assert report.overall_status.value == 'FAIL', report.to_dict()


def test_requested_precision_is_separate_from_actual_cpu_dtype(tmp_path):
    source = SOURCE.replace('x = x[:, :2]', 'x = x')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['scenarios']['precision'] = ['fp16']
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward', 'cpu_training'})
    coverage = report.coverage['precision']
    assert coverage['requested'] == ['fp16']
    assert coverage['cpu_checks'][0]['scenario_precision'] == 'fp32'
    assert coverage['cpu_checks'][0]['parameter_dtypes'] == ['torch.float32']
    assert coverage['cpu_checks'][0]['cast_checks'][0]['precision'] == 'fp16'
    assert coverage['target_metadata'][0]['requested'] == 'fp16'
    assert coverage['target_metadata'][0]['output_dtypes'] == ['torch.float32']
    assert coverage['target_numerics'] == 'NOT_RUN'


def test_parameters_are_checked_after_optimizer_step(tmp_path):
    source = SOURCE.replace('x = x[:, :2]', 'x = x')
    source = source.replace('class CandidateAdapter:', '''
class BrokenOptimizer(torch.optim.SGD):
    def step(self):
        with torch.no_grad():
            self.param_groups[0]['params'][0].fill_(float('inf'))

class CandidateAdapter:''').replace('return torch.optim.SGD(', 'return BrokenOptimizer(')
    report = check(manifest(tmp_path, source), only={'cpu_training'})
    assert report.overall_status.value == 'FAIL'
    assert report.diagnostics[0].code == 'NUM003'


def test_device_selection_can_pass_without_claiming_cuda_execution(tmp_path):
    source = SOURCE.replace('if torch.cuda.is_available():\n            x = x[:, :2]',
                            'device = "cuda" if torch.cuda.is_available() else "cpu"')
    report = check(manifest(tmp_path, source), only=set(STAGE_ORDER))
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert not report.gpu_submission_recommended
    assert report.gpu_check_required
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


def test_missing_cuda_grid_sample_metadata_uses_supported_cpu_metadata(tmp_path):
    source = SOURCE.replace('if torch.cuda.is_available():\n            x = x[:, :2]',
                            'grid = torch.zeros(x.shape[0], 2, 2, 2, device=x.device)\n'
                            '        x = torch.nn.functional.grid_sample(\n'
                            '            x.reshape(-1, 1, 2, 2), grid, '
                            'align_corners=False).flatten(1)')
    report = check(manifest(tmp_path, source), only={'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert all(stage.status.value == 'PASS' for stage in report.stages)
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


DEPENDENCY = {
    'operation': 'aten.nonzero.default', 'fallback': 'real_cpu',
    'depends_on': [{'path': [1], 'dtype': 'float32', 'shape': ['batch']}],
}


@pytest.mark.parametrize('inside_forward', [False, True])
@pytest.mark.parametrize('operation', ['aten._local_scalar_dense.default', 'torch.Tensor.numpy'])
def test_scalar_dependency_requires_completed_model_and_cpu_validation(
    tmp_path, inside_forward, operation,
):
    source = SOURCE.replace('if torch.cuda.is_available():\n            x = x[:, :2]',
                            'scale = x.sum().item()' if inside_forward else 'x = x')
    source = source.replace('return model(batch[0]).mean()',
                            'output = model(batch[0])\n'
                            '        count = batch[1].sum().item()\n'
                            '        return output.mean() / (count + 1)')
    source = source.replace('device=device), None',
                            "device=device), torch.ones(scenario['batch_size'], device=device)")
    if operation == 'torch.Tensor.numpy':
        source = source.replace('.sum().item()', '.detach().cpu().numpy().sum()')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['data_dependent_shapes'] = [{
        **DEPENDENCY, 'operation': operation,
        'metadata_path': 'model.forward',
    }]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE'
    assert not report.gpu_submission_recommended
    if not inside_forward:
        assert report.coverage['target_metadata']['status'] == 'PASS'
        partial = check(path, only={'abstract_forward'})
        assert partial.overall_status.value == 'BLOCK_INCONCLUSIVE'
        assert not partial.gpu_submission_recommended
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


def dynamic_source(labels):
    source = SOURCE.replace('if torch.cuda.is_available():\n            x = x[:, :2]', 'x = x')
    source = source.replace("device=device), None", f"device=device), {labels}")
    return source.replace('return model(batch[0]).mean()',
                          'logits = model(batch[0]).flatten()\n'
                          '        selected = logits[batch[1] > 0.5]\n'
                          '        return selected.sum() / (selected.numel() + 1)')


@pytest.mark.parametrize('labels', [
    "(torch.arange(scenario['batch_size'], device=device) % 2).float()",
    "torch.zeros(scenario['batch_size'], device=device)",
    "torch.ones(scenario['batch_size'], device=device)",
])
def test_declared_dynamic_shape_executes_real_cpu_loss(tmp_path, labels):
    path = manifest(tmp_path, dynamic_source(labels))
    raw = yaml.safe_load(path.read_text())
    raw['execution']['data_dependent_shapes'] = [DEPENDENCY]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only=set(STAGE_ORDER))
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    abstract = next(s for s in report.stages if s.name == 'abstract_forward')
    evidence = abstract.evidence['scenarios'][0]
    assert evidence['backend'] == 'real_cpu_fallback'
    assert evidence['fallback_operation'] == 'aten.nonzero.default'
    assert evidence['data_dependent_shapes'][0]['declared_dependencies'][0]['path'] == [1]
    assert report.coverage['target_metadata']['status'] == 'UNKNOWN'
    assert report.coverage['cuda_execution']['status'] == 'NOT_RUN'


def test_undeclared_dynamic_shape_remains_inconclusive(tmp_path):
    path = manifest(tmp_path, dynamic_source("torch.ones(scenario['batch_size'], device=device)"))
    report = check(path, only={'abstract_forward'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert report.stages[0].status.value == 'INCONCLUSIVE'


def test_dynamic_fallback_does_not_hide_nonfinite_loss(tmp_path):
    source = dynamic_source("torch.zeros(scenario['batch_size'], device=device)")
    source = source.replace('selected.sum() / (selected.numel() + 1)', 'selected.mean()')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['data_dependent_shapes'] = [DEPENDENCY]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward'})
    assert report.overall_status.value == 'FAIL', report.to_dict()
    assert any(d.code == 'NUM001' for d in report.diagnostics)


@pytest.mark.parametrize('run_cpu', [False, True])
def test_declared_metadata_path_requires_real_cpu_loss_validation(tmp_path, run_cpu):
    source = dynamic_source("torch.ones(scenario['batch_size'], device=device)")
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['data_dependent_shapes'] = [{**DEPENDENCY, 'metadata_path': 'model.forward'}]
    raw['scenarios']['train_batch_sizes'] = [2, 1024]
    path.write_text(yaml.safe_dump(raw))
    stages = {'abstract_forward', 'cpu_training'} if run_cpu else {'abstract_forward'}
    report = check(path, only=stages)
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert not report.gpu_submission_recommended
    abstract = next(s for s in report.stages if s.name == 'abstract_forward')
    assert all(s['logical_device'] == 'cuda' for s in abstract.evidence['scenarios'])
    assert all(s['metadata_path'] == 'model.forward' for s in abstract.evidence['scenarios'])
    assert abstract.evidence['loss_validation']['status'] == ('PASS' if run_cpu else 'UNKNOWN')
    if run_cpu:
        training = next(s for s in report.stages if s.name == 'cpu_training')
        sizes = [s['batch']['items'][0]['shape'][0] for s in training.evidence['scenarios']]
        assert sizes == [2, 1]


def test_declared_metadata_path_cannot_hide_a_bad_cpu_loss(tmp_path):
    source = dynamic_source("torch.zeros(scenario['batch_size'], device=device)")
    source = source.replace('selected.sum() / (selected.numel() + 1)', 'selected.mean()')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['data_dependent_shapes'] = [{**DEPENDENCY, 'metadata_path': 'model.forward'}]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward', 'cpu_training'})
    assert report.overall_status.value == 'FAIL', report.to_dict()
    assert any(d.code == 'NUM001' for d in report.diagnostics)


def test_dependency_inside_forward_cannot_claim_completed_forward_metadata(tmp_path):
    source = SOURCE.replace('if torch.cuda.is_available():\n            x = x[:, :2]',
                            'x = x[x[:, 0] > 0]')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['execution']['data_dependent_shapes'] = [{
        **DEPENDENCY, 'metadata_path': 'model.forward',
        'depends_on': [{'path': [0], 'dtype': 'float32', 'shape': ['batch', 4]}],
    }]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'abstract_forward'})
    assert report.overall_status.value == 'BLOCK_INCONCLUSIVE', report.to_dict()
    assert report.stages[0].status.value == 'INCONCLUSIVE'


@pytest.mark.parametrize('size', ['1', "min(scenario['batch_size'], 2)"])
def test_shrunk_batch_fails_before_training(tmp_path, size):
    source = SOURCE.replace("scenario['batch_size']", size)
    source = source.replace('return model(batch[0]).mean()',
                            'raise AssertionError("must not train")')
    path = manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    raw['scenarios']['train_batch_sizes'] = [2, 4]
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={'data_contract', 'cpu_training'})
    assert report.overall_status.value == 'FAIL', report.to_dict()
    assert all(d.code == 'DAT001' for d in report.diagnostics)
    assert next(s for s in report.stages if s.name == 'cpu_training').status.value == 'SKIPPED'
