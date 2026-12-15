import hashlib
import importlib.metadata
import json
import os
import py_compile
import sys
import textwrap

import pytest

from model_preflight.core.enums import StageStatus
from model_preflight.execution.startup_pipeline import (
    PipelineRaised,
    PipelineState,
    StartupFailure,
    _execute_validation,
    required_checks,
    run_startup,
    run_training,
)
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.manifest.models import ExecutionConfig
from model_preflight.manifest.submission import current_worker_identity, validate_submission

SOURCE = '''
import csv
import torch

def dataset(context):
    with open(context['resources']['train']) as handle:
        return list(csv.DictReader(handle))

def transform(sample, context):
    # Ordinary Python/data values need no source interpreter support.
    fields = {key: float(value) for key, value in sample.items()}
    return torch.tensor([fields['x'], fields['z']]), torch.tensor([fields['y']])

def collate(samples, context):
    return {'features': {'x': torch.stack([sample[0] for sample in samples])},
            'target': torch.stack([sample[1] for sample in samples])}

def model(context):
    return torch.nn.Linear(2, 1).to(context['device'])

def optimizer(model, context):
    return torch.optim.SGD(model.parameters(), lr=context['settings']['parameters']['lr'])

def forward(model, batch, context):
    return model(batch['features']['x'])

def loss(prediction, batch, context):
    return torch.nn.functional.mse_loss(prediction, batch['target'])

def entrypoint(state, context):
    return {'batch_size': context['batch_size'], 'device': context['device'],
            'precision': context['precision'], 'rows': len(state.dataset),
            'batch_rows': state.batch['target'].shape[0],
            'parameters': context['settings']['parameters']}
'''


def contract(tmp_path, source=SOURCE, kind='pytorch'):
    code = tmp_path / 'candidate.py'
    code.write_text(textwrap.dedent(source))
    data = tmp_path / 'data.csv'
    data.write_text('x,z,y\n1,2,3\n2,3,4\n3,4,5\n')
    output, scratch = tmp_path / 'outputs', tmp_path / 'scratch'
    output.mkdir()
    scratch.mkdir()
    roles = ['dataset', 'transform', 'collate', 'model', 'optimizer', 'forward', 'loss']
    if kind == 'cpu':
        roles = ['dataset', 'transform', 'collate', 'model', 'fit', 'predict']
    submission = {
        'version': 1, 'kind': kind, 'entrypoint': 'candidate:entrypoint',
        'code_files': [{'path': str(code),
                        'sha256': hashlib.sha256(code.read_bytes()).hexdigest()}],
        'worker': current_worker_identity(),
        'dependencies': [{'name': 'torch', 'version': importlib.metadata.version('torch'),
                          'import_name': 'torch', 'required': True}],
        'resources': [{'name': 'train', 'kind': 'dataset', 'path': str(data), 'required': True}],
        'paths': {'workdir': str(tmp_path), 'output_dir': str(output), 'scratch_dir': str(scratch)},
        'inputs': {'source': 'files',
                   'features': {'x': {'shape': ['batch', 2], 'dtype': 'float32'}},
                   'target': {'shape': ['batch', 1], 'dtype': 'float32',
                              'convention': 'regression'}},
        'settings': {'device': 'cpu', 'seed': 17, 'train_batch_size': 3, 'cpu_batch_size': 2,
                     'precision': 'fp32', 'parameters': {'lr': 0.01}},
        'pipeline': {role: 'candidate:' + role for role in roles},
    }
    manifest = {'candidate': {'root': str(tmp_path), 'kind': kind}, 'submission': submission,
                'execution': {}}
    result = validate_submission(manifest)
    assert result.status == 'PASS', result.issues
    manifest.update(resolved_submission=result.resolved,
                    submission_contract_sha256=result.contract_sha256)
    return manifest


def run(manifest):
    return SubprocessRunner(ExecutionConfig(maximum_cpu_memory_mb=8192)).run(
        WorkerRequest('startup', manifest), 45)


def test_shared_real_pipeline_completes_with_device_isolation(tmp_path):
    result = run(contract(tmp_path))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['pipeline_complete']
    assert result.evidence['cuda_initialized'] is False
    assert result.evidence['isolation']['gpu_devices'] == []
    assert result.evidence['isolation']['writes'] == 'private'
    assert result.evidence['parameter_count'] == 3
    assert result.evidence['data_reads'][0]['path'] == str(tmp_path / 'data.csv')
    assert result.evidence['settings_changes']['batch_size'] == {
        'declared': 3, 'requested_context': 1}
    assert result.evidence['observed_dtypes'] == {
        'model_parameters': ['torch.float32'], 'model_buffers': [],
        'prediction_tensor_leaves': ['torch.float32'], 'loss': 'torch.float32'}
    assert result.evidence['validation']['status'] == 'PASS'
    assert result.evidence['validation']['scope'] == 'reused_real_startup_batch'
    assert result.evidence['validation']['heldout_separation'] == 'NOT_ESTABLISHED'
    assert {'validation_data_provenance', 'validation_predict', 'validation_loss'} <= set(
        result.evidence['completed_checks'])


def test_bounded_startup_stops_before_entrypoint_and_records_executed_lines(tmp_path):
    source = SOURCE.replace('def entrypoint(state, context):',
                            'def entrypoint(state, context):\n'
                            '    raise AssertionError("full workflow must not run")')
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['scope'] == 'bounded_startup'
    assert result.evidence['sample']['training_records'] == 1
    assert result.evidence['pipeline_complete'] is True
    assert 'workflow' not in result.evidence
    assert 'entrypoint' not in result.evidence['completed_checks']
    assert result.evidence['source_trace_complete'] is True
    assert result.evidence['source_execution'][str(tmp_path / 'candidate.py')]
    assert result.evidence['configuration']['step_limits']['optimizer_updates'] == 1


def test_numerical_quality_does_not_reject_completed_startup_interfaces(tmp_path):
    source = SOURCE.replace(
        "return torch.nn.functional.mse_loss(prediction, batch['target'])",
        "return torch.nn.functional.mse_loss(prediction, batch['target']) * float('nan')")
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert {'forward', 'loss', 'backward', 'optimizer_step'} <= set(
        result.evidence['completed_checks'])
    assert not any(item.code.startswith('NUM') for item in result.diagnostics)


def test_expanded_preparation_sample_keeps_neural_update_batch_minimal(tmp_path):
    source = SOURCE.replace('def dataset(context):',
                            'def dataset(context):\n'
                            "    context['sample_evidence'] = {'reads': [{'records': 3}]}\n")
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['dataset_length'] == 3
    assert result.evidence['sample']['training_records'] == 1
    assert result.evidence['sample']['validation_records'] == 1


@pytest.mark.parametrize('steps', [1, 2])
@pytest.mark.parametrize('nonfinite', [False, True])
def test_unused_lazy_branch_preserves_initialized_parameter_checks(tmp_path, steps, nonfinite):
    source = SOURCE.replace('def model(context):', '''
class LazyBranch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.active = torch.nn.Linear(2, 1)
        self.unused = torch.nn.LazyLinear(4)

    def forward(self, value):
        return self.active(value)

def model(context):''').replace("return torch.nn.Linear(2, 1).to(context['device'])",
                               "return LazyBranch().to(context['device'])")
    if nonfinite:
        source = source.replace(
            "return torch.optim.SGD(model.parameters(), "
            "lr=context['settings']['parameters']['lr'])",
            "optimizer = torch.optim.SGD(model.parameters(), lr=0.01)\n"
            "    optimizer.register_step_post_hook(\n"
            "        lambda *args: model.active.weight.data.fill_(float('nan')))\n"
            "    return optimizer")
    manifest = contract(tmp_path, source)
    manifest['submission']['settings'].update(cpu_batch_size=1, cpu_accumulation_steps=steps)
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['uninitialized_parameters'] == ['unused.weight', 'unused.bias']
    assert result.evidence['parameter_count_scope'] == 'initialized_parameters_only'
    assert result.evidence['parameter_count'] == 3
    assert result.evidence['parameters_with_gradients'] == 2
    assert result.evidence['completed_checks'].count('optimizer_step') == 1


@pytest.mark.parametrize(('change', 'code'), [
    ("fields = {key: float(value) for key, value in sample.items()}", 'RUN001'),
    ("return torch.nn.Linear(2, 1).to(context['device'])", 'RUN001'),
    ("return model(batch['features']['x'])", 'SUB004'),
])
def test_actual_transform_dimension_and_bypassed_model_fail(tmp_path, change, code):
    replacement = {
        'RUN001': 'raise ValueError("broken transform")' if 'fields =' in change else
        "return torch.nn.Linear(4, 1).to(context['device'])",
        'SUB004': "return torch.ones_like(batch['target'], requires_grad=True)",
    }[code]
    result = run(contract(tmp_path, SOURCE.replace(change, replacement)))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == code
    assert result.evidence['pipeline_complete'] is False


def test_synthetic_bypass_cannot_satisfy_file_data_scope(tmp_path):
    source = SOURCE.replace("with open(context['resources']['train']) as handle:\n"
                            "        return list(csv.DictReader(handle))",
                            "return [{'x': 1, 'z': 2, 'y': 3}] * 3")
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
    assert result.diagnostics[0].code == 'DAT003'
    assert result.evidence['pipeline_complete'] is False


def test_valid_generator_dataset_is_unsupported_coverage_not_software_failure(tmp_path):
    source = SOURCE.replace('return list(csv.DictReader(handle))',
                            'yield from csv.DictReader(handle)')
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
    assert result.diagnostics[0].code == 'RUN002'
    assert '__len__ and integer __getitem__' in result.diagnostics[0].message
    assert result.evidence['category'] == 'coverage'
    assert result.evidence['pipeline_complete'] is False


def test_private_output_does_not_overwrite_training_output(tmp_path):
    source = SOURCE.replace('def dataset(context):',
                            "def dataset(context):\n"
                            "    with open(context['paths']['output_dir'] + '/marker', 'w') as f:\n"
                            "        f.write('private')")
    manifest = contract(tmp_path, source)
    marker = tmp_path / 'outputs' / 'marker'
    marker.write_text('training')
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert marker.read_text() == 'training'


def test_missing_bubblewrap_is_infrastructure_not_candidate_failure(tmp_path, monkeypatch):
    manifest = contract(tmp_path)
    monkeypatch.setenv('MODEL_PREFLIGHT_ISOLATION', 'bubblewrap')
    monkeypatch.setattr('model_preflight.execution.subprocess_runner.shutil.which', lambda _: None)
    result = run(manifest)
    assert result.status is StageStatus.INTERNAL_ERROR
    assert result.diagnostics[0].code == 'INFRA001'


def test_training_uses_original_batch_settings_and_verified_contract(tmp_path, monkeypatch):
    manifest = contract(tmp_path)
    path = tmp_path / 'resolved.json'
    path.write_text(json.dumps(manifest['resolved_submission']))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, 'candidate', raising=False)
    result = run_training(path, manifest['submission_contract_sha256'])
    assert result == {'batch_size': 3, 'device': 'cpu', 'precision': 'fp32', 'rows': 3,
                      'batch_rows': 3, 'parameters': {'lr': 0.01}}
    with pytest.raises(StartupFailure, match='hash changed'):
        run_training(path, 'sha256:' + '0' * 64)


def test_cpu_fit_predict_uses_actual_shared_pipeline(tmp_path):
    source = SOURCE.replace("return torch.nn.Linear(2, 1).to(context['device'])", "return {}")
    source += '''
def fit(model, batch, context):
    model['mean'] = float(batch['target'].mean())

def predict(model, batch, context):
    return [model['mean']] * len(batch['target'])
'''
    result = run(contract(tmp_path, source, kind='cpu'))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['prediction_scope'] == 'training_batch'
    assert result.evidence['prediction_shape'] == [1]
    assert {'fit', 'predict', 'validation_predict'} <= set(result.evidence['required_checks'])


def test_training_rejects_changed_target_environment_before_candidate_import(tmp_path, monkeypatch):
    manifest = contract(tmp_path)
    path = tmp_path / 'resolved.json'
    path.write_text(json.dumps(manifest['resolved_submission']))
    monkeypatch.delitem(sys.modules, 'candidate', raising=False)
    directory = os.getcwd()

    def changed_environment(submission):
        assert submission == manifest['resolved_submission']
        raise ValueError('target environment changed')

    monkeypatch.setattr('model_preflight.execution.target_environment.verify_target_environment',
                        changed_environment)
    with pytest.raises(StartupFailure, match='target environment changed') as exc:
        run_training(path, manifest['submission_contract_sha256'])
    assert exc.value.category == 'contract'
    assert 'candidate' not in sys.modules
    assert os.getcwd() == directory


def test_explicit_procedural_dataset_is_shared_and_reported(tmp_path):
    source = SOURCE.replace("with open(context['resources']['train']) as handle:\n"
                            "        return list(csv.DictReader(handle))",
                            "return [{'x': 1, 'z': 2, 'y': 3}] * 3")
    manifest = contract(tmp_path, source)
    manifest['submission']['inputs']['source'] = 'procedural'
    checked = validate_submission(manifest)
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['data_source'] == 'procedural'
    assert result.evidence['data_reads'] == []


def test_private_scratch_preserves_declared_source_and_real_data(tmp_path):
    manifest = contract(tmp_path)
    manifest['submission']['paths']['scratch_dir'] = str(tmp_path)
    checked = validate_submission(manifest)
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert (tmp_path / 'candidate.py').exists()


def test_resource_removed_after_controller_resolution_is_setup_failure(tmp_path):
    manifest = contract(tmp_path)
    (tmp_path / 'data.csv').unlink()
    result = run(manifest)
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.evidence['category'] == 'setup'
    assert result.diagnostics[0].code == 'SET001'


def test_imported_local_helper_requires_declared_identity(tmp_path):
    source = SOURCE.replace('import csv', 'import csv\nimport helper')
    (tmp_path / 'helper.py').write_text('VALUE = 1\n')
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'SUB004'
    assert 'helper' in result.diagnostics[0].message


def test_checker_exception_is_not_reported_as_candidate_failure(monkeypatch):
    def broken_isolation_probe():
        raise RuntimeError('checker probe failed')

    monkeypatch.setattr('model_preflight.execution.startup_pipeline._isolation',
                        broken_isolation_probe)
    result = run_startup({}, {})
    assert result.status == 'INTERNAL_ERROR'
    assert result.evidence['category'] == 'infra'
    assert result.diagnostics[0]['code'] == 'INFRA003'


def test_stale_timestamp_valid_bytecode_cannot_hide_dimension_failure(tmp_path):
    manifest = contract(tmp_path)
    path = tmp_path / 'candidate.py'
    timestamp = path.stat()
    py_compile.compile(str(path), doraise=True)
    path.write_text(path.read_text().replace('Linear(2, 1)', 'Linear(4, 1)'))
    os.utime(path, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
    assert path.stat().st_size == timestamp.st_size
    manifest['submission']['code_files'][0]['sha256'] = hashlib.sha256(
        path.read_bytes()).hexdigest()
    checked = validate_submission(manifest)
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert 'cannot be multiplied' in result.diagnostics[0].message


@pytest.mark.parametrize('signature', ['state', 'state, context, required'])
def test_training_entrypoint_signature_checked_without_invoking_training(tmp_path, signature):
    source = SOURCE.replace('def entrypoint(state, context):', f'def entrypoint({signature}):')
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'SUB004'
    assert 'must accept' in result.diagnostics[0].message


def operator_contract(tmp_path, source, reference, implementation):
    manifest = contract(tmp_path, source)
    for name, contents in [('reference_operator', reference), ('native_operator', implementation)]:
        path = tmp_path / (name + '.py')
        path.write_text(contents)
        manifest['submission']['code_files'].append({
            'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest['submission']['operators'] = {
        'custom': {'implementation': 'native_operator:operation',
                   'cpu_reference': 'reference_operator:operation',
                   'inputs': [{'shape': [None, 1], 'dtype': 'float32'}],
                   'gradient_inputs': [0], 'metadata': {'output_like': 0}}}
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


@pytest.mark.parametrize('exercise', [True, False])
def test_startup_selects_only_pinned_cpu_reference_and_requires_use(tmp_path, exercise):
    source = SOURCE
    if exercise:
        source = source.replace(
            "return model(batch['features']['x'])",
            "return context['operators']['custom'](model(batch['features']['x']))")
    manifest = operator_contract(
        tmp_path, source, 'def operation(value):\n    return value.square()\n',
        "raise RuntimeError('native implementation must not import in CPU startup')\n"
        'def operation(value):\n    return value.square()\n')
    result = run(manifest)
    if exercise:
        assert result.status is StageStatus.PASS, result.to_dict()
        receipt = result.evidence['operators'][0]
        assert receipt['numerical_execution'] is True
        assert receipt['observed_input_gradients'] == [0]
        assert receipt['implementation_execution'] == 'NOT_RUN'
        assert receipt['cuda_equivalence'] == 'NOT_ESTABLISHED'
        assert result.evidence['callables']['operator:custom']['reference'] == (
            'reference_operator:operation')
    else:
        assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
        assert 'was not exercised' in result.diagnostics[0].message
        assert result.evidence['pipeline_complete'] is False


def test_training_selects_implementation_without_importing_reference(tmp_path, monkeypatch):
    source = SOURCE[:SOURCE.index('def entrypoint(state, context):')] + '''
def entrypoint(state, context):
    return context['operators']['custom'](torch.ones(1)).item()
'''
    manifest = operator_contract(
        tmp_path, source,
        "raise RuntimeError('reference must not import in actual training')\n"
        'def operation(value):\n    return value + 7\n',
        'def operation(value):\n    return value + 7\n')
    path = tmp_path / 'resolved.json'
    path.write_text(json.dumps(manifest['resolved_submission']))
    for name in ('candidate', 'native_operator', 'reference_operator'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.chdir(tmp_path)
    assert run_training(path, manifest['submission_contract_sha256']) == 8


VALIDATION_SOURCE = '''
def validation_dataset(context):
    assert context['mode'] == 'validation'
    with open(context['resources']['validation']) as handle:
        return list(csv.DictReader(handle))

def validation_predict(model, batch, context):
    assert not model.training
    assert not torch.is_grad_enabled()
    assert (batch['features']['x'][:, 0] >= 10).all()
    return model(batch['features']['x'])

def validation_metric(prediction, batch, context):
    assert not torch.is_grad_enabled()
    return {'rmse': torch.nn.functional.mse_loss(prediction, batch['target']).sqrt()}
'''


def validation_contract(tmp_path, source=SOURCE + VALIDATION_SOURCE, kind='pytorch', *,
                        batch_size=None, overrides=False):
    manifest = contract(tmp_path, source, kind)
    data = tmp_path / 'validation.csv'
    data.write_text('x,z,y\n10,20,30\n20,30,40\n30,40,50\n')
    submission = manifest['submission']
    submission['resources'].append({'name': 'validation', 'kind': 'dataset',
                                    'path': str(data), 'required': True, 'startup_read': False})
    roles = ['validation_dataset', 'validation_predict', 'validation_metric']
    if overrides:
        roles += ['validation_transform', 'validation_collate']
    submission['pipeline'].update({role: 'candidate:' + role for role in roles})
    if batch_size is not None:
        submission['settings']['cpu_validation_batch_size'] = batch_size
    result = validate_submission(manifest)
    assert result.status == 'PASS', result.issues
    manifest.update(resolved_submission=result.resolved,
                    submission_contract_sha256=result.contract_sha256)
    return manifest


@pytest.mark.parametrize('batch_size', [None, 1])
def test_validation_runs_real_eval_prediction_and_metric_after_update(tmp_path, batch_size):
    source = (SOURCE + VALIDATION_SOURCE).replace(
        "assert not model.training",
        "assert not model.training\n"
        "    assert any(parameter.grad is not None for parameter in model.parameters())")
    manifest = validation_contract(tmp_path, source, batch_size=batch_size)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    evidence = result.evidence['validation']
    count = batch_size or 1
    assert evidence['status'] == 'PASS'
    assert evidence['batch_size'] == count
    assert evidence['sample_indices'] == list(range(count))
    assert evidence['prediction_shape'] == [count, 1]
    assert evidence['metric']['rmse'] >= 0
    assert evidence['data_reads'] == [{'resource': str(tmp_path / 'validation.csv'),
                                       'path': str(tmp_path / 'validation.csv')}]
    assert evidence['read_paths_overlap_training'] == []
    assert evidence['heldout_separation'] == 'NOT_ESTABLISHED'
    assert evidence['model_training_before'] is evidence['model_training_after'] is True
    assert evidence['callable_selection'] == {'validation_transform': 'transform',
                                               'validation_collate': 'collate'}
    assert result.evidence['isolation']['gpu_devices'] == []
    expected = required_checks('pytorch', manifest['submission']['pipeline'])
    assert result.evidence['required_checks'] == expected
    assert set(expected) <= set(result.evidence['completed_checks'])
    assert result.evidence['callables']['validation_metric']['sha256'] == (
        manifest['resolved_submission']['code_files'][0]['sha256'])


def test_validation_overrides_run_with_validation_context(tmp_path):
    source = SOURCE + VALIDATION_SOURCE + '''
def validation_transform(sample, context):
    assert context['mode'] == 'validation'
    sample['x'] = float(sample['x']) + 100
    return transform(sample, context)

def validation_collate(samples, context):
    result = collate(samples, context)
    assert (result['features']['x'][:, 0] >= 110).all()
    return result
'''
    result = run(validation_contract(tmp_path, source, overrides=True))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['validation']['callable_selection'] == {
        'validation_transform': 'validation_transform', 'validation_collate': 'validation_collate'}


def test_validation_checks_input_metadata_and_keeps_output_writes_private(tmp_path):
    source = SOURCE + VALIDATION_SOURCE + '''
def validation_collate(samples, context):
    with open(context['paths']['output_dir'] + '/marker', 'w') as handle:
        handle.write('private validation output')
    result = collate(samples, context)
    result['features']['x'] = result['features']['x'][:, :1]
    return result
'''
    source += '\nvalidation_transform = transform\n'
    manifest = validation_contract(tmp_path, source, overrides=True)
    marker = tmp_path / 'outputs' / 'marker'
    marker.write_text('training output')
    result = run(manifest)
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'DAT001'
    assert 'validation_predict' not in result.evidence['completed_checks']
    assert marker.read_text() == 'training output'


def test_validation_accepts_finite_scalar_metric(tmp_path):
    source = SOURCE + VALIDATION_SOURCE.replace(
        "{'rmse': torch.nn.functional.mse_loss(prediction, batch['target']).sqrt()}",
        "float(torch.nn.functional.mse_loss(prediction, batch['target']).sqrt())")
    result = run(validation_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert isinstance(result.evidence['validation']['metric'], float)


def test_cpu_validation_predicts_new_rows_after_actual_fit(tmp_path):
    source = SOURCE.replace("return torch.nn.Linear(2, 1).to(context['device'])", "return {}")
    source += VALIDATION_SOURCE.replace(
        "assert not model.training", "assert model['mean'] == 3.0").replace(
        "return model(batch['features']['x'])",
        "return torch.full_like(batch['target'], model['mean'])") + '''
def fit(model, batch, context):
    model['mean'] = float(batch['target'].mean())

def predict(model, batch, context):
    assert (batch['features']['x'][:, 0] < 10).all()
    return torch.full_like(batch['target'], model['mean'])
'''
    result = run(validation_contract(tmp_path, source, kind='cpu'))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['prediction_scope'] == 'training_batch'
    assert result.evidence['validation']['metric']['rmse'] > 20
    assert result.evidence['validation']['scope'] == 'declared_validation_batch'
    assert 'fit' in result.evidence['completed_checks']


@pytest.mark.parametrize(('prediction', 'code'), [
    ('torch.zeros(2, 1)', 'OUT001'),
    ("torch.full_like(batch['target'], float('nan'))", None),
])
def test_validation_checks_prediction_rows_without_numerical_quality_gate(
    tmp_path, prediction, code,
):
    source = SOURCE + VALIDATION_SOURCE.replace("return model(batch['features']['x'])",
                                               'return ' + prediction)
    result = run(validation_contract(tmp_path, source))
    if code is None:
        assert result.status is StageStatus.PASS, result.to_dict()
        assert 'validation_metric' in result.evidence['completed_checks']
        return
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == code
    assert result.evidence['validation']['status'] == 'FAIL'
    assert result.evidence['validation']['model_training_after'] is True
    assert 'validation_metric' not in result.evidence['completed_checks']


@pytest.mark.parametrize('metric', ["float('nan')", '[]', '{}', "{'rmse': [1.0]}"])
def test_validation_metric_requires_scalar_interface_without_quality_gate(tmp_path, metric):
    source = SOURCE + VALIDATION_SOURCE.replace(
        "{'rmse': torch.nn.functional.mse_loss(prediction, batch['target']).sqrt()}", metric)
    result = run(validation_contract(tmp_path, source))
    if metric == "float('nan')":
        assert result.status is StageStatus.PASS, result.to_dict()
        assert 'validation_metric' in result.evidence['completed_checks']
        return
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'VAL001'
    assert result.evidence['pipeline_complete'] is False


def test_actual_metric_api_exception_is_a_software_failure(tmp_path):
    pytest.importorskip('sklearn')
    source = SOURCE + VALIDATION_SOURCE.replace(
        "return {'rmse': torch.nn.functional.mse_loss(prediction, batch['target']).sqrt()}",
        "from sklearn.metrics import mean_squared_error\n"
        "    return mean_squared_error(batch['target'], prediction, squared=False)")
    result = run(validation_contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert 'validation_metric raised TypeError' in result.diagnostics[0].message
    assert 'squared' in result.diagnostics[0].message
    assert result.evidence['category'] == 'software'
    assert result.evidence['validation']['model_training_after'] is True


@pytest.mark.parametrize(('message', 'status', 'code'), [
    ("DefaultCPUAllocator: can't allocate memory: Error code 12", 'INCONCLUSIVE', 'RUN002'),
    ('DefaultCPUAllocator: out of memory', 'INCONCLUSIVE', 'RUN002'),
    ('candidate rejected an invalid memory layout', 'FAIL', 'RUN001'),
])
def test_validation_cpu_allocation_limit_is_not_a_confirmed_software_bug(
        tmp_path, message, status, code):
    source = SOURCE + VALIDATION_SOURCE.replace(
        "return model(batch['features']['x'])", f'raise RuntimeError({message!r})')
    result = run(validation_contract(tmp_path, source))
    assert result.status.value == status, result.to_dict()
    assert result.diagnostics[0].code == code
    assert result.evidence['validation']['status'] == status
    assert result.evidence['pipeline_complete'] is False


def test_validation_requires_observed_reads_and_never_invents_heldout_data(tmp_path):
    source = SOURCE + VALIDATION_SOURCE.replace(
        "with open(context['resources']['validation']) as handle:\n"
        "        return list(csv.DictReader(handle))",
        "return [{'x': 10, 'z': 20, 'y': 30}] * 3")
    result = run(validation_contract(tmp_path, source))
    assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
    assert result.diagnostics[0].code == 'DAT003'
    assert result.evidence['validation']['data_reads'] == []
    assert 'validation_predict' not in result.evidence['completed_checks']


def test_unsupported_validation_dataset_remains_unresolved(tmp_path):
    source = SOURCE + VALIDATION_SOURCE.replace('return list(csv.DictReader(handle))',
                                               'yield from csv.DictReader(handle)')
    result = run(validation_contract(tmp_path, source))
    assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
    assert result.diagnostics[0].code == 'RUN002'
    assert result.evidence['validation']['status'] == 'INCONCLUSIVE'


def test_validation_restores_nested_model_modes_and_grad_state_after_metric_failure():
    import torch

    model = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Dropout())
    model[1].eval()
    samples = [torch.ones(2), torch.ones(2)]

    def predict(model, batch, context):
        assert not any(module.training for module in model.modules())
        assert not torch.is_grad_enabled()
        return model(batch['features']['x'])

    def metric(prediction, batch, context):
        raise ValueError('real metric failed')

    state = PipelineState(
        {'kind': 'pytorch', 'settings': {'cpu_batch_size': 2}, 'resources': [],
         'code_files': [],
         'inputs': {'source': 'procedural', 'features': {
             'x': {'shape': ['batch', 2], 'dtype': 'float32'}}, 'target': None}},
        {'validation_dataset': lambda context: samples, 'transform': lambda value, context: value,
         'collate': lambda samples, context: {
             'features': {'x': torch.stack(samples)}, 'target': None},
         'validation_predict': predict, 'validation_metric': metric},
        model=model, evidence={'validation': {}, 'completed_checks': [], 'data_reads': []})
    with pytest.raises(PipelineRaised, match='real metric failed'):
        _execute_validation(state, {'device': 'cpu', 'mode': 'train', 'batch_size': 2})
    assert model.training and model[0].training and not model[1].training
    assert torch.is_grad_enabled()


def test_validation_operator_reference_keeps_training_backward_and_allows_no_grad(tmp_path):
    source = (SOURCE + VALIDATION_SOURCE).replace(
        "return model(batch['features']['x'])",
        "return context['operators']['custom'](model(batch['features']['x']))")
    source += '\ndef operation(value):\n    return value.square()\n'
    manifest = validation_contract(tmp_path, source)
    manifest['submission']['operators'] = {
        'custom': {'implementation': 'candidate:operation', 'cpu_reference': 'candidate:operation',
                   'inputs': [{'shape': [None, 1], 'dtype': 'float32'}],
                   'gradient_inputs': [0], 'metadata': {'output_like': 0}}}
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    training, validation = result.evidence['operators']
    assert training['grad_enabled'] is True
    assert training['observed_input_gradients'] == [0]
    assert validation['grad_enabled'] is False
    assert validation['observed_input_gradients'] == []
    assert training['numerical_execution'] is validation['numerical_execution'] is True
    assert result.evidence['validation']['status'] == 'PASS'


@pytest.mark.parametrize('start_method', ['fork', 'spawn'])
def test_isolated_startup_allows_tensor_dataloader_workers(tmp_path, start_method):
    source = SOURCE.replace(
        "return model(batch['features']['x'])",
        "loader = torch.utils.data.DataLoader(\n"
        "        torch.utils.data.TensorDataset(batch['features']['x']),\n"
        "        batch_size=2, num_workers=2, timeout=10,\n"
        f"        multiprocessing_context={start_method!r})\n"
        "    values = next(iter(loader))[0]\n"
        "    return model(values)",
    )
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['pipeline_complete']
    assert result.evidence['isolation']['network'] == 'isolated'
    assert result.evidence['cuda_initialized'] is False


@pytest.mark.parametrize('width', [2, 4])
def test_cpu_startup_resolves_cuda_probe_without_driver_query(tmp_path, width):
    prelude = '''import torch

def forbidden_cuda_query():
    raise AssertionError('CUDA discovery must not run during CPU startup')

torch.cuda._is_compiled = lambda: True
torch._C._cuda_getDeviceCount = forbidden_cuda_query
from torch.cuda import is_available as available
assert available() is False
'''
    source = prelude + SOURCE.replace('torch.nn.Linear(2, 1)',
                                     f'torch.nn.Linear({width}, 1)')
    result = run(contract(tmp_path, source))
    assert result.status is (StageStatus.PASS if width == 2 else StageStatus.FAIL), result.to_dict()
    assert result.evidence['cuda_availability'] == {
        'value': False, 'source': 'cpu_simulation', 'queried': False}
    if width == 4:
        assert 'mat1 and mat2' in result.diagnostics[0].message


def test_cpu_startup_invalid_cuda_probe_still_fails(tmp_path):
    source = 'import torch\ntorch.cuda.is_available(1)\n' + SOURCE
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.evidence['category'] == 'software'
    assert 'TypeError' in result.diagnostics[0].message



def test_cpu_startup_restores_availability_probe_after_error(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import torch

    from model_preflight.execution import startup_pipeline

    def original_probe():
        return True

    def fail_after_probe(*args, **kwargs):
        assert torch.cuda.is_available() is False
        raise RuntimeError('controlled preparation error')

    submission = {'code_root': '.', 'kind': 'pytorch', 'pipeline': {},
                  'paths': {'output_dir': str(tmp_path), 'scratch_dir': str(tmp_path)},
                  'settings': {'device': 'cpu', 'precision': 'fp32', 'train_batch_size': 1}}
    monkeypatch.setattr(torch.cuda, 'is_available', original_probe)
    monkeypatch.setattr(startup_pipeline, '_isolation', lambda: {})
    monkeypatch.setattr(startup_pipeline, '_resolved', lambda value: (submission, 'digest'))
    monkeypatch.setattr(startup_pipeline, 'pipeline_context',
                        lambda *args, **kwargs: {
                            'device': 'cpu', 'precision': 'fp32', 'batch_size': 1,
                            'reduced_workload': False, 'parameters': {}})
    monkeypatch.setattr(startup_pipeline, 'inspect_workflow_sources',
                        lambda value: {'status': 'INCONCLUSIVE'})
    monkeypatch.setattr(startup_pipeline, '_source_imports', lambda value: nullcontext())
    monkeypatch.setattr(startup_pipeline, 'prepare_pipeline', fail_after_probe)
    result = run_startup({'resolved_submission': submission,
                          'submission_contract_sha256': 'digest'}, {})
    assert result.status == 'INTERNAL_ERROR'
    assert 'controlled preparation error' in result.diagnostics[0]['message']
    assert torch.cuda.is_available is original_probe


@pytest.mark.parametrize('feature_name', ['x', 'target'])
@pytest.mark.parametrize(('width', 'status'), [(2, StageStatus.PASS), (3, StageStatus.FAIL),
                                             (0, StageStatus.FAIL)])
def test_cpu_data_dependent_features_retain_training_width_in_validation(
    tmp_path, width, status, feature_name,
):
    source = SOURCE.replace("return torch.nn.Linear(2, 1).to(context['device'])", 'return {}')
    source += VALIDATION_SOURCE.replace(
        'assert not model.training', "assert 'mean' in model").replace(
        "return model(batch['features']['x'])",
        "return torch.full_like(batch['target'], model['mean'])") + '''
def fit(model, batch, context):
    model['mean'] = float(batch['target'].mean())

def predict(model, batch, context):
    return torch.full_like(batch['target'], model['mean'])

def validation_transform(sample, context):
    x, y = transform(sample, context)
    return torch.cat([x[:1]] * WIDTH) if WIDTH else x[:0], y

validation_collate = collate
'''.replace('WIDTH', str(width))
    source = source.replace("{'features': {'x':", "{'features': {" + repr(feature_name) + ':')
    source = source.replace("batch['features']['x']", f"batch['features'][{feature_name!r}]")
    manifest = validation_contract(tmp_path, source, kind='cpu', overrides=True, batch_size=1)
    features = manifest['submission']['inputs']['features']
    features[feature_name] = features.pop('x')
    features[feature_name]['shape'] = ['batch', None]
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is status, result.to_dict()
    assert result.evidence['resolved_feature_shapes'] == {feature_name: [1, 2]}
    if status is StageStatus.PASS:
        assert result.evidence['validation']['status'] == 'PASS'
    else:
        assert result.diagnostics[0].code == 'DAT001'
        assert 'validation_predict' not in result.evidence['completed_checks']


def test_cpu_data_dependent_features_preserve_preparation_failure(tmp_path):
    source = SOURCE.replace("return torch.nn.Linear(2, 1).to(context['device'])", 'return {}')
    source = source.replace('fields = {key: float(value) for key, value in sample.items()}',
                            "raise KeyError('missing feature column')")
    source += '''
def fit(model, batch, context):
    raise AssertionError('fit must not run after failed preparation')

def predict(model, batch, context):
    raise AssertionError('predict must not run after failed preparation')
'''
    manifest = contract(tmp_path, source, kind='cpu')
    manifest['submission']['inputs']['features']['x']['shape'] = ['batch', None]
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert 'missing feature column' in result.diagnostics[0].message
    assert 'fit' not in result.evidence['completed_checks']


def _accumulation_contract(tmp_path, steps=2, source=SOURCE):
    manifest = contract(tmp_path, source)
    (tmp_path / 'data.csv').write_text('x,z,y\n1,2,3\n2,3,4\n3,4,5\n4,5,6\n5,6,7\n6,7,8\n')
    manifest['submission']['settings'].update(cpu_accumulation_steps=steps,
                                               train_accumulation_steps=8)
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


@pytest.mark.parametrize('steps', [2, 3])
@pytest.mark.parametrize('clip', [False, True])
def test_declared_accumulation_keeps_one_bounded_update(tmp_path, steps, clip):
    source = SOURCE.replace('import torch', 'import torch\nFORWARDS = 0\nSTEPS = 0')
    source = source.replace("return model(batch['features']['x'])", """global FORWARDS
    if context['mode'] == 'train':
        FORWARDS += 1
    else:
        assert STEPS == 1
    return model(batch['features']['x'])""")
    source = source.replace(
        "return torch.optim.SGD(model.parameters(), lr=context['settings']['parameters']['lr'])",
        """value = torch.optim.SGD(model.parameters(), lr=0.01)
    def before_step(optimizer, args, kwargs):
        assert FORWARDS == 1
        if CLIP:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    def after_step(optimizer, args, kwargs):
        global STEPS
        STEPS += 1
    value.register_step_pre_hook(before_step)
    value.register_step_post_hook(after_step)
    return value""".replace('CLIP', repr(clip)))
    result = run(_accumulation_contract(tmp_path, steps, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['sample_indices'] == [0]
    checks = result.evidence['completed_checks']
    assert checks.count('backward') == checks.count('optimizer_step') == 1
    assert result.evidence['configuration']['step_limits']['optimizer_updates'] == 1
    assert result.evidence['settings_changes']['accumulation_steps'] == {
        'declared': 8, 'requested_context': 1}


@pytest.mark.parametrize('change', [
    'transform_error', 'shape', 'nonfinite_loss', 'nonfinite_gradient',
    'disconnected_loss', 'bypassed_model', 'short_dataset',
])
def test_bounded_update_does_not_execute_later_training_microbatches(tmp_path, change):
    source = SOURCE.replace('import torch', 'import torch\nFORWARDS = 0')
    source = source.replace("return model(batch['features']['x'])", '''global FORWARDS
    FORWARDS += 1
    return model(batch['features']['x'])''')
    if change == 'transform_error':
        source = source.replace("fields = {key: float(value) for key, value in sample.items()}",
                                "fields = {key: float(value) for key, value in sample.items()}\n"
                                "    if fields['x'] > 2:\n"
                                "        raise ValueError('later input is broken')")
    elif change == 'shape':
        source = source.replace("torch.tensor([fields['x'], fields['z']])",
                                "torch.zeros(3) if fields['x'] > 2 else "
                                "torch.tensor([fields['x'], fields['z']])")
    elif change in {'nonfinite_loss', 'nonfinite_gradient', 'disconnected_loss'}:
        expression = {
            'nonfinite_loss': "prediction.sum() * float('nan')",
            'nonfinite_gradient': '(prediction.sum() - prediction.sum().detach()).sqrt()',
            'disconnected_loss': 'torch.tensor(1.0, requires_grad=True)',
        }[change]
        source = source.replace('def loss(prediction, batch, context):',
                                'def loss(prediction, batch, context):\n'
                                '    if context["mode"] == "train" and FORWARDS == 2:\n'
                                f'        return {expression}')
    elif change == 'bypassed_model':
        source = source.replace("return model(batch['features']['x'])",
                                "return (torch.ones_like(batch['target'], requires_grad=True) "
                                'if context["mode"] == "train" and FORWARDS == 2 '
                                "else model(batch['features']['x']))")
    manifest = _accumulation_contract(tmp_path, source=source)
    if change == 'short_dataset':
        (tmp_path / 'data.csv').write_text('x,z,y\n1,2,3\n2,3,4\n3,4,5\n')
        checked = validate_submission(manifest)
        assert checked.status == 'PASS', checked.issues
        manifest.update(resolved_submission=checked.resolved,
                        submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['sample_indices'] == [0]
    assert result.evidence['completed_checks'].count('backward') == 1
    assert result.evidence['completed_checks'].count('optimizer_step') == 1


def test_bounded_startup_reads_only_the_selected_sample(tmp_path):
    directory = tmp_path / 'samples'
    directory.mkdir()
    for index in range(1, 7):
        (directory / f'{index}.txt').write_text(str(index))
    source = SOURCE.replace("fields = {key: float(value) for key, value in sample.items()}",
                            "path = context['resources']['samples'] + '/' + sample['x'] + '.txt'\n"
                            "    with open(path) as handle:\n"
                            "        assert float(handle.read()) == float(sample['x'])\n"
                            "    fields = {key: float(value) for key, value in sample.items()}")
    manifest = _accumulation_contract(tmp_path, source=source)
    manifest['submission']['resources'].append({'name': 'samples', 'path': str(directory),
                                               'kind': 'dataset', 'required': True})
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    paths = {item['path'] for item in result.evidence['data_reads']}
    assert str(directory / '1.txt') in paths
    assert not {str(directory / f'{index}.txt') for index in range(2, 7)} & paths


def test_gradient_accumulation_training_context_retains_declared_steps(tmp_path):
    from model_preflight.execution.startup_pipeline import pipeline_context

    submission = _accumulation_contract(tmp_path)['resolved_submission']
    assert pipeline_context(submission, cpu_startup=False)['accumulation_steps'] == 8
    assert pipeline_context(submission, cpu_startup=True)['accumulation_steps'] == 1


@pytest.mark.parametrize('role', ['dataset', 'model', 'forward'])
def test_explicit_candidate_not_implemented_is_a_software_failure(tmp_path, role):
    lines = SOURCE.splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith(f'def {role}('))
    lines.insert(index + 1, "    raise NotImplementedError('candidate implementation is missing')")
    result = run(contract(tmp_path, '\n'.join(lines)))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert f'{role} raised NotImplementedError' in result.diagnostics[0].message
    assert result.evidence['category'] == 'software'


def test_unsupported_cpu_operator_not_implemented_remains_inconclusive(tmp_path):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            'return torch.linalg.svd(torch.eye(2).to_sparse())')
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
    assert result.diagnostics[0].code == 'RUN002'
    assert 'SparseCPU' in result.diagnostics[0].message
    assert result.evidence['category'] == 'coverage'


def test_library_not_implemented_remains_inconclusive(tmp_path):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            'return torch.distributions.Distribution().sample()')
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
    assert result.diagnostics[0].code == 'RUN002'
    assert result.evidence['category'] == 'coverage'


def test_process_sandbox_default_avoids_user_namespace_and_preserves_writes(tmp_path, monkeypatch):
    monkeypatch.delenv('MODEL_PREFLIGHT_ISOLATION', raising=False)
    monkeypatch.setattr('model_preflight.execution.subprocess_runner.shutil.which', lambda _: None)
    source = SOURCE.replace(
        "return torch.nn.Linear(2, 1).to(context['device'])",
        "from pathlib import Path\n"
        "    out_dir = Path(context['paths']['output_dir'])\n"
        "    out_dir.mkdir(parents=True, exist_ok=True)\n"
        "    (out_dir / 'marker').write_text('mutated')\n"
        "    return torch.nn.Linear(2, 1).to(context['device'])",
    )
    manifest = contract(tmp_path, source)
    marker = tmp_path / 'outputs' / 'marker'
    marker.write_text('training')
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    iso = result.evidence['isolation']
    assert iso['backend'] == 'process_sandbox'
    assert iso['user_namespace_requested'] is False
    assert iso['network'] == 'isolated'
    assert iso['network_hook'] == 'audit_hook'
    assert iso['gpu_devices'] == []
    assert marker.read_text() == 'training'


def test_process_sandbox_catches_runtime_value_error_as_confirmed_fail(tmp_path, monkeypatch):
    from model_preflight.core.enums import Classification
    monkeypatch.delenv('MODEL_PREFLIGHT_ISOLATION', raising=False)
    monkeypatch.setattr('model_preflight.execution.subprocess_runner.shutil.which', lambda _: None)
    source = SOURCE.replace(
        "def dataset(context):",
        "def dataset(context):\n    raise ValueError('bad tokenizer config')",
    )
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert result.diagnostics[0].classification is Classification.CONFIRMED
    assert 'ValueError' in result.diagnostics[0].message


def test_process_sandbox_blocks_network_connections(tmp_path, monkeypatch):
    monkeypatch.delenv('MODEL_PREFLIGHT_ISOLATION', raising=False)
    monkeypatch.setattr('model_preflight.execution.subprocess_runner.shutil.which', lambda _: None)
    source = SOURCE.replace(
        "def dataset(context):",
        "def dataset(context):\n"
        "    import socket\n"
        "    socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(('127.0.0.1', 1))",
    )
    result = run(contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'RUN001'
    assert 'PermissionError' in result.diagnostics[0].message
