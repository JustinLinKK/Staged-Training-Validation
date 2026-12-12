import copy
import hashlib
import sys
from types import CodeType, SimpleNamespace

import pytest

from model_preflight.core.enums import StageStatus
from model_preflight.core.results import StageResult
from model_preflight.execution import neural_target_probe, startup_pipeline
from model_preflight.execution.pinned_workflow import PinnedProgram, _code_sha256
from model_preflight.execution.startup_pipeline import (
    StartupFailure,
    execute_startup,
    pipeline_context,
    prepare_pipeline,
)
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.manifest.models import ExecutionConfig

MODEL = '''import torch
class FeatureRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 30)
    def forward(self, question_features, answer_features, metadata):
        return self.linear(torch.cat([question_features, answer_features, metadata], dim=1))
'''

PREPARATION = '''import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace

train = pd.read_csv(_contract['resources']['input'] + '/train.csv')
test = pd.read_csv(_contract['resources']['input'] + '/test.csv')
sample = pd.read_csv(_contract['resources']['input'] + '/sample_submission.csv')
targets = np.repeat(train[['value']].to_numpy(dtype=np.float32), 30, axis=1)
train_index = np.arange(256)
valid_index = np.arange(256, 384)
class Dataset:
    def __init__(self, indices):
        feature = torch.from_numpy(train[['value']].to_numpy(dtype=np.float32)[indices])
        self.question_features = torch.cat([feature, feature], dim=1)
        self.answer_features = feature
        self.metadata = feature
        self.targets = torch.from_numpy(targets[indices])
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, index):
        return (self.question_features[index], self.answer_features[index],
                self.metadata[index], self.targets[index])
train_loader = SimpleNamespace(dataset=Dataset(train_index), batch_size=32)
valid_loader = SimpleNamespace(dataset=Dataset(valid_index), batch_size=64)
'''

PIPELINE = '''from pathlib import Path
import torch
from torch.utils.data import default_collate
from candidate import FeatureRegressor
def _stage(name, values):
    path = Path(__file__).with_name(name)
    exec(compile(path.read_text(), str(path), 'exec'), values)
def _prepare(context):
    key = '_prepared_' + context['mode']
    if key not in context:
        values = {'_contract': context}
        _stage('preparation.py', values)
        context[key] = values
    return context[key]
def dataset(context):
    return _prepare(context)['train_loader'].dataset
def validation_dataset(context):
    return _prepare(context)['valid_loader'].dataset
def transform(sample, context):
    return sample
def collate(samples, context):
    values = default_collate(samples)
    return {'features': dict(zip(('question_features', 'answer_features', 'metadata'),
                                values[:3])), 'target': values[3]}
def model(context):
    return FeatureRegressor()
def optimizer(model, context):
    return torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
def forward(model, batch, context):
    return model(**batch['features'])
def loss_fn(prediction, batch, context):
    return torch.nn.functional.mse_loss(prediction, batch['target'])
def validation_predict(model, batch, context):
    return model(**batch['features'])
def validation_metric(prediction, batch, context):
    return float(torch.mean((prediction - batch['target']) ** 2))
def train(state, context):
    raise AssertionError('target probe must never execute native training')
'''


def setup(tmp_path, monkeypatch):
    files = {'candidate.py': MODEL, 'pipeline.py': PIPELINE,
             'preparation.py': PREPARATION, 'remaining.py': '# Synthetic fixture only.\n'}
    for name, value in files.items():
        (tmp_path / name).write_text(value)
    hashes = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in files}
    # This small executable fixture tests probe mechanics, not the source grammar.
    # The separate profile suite validates the grammar against pinned source only.
    features = ('question_features', 'answer_features', 'metadata')

    def profile(_submission):
        compiled = compile(MODEL, str(tmp_path / 'candidate.py'), 'exec')
        cls = next(item for item in compiled.co_consts
                   if isinstance(item, CodeType) and item.co_name == 'FeatureRegressor')
        codes = {item.co_name: _code_sha256(item) for item in cls.co_consts
                 if isinstance(item, CodeType)}

        def arrays(values, role):
            import numpy as np

            index = values['train_index' if role == 'train_loader' else 'valid_index']
            feature = values['train'][['value']].to_numpy(dtype=np.float32)[index]
            return {'features': {'question_features': np.hstack([feature, feature]),
                                 'answer_features': feature.copy(), 'metadata': feature.copy()},
                    'target': values['targets'][index].copy()}
        return SimpleNamespace(
            target_batch=64, validation_multiplier=2, seed=2026,
            source_hashes={str(tmp_path / name): digest for name, digest in hashes.items()},
            preparation=PinnedProgram(tmp_path / 'pipeline.py', hashes['pipeline.py'], '_stage',
                                      tmp_path / 'preparation.py', hashes['preparation.py']),
            names={'contract': '_contract', 'train_indices': 'train_index',
                   'valid_indices': 'valid_index', 'train_loader': 'train_loader',
                   'valid_loader': 'valid_loader', 'population': 'train', 'id_column': 'qa_id'},
            features=features, dataset_attributes=(*features, 'targets'),
            native_arrays=arrays, class_codes={'model': codes})
    monkeypatch.setattr(neural_target_probe, 'extract_split_program_profile', profile)
    for name in ('candidate', 'pipeline'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    resources = [{'name': 'input', 'path': str(tmp_path), 'kind': 'metadata',
                  'required': True, 'startup_read': False}]
    for name, filename, rows in (('labels', 'train.csv', 384), ('test', 'test.csv', 2),
                                 ('schema', 'sample_submission.csv', 2)):
        path = tmp_path / filename
        path.write_text('qa_id,value\n' + ''.join(f'{index},{index / 384}\n'
                                                for index in range(rows)))
        resources.append({'name': name, 'path': str(path), 'kind': 'dataset',
                          'required': True, 'startup_read': True,
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    for name in ('output', 'scratch'):
        (tmp_path / name).mkdir()
    pipeline = {name: 'pipeline:' + name for name in (
        'dataset', 'transform', 'collate', 'model', 'optimizer', 'forward',
        'validation_dataset', 'validation_predict', 'validation_metric')}
    pipeline['loss'] = 'pipeline:loss_fn'
    submission = {
        'kind': 'pytorch', 'code_root': str(tmp_path), 'entrypoint': 'pipeline:train',
        'code_files': [{'path': str(tmp_path / name), 'sha256': value}
                       for name, value in hashes.items()],
        'resources': resources, 'pipeline': pipeline,
        'callable_files': {reference: str(tmp_path / 'pipeline.py')
                           for reference in [*pipeline.values(), 'pipeline:train']},
        'settings': {'seed': 2026, 'train_batch_size': 64, 'cpu_batch_size': 2,
                     'cpu_validation_batch_size': 16, 'precision': 'fp32',
                     'device': 'cuda', 'parameters': {}},
        'paths': {'workdir': str(tmp_path), 'output_dir': str(tmp_path / 'output'),
                  'scratch_dir': str(tmp_path / 'scratch')},
        'inputs': {'source': 'files', 'features': {
            name: {'shape': ['batch', width], 'dtype': 'float32'}
            for name, width in (('question_features', 2), ('answer_features', 1), ('metadata', 1))},
                   'target': {'shape': ['batch', 30], 'dtype': 'float32',
                              'convention': 'regression'}},
    }
    context = pipeline_context(submission, cpu_startup=True)
    request = {'contract_sha256': 'synthetic-contract', 'train_batch_size': 64,
               'validation_batch_size': 128}
    return submission, context, request


def execute(submission, context, request, *, change=None):
    probe = neural_target_probe.TargetBatchProbe(submission, context, 'synthetic-contract', request)
    context['batch_size'] = 64
    with probe:
        state = prepare_pipeline(submission, context)
        if change is not None:
            change(state)
        execute_startup(state, context, target_probe=probe)
        result = probe.finish(state)
    return probe, state, result


def test_real_target_batches_bind_original_source_data_model_and_metric(tmp_path, monkeypatch):
    submission, context, request = setup(tmp_path, monkeypatch)
    before = copy.deepcopy(submission)
    _, state, result = execute(submission, context, request)
    assert result['status'] == 'PASS'
    assert result['static_resolutions'] == []
    assert result['contract_sha256'] == 'synthetic-contract'
    assert result['batch_bindings']['training']['rows'] == 64
    assert result['batch_bindings']['validation']['rows'] == 128
    assert result['batch_bindings']['validation']['row_ids'] == list(map(str, range(256, 384)))
    assert state.evidence['source_trace_complete'] is True
    assert state.evidence['source_execution'][str(tmp_path / 'preparation.py')]
    assert state.evidence['prediction']['shape'] == [64, 30]
    assert state.evidence['validation']['prediction_shape'] == [128, 30]
    assert result['program_executions'][0]['program']['source_sha256']
    assert submission == before


@pytest.mark.parametrize('change', ['short', 'reordered', 'layout', 'mutated_dataset'])
def test_shortened_reordered_or_different_layout_batches_cannot_bind(tmp_path, monkeypatch, change):
    def alter(state):
        if change == 'short':
            state.batch['features'] = {key: value[:32]
                                       for key, value in state.batch['features'].items()}
            state.batch['target'] = state.batch['target'][:32]
        elif change == 'reordered':
            state.batch['target'] = state.batch['target'].flip(0)
        elif change == 'layout':
            value = state.batch['features']['question_features']
            state.batch['features']['question_features'] = value.T.contiguous().T
        else:
            state.dataset.question_features.add_(1)
            state.batch['features']['question_features'].add_(1)

    with pytest.raises(StartupFailure, match='native (buffer|call)') as caught:
        execute(*setup(tmp_path, monkeypatch), change=alter)
    assert caught.value.status == 'INCONCLUSIVE'


@pytest.mark.parametrize('field,value', [('contract_sha256', 'other-contract'),
                                       ('validation_batch_size', 16), ('train_batch_size', 32)])
def test_request_must_match_contract_and_target_batch_counts(tmp_path, monkeypatch, field, value):
    submission, context, request = setup(tmp_path, monkeypatch)
    request[field] = value
    with pytest.raises(StartupFailure, match='exact contract'):
        neural_target_probe.TargetBatchProbe(submission, context, 'synthetic-contract', request)


@pytest.mark.parametrize('filename', ['candidate.py', 'train.csv'])
def test_changed_source_or_csv_bytes_are_rejected(tmp_path, monkeypatch, filename):
    submission, context, request = setup(tmp_path, monkeypatch)
    path = tmp_path / filename
    path.write_text(path.read_text() + '\n')
    with pytest.raises(StartupFailure, match='hash changed'):
        neural_target_probe.TargetBatchProbe(submission, context, 'synthetic-contract', request)


def test_no_target_probe_uses_default_single_record_counts(tmp_path, monkeypatch):
    submission, context, _ = setup(tmp_path, monkeypatch)
    state = prepare_pipeline(submission, context)
    execute_startup(state, context)
    assert state.evidence['prediction']['shape'] == [1, 30]
    assert state.evidence['validation']['prediction_shape'] == [1, 30]
    assert 'target_batch_software_check' not in state.evidence


def test_startup_dispatch_keeps_target_evidence_separate_from_workflow(tmp_path, monkeypatch):
    submission, _context, request = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(startup_pipeline, '_isolation', lambda: {'status': 'MOCKED'})
    monkeypatch.setattr(startup_pipeline, '_resolved',
                        lambda _value: (submission, 'synthetic-contract'))
    response = startup_pipeline.run_startup(
        {'resolved_submission': submission, 'submission_contract_sha256': 'synthetic-contract'},
        {'_neural_target_probe': request})
    assert response.status == 'PASS', response.to_dict()
    assert response.evidence['target_batch_software_check']['status'] == 'PASS'
    assert response.evidence['static_resolutions'] == []
    assert 'full_workflow_execution' not in response.evidence
    assert submission['settings']['cpu_batch_size'] == 2
    assert submission['settings']['cpu_validation_batch_size'] == 16


def test_native_update_failure_is_not_discharged_by_probe(tmp_path, monkeypatch):
    def alter(state):
        def failing_loss(prediction, batch, context):
            raise RuntimeError('native loss failed')

        state.functions['loss'] = failing_loss

    with pytest.raises(startup_pipeline.PipelineRaised) as caught:
        execute(*setup(tmp_path, monkeypatch), change=alter)
    assert isinstance(caught.value.original, RuntimeError)
    assert str(caught.value.original) == 'native loss failed'


def test_fresh_request_does_not_run_full_workflow_or_mutate_manifest(monkeypatch):
    monkeypatch.setattr(neural_target_probe, 'extract_split_program_profile',
                        lambda _value: SimpleNamespace(target_batch=64, validation_multiplier=2))
    manifest = {'submission_contract_sha256': 'contract', 'resolved_submission': {
        'settings': {'cpu_execute_full_workflow': True}}}
    original = copy.deepcopy(manifest)
    observed = []

    def once(self, request, timeout_seconds):
        observed.append(request)
        assert request.stage == 'startup' and timeout_seconds == 30
        assert '_full_workflow_only' not in request.scenario
        return StageResult('startup', StageStatus.PASS, evidence={
            'target_batch_software_check': {'status': 'PASS', 'contract_sha256': 'contract',
                                          'train_batch_size': 64, 'validation_batch_size': 128}})

    def forbidden(*_args, **_kwargs):
        raise AssertionError('normal multi-phase run must not be used')

    monkeypatch.setattr(SubprocessRunner, '_run_once', once)
    monkeypatch.setattr(SubprocessRunner, 'run', forbidden)
    result = neural_target_probe.run_target_probe(manifest, ExecutionConfig(), 30)
    assert result.status is StageStatus.PASS
    assert len(observed) == 1 and manifest == original


def test_private_binding_is_carried_without_changing_original_manifest(monkeypatch):
    observed = []
    monkeypatch.setattr(neural_target_probe, 'extract_split_program_profile',
                        lambda value: observed.append(value) or SimpleNamespace(
                            target_batch=64, validation_multiplier=2))
    binding = {'kind': 'neural_training', 'loader': {'path': 'loader', 'symbol': '_stage'},
               'preparation_program': {'path': 'preparation'}, 'program': {'path': 'remaining'}}
    manifest = {'submission_contract_sha256': 'contract', 'resolved_submission': {}}
    before = copy.deepcopy(manifest)

    def once(_self, request, _timeout):
        assert request.manifest == before
        assert request.scenario['_neural_target_probe']['binding'] == binding
        return StageResult('startup', StageStatus.INCONCLUSIVE)

    monkeypatch.setattr(SubprocessRunner, '_run_once', once)
    neural_target_probe.run_target_probe(manifest, ExecutionConfig(), 30, binding=binding)
    assert observed[0]['workflow']['native_program'] == binding
    assert manifest == before


def test_private_binding_keeps_worker_submission_identity(tmp_path, monkeypatch):
    submission, context, request = setup(tmp_path, monkeypatch)
    before = copy.deepcopy(submission)
    request['binding'] = {
        'kind': 'neural_training', 'loader': {'path': str(tmp_path / 'pipeline.py'),
                                            'symbol': '_stage'},
        'preparation_program': {'path': str(tmp_path / 'preparation.py')},
        'program': {'path': str(tmp_path / 'remaining.py')}}
    probe = neural_target_probe.TargetBatchProbe(submission, context, 'synthetic-contract', request)
    assert probe.submission is submission and submission == before
    assert 'workflow' not in submission


def test_private_binding_does_not_accept_unknown_proof_fields(tmp_path, monkeypatch):
    submission, context, request = setup(tmp_path, monkeypatch)
    request['binding'] = {'kind': 'neural_training', 'claimed_complete': True}
    with pytest.raises(StartupFailure, match='binding is incomplete') as caught:
        neural_target_probe.TargetBatchProbe(submission, context, 'synthetic-contract', request)
    assert caught.value.status == 'INCONCLUSIVE'


@pytest.mark.parametrize('status,receipt', [(StageStatus.PASS, {}), (StageStatus.INCONCLUSIVE, {})])
def test_missing_or_inconclusive_worker_evidence_stays_unresolved(monkeypatch, status, receipt):
    monkeypatch.setattr(neural_target_probe, 'extract_split_program_profile',
                        lambda _value: SimpleNamespace(target_batch=64, validation_multiplier=2))
    def once(*_args):
        return StageResult('startup', status, evidence=receipt)

    monkeypatch.setattr(SubprocessRunner, '_run_once', once)
    result = neural_target_probe.run_target_probe(
        {'submission_contract_sha256': 'contract', 'resolved_submission': {}},
        ExecutionConfig(), 30)
    assert result.status is StageStatus.INCONCLUSIVE


def test_startup_dispatch_rejects_probe_in_native_worker(monkeypatch):
    submission = {'kind': 'cpu', 'code_root': '/synthetic', 'settings': {
        'cpu_execute_full_workflow': True, 'seed': 2026, 'parameters': {}, 'device': 'cpu',
        'train_batch_size': 64, 'precision': 'fp32'}, 'resources': [], 'paths': {},
                  'pipeline': {}}
    monkeypatch.setattr(startup_pipeline, '_isolation', lambda: {'status': 'MOCKED'})
    monkeypatch.setattr(startup_pipeline, '_resolved', lambda _value: (submission, 'contract'))
    response = startup_pipeline.run_startup(
        {'resolved_submission': submission, 'submission_contract_sha256': 'contract'},
        {'_full_workflow_only': True, '_neural_target_probe': {}})
    assert response.status == 'INCONCLUSIVE'
    assert 'cannot share the native worker' in response.diagnostics[0]['message']


@pytest.mark.parametrize('node', ['021e147336ed4d11b755353d4d0f66f2',
                                 '3d1cb2ec8aef494696c54df3c76a03f6'])
def test_actual_source_variants_build_probe_without_importing_candidate(tmp_path, node):
    from test_neural_program_profile import source_fixture
    from test_neural_workflow import context_for

    submission = source_fixture(tmp_path, node)
    resources = [{'name': 'input', 'path': str(tmp_path)}]
    for name, filename in (('labels', 'train.csv'), ('test', 'test.csv'),
                           ('schema', 'sample_submission.csv')):
        path = tmp_path / filename
        path.write_text('id,value\n1,0\n')
        resources.append({'name': name, 'path': str(path),
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    submission['resources'] = resources
    probe = neural_target_probe.TargetBatchProbe(
        submission, context_for(submission, tmp_path), 'contract', {
            'contract_sha256': 'contract', 'train_batch_size': 64, 'validation_batch_size': 128})
    assert probe.profile.names['model_class'] == 'FeatureRegressor'
    assert len(probe.profile.features) == (3 if node.startswith('021e') else 1)
    assert probe.source == {item['path']: item['sha256'].removeprefix('sha256:')
                            for item in submission['code_files']}


def test_changed_target_literal_controls_fresh_worker_request(tmp_path, monkeypatch):
    from test_neural_program_profile import edit_source, source_fixture

    submission = source_fixture(tmp_path)
    edit_source(submission, 'preparation.py', "64 if device.type == 'cuda' else 32",
                "96 if device.type == 'cuda' else 32")
    submission['settings']['train_batch_size'] = 96
    manifest = {'submission_contract_sha256': 'contract', 'resolved_submission': submission}
    before = copy.deepcopy(manifest)

    def once(_self, request, _timeout):
        assert request.scenario['_neural_target_probe'] == {
            'contract_sha256': 'contract', 'train_batch_size': 96, 'validation_batch_size': 192}
        return StageResult('startup', StageStatus.PASS, evidence={
            'target_batch_software_check': {'status': 'PASS', 'contract_sha256': 'contract',
                                          'train_batch_size': 96, 'validation_batch_size': 192}})

    monkeypatch.setattr(SubprocessRunner, '_run_once', once)
    result = neural_target_probe.run_target_probe(manifest, ExecutionConfig(), 30)
    assert result.status is StageStatus.PASS
    assert manifest == before


def test_unsupported_profile_is_coverage_not_candidate_failure(tmp_path):
    from test_neural_program_profile import edit_source, source_fixture
    from test_neural_workflow import context_for

    submission = source_fixture(tmp_path)
    edit_source(submission, 'remaining.py', 'optimizer.step()', 'optimizer.zero_grad()')
    with pytest.raises(StartupFailure) as caught:
        neural_target_probe.TargetBatchProbe(submission, context_for(submission, tmp_path),
                                             'contract', {})
    assert caught.value.status == 'INCONCLUSIVE' and caught.value.category == 'coverage'
    result = neural_target_probe.run_target_probe({
        'submission_contract_sha256': 'contract', 'resolved_submission': submission},
        ExecutionConfig(), 30)
    assert result.status is StageStatus.INCONCLUSIVE
    assert result.evidence['static_resolutions'] == []
