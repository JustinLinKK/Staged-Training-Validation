"""Exact source and synthetic evidence only; no archived preparation or training."""

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
import test_neural_target_probe as target_fixture
import yaml
from test_neural_pilot_composition import observations
from test_neural_program_profile import edit_source, source_fixture
from test_neural_target_probe import execute, setup
from test_neural_workflow_api import host_phases

from model_preflight.core.enums import StageStatus
from model_preflight.execution import neural_target_probe
from model_preflight.execution import neural_workflow_api as api
from model_preflight.execution.neural_batch_shapes import bind_batch_shapes, prove_batch_grammar
from model_preflight.execution.neural_program_profile import extract_split_program_profile
from model_preflight.execution.startup_pipeline import StartupFailure, pipeline_context
from model_preflight.manifest import load_manifest
from model_preflight.manifest.submission import validate_submission

NODES = ('021e147336ed4d11b755353d4d0f66f2', 'ce07b3bc48704788a59f233576eec6a0')
FEATURES = ('question_features', 'answer_features', 'metadata')


@pytest.mark.parametrize('node', NODES)
def test_exact_three_feature_originals_have_conditional_batch_proof(tmp_path, node):
    submission = source_fixture(tmp_path, node)
    profile = extract_split_program_profile(submission)
    proof = prove_batch_grammar(submission, profile)
    assert proof['status'] == 'PASS' and proof['targets'] == 30
    assert proof['feature_names'] == list(FEATURES)
    assert proof['source_hashes'] == profile.source_hashes
    assert 'Requires observed full native folds and fresh target-size evidence' in proof['limits']


@pytest.mark.parametrize('node', NODES)
def test_prepared_binding_changes_only_authorization_and_private_paths(node):
    if os.environ.get('MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS') != '1':
        pytest.skip('private archive bindings require MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS=1')
    root = Path('/mnt/d/MLEvolve/preflight_current_1000/contracts')
    old_root = root / 'astra_quest_feature_v1' / node
    new_root = root / 'revision61_neural_three_feature_v1' / node
    required = [old_root / 'manifest.yaml', new_root / 'manifest.yaml',
                new_root / 'workflow_reconstruction.json']
    if not all(path.is_file() for path in required):
        pytest.skip(f'private archived binding fixtures are unavailable: {required}')
    old = yaml.safe_load((old_root / 'manifest.yaml').read_text())
    new = yaml.safe_load((new_root / 'manifest.yaml').read_text())
    restored = copy.deepcopy(new)
    restored['candidate']['root'] = old['candidate']['root']
    restored['submission']['paths'] = old['submission']['paths']
    del restored['submission']['settings']['cpu_execute_full_workflow']
    del restored['submission']['workflow']
    assert restored == old
    assert new['execution']['cpu_timeout_seconds'] == 900
    assert new['execution']['maximum_cpu_memory_mb'] == 8192
    for item in new['submission']['code_files']:
        assert (old_root / item['path']).read_bytes() == (new_root / item['path']).read_bytes()
    receipt = json.loads((new_root / 'workflow_reconstruction.json').read_text())
    for path, digest in receipt['artifact_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    checked = validate_submission(load_manifest(new_root / 'manifest.yaml'))
    assert checked.status == 'PASS', checked.issues
    profile = extract_split_program_profile(checked.resolved)
    assert prove_batch_grammar(checked.resolved, profile)['status'] == 'PASS'


@pytest.mark.parametrize('before,after', [
    ('nn.LayerNorm(256)', 'nn.BatchNorm1d(256)'),
    ('nn.Linear(192, 128)', 'nn.Linear(191, 128)'),
    ('torch.cat([question_output, answer_output], dim=1)',
     'torch.cat([question_output, answer_output], dim=0)'),
    ('return mse_loss\n', 'return ranking_loss\n'),
    ('np.vstack(outputs)', 'np.hstack(outputs)'),
    ('question_features=question_features.to(device)',
     'question_features=answer_features.to(device)'),
    ('class FeatureRegressor(nn.Module):',
     'def min(left, right):\n    return right\n\nclass FeatureRegressor(nn.Module):'),
])
def test_repinned_three_feature_algorithm_changes_stay_unsupported(tmp_path, before, after):
    submission = source_fixture(tmp_path, NODES[0])
    for filename in ('candidate.py', 'preparation.py'):
        edit_source(submission, filename, before, after)
    with pytest.raises(ValueError):
        prove_batch_grammar(submission, extract_split_program_profile(submission))


def test_same_towers_do_not_accept_the_unreviewed_soft_rank_loss(tmp_path):
    submission = source_fixture(tmp_path, '84e28636acc942f29d5d80d8b73d2c57')
    profile = extract_split_program_profile(submission)
    assert profile.features == FEATURES
    with pytest.raises(ValueError):
        prove_batch_grammar(submission, profile)


def three_feature_observations():
    profile, grammar, native, target = observations()
    profile.features = FEATURES
    grammar['feature_names'] = list(FEATURES)
    for role, receipt in target['batch_bindings'].items():
        rows = 64 if role == 'training' else 128
        widths = dict(zip(FEATURES, (7, 11, 3), strict=True))
        receipt['feature_shapes'] = {name: [rows, width] for name, width in widths.items()}
        receipt['dtypes'] = dict.fromkeys(FEATURES, 'float32')
        receipt['strides'] = {name: [4 * width, 4] for name, width in widths.items()}
    for fold, widths in zip(native['folds'], ((7, 11, 3), (9, 11, 5)), strict=True):
        fold['construction']['dataset_rows']['test_loader'] = 1
        fold['native_dataset_layouts'] = [
            {'shape': [67, width], 'dtype': '<f4', 'c_contiguous': False}
            for width in (*widths, 30)]
        fold['native_batch_layouts'] = [
            [{'shape': [rows, width], 'dtype': '<f4', 'c_contiguous': True}
             for width in (*widths, 30)] for rows in (32, 3)]
    return profile, grammar, native, target


def test_all_feature_widths_and_positive_tails_are_bound_without_dataset_conversion():
    proof = bind_batch_shapes(*three_feature_observations())
    assert proof['status'] == 'PASS'
    assert proof['executed_target_feature_widths'] == dict(zip(FEATURES, (7, 11, 3), strict=True))
    assert proof['folds'][1]['feature_widths'] == dict(zip(FEATURES, (9, 11, 5), strict=True))
    assert proof['folds'][0]['target_batch_sizes_including_tail'] == {
        'train_loader': [3, 64], 'valid_loader': [7, 128], 'test_loader': [1]}
    assert proof['numerical_training_equivalence_claimed'] is False
    assert proof['gpu_execution'] == 'NOT_RUN'


@pytest.mark.parametrize('mutation', [
    'missing_feature', 'extra_feature', 'feature_order', 'native_order', 'truncated_feature',
    'wrong_dtype', 'wrong_stride', 'zero_width', 'wrong_target', 'missing_target',
    'missing_fold', 'missing_population', 'empty_batch', 'different_source',
    'different_model', 'content_order', 'different_target_width', 'different_native_width',
])
def test_three_feature_or_tail_evidence_cannot_be_partially_matched(mutation):
    profile, grammar, native, target = three_feature_observations()
    training = target['batch_bindings']['training']
    fold = native['folds'][0]
    if mutation == 'missing_feature':
        training['feature_shapes'].pop('metadata')
    elif mutation == 'extra_feature':
        training['feature_shapes']['features'] = [64, 3]
    elif mutation == 'feature_order':
        profile.features = ('answer_features', 'question_features', 'metadata')
    elif mutation == 'native_order':
        batch = fold['native_batch_layouts'][0]
        batch[0], batch[1] = batch[1], batch[0]
    elif mutation == 'truncated_feature':
        fold['native_dataset_layouts'][1]['shape'][0] -= 1
    elif mutation == 'wrong_dtype':
        training['dtypes']['metadata'] = 'float64'
    elif mutation == 'wrong_stride':
        training['strides']['metadata'] = [4, 256]
    elif mutation == 'zero_width':
        fold['native_dataset_layouts'][2]['shape'][1] = 0
    elif mutation == 'wrong_target':
        fold['native_batch_layouts'][0][-1]['shape'][1] = 29
    elif mutation == 'missing_target':
        target['batch_bindings'].pop('validation')
    elif mutation == 'missing_fold':
        native['folds'].pop()
    elif mutation == 'missing_population':
        fold['construction']['dataset_rows'].pop('valid_loader')
    elif mutation == 'empty_batch':
        fold['native_batch_layouts'][0][0]['shape'][0] = 0
    elif mutation == 'different_source':
        grammar['source_hashes'] = {'different': 'source'}
    elif mutation == 'different_model':
        target['model_signature']['model_code'] = {'changed': 'code'}
    elif mutation == 'content_order':
        training['full_content_order_targets_match'] = False
    elif mutation == 'different_target_width':
        target['batch_bindings']['validation']['feature_shapes']['metadata'][1] = 4
        target['batch_bindings']['validation']['strides']['metadata'] = [16, 4]
    else:
        fold['native_dataset_layouts'][2]['shape'][1] = 4
    with pytest.raises((ValueError, KeyError)):
        bind_batch_shapes(profile, grammar, native, target)


@pytest.mark.parametrize('swapped', [False, True])
def test_actual_target_probe_binds_equal_shaped_question_and_answer(tmp_path, monkeypatch, swapped):
    preparation = target_fixture.PREPARATION.replace(
        'self.question_features = torch.cat([feature, feature], dim=1)',
        'self.question_features = feature').replace(
            'self.answer_features = feature', 'self.answer_features = feature + 1')
    monkeypatch.setattr(target_fixture, 'PREPARATION', preparation)
    monkeypatch.setattr(target_fixture, 'MODEL', target_fixture.MODEL.replace(
        'torch.nn.Linear(4, 30)', 'torch.nn.Linear(3, 30)'))
    submission, _context, request = setup(tmp_path, monkeypatch)
    original_profile = neural_target_probe.extract_split_program_profile

    def profile(value):
        result = original_profile(value)
        original_arrays = result.native_arrays

        def arrays(values, role):
            batch = original_arrays(values, role)
            batch['features']['question_features'] = (
                batch['features']['question_features'][:, :1].copy())
            batch['features']['answer_features'] += 1
            return batch

        result.native_arrays = arrays
        return result

    monkeypatch.setattr(neural_target_probe, 'extract_split_program_profile', profile)
    submission['inputs']['features']['question_features']['shape'] = ['batch', 1]
    context = pipeline_context(submission, cpu_startup=True)

    def alter(state):
        features = state.batch['features']
        assert features['question_features'].shape == features['answer_features'].shape
        features['question_features'], features['answer_features'] = (
            features['answer_features'], features['question_features'])

    if swapped:
        with pytest.raises(StartupFailure, match='native call changed full feature/target content'):
            execute(submission, context, request, change=alter)
    else:
        _probe, _state, result = execute(submission, context, request)
        assert result['status'] == 'PASS'


@pytest.mark.parametrize('missing', ['native', 'target'])
def test_grammar_feature_names_cannot_replace_runtime_evidence(missing):
    profile, grammar, native, target = three_feature_observations()
    if missing == 'native':
        native = {}
    else:
        target = {}
    with pytest.raises(ValueError, match='batch evidence is incomplete'):
        bind_batch_shapes(profile, grammar, native, target)


@pytest.mark.parametrize('feature', ['answer_features', 'metadata'])
def test_actual_target_probe_rejects_changed_secondary_feature(tmp_path, monkeypatch, feature):
    def alter(state):
        state.batch['features'][feature].add_(1)

    with pytest.raises(StartupFailure, match='native (buffer|call)') as caught:
        execute(*setup(tmp_path, monkeypatch), change=alter)
    assert caught.value.status == 'INCONCLUSIVE'


@pytest.mark.parametrize('missing_feature', [False, True])
def test_host_composition_requires_complete_three_feature_target_evidence(monkeypatch,
                                                                         missing_feature):
    request, runner, stages, _calls, _identity, _clock = host_phases(monkeypatch)
    profile, grammar, native, target = three_feature_observations()
    monkeypatch.setattr(api, 'extract_split_program_profile', lambda _value: profile)
    monkeypatch.setattr(api, 'prove_batch_grammar', lambda *_args: grammar)
    observed = stages[1].evidence['native_neural_workflow']['native_observations']
    observed['folds'] = native['folds']
    witness = stages[2].evidence['target_batch_software_check']
    witness['batch_bindings'] = target['batch_bindings']
    if missing_feature:
        witness['batch_bindings']['validation']['feature_shapes'].pop('metadata')
    result = api.run_neural_workflow(runner, request, 900)
    assert result.status is (StageStatus.INCONCLUSIVE if missing_feature else StageStatus.PASS)
    assert result.evidence['workflow']['status'] == ('INCONCLUSIVE' if missing_feature else 'PASS')
