"""Private composition negatives; archive fixtures are parsed, never executed."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_neural_program_profile import edit_source, source_fixture

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, OverallStatus, Severity, StageStatus
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.execution import neural_pilot_composition as composition
from model_preflight.execution.neural_batch_shapes import bind_batch_shapes, prove_batch_grammar
from model_preflight.execution.neural_program_profile import extract_split_program_profile


def test_actual_single_feature_source_has_batch_axis_proof(tmp_path):
    submission = source_fixture(tmp_path)
    profile = extract_split_program_profile(submission)
    proof = prove_batch_grammar(submission, profile)
    assert proof['status'] == 'PASS'
    assert proof['targets'] == 30 and proof['hidden_widths'] == [512, 256]
    assert proof['source_hashes'] == profile.source_hashes


@pytest.mark.parametrize('before,after', [
    ('nn.LayerNorm(512)', 'nn.BatchNorm1d(512)'),
    ('return mse_loss\n', 'return ranking_loss\n'),
    ('np.vstack(outputs)', 'np.hstack(outputs)'),
    ('from torch.nn import functional as F', 'from unrelated import functional as F'),
])
def test_repinned_algorithm_outside_shape_grammar_is_rejected(tmp_path, before, after):
    submission = source_fixture(tmp_path)
    for filename in ('candidate.py', 'preparation.py'):
        edit_source(submission, filename, before, after)
    profile = extract_split_program_profile(submission)
    with pytest.raises(ValueError):
        prove_batch_grammar(submission, profile)


def observations():
    profile = SimpleNamespace(folds=2, target_batch=64, validation_multiplier=2,
                              source_hashes={'source': 'hash'},
                              class_codes={'model': {'f': 'code'}})
    target = {'status': 'PASS', 'source_hashes': profile.source_hashes,
              'contract_sha256': 'contract', 'resource_hashes': {},
              'train_batch_size': 64, 'validation_batch_size': 128,
              'model_signature': {'model_code': profile.class_codes['model']}, 'batch_bindings': {}}
    for role, count in (('training', 64), ('validation', 128)):
        target['batch_bindings'][role] = {
            'full_content_order_targets_match': True, 'model_identity_matches': True,
            'rows': count, 'feature_shapes': {'features': [count, 7]},
            'target_shape': [count, 30], 'dtypes': {'features': 'float32'},
            'strides': {'features': [28, 4]}}
    native = {'native_execution_status': 'PASS', 'folds': []}
    for index, width in enumerate((7, 9)):
        native['folds'].append({
            'fold': index,
            'construction': {'dataset_rows': {'train_loader': 67, 'valid_loader': 135,
                                               'test_loader': 9}},
            'native_dataset_layouts': [{'shape': [67, width], 'dtype': '<f4'},
                                      {'shape': [67, 30], 'dtype': '<f4'}],
            'native_batch_layouts': [[{'shape': [32, width], 'dtype': '<f4', 'c_contiguous': True},
                                      {'shape': [32, 30], 'dtype': '<f4', 'c_contiguous': True}]],
        })
    grammar = {'status': 'PASS', 'targets': 30, 'source_hashes': profile.source_hashes}
    return profile, grammar, native, target


def test_fold_widths_and_positive_final_batches_are_explicit():
    proof = bind_batch_shapes(*observations())
    assert [fold['feature_width'] for fold in proof['folds']] == [7, 9]
    assert proof['executed_target_feature_width'] == 7
    assert proof['folds'][0]['target_batch_sizes_including_tail'] == {
        'train_loader': [3, 64], 'valid_loader': [7, 128], 'test_loader': [9]}
    assert proof['numerical_training_equivalence_claimed'] is False


@pytest.mark.parametrize('mutation', ['missing_fold', 'zero_width', 'changed_targets',
                                    'wrong_dtype', 'wrong_layout', 'changed_order',
                                    'different_model', 'missing_population', 'empty_batch',
                                    'different_grammar'])
def test_shapes_do_not_discharge_unmatched_runtime_bindings(mutation):
    profile, grammar, native, target = observations()
    if mutation == 'missing_fold':
        native['folds'].pop()
    elif mutation == 'zero_width':
        native['folds'][1]['native_dataset_layouts'][0]['shape'][1] = 0
    elif mutation == 'changed_targets':
        native['folds'][1]['native_dataset_layouts'][1]['shape'][1] = 29
    elif mutation == 'wrong_dtype':
        target['batch_bindings']['training']['dtypes']['features'] = 'float64'
    elif mutation == 'wrong_layout':
        target['batch_bindings']['training']['strides']['features'] = [4, 256]
    elif mutation == 'changed_order':
        target['batch_bindings']['validation']['full_content_order_targets_match'] = False
    elif mutation == 'different_model':
        target['model_signature']['model_code'] = {'f': 'changed'}
    elif mutation == 'missing_population':
        del native['folds'][0]['construction']['dataset_rows']['test_loader']
    elif mutation == 'empty_batch':
        native['folds'][0]['native_batch_layouts'][0][0]['shape'][0] = 0
    else:
        grammar['source_hashes'] = {'different': 'source'}
    with pytest.raises(ValueError):
        bind_batch_shapes(profile, grammar, native, target)


def host_records(tmp_path, monkeypatch):
    profile, grammar, observed, target_receipt = observations()
    manifest = SimpleNamespace(candidate=SimpleNamespace(id='synthetic'),
                               to_dict=lambda: {'original': 'manifest'})
    submission = {'kind': 'pytorch', 'settings': {'device': 'cuda', 'precision': 'fp32',
                  'cpu_batch_size': 2, 'cpu_validation_batch_size': 16}, 'pipeline': {}}
    binding = {'kind': 'neural_training', 'loader': {'path': 'loader', 'symbol': 'load'},
               'preparation_program': {'path': 'preparation'}, 'program': {'path': 'remaining'}}
    checked = SimpleNamespace(status='PASS', resolved=submission, contract_sha256='contract')
    identity = {'contract_sha256': 'contract', 'resources': {}, 'source': 'current-checker'}
    monkeypatch.setattr(composition, 'validate_submission', lambda _value: checked)
    monkeypatch.setattr(composition, 'execution_identity', lambda _value: identity)
    monkeypatch.setattr(composition, 'extract_split_program_profile', lambda _value: profile)
    original = {'status': 'PASS', 'source_hashes': profile.source_hashes}
    monkeypatch.setattr(composition, 'prove_original_split', lambda *_args: original)
    monkeypatch.setattr(composition, 'prove_batch_grammar', lambda *_args: grammar)
    monkeypatch.setattr(composition.os, 'readlink', lambda path: f'{Path(path).name}:[1]')
    isolation = {'backend': 'bubblewrap', 'gpu_devices': [], 'network': 'isolated',
                 'inputs': 'read_only', 'writes': 'private',
                 'namespaces': {name: f'{name}:[2]' for name in ('mnt', 'pid', 'net', 'user')}}
    evidence = {'contract_sha256': 'contract', 'cuda_execution': 'NOT_RUN',
                'cuda_initialized': False, 'isolation': isolation}
    source = StageResult('static_source', StageStatus.PASS)
    stages = [StageResult(name, StageStatus.PASS, evidence=copy.deepcopy(evidence))
              for name in ('submission_contract', 'hardware', 'startup')]
    stages.insert(1, source)
    report = PreflightReport('synthetic', 'candidate', '61', OverallStatus.INCONCLUSIVE,
                             False, manifest.to_dict(), stages, [Diagnostic(
                                 'WFL001', Severity.WARNING, 'workflow',
                                 Classification.INCONCLUSIVE, 'missing full workflow')],
                             coverage={'scope': 'declared_workflow', 'failure_evidence': [],
                                       'source_shapes': {'status': 'PASS'},
                                       'startup': {'contract_sha256': 'contract',
                                                   'bounded_checks_complete': True},
                                       'target_metadata': {'status': 'PASS'}})
    observed.update({'contract_sha256': 'contract', 'source_hashes': profile.source_hashes,
                     'program_executions': [{'completed': True}, {'completed': True}],
                     'output': {'sha256': 'output'}})
    request = {'contract_sha256': 'contract', 'binding': binding, 'execute_full_native': True}
    receipt = {'contract_sha256': 'contract', 'native_execution_status': 'PASS',
               'private_request': request, 'private_request_sha256': composition._digest(request),
               'original_source_equivalence': original, 'native_observations': observed,
               'rng_boundaries': [{'boundary': name} for name in
                                  ('preparation_return', 'model_construction', 'suffix_entry')]}
    native = StageResult('startup', StageStatus.INCONCLUSIVE,
                          evidence={**copy.deepcopy(evidence), 'native_neural_workflow': receipt})
    target = StageResult('startup', StageStatus.PASS,
                          evidence={**copy.deepcopy(evidence),
                                    'target_batch_software_check': target_receipt})
    fidelity = dict.fromkeys(('candidate_preserved', 'full_datasets_equal', 'initial_weights_equal',
                             'updated_weights_equal', 'scheduler_state_equal', 'predictions_equal',
                             'metric_equal'), True)
    fidelity.update({'status': 'PASS', 'contract_sha256': 'contract', 'cuda_initialized': False,
                     'training_rows': 67, 'validation_rows': 135,
                     'training_samples': 2, 'validation_samples': 16})
    records = {'default': report.to_dict(), 'native': native.to_dict(), 'target': target.to_dict(),
               'fidelity': fidelity}
    producer = tmp_path / 'host_producer.py'
    producer.write_text('# Synthetic host producer identity; never executed.\n')

    def bind(values):
        phases = {}
        for number, (role, payload) in enumerate(values.items()):
            path = tmp_path / (role + '.json')
            path.write_text(json.dumps(payload))
            phases[role] = {'execution': 'fresh_cpu', 'run_id': 'synthetic-run',
                            'identity_before': identity, 'identity_after': identity, 'exit_code': 0,
                            'start': number, 'end': number + 1,
                            'producer': {'path': str(producer),
                                         'sha256': composition._sha(producer)},
                            'artifact': {'path': str(path), 'sha256': composition._sha(path)}}
        index = tmp_path / 'host_index.json'
        index.write_text(json.dumps({'origin': 'checker_host', 'status': 'COMPLETE',
                                     'run_id': 'synthetic-run', 'phases': phases,
                                     'phase_order': list(values),
                                     'controller': {'path': str(producer),
                                                    'sha256': composition._sha(producer)}}))
        return composition.load_receipts(index, composition._sha(index), identity)[1]
    return manifest, binding, records, bind, identity


def test_complete_bound_evidence_closes_generic_workflow_gap(tmp_path, monkeypatch):
    manifest, binding, records, bind, _identity = host_records(tmp_path, monkeypatch)
    result = composition.compose_pilot(manifest, binding, records, bind(records))
    assert result.overall_status is OverallStatus.PASS_WITH_RISK
    assert result.coverage['workflow_certificate'] is True
    assert result.coverage['unresolved_workflow'] == []
    assert result.coverage['static_resolutions'] == []
    assert result.coverage['composition']['original_records']['default']['overall_status'] \
        == 'INCONCLUSIVE'
    assert all(item.code != 'WFL001' for item in result.diagnostics)


@pytest.mark.parametrize('mutation', ['source_unknown', 'incomplete_paths', 'wrong_contract',
                                    'missing_fidelity', 'short_fidelity', 'missing_rng',
                                    'native_incomplete', 'wrong_target', 'missing_isolation'])
def test_unresolved_cpu_obligations_never_become_gpu_risk(tmp_path, monkeypatch, mutation):
    manifest, binding, records, bind, _identity = host_records(tmp_path, monkeypatch)
    native = records['native']['evidence']['native_neural_workflow']
    if mutation == 'source_unknown':
        records['default']['coverage']['source_shapes']['status'] = 'UNKNOWN'
    elif mutation == 'incomplete_paths':
        records['default']['coverage']['scope'] = 'component_checks'
    elif mutation == 'wrong_contract':
        native['contract_sha256'] = 'another'
    elif mutation == 'missing_fidelity':
        records['fidelity'].pop('metric_equal')
    elif mutation == 'short_fidelity':
        records['fidelity']['training_rows'] = 16
    elif mutation == 'missing_rng':
        native['rng_boundaries'].pop()
    elif mutation == 'native_incomplete':
        native['native_execution_status'] = 'INCONCLUSIVE'
    elif mutation == 'wrong_target':
        records['target']['evidence']['target_batch_software_check']['train_batch_size'] = 32
    else:
        records['native']['evidence']['isolation']['gpu_devices'] = ['/dev/dxg']
    result = composition.compose_pilot(manifest, binding, records, bind(records))
    assert result.overall_status is OverallStatus.INCONCLUSIVE
    assert result.coverage['workflow_certificate'] is False


def test_proven_candidate_failure_survives_independent_coverage_gap(tmp_path, monkeypatch):
    manifest, binding, records, bind, _identity = host_records(tmp_path, monkeypatch)
    records['native']['status'] = 'FAIL'
    records['native']['diagnostics'] = [Diagnostic(
        'RUN001', Severity.ERROR, 'startup', Classification.CONFIRMED,
        'native candidate raised').to_dict()]
    records['fidelity'].pop('metric_equal')
    result = composition.compose_pilot(manifest, binding, records, bind(records))
    assert result.overall_status is OverallStatus.FAIL
    assert result.gpu_submission_recommended is False


def test_demonstrated_target_metadata_incompatibility_remains_failure(tmp_path, monkeypatch):
    manifest, binding, records, bind, _identity = host_records(tmp_path, monkeypatch)
    hardware = next(stage for stage in records['default']['stages'] if stage['name'] == 'hardware')
    hardware['status'] = 'FAIL'
    hardware['diagnostics'] = [Diagnostic(
        'GPU109', Severity.ERROR, 'hardware', Classification.CONFIRMED,
        'declared target is incompatible').to_dict()]
    result = composition.compose_pilot(manifest, binding, records, bind(records))
    assert result.overall_status is OverallStatus.FAIL
    assert result.coverage['startup']['outcome_category'] == 'hardware_incompatibility'


def test_infrastructure_error_is_unresolved_not_candidate_failure(tmp_path, monkeypatch):
    manifest, binding, records, bind, _identity = host_records(tmp_path, monkeypatch)
    records['native']['status'] = 'INTERNAL_ERROR'
    records['native']['diagnostics'] = [Diagnostic(
        'INFRA003', Severity.ERROR, 'startup', Classification.CHECKER_ERROR,
        'worker failed to emit evidence').to_dict()]
    result = composition.compose_pilot(manifest, binding, records, bind(records))
    assert result.overall_status is OverallStatus.INCONCLUSIVE
    assert result.coverage['infrastructure_errors']


def test_failure_for_a_different_job_cannot_reject_current_candidate(tmp_path, monkeypatch):
    manifest, binding, records, bind, _identity = host_records(tmp_path, monkeypatch)
    records['default']['candidate_id'] = 'different-node'
    records['native']['status'] = 'FAIL'
    records['native']['diagnostics'] = [Diagnostic(
        'RUN001', Severity.ERROR, 'startup', Classification.CONFIRMED,
        'another candidate raised').to_dict()]
    result = composition.compose_pilot(manifest, binding, records, bind(records))
    assert result.overall_status is OverallStatus.INCONCLUSIVE


@pytest.mark.parametrize('mutation', ['artifact', 'producer', 'identity', 'origin', 'phase',
                                    'overlap', 'run_id', 'order', 'other_producer'])
def test_host_receipt_rejects_stale_or_candidate_asserted_evidence(tmp_path, monkeypatch, mutation):
    _manifest, _binding, records, bind, identity = host_records(tmp_path, monkeypatch)
    provenance = bind(records)
    index = Path(provenance['path'])
    value = json.loads(index.read_text())
    if mutation == 'artifact':
        Path(value['phases']['fidelity']['artifact']['path']).write_text('{}')
    elif mutation == 'producer':
        Path(value['phases']['fidelity']['producer']['path']).write_text('# Changed\n')
    elif mutation == 'identity':
        value['phases']['native']['identity_after']['source'] = 'old'
    elif mutation == 'origin':
        value['origin'] = 'candidate'
    elif mutation == 'phase':
        del value['phases']['target']
    elif mutation == 'overlap':
        value['phases']['native']['start'] = 0
    elif mutation == 'run_id':
        value['phases']['native']['run_id'] = 'different-run'
    elif mutation == 'order':
        value['phase_order'].reverse()
    else:
        other = tmp_path / 'other_producer.py'
        other.write_text('# Other producer\n')
        value['phases']['native']['producer'] = {'path': str(other),
                                                'sha256': composition._sha(other)}
    index.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        composition.load_receipts(index, composition._sha(index), identity)


def test_changed_in_memory_record_cannot_bypass_frozen_receipt(tmp_path, monkeypatch):
    manifest, binding, records, bind, _identity = host_records(tmp_path, monkeypatch)
    provenance = bind(records)
    records['fidelity']['metric_equal'] = False
    result = composition.compose_pilot(manifest, binding, records, provenance)
    assert result.overall_status is OverallStatus.INCONCLUSIVE


def test_source_fixture_is_not_selected_by_archived_node_hash(tmp_path):
    submission = source_fixture(tmp_path)
    for filename in ('candidate.py', 'preparation.py'):
        edit_source(submission, filename, 'nn.Dropout(0.18)', 'nn.Dropout(0.2)')
    proof = prove_batch_grammar(submission, extract_split_program_profile(submission))
    assert proof['status'] == 'PASS'


def test_execution_identity_includes_fidelity_and_target_metadata_inputs(tmp_path, monkeypatch):
    code, data, profile = (tmp_path / name for name in ('candidate.py', 'train.csv', 'gpu.yaml'))
    receipt = tmp_path / 'reconstruction.json'
    for path in (code, data, profile, receipt):
        path.write_text('original')
    manifest = SimpleNamespace(to_dict=lambda: {'original': True}, source_path=code,
                               target=SimpleNamespace(profile=str(profile)))
    resolved = {'code_root': str(tmp_path),
                'code_files': [{'path': str(code), 'sha256': composition._sha(code)}],
                'resources': [{'name': 'labels', 'path': str(data),
                               'sha256': composition._sha(data)}],
                'worker': {'python_executable': str(code)}}
    monkeypatch.setattr(composition, 'validate_submission', lambda _: SimpleNamespace(
        status='PASS', resolved=resolved, contract_sha256='contract'))
    monkeypatch.setattr(composition, 'load_manifest', lambda _: manifest)
    monkeypatch.setattr(composition.importlib.metadata, 'distribution', lambda _: SimpleNamespace(
        version='synthetic', read_text=lambda _: 'synthetic metadata'))
    before = composition.execution_identity(manifest)
    receipt.write_text('changed receipt')
    after_receipt = composition.execution_identity(manifest)
    assert before['fidelity_input_files'] != after_receipt['fidelity_input_files']
    profile.write_text('changed intended device')
    after_profile = composition.execution_identity(manifest)
    assert after_profile['target_profile_files'] != after_receipt['target_profile_files']
    data.write_text('changed data')
    with pytest.raises(ValueError, match='resource bytes changed'):
        composition.execution_identity(manifest)


def test_manifest_mutation_cannot_hide_in_cached_object(tmp_path, monkeypatch):
    manifest = SimpleNamespace(to_dict=lambda: {'execution': 'original'},
                               source_path=tmp_path / 'manifest.yaml')
    monkeypatch.setattr(composition, 'load_manifest', lambda _: SimpleNamespace(
        to_dict=lambda: {'execution': 'changed'}))
    with pytest.raises(ValueError, match='manifest file changed'):
        composition.execution_identity(manifest)
