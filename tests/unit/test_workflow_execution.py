import copy
import errno
import importlib.metadata
import time
from pathlib import Path

import pytest
from test_startup_pipeline import SOURCE, contract, validation_contract
from test_startup_pipeline import run as run_startup

from model_preflight.core.enums import StageStatus
from model_preflight.core.results import StageResult
from model_preflight.execution.startup_pipeline import _missing_output_write, _observe_io
from model_preflight.execution.subprocess_runner import SubprocessRunner
from model_preflight.execution.worker_protocol import WorkerRequest
from model_preflight.execution.workflow import (
    inspect_workflow_sources,
    required_workflow_checks,
    workflow_evidence,
)
from model_preflight.manifest.models import ExecutionConfig
from model_preflight.manifest.submission import validate_submission

CPU_SOURCE = SOURCE.split('def entrypoint(state, context):')[0].replace(
    "return torch.nn.Linear(2, 1).to(context['device'])", "return {}") + '''
def fit(model, batch, context):
    assert 'mean' not in model, 'state was already trained'
    model['mean'] = float(batch['target'].mean())

def predict(model, batch, context):
    return torch.full_like(batch['target'], model['mean'])

def validation_dataset(context):
    assert context['mode'] == 'validation'
    with open(context['resources']['validation']) as handle:
        return list(csv.DictReader(handle))

def validation_predict(model, batch, context):
    return torch.full_like(batch['target'], model['mean'])

def validation_metric(prediction, batch, context):
    return torch.nn.functional.mse_loss(prediction, batch['target']).sqrt()

def entrypoint(state, context):
    assert context['device'] == context['settings']['device']
    assert context['precision'] == context['settings']['precision']
    assert context['batch_size'] == context['settings']['train_batch_size']
    fit(state.model, state.batch, context)
    predict(state.model, state.batch, context)
    valid_context = {**context, 'mode': 'validation'}
    rows = validation_dataset(valid_context)
    batch = collate([transform(row, valid_context) for row in rows], valid_context)
    with torch.no_grad():
        prediction = validation_predict(state.model, batch, valid_context)
        validation_metric(prediction, batch, valid_context)
'''


def cpu_contract(tmp_path, source=CPU_SOURCE, **settings):
    manifest = validation_contract(tmp_path, source, kind='cpu', batch_size=3)
    manifest['submission']['settings'].update(cpu_batch_size=3, cpu_execute_full_workflow=True,
                                               **settings)
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


def run_full_workflow(manifest, *, runner=None, timeout_seconds=45):
    """Exercise legacy audit utilities explicitly; ordinary startup never dispatches them."""
    deadline = time.monotonic() + timeout_seconds
    runner = runner or SubprocessRunner(ExecutionConfig(maximum_cpu_memory_mb=8192))
    request_manifest = copy.deepcopy(manifest)
    request_manifest.setdefault('execution', {})['reduced_workload'] = False
    full = runner._run_once(WorkerRequest('startup', request_manifest,
                                         {'_full_workflow_only': True}),
                            max(0, deadline - time.monotonic()))
    if full.status is not StageStatus.PASS:
        return full
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return StageResult('startup', StageStatus.INCONCLUSIVE,
                           evidence={'full_workflow_phase': full.to_dict()})
    result = runner._run_once(WorkerRequest('startup', request_manifest), remaining)
    result.evidence['full_workflow_phase'] = full.to_dict()
    result.evidence['workflow_isolation'] = 'sequential_fresh_processes'
    result.evidence['workflow_source'] = full.evidence['workflow_source']
    result.evidence['workflow'] = workflow_evidence(
        manifest['resolved_submission'], manifest['submission_contract_sha256'],
        result.evidence, full.evidence['full_workflow_execution'])
    return result


def obligation(result, name):
    return next(item for item in result.evidence['workflow']['obligations']
                if item['name'] == name)


def test_default_bounded_neural_execution_is_not_a_workflow_certificate(tmp_path):
    result = run_startup(contract(tmp_path))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['scope'] == 'bounded_startup'
    assert 'workflow' not in result.evidence
    assert result.evidence['pipeline_complete_scope'] == 'declared bounded CPU checks only'
    assert 'full_workflow_phase' not in result.evidence


def test_full_cpu_workflow_runs_fresh_native_state_and_all_rows(tmp_path):
    result = run_full_workflow(cpu_contract(tmp_path))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    assert result.evidence['workflow_isolation'] == 'sequential_fresh_processes'
    assert result.evidence['full_workflow_phase']['evidence']['settings_changes'] == {}
    assert result.evidence['workflow']['gpu_only_risks'] == []
    assert result.evidence['static_resolutions'] == []
    assert obligation(result, 'full_fit_data')['status'] == 'PASS'
    assert obligation(result, 'full_validation_data')['status'] == 'PASS'


def test_noop_entrypoint_is_not_a_full_workflow(tmp_path):
    source = CPU_SOURCE.split('def entrypoint(state, context):')[0] + '''
def entrypoint(state, context):
    return {'success': True}
'''
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'
    assert 'fit' in obligation(result, 'full_workflow')['evidence']['missing_roles']


def test_full_cpu_optin_cannot_authorize_neural_training_on_cpu(tmp_path):
    manifest = contract(tmp_path)
    manifest['submission']['settings']['cpu_execute_full_workflow'] = True
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    bounded = run_startup(manifest)
    assert bounded.status is StageStatus.PASS, bounded.to_dict()
    assert 'full_workflow_phase' not in bounded.evidence
    native = run_full_workflow(manifest)
    assert native.status is not StageStatus.PASS
    assert any('not authorized' in item.message for item in native.diagnostics)


def test_declared_cpu_precision_is_preserved_in_full_phase(tmp_path):
    result = run_full_workflow(cpu_contract(tmp_path, precision='bf16'))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['full_workflow_phase']['evidence']['settings_changes'] == {}
    # The existing bounded FP32 phase is explicitly separate from native context.
    assert result.evidence['settings_changes']['precision']['requested_context'] == 'fp32'


def test_unused_local_output_helper_is_explicitly_excluded(tmp_path):
    source = CPU_SOURCE + '''
def optional_output(path):
    path.write_text('not reached')
'''
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    assert any(item.get('definition') == 'optional_output'
               for item in result.evidence['workflow_source']['exclusions'])


def test_suffix_failure_is_exposed_by_full_native_entrypoint(tmp_path):
    source = CPU_SOURCE + "    raise ValueError('native suffix failed')\n"
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert 'native suffix failed' in result.diagnostics[0].message
    assert result.evidence['scope'] == 'fresh_native_cpu_workflow'


def test_native_nonfinite_metric_is_not_a_gpu_risk(tmp_path):
    source = CPU_SOURCE.replace(
        "return torch.nn.functional.mse_loss(prediction, batch['target']).sqrt()",
        "return float('nan')")
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'VAL001'
    assert result.evidence['full_workflow_execution']['metric_failure'] is True


def test_full_cpu_workflow_proves_population_despite_bounded_startup_subset(tmp_path):
    manifest = cpu_contract(tmp_path)
    manifest['submission']['settings']['cpu_batch_size'] = 2
    manifest['submission']['settings']['cpu_validation_batch_size'] = 1
    checked = validate_submission(manifest)
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run_full_workflow(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'PASS'
    assert len(result.evidence['sample_indices']) == 2
    assert len(result.evidence['validation']['sample_indices']) == 1
    for name in ['full_fit_data', 'full_validation_data']:
        assert obligation(result, name)['status'] == 'PASS'
        assert obligation(result, name)['evidence']['source'] == 'full_workflow'
    assert result.evidence['workflow']['status'] == 'PASS'


@pytest.mark.parametrize('container', ['csr_matrix', 'csc_matrix'])
@pytest.mark.parametrize('truncated', [False, True])
def test_full_cpu_sparse_validation_uses_row_shape(tmp_path, container, truncated):
    source = CPU_SOURCE.replace('import csv', 'import csv\nfrom scipy import sparse').replace(
        "'x': torch.stack([sample[0] for sample in samples])",
        "'x': sparse." + container + "(torch.stack([sample[0] for sample in samples]).numpy())")
    if truncated:
        source = source.replace('for row in rows], valid_context)',
                                'for row in rows[:-1]], valid_context)')
    manifest = cpu_contract(tmp_path, source)
    manifest['submission']['dependencies'].append({
        'name': 'scipy', 'version': importlib.metadata.version('scipy'),
        'import_name': 'scipy', 'required': True})
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run_full_workflow(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['workflow']['status'] == ('INCONCLUSIVE' if truncated else 'PASS'), \
        result.to_dict()
    if truncated:
        assert 'native prediction did not cover all held-out rows' in \
            obligation(result, 'full_workflow')['evidence']['unresolved']


@pytest.mark.parametrize('full', [
    None,
    {'status': 'PASS', 'contract_sha256': 'previous'},
    {'status': 'INCONCLUSIVE', 'contract_sha256': 'current'},
    {'status': 'FAIL', 'contract_sha256': 'current'},
])
def test_bounded_subset_needs_successful_matching_full_workflow(full):
    call = {'obligation': 'output', 'path': 'pipeline.py', 'line': 1}
    startup = {
        'workflow_source': {'status': 'PASS', 'relevant_calls': [call]},
        'completed_checks': ['fit', 'predict'],
        'dataset_length': 3, 'sample_indices': [0, 1],
        'validation': {'status': 'PASS', 'dataset_length': 2, 'sample_indices': [0]},
    }
    if full is not None:
        full = {**full, 'observed_calls': [call]}
    evidence = workflow_evidence({'kind': 'cpu', 'pipeline': {}}, 'current', startup, full)
    statuses = {item['name']: item['status'] for item in evidence['obligations']}
    for name in ['full_fit_data', 'full_validation_data', 'full_workflow', 'output']:
        assert statuses[name] == 'INCONCLUSIVE'


def test_source_inventory_binds_hash_and_keeps_dynamic_exec_unresolved(tmp_path):
    manifest = cpu_contract(tmp_path, CPU_SOURCE + "    exec('pass')\n")
    source = inspect_workflow_sources(manifest['resolved_submission'])
    assert source['status'] == 'PASS'
    assert source['unsupported_dynamic_calls'][0]['call'] == 'exec'
    Path(manifest['resolved_submission']['code_files'][0]['path']).write_text('changed = True\n')
    assert inspect_workflow_sources(manifest['resolved_submission'])['status'] == 'INCONCLUSIVE'


def test_missing_hooks_cannot_remove_required_validation_obligations():
    assert 'validation_metric' in required_workflow_checks('cpu', {})
    assert 'validation_metric' in required_workflow_checks('pytorch', {})
    assert 'full_workflow' in required_workflow_checks('pytorch', {})


def test_full_evidence_cannot_cross_contract_identity():
    startup = {'workflow_source': {'status': 'PASS'}, 'completed_checks': []}
    evidence = workflow_evidence({'kind': 'cpu', 'pipeline': {}}, 'current', startup,
                                 {'status': 'PASS', 'contract_sha256': 'previous'})
    assert next(item for item in evidence['obligations']
                if item['name'] == 'full_workflow')['status'] == 'INCONCLUSIVE'


def test_fresh_phase_timeout_uses_shared_budget_and_preserves_evidence(monkeypatch):
    runner = SubprocessRunner(ExecutionConfig())
    calls = []
    clock = iter([0.0, 0.0, 6.0])
    monkeypatch.setattr(time, 'monotonic', lambda: next(clock))

    def one(request, timeout, *args):
        calls.append((request, timeout))
        return StageResult('startup', StageStatus.PASS, evidence={'native_complete': True})

    monkeypatch.setattr(runner, '_run_once', one)
    request = WorkerRequest('startup', {'resolved_submission': {
        'settings': {'cpu_execute_full_workflow': True}}})
    result = run_full_workflow(request.manifest, runner=runner, timeout_seconds=5)
    assert len(calls) == 1
    assert calls[0][0].scenario['_full_workflow_only'] is True
    assert request.scenario == {}
    assert result.status is StageStatus.INCONCLUSIVE
    assert result.evidence['full_workflow_phase']['evidence']['native_complete'] is True


def test_full_failure_prevents_second_worker(monkeypatch):
    runner = SubprocessRunner(ExecutionConfig())
    calls = []

    def one(request, timeout, *args):
        calls.append(request)
        return StageResult('startup', StageStatus.FAIL)

    monkeypatch.setattr(runner, '_run_once', one)
    result = runner.run(WorkerRequest('startup', {'resolved_submission': {
        'settings': {'cpu_execute_full_workflow': True}}}), 10)
    assert len(calls) == 1
    assert calls[0].scenario == {}
    assert result.status is StageStatus.FAIL


def test_literal_inactive_output_branch_has_explicit_exclusion_proof(tmp_path):
    source = CPU_SOURCE + "    if False:\n        Path('unused').write_text('unused')\n"
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    assert any(item.get('proof') == 'literal boolean branch'
               for item in result.evidence['workflow_source']['exclusions'])


def test_runtime_inactive_output_branch_remains_unresolved(tmp_path):
    source = CPU_SOURCE + "    if context['seed'] < 0:\n        Path('later').write_text('later')\n"
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'output')['status'] == 'INCONCLUSIVE'


def test_preparation_output_is_observed_in_fresh_phase(tmp_path):
    source = CPU_SOURCE.replace('import csv', 'import csv\nfrom pathlib import Path').replace(
        '    return {}',
        "    Path(context['paths']['output_dir'], 'prepared.txt').write_text('prepared')\n"
        '    return {}')
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    assert obligation(result, 'output')['status'] == 'PASS'
    assert not (tmp_path / 'outputs' / 'prepared.txt').exists()


def test_gpu_risks_are_explicit_but_cannot_hide_missing_cpu_workflow():
    submission = {'kind': 'pytorch', 'pipeline': {},
                  'settings': {'device': 'cuda', 'precision': 'bf16'},
                  'operators': {'kernel': {'implementation': 'native:kernel',
                                           'cpu_reference': 'reference:kernel'}}}
    evidence = workflow_evidence(submission, 'identity', {})
    assert evidence['status'] == 'INCONCLUSIVE'
    assert {item['kind'] for item in evidence['gpu_only_risks']} == {
        'target_gpu_execution', 'target_precision', 'custom_cuda_kernel'}
    assert all(item['requires_gpu_execution'] is True for item in evidence['gpu_only_risks'])


def test_native_write_to_missing_output_parent_is_software_failure(tmp_path):
    source = CPU_SOURCE.replace('import csv', 'import csv\nfrom pathlib import Path') + (
        "    Path(context['paths']['output_dir'], 'missing', 'result.txt').write_text('result')\n")
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.evidence['category'] == 'software'
    assert result.diagnostics[0].code == 'RUN001'
    assert result.evidence['failure_io']['operation'] == 'write'
    assert '/missing/result.txt' in result.evidence['failure_io']['path']


def test_missing_input_read_stays_setup_not_confirmed_output_failure(tmp_path):
    source = CPU_SOURCE + "    open(context['resources']['validation'] + '.missing').read()\n"
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.evidence['category'] == 'setup', result.to_dict()
    assert result.diagnostics[0].code == 'SET001'
    assert 'failure_io' not in result.evidence


def test_missing_output_read_and_fabricated_exception_cannot_reuse_write_evidence(tmp_path):
    observed = {}
    submission = {'paths': {'output_dir': str(tmp_path), 'scratch_dir': str(tmp_path)}}
    with _observe_io(observed):
        (tmp_path / 'exists').write_text('existing')
        try:
            (tmp_path / 'missing').read_text()
        except FileNotFoundError as exc:
            assert _missing_output_write(exc, submission, observed) is None
        (tmp_path / 'exists').write_text('updated')
        try:
            raise FileNotFoundError(errno.ENOENT, 'synthetic exception', str(tmp_path / 'exists'))
        except FileNotFoundError as exc:
            assert _missing_output_write(exc, submission, observed) is None


def test_preparation_parameter_mutation_is_recorded_and_blocks_certificate(tmp_path):
    source = CPU_SOURCE.replace('    return {}',
                                "    context['parameters']['lr'] += 1\n    return {}")
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    full = result.evidence['full_workflow_phase']['evidence']
    assert full['native_context_changes']
    assert any(item['boundary'] == 'after_preparation' and item['field'] == 'parameters'
               for item in full['native_context_changes'])
    assert full['full_workflow_execution']['settings_changes'] == full['native_context_changes']
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'


def test_entrypoint_precision_mutation_is_not_reported_as_unchanged(tmp_path):
    source = CPU_SOURCE + "    context['precision'] = 'bf16'\n"
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    changes = result.evidence['full_workflow_phase']['evidence']['native_context_changes']
    assert any(item['boundary'] == 'after_entrypoint' and item['field'] == 'precision'
               and item['declared'] == 'fp32' and item['observed'] == 'bf16' for item in changes)
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'


def test_restored_context_change_is_still_visible_at_native_fit_boundary(tmp_path):
    source = CPU_SOURCE.replace(
        '    fit(state.model, state.batch, context)',
        "    context['precision'] = 'bf16'\n"
        '    fit(state.model, state.batch, context)\n'
        "    context['precision'] = 'fp32'")
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    changes = result.evidence['full_workflow_phase']['evidence']['native_context_changes']
    assert any(item['boundary'] == 'before_fit' and item['field'] == 'precision'
               for item in changes)
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'


def test_rng_consumption_is_observed_without_claiming_original_program_equivalence(tmp_path):
    source = CPU_SOURCE.replace('import csv', 'import csv\nimport random') + (
        '    random.random()\n    torch.rand(3)\n')
    result = run_full_workflow(cpu_contract(tmp_path, source))
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    full = result.evidence['full_workflow_phase']['evidence']['full_workflow_execution']
    boundaries = full['rng_boundaries']
    assert set(boundaries) == {'before_preparation', 'before_entrypoint', 'after_entrypoint'}
    assert all(item['original_program_equivalence'] == 'NOT_ESTABLISHED'
               for item in boundaries.values())
    for name in ('python', 'torch_cpu'):
        assert (boundaries['before_entrypoint']['state_sha256'][name]
                != boundaries['after_entrypoint']['state_sha256'][name])
    assert full['settings_changes'] == []
