import pytest
import torch
from test_workflow_execution import CPU_SOURCE, cpu_contract, obligation, run_full_workflow

from model_preflight.core.enums import StageStatus
from model_preflight.execution.pinned_workflow import capture_native_batch, verify_native_batch
from model_preflight.manifest.submission import validate_submission


def bounded_contract(tmp_path, source):
    manifest = cpu_contract(tmp_path, source)
    manifest['submission']['settings'].update(cpu_batch_size=2, cpu_validation_batch_size=1)
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


@pytest.mark.parametrize('restore_inside_fit', [False, True])
def test_truncated_fit_input_is_rejected_before_candidate_can_restore_it(
    tmp_path, restore_inside_fit,
):
    source = CPU_SOURCE.replace(
        '    fit(state.model, state.batch, context)',
        "    context['_original_batch'] = {'features': dict(state.batch['features']), "
        "'target': state.batch['target']}\n"
        "    state.batch['features']['x'] = state.batch['features']['x'][:1]\n"
        "    state.batch['target'] = state.batch['target'][:1]\n"
        '    fit(state.model, state.batch, context)')
    if restore_inside_fit:
        source = source.replace(
            "    model['mean'] = float(batch['target'].mean())",
            "    model['mean'] = float(batch['target'].mean())\n"
            "    if '_original_batch' in context:\n"
            "        batch.update(context['_original_batch'])")
    result = run_full_workflow(bounded_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    full = obligation(result, 'full_workflow')
    assert full['status'] == 'INCONCLUSIVE'
    assert any('native fit population changed:' in item for item in full['evidence']['unresolved'])
    assert obligation(result, 'full_fit_data')['status'] == 'INCONCLUSIVE'


def test_same_size_reordered_fit_rows_do_not_satisfy_full_population(tmp_path):
    source = CPU_SOURCE.replace(
        '    fit(state.model, state.batch, context)',
        "    state.batch['features']['x'] = state.batch['features']['x'].flip(0)\n"
        "    state.batch['target'] = state.batch['target'].flip(0)\n"
        '    fit(state.model, state.batch, context)')
    result = run_full_workflow(bounded_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_fit_data')['status'] == 'INCONCLUSIVE'
    assert any('native fit population changed:' in item
               for item in obligation(result, 'full_workflow')['evidence']['unresolved'])


def test_heldout_model_cannot_replace_the_captured_native_fit_model(tmp_path):
    source = CPU_SOURCE.replace(
        '    predict(state.model, state.batch, context)',
        "    state.model = {'mean': 0.0}\n"
        '    predict(state.model, state.batch, context)')
    result = run_full_workflow(bounded_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    full = obligation(result, 'full_workflow')
    assert full['status'] == 'INCONCLUSIVE'
    assert 'held-out prediction did not use the declared fitted model' in \
        full['evidence']['unresolved']


@pytest.mark.parametrize('truncated', ['prediction', 'target'])
def test_finite_broadcast_metric_cannot_hide_truncated_native_validation(tmp_path, truncated):
    if truncated == 'prediction':
        source = CPU_SOURCE.replace(
            "def validation_predict(model, batch, context):\n"
            "    return torch.full_like(batch['target'], model['mean'])",
            "def validation_predict(model, batch, context):\n"
            "    return torch.full_like(batch['target'][:1], model['mean'])")
    else:
        source = CPU_SOURCE.replace(
            "    batch = collate([transform(row, valid_context) for row in rows], valid_context)",
            "    batch = collate([transform(row, valid_context) for row in rows], valid_context)\n"
            "    batch['target'] = batch['target'][:1]")
    result = run_full_workflow(bounded_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    full = obligation(result, 'full_workflow')
    assert full['status'] == 'INCONCLUSIVE'
    assert full['evidence']['metric_failure'] is False
    assert 'native prediction did not cover all held-out rows' in full['evidence']['unresolved']
    assert obligation(result, 'full_validation_data')['status'] == 'INCONCLUSIVE'


def test_complete_native_population_has_call_boundary_receipts(tmp_path):
    result = run_full_workflow(bounded_contract(tmp_path, CPU_SOURCE))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    bindings = obligation(result, 'full_workflow')['evidence']['population_bindings']
    assert bindings['fit']['rows'] == 3
    assert bindings['fit']['boundary'] == 'before native fit body'
    assert bindings['fit']['row_id_scope'] == 'indices of the declared prepared dataset'
    assert bindings['heldout']['feature_rows'] == {'x': 3}
    assert bindings['heldout']['target_rows'] == bindings['heldout']['prediction_rows'] == 3


@pytest.mark.parametrize('fortran', [False, True])
def test_exact_cpu_tensor_binding_preserves_buffers_autograd_and_layout(fortran):
    features = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    if fortran:
        features = features.t().contiguous().t()
    features.requires_grad_()
    target = torch.arange(4, dtype=torch.float64)
    values = {'features': {'x': features}, 'target': target}
    model, ids = object(), (0, 1, 2, 3)
    before = (features.data_ptr(), features.stride(), features.requires_grad, features._version)
    expected = capture_native_batch('fit', values, model, ids)
    copied = {'features': {'x': features.clone()}, 'target': target.clone()}
    assert verify_native_batch(expected, copied, model, ids)['rows'] == 4
    assert before == (features.data_ptr(), features.stride(), features.requires_grad,
                      features._version)
    assert features.grad is None
    assert expected.features[0][1].tensor_dtype == 'torch.float64'
    assert expected.features[0][1].tensor_requires_grad is True
    copied['features']['x'] = features.detach().numpy()
    with pytest.raises(ValueError, match='dtype or layout'):
        verify_native_batch(expected, copied, model, ids)


@pytest.mark.parametrize('unsupported', ['noncontiguous', 'sparse', 'subclass'])
def test_unsupported_tensor_buffers_stay_unresolved_without_conversion(unsupported):
    features = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    if unsupported == 'noncontiguous':
        features = features[:, ::2]
    elif unsupported == 'sparse':
        features = features.to_sparse()
    else:
        features = torch.nn.Parameter(features)
    with pytest.raises(ValueError):
        capture_native_batch('fit', {'features': {'x': features}, 'target': torch.arange(4)},
                             object(), (0, 1, 2, 3))
