import copy
import json
import uuid
from pathlib import Path

import pytest
import torch
import yaml

from model_preflight.execution.operator_contracts import abstract_contracts
from model_preflight.execution.operator_evidence import (
    lookup_profile,
    operator_evidence,
    profile_key,
    record_profile,
    tensor_metadata,
)
from model_preflight.execution.torch_compat import create_fake_tensor_mode


@pytest.fixture
def evidence(tmp_path):
    operation = 'preflight_evidence_test::op_' + uuid.uuid4().hex

    @torch.library.custom_op(operation, mutates_args=(), device_types='cuda')
    def custom(x: torch.Tensor) -> torch.Tensor:
        return x.abs() + 1

    environment = {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
                   'compute_capability': '12.0', 'driver': 'unit-test-environment'}
    contract = {'schema_version': 1, 'database': 'evidence.sqlite',
                'target_environment': environment,
                'operators': [{'operation': operation,
                               'implementation_paths': [str(Path(__file__).resolve())]}]}
    path = tmp_path / 'contract.json'
    path.write_text(json.dumps(contract))
    with create_fake_tensor_mode(), abstract_contracts():
        x = torch.empty(2, 4, device='cuda')
        key = profile_key(operation, [Path(__file__).resolve()], environment, (x,), {})
        observation = {'status': 'PASS', 'scope': 'metadata', 'value_independent': True,
                       'schema_checked': True, 'fake_checked': True, 'negative_controls': 1,
                       'output': tensor_metadata(x)}
    record_profile(tmp_path / 'evidence.sqlite', key, observation)
    return custom, path, key, observation


def test_exact_metadata_profile_runs_without_cuda_and_is_scoped(evidence):
    custom, path, key, observation = evidence
    used = []
    with create_fake_tensor_mode(), abstract_contracts(), operator_evidence(
        str(path), {'compute_capability': '12.0'}, used,
    ):
        x = torch.empty(2, 4, device='cuda')
        assert list(custom(x).shape) == [2, 4]
        with pytest.raises(NotImplementedError, match='no validated'):
            custom(torch.empty(3, 4, device='cuda'))
        with pytest.raises(NotImplementedError, match='no validated'):
            custom(torch.empty(4, 2, device='cuda').T)
        with pytest.raises(NotImplementedError, match='no validated'):
            custom(torch.empty(2, 4, device='cuda', dtype=torch.float16))
    assert used and not torch.cuda.is_initialized()
    assert custom._abstract_fn is None
    assert lookup_profile(path.parent / 'evidence.sqlite', key) == observation


def test_conflicting_samples_and_negative_observations_are_not_overwritten(evidence):
    _, path, key, observation = evidence
    database = path.parent / 'evidence.sqlite'
    changed = copy.deepcopy(observation)
    changed['output']['shape'] = [2, 3]
    record_profile(database, key, changed)
    record_profile(database, key, observation)
    assert lookup_profile(database, key) is None
    other_key = {**key, 'negative_control': True}
    record_profile(database, other_key, {**observation, 'status': 'FAIL'})
    record_profile(database, other_key, observation)
    assert lookup_profile(database, other_key) is None


def test_environment_and_implementation_binding_must_match(evidence, tmp_path):
    _, path, key, _ = evidence
    with (pytest.raises(NotImplementedError, match='environment'),
          operator_evidence(str(path), {'compute_capability': '7.0'}, [])):
        pass
    wrong = tmp_path / 'different.py'
    wrong.write_text('def unrelated(): pass')
    with create_fake_tensor_mode(), abstract_contracts():
        x = torch.empty(2, 4, device='cuda')
        with pytest.raises(NotImplementedError, match='bind the loaded'):
            profile_key(key['operation'], [wrong], key['environment'], (x,), {})
    assert lookup_profile(path.parent / 'evidence.sqlite', {**key, 'environment': {}}) is None


def test_registry_can_include_operators_unused_by_the_candidate(evidence):
    custom, path, _, _ = evidence
    contract = json.loads(path.read_text())
    unrelated = {**contract['operators'][0], 'operation': 'unused_calibration::other'}
    contract['operators'].insert(0, unrelated)
    path.write_text(json.dumps(contract))
    with create_fake_tensor_mode(), abstract_contracts(), operator_evidence(
        str(path), {'compute_capability': '12.0'}, [],
    ):
        assert custom(torch.empty(2, 4, device='cuda')).shape == (2, 4)


@pytest.mark.parametrize('field,value', [('value_independent', False), ('schema_checked', False),
                                        ('fake_checked', False), ('negative_controls', 0),
                                        ('scope', 'numerical_sample')])
def test_unverified_or_value_dependent_observations_do_not_supply_metadata(evidence, field, value):
    custom, path, key, observation = evidence
    record_profile(path.parent / 'evidence.sqlite', key, {**observation, field: value})
    with (create_fake_tensor_mode(), abstract_contracts(), operator_evidence(
        str(path), {'compute_capability': '12.0'}, [],
    ), pytest.raises(NotImplementedError, match='no validated')):
        custom(torch.empty(2, 4, device='cuda'))
    assert custom._abstract_fn is None


def test_evidence_database_and_implementation_changes_invalidate_cache(evidence, tmp_path):
    from model_preflight.engine.runner import PreflightRunner
    from model_preflight.manifest import load_manifest

    _, descriptor, key, observation = evidence
    implementation = tmp_path / 'implementation.py'
    implementation.write_text('version = 1\n')
    raw = json.loads(descriptor.read_text())
    raw['operators'][0]['implementation_paths'].append(str(implementation))
    descriptor.write_text(json.dumps(raw))
    fixture = Path(__file__).parents[1] / 'fixtures/valid.yaml'
    manifest = yaml.safe_load(fixture.read_text())
    manifest['candidate']['root'] = str(fixture.parent / 'valid_candidate')
    manifest['execution']['operator_evidence'] = str(descriptor)
    path = tmp_path / 'manifest.yaml'
    path.write_text(yaml.safe_dump(manifest))
    runner = PreflightRunner(load_manifest(path), only={'abstract_forward'})
    assert runner.use_cache is False
    before = runner._cache_inputs()
    record_profile(descriptor.parent / 'evidence.sqlite', key, {**observation, 'status': 'FAIL'})
    after_database = runner._cache_inputs()
    assert before != after_database
    implementation.write_text('version = 2\n')
    assert after_database != runner._cache_inputs()


def test_changed_kernel_closure_state_invalidates_metadata_profile(tmp_path):
    settings = {'width': 4}
    operation = 'preflight_evidence_test::state_' + uuid.uuid4().hex

    @torch.library.custom_op(operation, mutates_args=(), device_types='cuda')
    def custom(x: torch.Tensor) -> torch.Tensor:
        return x[:, :settings['width']].clone()

    environment = {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
                   'compute_capability': '12.0', 'driver': 'unit-test-environment'}
    with create_fake_tensor_mode(), abstract_contracts():
        value = torch.empty(2, 4, device='cuda')
        initial = profile_key(operation, [Path(__file__).resolve()], environment, (value,), {})
        record_profile(tmp_path / 'evidence.sqlite', initial,
                       {'status': 'PASS', 'output': tensor_metadata(value)})
        settings['width'] = 3
        changed = profile_key(operation, [Path(__file__).resolve()], environment, (value,), {})
    assert initial != changed
    assert lookup_profile(tmp_path / 'evidence.sqlite', changed) is None


def test_opaque_kernel_state_cannot_reuse_metadata_evidence():
    weights = torch.ones(4)
    operation = 'preflight_evidence_test::opaque_' + uuid.uuid4().hex

    @torch.library.custom_op(operation, mutates_args=(), device_types='cuda')
    def custom(x: torch.Tensor) -> torch.Tensor:
        return x + weights

    with (create_fake_tensor_mode(), abstract_contracts(),
          pytest.raises(NotImplementedError, match='opaque kernel state')):
        profile_key(operation, [Path(__file__).resolve()], {},
                    (torch.ones(2, 4, device='cuda'),), {})


def test_changed_helper_default_invalidates_metadata_profile():
    settings = {'width': 4}

    def helper(x, options=settings):
        return x[:, :options['width']].clone()

    operation = 'preflight_evidence_test::defaults_' + uuid.uuid4().hex

    @torch.library.custom_op(operation, mutates_args=(), device_types='cuda')
    def custom(x: torch.Tensor) -> torch.Tensor:
        return helper(x)

    with create_fake_tensor_mode(), abstract_contracts():
        value = torch.empty(2, 4, device='cuda')
        before = profile_key(operation, [Path(__file__).resolve()], {}, (value,), {})
        settings['width'] = 3
        after = profile_key(operation, [Path(__file__).resolve()], {}, (value,), {})
    assert before != after
