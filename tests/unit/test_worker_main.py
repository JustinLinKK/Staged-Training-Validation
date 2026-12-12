from pathlib import Path

import pytest
import torch

from model_preflight.checks.hardware import load_profile
from model_preflight.checks.numeric import estimate_resources
from model_preflight.core.enums import Classification, Severity
from model_preflight.execution.worker_main import (
    CandidateRaised,
    ConfirmedFailure,
    _build_batch,
    _construct_stage,
    _cpu_training_stage,
    _export_inputs,
    _find_inputs_and_target,
    _raised_diagnostic,
    _run,
    _validate_batch,
    _validate_data_dependencies,
    _validation_stage,
)
from model_preflight.execution.worker_protocol import PROTOCOL_VERSION
from model_preflight.manifest import load_manifest


@pytest.mark.parametrize("stage", [
    "construction", "abstract_forward", "cpu_training", "validation",
])
def test_uninitialized_module_is_a_candidate_construction_failure(monkeypatch, stage):
    class Model(torch.nn.Module):
        pass

    class Adapter:
        def build_model(self, context):
            return Model.__new__(Model)

    monkeypatch.setattr("model_preflight.execution.worker_main._load", lambda _: Adapter())
    manifest = load_manifest(Path(__file__).parents[1] / "fixtures/valid.yaml")
    response = _run({"protocol_version": PROTOCOL_VERSION, "stage": stage,
                     "manifest": manifest.to_dict(), "scenario": manifest.scenarios.matrix()[0]})
    assert response.status == "FAIL"
    diagnostic = response.diagnostics[0]
    assert diagnostic["code"] == "CON001"
    assert diagnostic["evidence"]["missing_module_state"] == ["_parameters", "_buffers", "_modules"]


def test_meta_fallback_rejects_uninitialized_module_before_transfer(monkeypatch):
    from model_preflight.execution.worker_main import _abstract_meta_stage

    class Adapter:
        def build_model(self, context):
            return torch.nn.Linear.__new__(torch.nn.Linear)

    monkeypatch.setattr("model_preflight.execution.worker_main._load", lambda _: Adapter())
    manifest = load_manifest(Path(__file__).parents[1] / "fixtures/valid.yaml")
    with pytest.raises(ConfirmedFailure) as error:
        _abstract_meta_stage(manifest.to_dict(), manifest.scenarios.matrix()[0])
    assert error.value.code == "CON001"


def test_worker_disables_tokenizer_threads_without_preserving_secret_tokens(monkeypatch, tmp_path):
    from model_preflight.execution.subprocess_runner import _safe_environment

    monkeypatch.setenv('TOKENIZERS_PARALLELISM', 'true')
    monkeypatch.setenv('HF_TOKEN', 'test-secret')
    environment = _safe_environment(tmp_path, True)
    assert environment['TOKENIZERS_PARALLELISM'] == 'false'
    assert 'HF_TOKEN' not in environment


def test_precision_cast_checks_distinguish_fp16_and_bf16_without_mutating_values():
    from model_preflight.execution.worker_main import _precision_cast_checks

    values = torch.tensor([70000., 1e-10, 1.0], requires_grad=True)
    original = values.detach().clone()
    checks = _precision_cast_checks([values], ['fp16', 'bf16', 'tf32'])
    assert checks[0]['overflow_values'] == 1
    assert checks[0]['underflow_to_zero_values'] == 1
    assert checks[0]['status'] == 'RISK'
    assert checks[1]['status'] == 'PASS'
    assert len(checks) == 2
    assert torch.equal(values, original)
    assert values.grad is None


@pytest.mark.parametrize('stage', ['abstract_forward', 'data_contract', 'cpu_training'])
def test_missing_fixture_metadata_is_not_misclassified_from_key_name(stage):
    diagnostic = _raised_diagnostic(
        stage, CandidateRaised('fixture', KeyError('n_targets'), ''), {})
    assert diagnostic.code == 'FIX001'
    assert diagnostic.classification is Classification.INCONCLUSIVE


@pytest.mark.parametrize('stage', ['data_contract', 'cpu_training', 'validation'])
def test_invalid_cpu_preprocessing_keyword_is_a_confirmed_failure(stage):
    def preprocessing(*, features=4):
        return features

    try:
        preprocessing(min_df=1)
    except TypeError as error:
        diagnostic = _raised_diagnostic(stage, CandidateRaised('fixture', error, ''), {})
    assert diagnostic.code == 'RUN001'
    assert diagnostic.classification is Classification.CONFIRMED


@pytest.mark.parametrize(('stage', 'message'), [
    ('abstract_forward', "preprocessing() got an unexpected keyword argument 'min_df'"),
    ('data_contract', "float() argument must be a string or a real number, not 'NoneType'"),
])
def test_unresolved_fixture_types_and_abstract_calls_remain_inconclusive(stage, message):
    diagnostic = _raised_diagnostic(stage, CandidateRaised('fixture', TypeError(message), ''), {})
    assert diagnostic.classification is Classification.INCONCLUSIVE


def test_incomplete_lazy_initialization_is_not_a_confirmed_candidate_bug():
    diagnostic = _raised_diagnostic('construction', CandidateRaised(
        'initialization', NotImplementedError('an inactive lazy branch remains uninitialized'), ''),
        {})
    assert diagnostic.classification is Classification.INCONCLUSIVE
    diagnostic = _raised_diagnostic('construction', CandidateRaised(
        'initialization', RuntimeError('mat1 and mat2 shapes cannot be multiplied'), ''), {})
    assert diagnostic.classification is Classification.CONFIRMED
    assert diagnostic.code == 'SHP002'


def test_metadata_import_supports_package_discovery_and_restores_modules():
    import importlib.util
    import sys

    from model_preflight.execution.operator_contracts import abstract_contracts

    original = sys.modules.get('flash_attn')
    with abstract_contracts():
        spec = importlib.util.find_spec('flash_attn')
        assert spec is not None
        assert spec.submodule_search_locations is not None
    assert sys.modules.get('flash_attn') is original


@pytest.mark.parametrize(('error', 'status', 'code'), [
    (RuntimeError('mat1 and mat2 shapes cannot be multiplied'), 'FAIL', 'SHP002'),
    (FileNotFoundError('required checkpoint is missing'), 'INCONCLUSIVE', 'FIX001'),
])
def test_abstract_fallback_does_not_retry_candidate_failures(monkeypatch, error, status, code):
    def fail(*args):
        raise CandidateRaised('construction', error, 'original candidate traceback')

    monkeypatch.setattr('model_preflight.execution.worker_main._abstract_fake_stage', fail)
    response = _run({
        'protocol_version': PROTOCOL_VERSION, 'stage': 'abstract_forward',
        'manifest': {'candidate': {}, 'execution': {'allow_real_cpu_abstract_fallback': True}},
    })
    assert response.status == status
    assert response.diagnostics[0]['code'] == code
    assert response.diagnostics[0]['stack_trace'] == 'original candidate traceback'
    assert '_abstract_fallback' not in response.evidence


def test_real_cpu_backend_requires_existing_fallback_authorization():
    with pytest.raises(ValueError, match='not authorized'):
        _run({
            'protocol_version': PROTOCOL_VERSION, 'stage': 'abstract_forward',
            'manifest': {'candidate': {}, 'execution': {}},
            '_abstract_backend': 'real_cpu',
        })


@pytest.mark.parametrize(('path', 'dtype', 'shape'), [
    (['missing'], 'float32', ['batch']),
    (['target'], 'int64', ['batch']),
    (['target'], 'float32', ['batch', 1]),
])
def test_dependency_contract_checks_actual_fixture_metadata(path, dtype, shape):
    manifest = {'execution': {'data_dependent_shapes': [{
        'operation': 'aten.nonzero.default', 'fallback': 'real_cpu',
        'depends_on': [{'path': path, 'dtype': dtype, 'shape': shape}],
    }]}}
    with pytest.raises(ConfirmedFailure) as raised:
        _validate_data_dependencies({'target': torch.zeros(2)}, manifest, {'batch_size': 2})
    assert raised.value.code == 'DAT003'


@pytest.mark.parametrize('model_mask', [False, True])
def test_fixture_value_scope_is_reported_without_certifying_model_dependent_masks(
    monkeypatch, model_mask,
):
    from model_preflight.execution.worker_main import _abstract_fake_stage

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, 3))

        def forward(self, inputs):
            mask = self.weight[:, 0] > 0 if model_mask else inputs[:, 0] > 0
            return self.weight[mask].sum()

    class Adapter:
        def build_model(self, context):
            return Model()

        def build_train_batch(self, scenario, device):
            return {'inputs': torch.tensor([[1, 0], [0, 1]], device=device),
                    'target': torch.ones(2, device=device)}

        def training_step(self, model, batch, context):
            return model(batch['inputs'])

    monkeypatch.setattr('model_preflight.execution.worker_main._load', lambda _: Adapter())
    monkeypatch.setattr(torch._C, '_cuda_init', lambda: pytest.fail('real CUDA initialization'))
    manifest = {'candidate': {}, 'task': {}, 'execution': {'cpu_fixture_initialization': True}}
    scenario = {'batch_size': 2, 'precision': 'fp32'}
    if model_mask:
        with pytest.raises(CandidateRaised) as raised:
            _abstract_fake_stage(manifest, scenario, 'cuda')
        assert type(raised.value.original).__name__ == 'DynamicOutputShapeException'
    else:
        evidence = _abstract_fake_stage(manifest, scenario, 'cuda')
        assert evidence['logical_device'] == 'cuda'
        assert evidence['fixture_value_guards'][0]['path'] == "['inputs']"
        assert 'alternate values and branches untested' in evidence['fixture_value_scope']
    assert not torch.cuda.is_initialized()


def test_multimodal_input_list_is_not_mistaken_for_a_sample_axis():
    class Adapter:
        def build_train_batch(self, scenario, device):
            return [torch.zeros(3, 4), torch.zeros(3, 2)], torch.zeros(3)

    batch = _build_batch(Adapter(), {'candidate': {}, 'execution': {}},
                         {'batch_size': 3}, 'cpu')
    assert batch[0][0].shape == (3, 4)


@pytest.mark.parametrize(
    ("output", "code"),
    [([float("nan")] * 2, "NUM001"), ([float("inf")] * 2, "NUM001"),
     ([1], "OUT001"), (None, "OUT001"), ([], "OUT001"), (["bad"] * 2, "OUT001"),
     ([[1], [1, 2]], "SHP003")],
)
def test_cpu_algorithm_rejects_invalid_predictions(monkeypatch, output, code) -> None:
    class Adapter:
        def build_model(self, context):
            return {}

        def build_train_batch(self, scenario, device):
            return [[1]] * scenario["batch_size"], None

        build_validation_batch = build_train_batch

        def training_step(self, model, batch, context):
            model["fitted"] = True

        def validation_step(self, model, batch, context):
            assert model["fitted"]
            return output

    monkeypatch.setattr("model_preflight.execution.worker_main._load", lambda _: Adapter())
    response = _run({
        "protocol_version": PROTOCOL_VERSION, "stage": "validation",
        "manifest": {"candidate": {"kind": "cpu"}, "task": {},
                     "scenarios": {"train_batch_sizes": [4]}},
        "scenario": {"batch_size": 2, "mode": "validation"},
    })
    assert response.status == "FAIL"
    assert response.diagnostics[0]["code"] == code


@pytest.mark.parametrize(
    ("exception", "status"),
    [(ValueError("bad algorithm"), "FAIL"), (FileNotFoundError("fixture"), "INCONCLUSIVE")],
)
def test_cpu_algorithm_execution_errors_remain_visible(monkeypatch, exception, status) -> None:
    class Adapter:
        def build_model(self, context):
            raise exception

    monkeypatch.setattr("model_preflight.execution.worker_main._load", lambda _: Adapter())
    response = _run({
        "protocol_version": PROTOCOL_VERSION, "stage": "construction",
        "manifest": {"candidate": {"kind": "cpu"}, "task": {}}, "scenario": {},
    })
    assert response.status == status


def test_cpu_algorithm_fit_failure_is_not_an_autograd_failure() -> None:
    diagnostic = _raised_diagnostic(
        "cpu_training", CandidateRaised("cpu_algorithm", ValueError("invalid fit"), ""), {}
    )
    assert diagnostic.code == "RUN001"
    assert diagnostic.classification is Classification.CONFIRMED


@pytest.mark.parametrize(
    ("task", "size", "code"),
    [({}, 3, "DAT001"), ({"input_rank": 2}, 2, "SHP001"),
     ({"target_dtype": "float32"}, 2, "DAT002")],
)
def test_cpu_algorithm_enforces_array_fixture_contract(monkeypatch, task, size, code) -> None:
    np = pytest.importorskip("numpy")

    class Adapter:
        def build_train_batch(self, scenario, device):
            return np.ones((size, 4)), np.zeros(size, dtype="int64")

    monkeypatch.setattr("model_preflight.execution.worker_main._load", lambda _: Adapter())
    response = _run({
        "protocol_version": PROTOCOL_VERSION, "stage": "data_contract",
        "manifest": {"candidate": {"kind": "cpu"}, "task": task},
        "scenario": {"batch_size": 2},
    })
    assert response.status == "FAIL"
    assert response.diagnostics[0]["code"] == code


def test_finds_feature_tensor_named_feats_in_mapping_batch() -> None:
    """Feature-extractor adapters commonly expose ``feats`` plus side inputs."""
    batch = {
        "feats": torch.randn(3, 1152),
        "metas": torch.randn(3, 12),
        "targets": torch.randn(3),
    }

    inputs, target = _find_inputs_and_target(batch)

    assert inputs is batch["feats"]
    assert target is batch["targets"]


def test_finds_multiple_named_tensor_inputs_without_guessing_a_primary_input() -> None:
    from model_preflight.execution.worker_main import _validate_batch

    batch = {'question_features': torch.ones(2, 4), 'answer_features': torch.ones(2, 7),
             'target': torch.ones(2, 3)}
    inputs, target = _find_inputs_and_target(batch)
    assert set(inputs) == {'question_features', 'answer_features'}
    assert target is batch['target']
    _validate_batch(batch, {'task': {'target_dtype': 'float32'}})
    with pytest.raises(CandidateRaised, match='ambiguous'):
        _validate_batch(batch, {'task': {'input_rank': 1}})
    assert _find_inputs_and_target({'target': torch.ones(2, 3)})[0] is None
    assert _find_inputs_and_target({'configuration': 'text', 'target': torch.ones(2, 3)})[0] is None


def test_finds_transformer_pixel_values_in_mapping_batch() -> None:
    """Vision Transformer adapters conventionally name the image tensor pixel_values."""
    batch = {
        "pixel_values": torch.randn(3, 1152),
        "tabular": torch.randn(3, 12),
        "y": torch.randn(3),
    }

    inputs, target = _find_inputs_and_target(batch)

    assert inputs is batch["pixel_values"]
    assert target is batch["y"]


@pytest.mark.parametrize("area", ["import", "construction", "fixture", "training"])
@pytest.mark.parametrize("stage", ["construction", "abstract_forward", "cpu_training"])
def test_missing_file_is_inconclusive_in_every_stage(area, stage) -> None:
    raised = CandidateRaised(area, FileNotFoundError("input/train.csv"), "")
    diagnostic = _raised_diagnostic(stage, raised, {})
    assert diagnostic.code == "FIX001"
    assert diagnostic.classification is Classification.INCONCLUSIVE
    assert diagnostic.severity is Severity.WARNING


def test_invalid_construction_remains_a_confirmed_failure() -> None:
    raised = CandidateRaised("construction", TypeError("invalid model argument"), "")
    diagnostic = _raised_diagnostic("construction", raised, {})
    assert diagnostic.code == "CON001"
    assert diagnostic.classification is Classification.CONFIRMED


@pytest.mark.parametrize('asset', ['missing_local', 'invalid_remote', 'invalid_config',
                                  'invalid_local_path'])
def test_huggingface_missing_local_asset_is_distinguished_from_invalid_model(tmp_path, asset):
    transformers = pytest.importorskip('transformers')
    reference = str(tmp_path / 'absent-model')
    if asset == 'invalid_remote':
        reference = 'invalid/repo/identifier'
    elif asset == 'invalid_local_path':
        reference += '\0invalid'
    elif asset == 'invalid_config':
        (tmp_path / 'config.json').write_text('{invalid json')
        reference = str(tmp_path)
    with pytest.raises(OSError) as raised:
        transformers.AutoConfig.from_pretrained(reference, local_files_only=True)
    diagnostic = _raised_diagnostic(
        'construction', CandidateRaised('construction', raised.value, ''), {})
    if asset == 'missing_local':
        assert diagnostic.code == 'FIX001'
        assert diagnostic.classification is Classification.INCONCLUSIVE
    else:
        assert diagnostic.code == 'CON001'
        assert diagnostic.classification is Classification.CONFIRMED


@pytest.mark.parametrize("exception", [MemoryError("allocation failed"), RuntimeError(
    "DefaultCPUAllocator: can't allocate memory: you tried to allocate 9437184 bytes"),
    RuntimeError("can't start new thread")])
def test_cpu_resource_exhaustion_is_not_an_autograd_bug(exception) -> None:
    diagnostic = _raised_diagnostic(
        "cpu_training", CandidateRaised("optimizer_step", exception, ""), {}
    )
    assert diagnostic.code == "CHK001"
    assert diagnostic.classification is Classification.INCONCLUSIVE


@pytest.mark.parametrize("message, classification", [
    ("ThreadPoolBuildError: Resource temporarily unavailable", Classification.INCONCLUSIVE),
    ("invalid tokenizer input", Classification.CONFIRMED),
])
def test_native_thread_pool_limit_is_not_a_model_failure(message, classification) -> None:
    class PanicException(BaseException):
        pass

    diagnostic = _raised_diagnostic(
        "construction", CandidateRaised("construction", PanicException(message), ""), {}
    )
    assert diagnostic.classification is classification


def test_text_batch_preserves_attention_mask_for_export_and_excludes_targets() -> None:
    batch = {"input_ids": torch.ones(2, 8, dtype=torch.long),
             "attention_mask": torch.ones(2, 8, dtype=torch.long),
             "target": torch.zeros(2, 30)}
    _validate_batch(batch, {"task": {"input_rank": 1, "target_dtype": "float32"}})
    args, kwargs = _export_inputs(batch)
    assert args == ()
    assert set(kwargs) == {"input_ids", "attention_mask"}
    assert kwargs["attention_mask"] is batch["attention_mask"]
    assert _find_inputs_and_target(batch)[0] is batch["input_ids"]


@pytest.mark.parametrize("lazy", [False, True])
def test_lazy_parameters_do_not_block_training_or_imply_known_memory(
    tmp_path: Path, lazy: bool
) -> None:
    fixtures = Path(__file__).parents[1] / "fixtures"
    candidate = tmp_path / "valid_candidate"
    candidate.mkdir()
    source = (fixtures / "valid_candidate" / "preflight_adapter.py").read_text()
    if lazy:
        source = source.replace("nn.Linear(4, 2)", "nn.LazyLinear(2)")
    module_name = f"parameter_fixture_{lazy}"
    (candidate / f"{module_name}.py").write_text(source)
    path = tmp_path / "preflight.yaml"
    path.write_text(
        (fixtures / "valid.yaml").read_text().replace("preflight_adapter:", f"{module_name}:")
    )
    manifest = load_manifest(path)
    normalized = manifest.to_dict()
    scenario = manifest.scenarios.cpu_scenarios()[0]

    construction = _construct_stage(normalized, scenario)
    training = _cpu_training_stage(normalized, scenario)
    validation = _validation_stage(normalized, scenario)
    assert training["parameters_with_gradients"] == 2
    assert torch.isfinite(torch.tensor(training["loss"]))
    assert validation["validation_output"]["shape"] == [2, 2]
    memory, estimate = estimate_resources(manifest, load_profile(manifest), construction, 0)
    if lazy:
        assert construction["uninitialized_parameter_tensors"] == 2
        assert "parameter_bytes" not in construction
        assert memory.status.value == "INCONCLUSIVE"
        assert memory.diagnostics[0].classification is Classification.INCONCLUSIVE
        assert "estimated_total_bytes" not in estimate
    else:
        assert construction["parameter_count"] == 10
        assert construction["parameter_bytes"] == 40
        assert memory.status.value == "PASS"
        assert estimate["parameter_bytes_exact"] == 40


@pytest.mark.parametrize('event', ['socket.bind', 'socket.connect'])
def test_network_guard_allows_only_declared_private_unix_ipc(tmp_path, event):
    import os
    import socket

    from model_preflight.execution.worker_main import _block_network

    root = tmp_path / 'private'
    root.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    (root / 'escape').symlink_to(outside, target_is_directory=True)
    with socket.socket(socket.AF_UNIX) as sock:
        address = str(root / 'listener')
        _block_network(event, (sock, address), ipc_root=root)
        _block_network(event, (sock, os.fsencode(address)), ipc_root=root)
        for blocked in (str(outside / 'listener'), str(root / 'escape' / 'listener'),
                        str(root / '..' / 'outside' / 'listener'), 'listener',
                        '\0abstract-listener', b'\0abstract-listener'):
            with pytest.raises(PermissionError, match='network access is disabled'):
                _block_network(event, (sock, blocked), ipc_root=root)
        with pytest.raises(PermissionError, match='network access is disabled'):
            _block_network(event, (sock, address))
    with socket.socket(socket.AF_INET) as sock, pytest.raises(
        PermissionError, match='network access is disabled',
    ):
        _block_network(event, (sock, ('127.0.0.1', 12345)), ipc_root=root)


@pytest.mark.parametrize('variable', ['OPENBLAS_NUM_THREADS', 'LOKY_MAX_CPU_COUNT'])
def test_worker_limits_cpu_library_threads_despite_inherited_environment(
    monkeypatch, tmp_path, variable,
):
    from model_preflight.execution.subprocess_runner import _safe_environment

    monkeypatch.setenv(variable, '32')
    assert _safe_environment(tmp_path, True)[variable] == '1'
