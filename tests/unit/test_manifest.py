import json
from pathlib import Path

import pytest

from model_preflight.core.exceptions import ManifestError
from model_preflight.manifest import load_manifest
from model_preflight.manifest.loader import validate_data_dependent_shapes

FIXTURES = Path(__file__).parents[1] / "fixtures"


def test_manifest_paths_are_normalized() -> None:
    manifest = load_manifest(FIXTURES / "valid.yaml")
    assert manifest.candidate.root.is_absolute()
    assert manifest.candidate.root.name == "valid_candidate"
    assert manifest.scenarios.train_batch_sizes == (2, 4, 8, 16, 32)
    assert manifest.policy.mode.value == "balanced"


def test_total_deadline_defaults_to_three_hundred_seconds():
    from model_preflight.manifest.models import ExecutionConfig

    assert ExecutionConfig().total_timeout_seconds == 300
    assert load_manifest(FIXTURES / "valid.yaml").execution.total_timeout_seconds == 300


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
@pytest.mark.parametrize("value", [1e-5, 1e20])
def test_json_scientific_notation_preserves_numbers(tmp_path, suffix, value):
    raw = load_manifest(FIXTURES / "valid.yaml").to_dict()
    raw["scenarios"]["parameters"] = {"learning_rate": value}
    path = tmp_path / ("preflight" + suffix)
    path.write_text(json.dumps(raw))
    assert load_manifest(path).scenarios.parameters["learning_rate"] == value


@pytest.mark.parametrize("enabled", [True, False])
def test_reduced_workload_defaults_on_and_roundtrips(tmp_path, enabled):
    manifest = load_manifest(FIXTURES / "valid.yaml")
    assert manifest.execution.reduced_workload is True
    raw = manifest.to_dict()
    raw["execution"]["reduced_workload"] = enabled
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(raw))
    parsed = load_manifest(path)
    assert parsed.execution.reduced_workload is enabled
    assert parsed.to_dict()["execution"]["reduced_workload"] is enabled


def test_reduced_workload_rejects_non_boolean(tmp_path):
    raw = load_manifest(FIXTURES / "valid.yaml").to_dict()
    raw["execution"]["reduced_workload"] = "false"
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ManifestError, match="reduced_workload"):
        load_manifest(path)


@pytest.mark.parametrize("seconds", [301, 600])
def test_total_deadline_above_hard_cap_is_rejected(tmp_path, seconds):
    raw = load_manifest(FIXTURES / "valid.yaml").to_dict()
    raw["execution"]["total_timeout_seconds"] = seconds
    path = tmp_path / "preflight.yaml"
    path.write_text(json.dumps(raw))
    with pytest.raises(ManifestError, match="total_timeout_seconds"):
        load_manifest(path)


@pytest.mark.parametrize('parameters', [
    {'batch_size': 12}, {'device': 'cuda'}, {'manifest': 'replacement'},
    {'nested': {'value': 1}}, {'n_targets': float('inf')}, {'__private': 1},
])
def test_scenario_parameters_cannot_override_checker_context(parameters):
    from model_preflight.manifest.loader import validate_scenario_parameters

    with pytest.raises(ManifestError):
        validate_scenario_parameters(parameters)


def test_scenario_parameters_are_preserved_in_every_batch_and_precision():
    from model_preflight.execution.worker_main import _context
    from model_preflight.manifest.models import ScenarioConfig

    scenarios = ScenarioConfig(train_batch_sizes=(2, 4), precision=('fp32', 'fp16'),
                               parameters={'n_targets': 30, 'metadata_file': 'labels.json'})
    for scenario in scenarios.matrix() + scenarios.cpu_scenarios():
        assert scenario['n_targets'] == 30
        assert scenario['metadata_file'] == 'labels.json'
    context = _context({'task': {}, 'scenarios': {'parameters': scenarios.parameters}},
                       scenarios.matrix()[0], 'cpu')
    assert context['n_targets'] == 30 and context['device'] == 'cpu'


def test_unknown_schema_version_is_manifest_error(tmp_path: Path) -> None:
    path = tmp_path / "preflight.yaml"
    path.write_text("schema_version: 99\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="schema_version"):
        load_manifest(path)


def test_missing_candidate_is_rejected_before_execution(tmp_path: Path) -> None:
    path = tmp_path / "preflight.yaml"
    path.write_text(
        """
schema_version: 1
candidate:
  id: missing
  root: ./does-not-exist
  adapter: adapter:CandidateAdapter
task:
  name: test
scenarios:
  train_batch_sizes: [1]
target:
  profile: nvidia/a10_24gb
""",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="does not exist"):
        load_manifest(path)


def test_unknown_fields_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "candidate"
    root.mkdir()
    path = tmp_path / "preflight.yaml"
    path.write_text(
        f"""
schema_version: 1
candidate:
  id: invalid
  root: {root}
  adapter: adapter:CandidateAdapter
  surprise: true
task:
  name: test
scenarios:
  train_batch_sizes: [1]
target:
  profile: nvidia/a10_24gb
""",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="surprise"):
        load_manifest(path)


@pytest.mark.parametrize('contract', [
    [{'operation': 'aten.nonzero.default', 'fallback': 'real_cpu', 'depends_on': []}],
    [{'operation': 'invented', 'fallback': 'real_cpu',
      'depends_on': [{'path': ['target'], 'dtype': 'float32', 'shape': ['batch']}]}],
    [{'operation': 'aten.nonzero.default', 'fallback': 'real_cpu',
      'depends_on': [{'path': [-1], 'dtype': 'float32', 'shape': ['batch']}]}],
    [{'operation': 'aten.nonzero.default', 'fallback': 'assume_pass',
      'depends_on': [{'path': ['target'], 'dtype': 'float32', 'shape': ['batch']}]}],
])
def test_invalid_data_dependencies_are_rejected(contract):
    with pytest.raises(ManifestError, match='data_dependent_shapes'):
        validate_data_dependent_shapes(contract)
