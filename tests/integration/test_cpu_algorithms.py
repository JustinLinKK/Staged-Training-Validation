from pathlib import Path

import pytest
import yaml

from model_preflight import check
from model_preflight.core.exceptions import ManifestError
from model_preflight.engine.registry import STAGE_ORDER
from model_preflight.manifest import load_manifest
from model_preflight.reporting.json_report import write_json

CPU_SOURCE = '''
class CandidateAdapter:
    def build_model(self, context):
        return lambda row: sum(row)

    def build_train_batch(self, scenario, device):
        assert device == "cpu" and scenario["mode"] == "train"
        return [[i, i + 1] for i in range(scenario["batch_size"])], None

    def build_validation_batch(self, scenario, device):
        assert device == "cpu" and scenario["mode"] == "validation"
        return [[i + 10, i + 11] for i in range(scenario["batch_size"])], None

    def training_step(self, model, batch, context):
        assert context["scenario"]["mode"] == "train"
        assert len(batch[0]) == 4

    def validation_step(self, model, batch, context):
        return [model(row) for row in batch[0]]
'''


def _manifest(tmp_path: Path, source: str = CPU_SOURCE) -> Path:
    (tmp_path / "candidate.py").write_text(source)
    path = tmp_path / "preflight.yaml"
    path.write_text(yaml.safe_dump({
        "schema_version": 1,
        "candidate": {"id": "cpu", "root": str(tmp_path),
                      "adapter": "candidate:CandidateAdapter", "kind": "cpu"},
        "task": {"name": "cpu-test"},
        "scenarios": {"train_batch_sizes": [4], "last_batch_size": 1},
        "target": {"profile": "cpu"},
        "policy": {"mode": "strict"},
    }))
    return path


def test_stateless_algorithm_passes_without_torch_model_or_gpu_profile(tmp_path: Path) -> None:
    source = "import sys\nsys.modules['torch'] = None\n" + CPU_SOURCE
    report = check(_manifest(tmp_path, source), only=set(STAGE_ORDER))
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert not report.gpu_submission_recommended
    assert report.gpu_check_required is False
    assert report.resource_estimate is None
    stages = {stage.name: stage for stage in report.stages}
    for name in ("hardware", "memory", "abstract_forward"):
        assert stages[name].status.value == "SKIPPED"
    for name in ("static_source", "construction", "data_contract", "cpu_training", "validation"):
        assert stages[name].status.value == "PASS"
    assert [item["prediction_shape"] for item in stages["validation"].evidence["scenarios"]] == [
        [4], [1],
    ]
    write_json(report, tmp_path / "report.json")


def test_sklearn_estimator_is_fitted_before_validation(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    source = CPU_SOURCE.replace(
        "return lambda row: sum(row)",
        "from sklearn.linear_model import LogisticRegression\n        return LogisticRegression()",
    ).replace(
        '], None', '], [i % 2 for i in range(scenario["batch_size"])]',
    ).replace(
        "assert len(batch[0]) == 4",
        "assert len(batch[0]) == 4\n        model.fit(*batch)",
    ).replace("return [model(row) for row in batch[0]]", "return model.predict_proba(batch[0])")
    report = check(_manifest(tmp_path, source), only={"cpu_training", "validation"})
    assert report.overall_status.value == "BLOCK_INCONCLUSIVE", report.to_dict()
    assert not report.gpu_submission_recommended
    assert all(stage.status.value == "PASS" for stage in report.stages)
    validation = next(stage for stage in report.stages if stage.name == "validation")
    assert [item["prediction_shape"] for item in validation.evidence["scenarios"]] == [
        [4, 2], [1, 2],
    ]


@pytest.mark.parametrize("kind", ["invalid", 123])
def test_invalid_candidate_kind_is_rejected(tmp_path: Path, kind: object) -> None:
    path = _manifest(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["candidate"]["kind"] = kind
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ManifestError, match="kind"):
        load_manifest(path)


def test_missing_kind_preserves_pytorch_contract(tmp_path: Path) -> None:
    source = CPU_SOURCE + '\n    def build_optimizer(self, model, context): return None\n'
    path = _manifest(tmp_path, source)
    raw = yaml.safe_load(path.read_text())
    del raw["candidate"]["kind"]
    raw["target"]["profile"] = "nvidia/a10_24gb"
    path.write_text(yaml.safe_dump(raw))
    report = check(path, only={"construction"})
    assert report.overall_status.value == "FAIL"
    assert report.diagnostics[0].code == "CON001"
