"""Two CPU epochs must traverse the complete one-batch fixture twice."""

from pathlib import Path

import pytest
import yaml

from model_preflight.api import check


def test_sklearn_estimator_is_inconclusive_not_a_confirmed_pytorch_failure(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "adapter.py").write_text("""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
class CandidateAdapter:
    def build_model(self, context):
        return HistGradientBoostingRegressor()
    def build_optimizer(self, model, context):
        return None
    def build_train_batch(self, scenario, device):
        return (np.ones((2, 1)), np.zeros(2))
    def build_validation_batch(self, scenario, device):
        return self.build_train_batch(scenario, device)
    def training_step(self, model, batch, context):
        model.fit(batch[0], batch[1])
    def validation_step(self, model, batch, context):
        return model.predict(batch[0])
""", encoding="utf-8")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text(yaml.safe_dump({
        "schema_version": 1,
        "candidate": {"id": "sklearn", "root": "./candidate", "adapter": "adapter:CandidateAdapter"},
        "task": {"name": "sklearn fixture", "target_dtype": "float32"},
        "scenarios": {"train_batch_sizes": [2], "test_last_batch": False, "run_validation": True},
        "target": {"profile": "nvidia/a10_24gb"},
        "execution": {"cpu_timeout_seconds": 30, "maximum_cpu_memory_mb": 8192},
    }), encoding="utf-8")
    report = check(manifest)
    assert report.overall_status.value == "INCONCLUSIVE", report.to_dict()
    assert any(item.code == "ENV004" for item in report.diagnostics)
    assert not any(item.classification.value == "confirmed_candidate_failure" for item in report.diagnostics)
    assert report.gpu_submission_recommended is True


def test_non_estimator_invalid_model_still_fails_construction(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "adapter.py").write_text("""
class CandidateAdapter:
    def build_model(self, context): return 7
    def build_optimizer(self, model, context): return None
    def build_train_batch(self, scenario, device): return None
    def training_step(self, model, batch, context): return None
""", encoding="utf-8")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text(yaml.safe_dump({
        "schema_version": 1,
        "candidate": {"id": "invalid", "root": "./candidate", "adapter": "adapter:CandidateAdapter"},
        "task": {"name": "invalid fixture"},
        "scenarios": {"train_batch_sizes": [2], "test_last_batch": False},
        "target": {"profile": "nvidia/a10_24gb"},
        "execution": {"cpu_timeout_seconds": 30, "maximum_cpu_memory_mb": 8192},
    }), encoding="utf-8")
    report = check(manifest, only={"construction"})
    assert report.overall_status.value == "FAIL"
    assert any(item.code == "CON001" and item.classification.value == "confirmed_candidate_failure"
               for item in report.diagnostics)


def test_context_from_model_construction_reaches_cpu_training_and_validation(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "adapter.py").write_text(
        """
import torch
from torch import nn

class CandidateAdapter:
    def build_model(self, context):
        context['loss_fn'] = nn.MSELoss()
        return nn.Linear(1, 1)
    def build_optimizer(self, model, context):
        return torch.optim.SGD(model.parameters(), lr=0.01)
    def build_train_batch(self, scenario, device):
        # Two fixture examples, each with one feature and one target: [batch=2, feature=1].
        return (torch.ones(2, 1, device=device), torch.zeros(2, 1, device=device))
    def build_validation_batch(self, scenario, device):
        return self.build_train_batch(scenario, device)
    def training_step(self, model, batch, context):
        return context['loss_fn'](model(batch[0]), batch[1])
    def validation_step(self, model, batch, context):
        return context['loss_fn'](model(batch[0]), batch[1])
""", encoding="utf-8",
    )
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text(yaml.safe_dump({
        "schema_version": 1,
        "candidate": {"id": "context", "root": "./candidate", "adapter": "adapter:CandidateAdapter"},
        "task": {"name": "context fixture", "target_dtype": "float32"},
        "scenarios": {"train_batch_sizes": [2], "test_last_batch": False, "run_validation": True},
        "target": {"profile": "nvidia/a10_24gb"},
        "execution": {"cpu_timeout_seconds": 30, "maximum_cpu_memory_mb": 8192},
    }), encoding="utf-8")
    report = check(manifest, only={"cpu_training", "validation"})
    assert report.overall_status.value == "PASS", report.to_dict()


@pytest.mark.parametrize("explicit_epoch_count", [True, False])
def test_two_cpu_fixture_epochs_rebuild_the_batch_and_keep_optimizer_state(
    tmp_path: Path, explicit_epoch_count: bool,
) -> None:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "adapter.py").write_text(
        """
import torch
from torch import nn

class CandidateAdapter:
    def __init__(self):
        self.batches_built = 0
        self.training_steps = 0

    def build_model(self, context):
        return nn.Linear(1, 1)

    def build_optimizer(self, model, context):
        return torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    def build_train_batch(self, scenario, device):
        self.batches_built += 1
        return (
            torch.tensor([[1.0], [2.0]], device=device),
            torch.tensor([[1.0], [2.0]], device=device),
            self.batches_built,
        )

    def training_step(self, model, batch, context):
        self.training_steps += 1
        assert batch[2] == self.training_steps, "epoch batch was reused"
        assert batch[0].shape[0] == 2, "epoch missed a fixture example"
        return (model(batch[0]) - batch[1]).square().mean()
""",
        encoding="utf-8",
    )
    manifest = tmp_path / "preflight.yaml"
    manifest_data = {
                "schema_version": 1,
                "candidate": {
                    "id": "two_epochs", "root": "./candidate",
                    "adapter": "adapter:CandidateAdapter",
                },
                "task": {"name": "two-row fixture", "target_dtype": "float32"},
                "scenarios": {
                    "train_batch_sizes": [2], "test_last_batch": False,
                    "run_validation": False,
                },
                "target": {"profile": "nvidia/a10_24gb"},
                "execution": {"cpu_timeout_seconds": 30, "maximum_cpu_memory_mb": 8192},
            }
    if explicit_epoch_count:
        manifest_data["scenarios"]["cpu_epochs"] = 2
    manifest.write_text(yaml.safe_dump(manifest_data), encoding="utf-8")

    report = check(manifest, only={"cpu_training"})

    assert report.overall_status.value == "PASS", report.to_dict()
    evidence = report.stages[0].evidence["scenarios"][0]
    assert evidence["epochs"] == 2
    assert evidence["steps"] == 2
