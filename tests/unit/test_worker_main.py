import pytest
import torch

from model_preflight.core.enums import Classification, Severity
from model_preflight.execution.worker_main import (
    CandidateRaised,
    _export_inputs,
    _find_inputs_and_target,
    _raised_diagnostic,
    _validate_batch,
)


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


@pytest.mark.parametrize("exception", [MemoryError("allocation failed"), RuntimeError(
    "DefaultCPUAllocator: can't allocate memory: you tried to allocate 9437184 bytes")])
def test_cpu_memory_exhaustion_is_not_an_autograd_bug(exception) -> None:
    diagnostic = _raised_diagnostic(
        "cpu_training", CandidateRaised("optimizer_step", exception, ""), {}
    )
    assert diagnostic.code == "CHK001"
    assert diagnostic.classification is Classification.INCONCLUSIVE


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
