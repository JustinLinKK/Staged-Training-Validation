"""Observed neural feature widths retain runtime shape/interface checks."""

import pytest
from test_startup_pipeline import SOURCE, contract, run

from model_preflight.core.enums import StageStatus
from model_preflight.execution.startup_pipeline import StartupFailure, _batch_metadata
from model_preflight.manifest.submission import validate_submission


@pytest.mark.parametrize("wrong_model_width", [False, True])
def test_dynamic_neural_width_does_not_repair_fixed_model_mismatch(tmp_path, wrong_model_width):
    source = SOURCE.replace("Linear(2, 1)", "Linear(3, 1)") if wrong_model_width else SOURCE
    manifest = contract(tmp_path, source)
    manifest["submission"]["inputs"]["features"]["x"]["shape"] = ["batch", None]
    validated = validate_submission(manifest)
    assert validated.status == "PASS", validated.issues
    manifest.update(resolved_submission=validated.resolved,
                    submission_contract_sha256=validated.contract_sha256)
    result = run(manifest)
    assert result.status is (StageStatus.FAIL if wrong_model_width else StageStatus.PASS)
    assert result.evidence["resolved_feature_shapes"] == {"x": [1, 2]}
    if wrong_model_width:
        assert result.diagnostics[0].code == "RUN001"
        assert "forward raised RuntimeError" in result.diagnostics[0].message
    else:
        assert result.evidence["pipeline_complete"] is True
        assert "validation_predict" in result.evidence["completed_checks"]


@pytest.mark.parametrize(("shape", "dtype", "code"), [
    ((1, 0), "float32", "DAT001"),
    ((1, 2, 1), "float32", "DAT001"),
    ((1, 2), "float64", "DAT002"),
])
def test_dynamic_feature_dimensions_keep_positive_rank_and_dtype_guards(shape, dtype, code):
    import torch

    submission = {"kind": "pytorch", "inputs": {
        "features": {"x": {"shape": ["batch", None], "dtype": "float32"}}, "target": None}}
    batch = {"features": {"x": torch.zeros(shape, dtype=getattr(torch, dtype))}, "target": None}
    with pytest.raises(StartupFailure) as raised:
        _batch_metadata(batch, submission, 1, "cpu")
    assert raised.value.code == code


def test_neural_validation_must_keep_the_observed_training_width(tmp_path):
    source = SOURCE + '''
def validation_dataset(context):
    return dataset(context)

def validation_collate(samples, context):
    batch = collate(samples, context)
    batch['features']['x'] = torch.cat(
        [batch['features']['x'], torch.ones(len(samples), 1)], dim=1)
    return batch

def validation_predict(model, batch, context):
    return forward(model, batch, context)

def validation_metric(prediction, batch, context):
    return float(torch.nn.functional.mse_loss(prediction, batch['target']))
'''
    manifest = contract(tmp_path, source)
    submission = manifest["submission"]
    submission["inputs"]["features"]["x"]["shape"] = ["batch", None]
    submission["pipeline"].update({role: "candidate:" + role for role in (
        "validation_dataset", "validation_collate", "validation_predict", "validation_metric")})
    validated = validate_submission(manifest)
    assert validated.status == "PASS", validated.issues
    manifest.update(resolved_submission=validated.resolved,
                    submission_contract_sha256=validated.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.FAIL
    assert result.diagnostics[0].code == "DAT001"
    assert "observed training feature dimension" in result.diagnostics[0].message
