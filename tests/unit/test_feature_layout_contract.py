"""Explicit feature layout contracts are checked before model execution."""

import copy
from collections import OrderedDict

import numpy as np
import pytest
import torch
from test_source_submission import contract as source_contract
from test_startup_pipeline import SOURCE, contract, run

from model_preflight.checks.source.ast_checker import run_static_checks
from model_preflight.core.enums import StageStatus
from model_preflight.execution.startup_pipeline import StartupFailure, _batch_metadata
from model_preflight.manifest.submission import validate_submission


def declared_batch(value, *, layout="strided"):
    feature = {"shape": ["batch", 3], "dtype": "float32"}
    if layout is not None:
        feature["tensor_layout"] = layout
    submission = {"kind": "pytorch", "inputs": {"features": {"x": feature}, "target": None}}
    return {"features": {"x": value}, "target": None}, submission


@pytest.mark.parametrize("value", [
    torch.ones(2, 3), torch.nn.Parameter(torch.ones(2, 3)),
    torch.ones(3, 2).t(), torch.ones(2, 9)[:, 1::3], torch.ones(1, 3).expand(2, 3),
])
def test_plain_strided_features_accept_noncontiguous_and_overlapping_storage(value):
    batch, submission = declared_batch(value)
    result = _batch_metadata(batch, submission, 2, "cpu")
    assert result["x"] == {"shape": [2, 3], "dtype": "float32", "tensor_layout": "strided"}


class TensorSubclass(torch.Tensor):
    pass


class MetadataPretender:
    @property
    def shape(self):
        raise AssertionError("custom metadata must not be read")


@pytest.mark.parametrize("value", [
    torch.ones(2, 3).to_sparse(), torch.ones(2, 3).as_subclass(TensorSubclass),
    np.ones((2, 3), dtype=np.float32), MetadataPretender(),
])
def test_declared_layout_rejects_sparse_subclass_and_custom_features(value):
    batch, submission = declared_batch(value)
    with pytest.raises(StartupFailure) as caught:
        _batch_metadata(batch, submission, 2, "cpu")
    assert caught.value.code == "SUB005"
    assert caught.value.category == "contract"
    assert "tensor layout" in caught.value.message


@pytest.mark.parametrize("kind", ["inference", "nested"])
def test_declared_layout_rejects_special_plain_tensors(kind):
    if kind == "inference":
        with torch.inference_mode():
            value = torch.ones(2, 3)
    else:
        value = torch.nested.nested_tensor([torch.ones(3), torch.ones(3)])
    batch, submission = declared_batch(value)
    with pytest.raises(StartupFailure) as caught:
        _batch_metadata(batch, submission, 2, "cpu")
    assert caught.value.code == "SUB005"
    assert caught.value.category == "contract"


@pytest.mark.parametrize("inference", [False, True])
def test_feature_inference_check_ignores_instance_method_override(inference):
    with torch.inference_mode(inference):
        value = torch.ones(2, 3)
    value.is_inference = lambda: not inference
    batch, submission = declared_batch(value)
    if inference:
        with pytest.raises(StartupFailure) as caught:
            _batch_metadata(batch, submission, 2, "cpu")
        assert caught.value.code == "SUB005"
        assert caught.value.category == "contract"
    else:
        assert _batch_metadata(batch, submission, 2, "cpu")["x"]["tensor_layout"] == "strided"


@pytest.mark.parametrize("mapping", ["batch", "features"])
@pytest.mark.parametrize("base", [dict, OrderedDict])
def test_declared_layout_rejects_custom_batch_mappings(mapping, base):
    class MappingSubclass(base):
        def get(self, key, default=None):
            raise AssertionError("custom mapping dispatch must not run")

    batch, submission = declared_batch(torch.ones(2, 3))
    if mapping == "batch":
        batch = MappingSubclass(batch)
    else:
        batch["features"] = MappingSubclass(batch["features"])
    with pytest.raises(StartupFailure, match="ordinary batch mappings"):
        _batch_metadata(batch, submission, 2, "cpu")


@pytest.mark.parametrize("mapping", ["batch", "features", "both"])
def test_declared_layout_accepts_plain_ordered_mappings(mapping):
    batch, submission = declared_batch(torch.ones(2, 3))
    if mapping in {"features", "both"}:
        batch["features"] = OrderedDict(batch["features"])
    if mapping in {"batch", "both"}:
        batch = OrderedDict(batch)
    assert _batch_metadata(batch, submission, 2, "cpu")["x"]["tensor_layout"] == "strided"


@pytest.mark.parametrize("mapping", ["batch", "features"])
def test_declared_layout_rejects_ordered_mapping_method_overrides(mapping):
    def custom_get(key, default=None):
        raise AssertionError("custom mapping dispatch must not run")

    batch, submission = declared_batch(torch.ones(2, 3))
    if mapping == "batch":
        batch = OrderedDict(batch)
        batch.get = custom_get
    else:
        batch["features"] = OrderedDict(batch["features"])
        batch["features"].get = custom_get
    with pytest.raises(StartupFailure, match="ordinary batch mappings"):
        _batch_metadata(batch, submission, 2, "cpu")


@pytest.mark.parametrize("mapping", ["batch", "features"])
def test_ordered_mapping_attributes_cannot_hide_with_custom_truthiness(mapping):
    class HiddenAttributes(dict):
        def __bool__(self):
            return False

        def __len__(self):
            return 0

    def custom_get(key, default=None):
        raise AssertionError("custom mapping dispatch must not run")

    batch, submission = declared_batch(torch.ones(2, 3))
    if mapping == "batch":
        batch = OrderedDict(batch)
        batch.__dict__ = HiddenAttributes(get=custom_get)
    else:
        batch["features"] = OrderedDict(batch["features"])
        batch["features"].__dict__ = HiddenAttributes(get=custom_get)
    with pytest.raises(StartupFailure, match="ordinary batch mappings"):
        _batch_metadata(batch, submission, 2, "cpu")


def test_undeclared_layout_does_not_impose_new_tensor_requirements():
    batch, submission = declared_batch(np.ones((2, 3), dtype=np.float32), layout=None)
    assert _batch_metadata(batch, submission, 2, "cpu")["x"] == {
        "shape": [2, 3], "dtype": "float32"}


@pytest.mark.parametrize("layout, dtype, valid", [
    ("strided", "float32", True), ("contiguous", "float32", False),
    ("sparse", "float32", False), (True, "float32", False),
    ("strided", "string", False), ("strided", "dataframe", False),
])
def test_feature_layout_schema_is_explicit_and_tensor_only(tmp_path, layout, dtype, valid):
    manifest = contract(tmp_path)
    manifest["submission"]["inputs"]["features"]["x"].update(
        tensor_layout=layout, dtype=dtype)
    result = validate_submission(manifest)
    assert result.status == ("PASS" if valid else "FAIL"), result.issues


@pytest.mark.parametrize("sparse", [False, True])
def test_startup_checks_layout_before_calling_model(tmp_path, sparse):
    source = SOURCE
    if sparse:
        source = source.replace("torch.stack([sample[0] for sample in samples])",
                                "torch.stack([sample[0] for sample in samples]).to_sparse()")
        source = source.replace("return torch.nn.Linear(2, 1).to(context['device'])",
                                "raise AssertionError('model must not run')")
    manifest = contract(tmp_path, source)
    manifest["submission"]["inputs"]["features"]["x"]["tensor_layout"] = "strided"
    checked = validate_submission(manifest)
    assert checked.status == "PASS", checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    result = run(manifest)
    if sparse:
        assert result.status is StageStatus.FAIL, result.to_dict()
        assert result.diagnostics[0].code == "SUB005"
        assert "model" not in result.evidence["completed_checks"]
    else:
        assert result.status is StageStatus.PASS, result.to_dict()
        assert result.evidence["batch"]["x"]["tensor_layout"] == "strided"


def test_static_storage_proof_requires_the_feature_layout_declaration(tmp_path):
    source = '''import torch

def model(context):
    return torch.nn.Identity()

def forward(model, batch, context):
    raw = (batch['features']['x'][0] * torch.tensor(0.9)).to(torch.float32)
    return model(raw.as_strided((2,), (1,), 0))
'''
    manifest, resolved = source_contract(tmp_path, source)
    before = run_static_checks(manifest, resolved_submission=resolved).evidence["source_shapes"][0]
    assert before["status"] == "UNKNOWN", before
    declared = copy.deepcopy(resolved)
    declared["inputs"]["features"]["x"]["tensor_layout"] = "strided"
    after = run_static_checks(manifest, resolved_submission=declared).evidence["source_shapes"][0]
    assert after["status"] == "PASS", after
    assert after["output_shape"] == [2]
