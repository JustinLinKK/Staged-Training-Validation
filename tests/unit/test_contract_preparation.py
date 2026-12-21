import pytest
import torch

from model_preflight.manifest import preparation


def test_dependency_pins_use_observed_versions(monkeypatch):
    monkeypatch.setattr(preparation, "version", lambda name: {"torch": "2.11.0",
                        "triton": "3.6.0", "numpy": "2.4.6"}[name])
    pins = preparation.triton_dependency_pins()
    assert [pin["version"] for pin in pins] == ["2.11.0", "3.6.0", "2.4.6"]
    assert all(pin["required"] for pin in pins)


def test_layout_metadata_preserves_views_offsets_and_aliases():
    base = torch.arange(30, dtype=torch.float32)
    first, second = base[2:20:2], base[4:22:2]
    actual = preparation.describe_operator_inputs(first, second, first.clone())
    assert actual[0] == {"shape": [9], "dtype": "float32", "layout": {
        "stride": [2], "storage_offset": 2, "storage_size": 30}}
    assert actual[1]["layout"] == {
        "stride": [2], "storage_offset": 4, "storage_size": 30, "alias_of": 0}
    assert "alias_of" not in actual[2]["layout"]
    assert actual[2]["layout"]["storage_size"] == 9


def test_unrelated_empty_storages_are_not_aliases():
    first, second = torch.empty(0), torch.empty(0)
    actual = preparation.describe_operator_inputs(first, second, first[:])
    assert "alias_of" not in actual[1]["layout"]
    assert actual[2]["layout"]["alias_of"] == 0


@pytest.mark.parametrize("value", [None, torch.empty(2, device="meta"),
                                    torch.zeros(2).to_sparse()])
def test_nonconcrete_inputs_are_not_metadata_evidence(value):
    with pytest.raises(ValueError, match="ordinary strided CPU"):
        preparation.describe_operator_inputs(value)


def test_reinterpreted_storage_requires_explicit_support():
    value = torch.ones(2)
    with pytest.raises(ValueError, match="single declared dtype"):
        preparation.describe_operator_inputs(value, value.view(torch.int32))


def test_inference_tensors_do_not_claim_ordinary_training_inputs():
    with torch.inference_mode():
        value = torch.ones(2)
    with pytest.raises(ValueError, match="ordinary strided CPU"):
        preparation.describe_operator_inputs(value)


@pytest.mark.parametrize("inference", [False, True])
def test_observed_inference_flag_ignores_instance_method_override(inference):
    with torch.inference_mode(inference):
        value = torch.ones(2)
    value.is_inference = lambda: not inference
    if inference:
        with pytest.raises(ValueError, match="ordinary strided CPU"):
            preparation.describe_operator_inputs(value)
    else:
        assert preparation.describe_operator_inputs(value)[0]["shape"] == [2]
