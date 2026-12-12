"""Profile-driven observer checks; archived programs are read but never executed."""

import hashlib
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_neural_program_profile import NODES, edit_source, runtime_fixture, source_fixture

from model_preflight.execution.neural_workflow import NeuralWorkflowObserver


def context_for(submission, tmp_path):
    for name in ("output", "scratch"):
        (tmp_path / name).mkdir(exist_ok=True)
    return {"seed": submission["settings"]["seed"], "device": "cpu", "precision": "fp32",
            "settings": submission["settings"], "parameters": {}, "resources": {},
            "paths": {"output_dir": str(tmp_path / "output"),
                      "scratch_dir": str(tmp_path / "scratch")}}


@pytest.mark.parametrize("node", NODES)
def test_actual_profile_binds_feature_variants_without_executing_them(tmp_path, node):
    submission = source_fixture(tmp_path, node)
    context = context_for(submission, tmp_path)
    observer = NeuralWorkflowObserver(submission, context, "contract", source_findings=[{
        "status": "UNKNOWN", "reason": "unresolved shape obligation"}])
    assert observer.profile.features == (("question_features", "answer_features", "metadata")
                                         if node == NODES[0] else ("features",))
    assert len(observer.original_outputs) == observer.profile.folds + 1
    assert {site["role"] for site in observer.sites.values()} >= {
        "forward", "loss", "backward", "optimizer_step", "validation_predict",
        "test_predict", "checkpoint_load", "restore_diagnostics", "output"}
    result = observer.result()
    assert result["status"] == result["native_execution_status"] == "INCONCLUSIVE"
    assert result["static_resolutions"] == []
    assert result["unresolved_source_findings"][0]["status"] == "UNKNOWN"
    assert result["target_batch_software_check"]["batch_size"] == 64


def test_nested_test_prediction_is_a_bound_call_not_an_assignment_guess(tmp_path):
    submission = source_fixture(tmp_path)
    observer = NeuralWorkflowObserver(submission, context_for(submission, tmp_path), "contract")
    sites = [site for site in observer.sites.values() if site["role"] == "test_predict"]
    assert len(sites) == 2 and all(site["target"] is None for site in sites)
    assert all(site["call"] == observer.profile.names["predict"] for site in sites)


def test_renamed_model_and_changed_target_count_are_derived(tmp_path):
    submission = source_fixture(tmp_path)
    for filename in ("candidate.py", "pipeline.py", "preparation.py", "remaining.py"):
        edit_source(submission, filename, "FeatureRegressor", "OtherNetwork")
    edit_source(submission, "candidate.py", '64 if device.type == "cuda" else 32',
                '96 if device.type == "cuda" else 32')
    edit_source(submission, "preparation.py", "64 if device.type == 'cuda' else 32",
                "96 if device.type == 'cuda' else 32")
    submission["settings"]["train_batch_size"] = 96
    observer = NeuralWorkflowObserver(submission, context_for(submission, tmp_path), "contract")
    assert observer.profile.names["model_class"] == "OtherNetwork"
    assert observer.result()["target_batch_software_check"]["batch_size"] == 96


@pytest.mark.parametrize("mutation", ["source", "context", "binding", "checkpoint"])
def test_unproven_or_stale_observer_bindings_fail_closed(tmp_path, mutation):
    submission = source_fixture(tmp_path)
    context = context_for(submission, tmp_path)
    if mutation == "source":
        Path(submission["code_root"], "remaining.py").write_text("pass\n")
    elif mutation == "context":
        context["seed"] += 1
    elif mutation == "binding":
        del submission["workflow"]
    else:
        (tmp_path / "scratch/best_model_fold_0.pt").write_bytes(b"stale")
    with pytest.raises(ValueError):
        NeuralWorkflowObserver(submission, context, "contract")


def synthetic_observer(tmp_path):
    # Runtime fixture executes only a tiny synthetic Linear model/dataset, never archive code.
    profile, values, expected = runtime_fixture(tmp_path)
    names = dict(profile.names)
    names.update({name: name for name in ("epoch", "loss", "prediction", "labels", "patience",
                                         "bad_epochs", "checkpoint", "checkpoint_path")})
    names["batch:features"] = "features"
    names["test_population"] = "test"
    profile = replace(profile, names=names)
    observer = object.__new__(NeuralWorkflowObserver)
    observer.profile = profile
    observer.prepared_batches = expected
    observer.folds = {}
    observer.events = Counter()
    observer.returned_calls = []
    observer.original_outputs = [tmp_path / "out.csv", tmp_path / "checkpoint.pt"]
    values.update(epoch=0, test=range(4), patience=1, bad_epochs=0)
    return observer, values


def test_construction_binds_full_source_rows_before_updates(tmp_path):
    observer, values = synthetic_observer(tmp_path)
    fold = observer._fold(values)
    assert fold["construction"]["data_bindings"]["fit"]["rows"] == 4
    assert fold["validation_rows"] == 4 and fold["target_width"] == 1
    assert fold["construction"]["complete_workflow"] is False


@pytest.mark.parametrize("mutation", ["shortened", "reordered", "targets", "model", "batch"])
def test_changed_prepared_state_cannot_supply_observer_construction(tmp_path, mutation):
    observer, values = synthetic_observer(tmp_path)
    dataset = values["train_loader"].dataset
    if mutation == "shortened":
        dataset.features = dataset.features[:2]
    elif mutation == "reordered":
        dataset.features = dataset.features.flip(0)
    elif mutation == "targets":
        dataset.targets.add_(1)
    elif mutation == "model":
        values["model"] = object()
    else:
        object.__setattr__(values["train_loader"], "batch_size", 1)
    with pytest.raises(ValueError):
        observer._fold(values)


def test_native_helper_must_return_actual_prediction(tmp_path):
    observer, values = synthetic_observer(tmp_path)
    with pytest.raises(ValueError, match="return was not observed"):
        observer._completed_call({"role": "test_predict"}, values)


@pytest.mark.parametrize("role", ["validation_predict", "test_predict"])
def test_native_prediction_returns_keep_full_shape_and_target_binding(tmp_path, role):
    observer, values = synthetic_observer(tmp_path)
    observer._completed_call({"role": role, "returned": True,
                              "return_value": np.zeros((4, 1), dtype=np.float32)}, values)
    assert observer.folds[0]["prediction_returns"][0]["shape"] == [4, 1]
    with pytest.raises(ValueError, match="every intended row/target"):
        observer._completed_call({"role": role, "returned": True,
                                  "return_value": np.zeros((2, 1), dtype=np.float32)}, values)


def test_heldout_mutation_after_construction_is_not_hidden_by_valid_shape(tmp_path):
    observer, values = synthetic_observer(tmp_path)
    observer._fold(values)
    values["valid_loader"].dataset.targets.add_(1)
    with pytest.raises(ValueError, match="native call changed full feature/target content"):
        observer._completed_call({"role": "validation_predict", "returned": True,
                                  "return_value": np.zeros((4, 1), dtype=np.float32)}, values)


@pytest.mark.parametrize("role", ["loss", "backward", "optimizer_step", "scheduler"])
def test_missing_native_update_sequence_cannot_complete_an_epoch(tmp_path, role):
    observer, values = synthetic_observer(tmp_path)
    with pytest.raises(ValueError):
        observer._completed_call({"role": role}, values)


def test_csv_output_compares_actual_values_ids_and_columns(tmp_path):
    submission = source_fixture(tmp_path)
    observer = NeuralWorkflowObserver(submission, context_for(submission, tmp_path), "contract")
    names = observer.profile.names
    predictions = np.asarray([[0.1], [0.4]], dtype=np.float32)
    frame = pd.DataFrame(predictions, columns=["target"])
    frame.insert(0, names["id_column"], [7, 9])
    values = {names["output_frame"]: frame, names["test_prediction"]: predictions,
              names["target_columns"]: ["target"], names["test_population"]: pd.DataFrame({
                  names["id_column"]: [7, 9]})}
    frame.to_csv(observer.original_outputs[0], index=False)
    observer._output(values)
    assert observer.output["rows"] == 2
    path = observer.original_outputs[0]
    path.write_text(path.read_text().replace("7,", "8,"))
    with pytest.raises(ValueError, match="identities/order"):
        observer._output(values)


def test_checkpoint_restore_requires_observed_write_identity_and_native_horizon(tmp_path):
    observer, values = synthetic_observer(tmp_path)
    fold = observer._fold(values)
    values["checkpoint_path"] = observer.original_outputs[1]
    values["checkpoint_path"].write_bytes(b"checkpoint")
    with pytest.raises(ValueError, match="saved checkpoint"):
        observer._completed_call({"role": "checkpoint_load"}, values)
    fold["checkpoints"] = [{"sha256": hashlib.sha256(b"checkpoint").hexdigest()}]
    with pytest.raises(ValueError, match="patience/horizon"):
        observer._completed_call({"role": "checkpoint_load"}, values)


def test_observer_cannot_rebind_to_a_second_model(tmp_path):
    submission = source_fixture(tmp_path)
    observer = NeuralWorkflowObserver(submission, context_for(submission, tmp_path), "contract")
    synthetic = tmp_path / "synthetic"
    synthetic.mkdir()
    _profile, values, _expected = runtime_fixture(synthetic)
    state = SimpleNamespace(model=values["model"], optimizer=values["optimizer"])
    observer.bind(state)
    with pytest.raises(ValueError, match="only be bound once"):
        observer.bind(state)


@pytest.mark.parametrize("mutation", ["model", "optimizer"])
def test_prepared_state_digest_detects_changes_before_native_suffix(tmp_path, mutation):
    from model_preflight.execution.neural_workflow import _state_hash

    _profile, values, _expected = runtime_fixture(tmp_path)
    state = SimpleNamespace(model=values["model"], optimizer=values["optimizer"])
    before = _state_hash(state)
    if mutation == "model":
        next(state.model.parameters()).data.add_(1)
    else:
        state.optimizer.param_groups[0]["lr"] = 0.5
    assert _state_hash(state) != before


def test_source_change_after_registration_cannot_complete_evidence(tmp_path):
    submission = source_fixture(tmp_path)
    observer = NeuralWorkflowObserver(submission, context_for(submission, tmp_path), "contract")
    path = tmp_path / "remaining.py"
    path.write_text(path.read_text() + "\nchanged = True\n")
    assert "native source changed after profile registration" in observer.result()["unresolved"]


def test_complete_synthetic_epoch_records_every_row_and_native_update(tmp_path):
    import torch

    observer, values = synthetic_observer(tmp_path)
    observer._fold(values)
    for features, labels in values["train_loader"]:
        values["optimizer"].zero_grad(set_to_none=True)
        values.update(features=features, labels=labels)
        values["prediction"] = values["model"](features)
        observer._completed_call({"role": "forward"}, values)
        values["loss"] = torch.nn.functional.mse_loss(values["prediction"], labels)
        observer._completed_call({"role": "loss"}, values)
        values["loss"].backward()
        observer._completed_call({"role": "backward"}, values)
        values["optimizer"].step()
        observer._completed_call({"role": "optimizer_step"}, values)
    values["scheduler"].step()
    observer._completed_call({"role": "scheduler"}, values)
    fold = observer.folds[0]
    assert fold["epochs"] == [0] and fold["rows"] == Counter()
    assert fold["events"]["optimizer_step"] == 2
    assert fold["construction"]["complete_workflow"] is False
