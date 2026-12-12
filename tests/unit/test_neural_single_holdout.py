"""One source-bound group holdout; archived programs are parsed, never executed."""

import ast
import hashlib
import importlib.metadata
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_neural_pilot_composition import observations
from test_neural_program_profile import edit_source, runtime_fixture, source_fixture, verify_runtime
from test_neural_workflow import context_for, synthetic_observer

from model_preflight.execution.neural_batch_shapes import bind_batch_shapes, prove_batch_grammar
from model_preflight.execution.neural_original_workflow import prove_original_split
from model_preflight.execution.neural_program_profile import (
    _mean_mse_codes,
    extract_split_program_profile,
)
from model_preflight.execution.neural_workflow import NeuralWorkflowObserver

NODE = "96d0a27b7500468b9413628beeb556ce"


def mean_mse_profile(profile):
    names = {key: value for key, value in profile.names.items() if key != "fold"}
    names["criterion"] = "criterion"
    codes = {**profile.class_codes, "mean_mse": _mean_mse_codes({"dependencies": [
        {"name": "torch", "version": importlib.metadata.version("torch")}]})}
    return replace(profile, names=names, class_codes=codes, single_holdout=True, folds=1)


def test_exact_original_single_holdout_has_full_source_and_mse_shape_proof(tmp_path):
    submission = source_fixture(tmp_path, NODE)
    profile = extract_split_program_profile(submission)
    original = prove_original_split(submission, profile)
    grammar = prove_batch_grammar(submission, profile)
    assert profile.single_holdout and profile.folds == 1 and "fold" not in profile.names
    assert (profile.seed, profile.epochs, profile.patience) == (2026, 12, 4)
    assert (profile.cpu_batch, profile.target_batch, profile.validation_multiplier) == (32, 64, 2)
    assert original["status"] == grammar["status"] == "PASS"
    assert grammar["targets"] == 30 and grammar["hidden_widths"] == [512, 256]
    assert original["complete_workflow"] is False
    tree = ast.parse(Path(original["original_source"]).read_bytes())
    main = tree.body[-1]
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "build_dense_features"]
    assert [ast.unparse(node) for node in calls] == [
        "build_dense_features(train_part, valid_part)", "build_dense_features(train_part, test)"]
    sites = profile.call_sites
    final = [site for site in sites if site["role"] == "final_metric"]
    assert len(final) == 1
    assert final[0]["line"] > max(site["line"] for site in sites
                                  if site["role"].startswith("restore_"))
    assert len([site for site in sites if site["role"] == "validation_predict"]) == 2
    assert len(profile.output_paths(context_for(submission, tmp_path))) == 2


@pytest.mark.parametrize("filename,before,after", [
    ("preparation.py", "n_splits=1", "n_splits=2"),
    ("preparation.py", "test_size=0.18", "test_size=0.20"),
    ("preparation.py", "random_state=SEED", "random_state=SEED + 1"),
    ("preparation.py", "criterion = nn.MSELoss()", "criterion = nn.MSELoss(reduction='none')"),
    ("preparation.py", "criterion = nn.MSELoss()",
     "nn.MSELoss = effectful\ncriterion = nn.MSELoss()"),
    ("preparation.py", "criterion = nn.MSELoss()", "criterion = effectful()"),
    ("remaining.py", "scheduler.load_state_dict(checkpoint['scheduler'])", "pass"),
    ("remaining.py", "weights_only=False", "weights_only=True"),
    ("remaining.py", "mean_spearman(y_valid, final_valid_predictions)",
     "mean_spearman(y_train, final_valid_predictions)"),
    ("remaining.py", "final_valid_predictions = predict(model, valid_loader, device)",
     "final_valid_predictions = predict(model, train_loader, device)"),
    ("remaining.py", "index=False", "index=True"),
])
def test_changed_holdout_or_incomplete_native_suffix_is_rejected(tmp_path, filename, before, after):
    submission = source_fixture(tmp_path, NODE)
    edit_source(submission, filename, before, after)
    with pytest.raises(ValueError):
        profile = extract_split_program_profile(submission)
        prove_original_split(submission, profile)
        prove_batch_grammar(submission, profile)


def test_checkpoint_default_of_other_source_is_not_normalized(tmp_path):
    submission = source_fixture(tmp_path, "9c9cddaade74454badf08a9f6bc71fc3")
    with pytest.raises(ValueError):
        extract_split_program_profile(submission)


def test_original_outer_loop_cannot_be_relabelled_as_one_holdout(tmp_path):
    submission = source_fixture(tmp_path, NODE)
    edit_source(submission, "candidate.py", "    final_valid_predictions =",
                "    for hidden_fold in range(2):\n        pass\n    final_valid_predictions =")
    with pytest.raises(ValueError, match="original outer"):
        extract_split_program_profile(submission)


def test_removed_second_feature_build_is_not_source_equivalent(tmp_path):
    submission = source_fixture(tmp_path, NODE)
    edit_source(submission, "preparation.py",
                "_, x_test = build_dense_features(train_part, test)", "x_test = x_valid")
    profile = extract_split_program_profile(submission)
    with pytest.raises(ValueError, match="complete original/split AST differs"):
        prove_original_split(submission, profile)


def test_full_selected_population_binding_needs_no_fictitious_fold_variable(tmp_path):
    profile, values, expected = runtime_fixture(tmp_path)
    profile = mean_mse_profile(profile)
    values.pop("fold")
    values["criterion"] = torch.nn.MSELoss()
    proof = verify_runtime(profile, values, expected)
    assert proof["fold"] == 0
    assert proof["data_bindings"]["fit"]["rows"] == 4
    assert proof["data_bindings"]["heldout"]["rows"] == 4
    assert proof["complete_workflow"] is False


@pytest.mark.parametrize("mutation", ["shortened", "reordered", "target", "indices",
                                      "criterion", "constructor", "defaults", "forward"])
def test_changed_full_data_or_mse_binding_is_rejected(tmp_path, monkeypatch, mutation):
    profile, values, expected = runtime_fixture(tmp_path)
    profile = mean_mse_profile(profile)
    values.pop("fold")
    values["criterion"] = torch.nn.MSELoss()
    valid = values["valid_loader"].dataset
    if mutation == "shortened":
        valid.features = valid.features[:2]
        valid.targets = valid.targets[:2]
    elif mutation == "reordered":
        valid.features = valid.features.flip(0)
    elif mutation == "target":
        valid.targets.add_(1)
    elif mutation == "indices":
        values["valid_indices"] = values["valid_indices"][::-1]
    elif mutation == "criterion":
        values["criterion"].reduction = "sum"
    elif mutation == "constructor":
        monkeypatch.setattr(torch.nn.MSELoss, "__init__", lambda self: None)
    elif mutation == "defaults":
        monkeypatch.setattr(torch.nn.MSELoss.__init__, "__defaults__", (None, None, "sum"))
    else:
        monkeypatch.setattr(torch.nn.MSELoss, "forward", lambda self, value, target: value.sum())
    with pytest.raises(ValueError):
        verify_runtime(profile, values, expected)


def test_native_single_holdout_coverage_requires_selected_rows_not_entire_population(tmp_path):
    submission = source_fixture(tmp_path, NODE)
    observer = NeuralWorkflowObserver(submission, context_for(submission, tmp_path), "contract")
    small = tmp_path / "synthetic"
    small.mkdir()
    synthetic, values = synthetic_observer(small)
    observer.profile = mean_mse_profile(synthetic.profile)
    observer.prepared_batches = synthetic.prepared_batches
    values.pop("fold")
    values["criterion"] = torch.nn.MSELoss()
    fold = observer._fold(values)
    assert fold["validation_indices"] == [4, 5, 6, 7] and fold["population_rows"] == 8
    result = observer.result()
    assert not any("full selected rows" in value for value in result["unresolved"])
    assert result["native_execution_status"] == "INCONCLUSIVE"
    fold["validation_indices"].pop()
    assert any("full selected rows" in value for value in observer.result()["unresolved"])


@pytest.mark.parametrize("mutation", ["missing", "truncated"])
def test_missing_or_truncated_checkpoint_cannot_complete_native_restore(tmp_path, mutation):
    observer, values = synthetic_observer(tmp_path)
    observer.profile = mean_mse_profile(observer.profile)
    values.pop("fold")
    values["criterion"] = torch.nn.MSELoss()
    fold = observer._fold(values)
    path = tmp_path / "checkpoint.pt"
    values["checkpoint_path"] = str(path)
    if mutation == "missing":
        with pytest.raises(ValueError, match="checkpoint did not appear"):
            observer._completed_call({"role": "checkpoint_save"}, values)
    else:
        full = b"synthetic completed checkpoint"
        path.write_bytes(full[:4])
        fold["checkpoints"] = [{"path": str(path), "sha256": hashlib.sha256(full).hexdigest()}]
        with pytest.raises(ValueError, match="bound to the saved checkpoint"):
            observer._completed_call({"role": "checkpoint_load"}, values)


def test_single_holdout_target_and_validation_tails_are_not_dropped():
    profile, grammar, native, target = observations()
    profile.folds = 1
    native["folds"] = native["folds"][:1]
    fold = native["folds"][0]
    fold["construction"]["dataset_rows"] = {
        "train_loader": 4513, "valid_loader": 958, "test_loader": 608}
    for layout in fold["native_dataset_layouts"]:
        layout["shape"][0] = 4513
    fold["native_batch_layouts"].append([
        {"shape": [1, 7], "dtype": "<f4", "c_contiguous": True},
        {"shape": [1, 30], "dtype": "<f4", "c_contiguous": True}])
    proof = bind_batch_shapes(profile, grammar, native, target)
    assert proof["folds"][0]["target_batch_sizes_including_tail"] == {
        "train_loader": [33, 64], "valid_loader": [62, 128], "test_loader": [96, 128]}
    assert proof["numerical_training_equivalence_claimed"] is False


def test_contract_clone_preserves_every_original_code_byte_and_training_setting():
    import copy
    import json

    import yaml

    if os.environ.get('MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS') != '1':
        pytest.skip('private archive amendment requires MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS=1')
    base = Path('/home/justin/MLEvolve/records/2026-12-08_preflight_1000')
    amendment_path = base / 'revision61_neural_holdout_contract_amendment_v1.json'
    if not amendment_path.is_file():
        pytest.skip(f'private archived amendment is unavailable: {amendment_path}')
    amendment = json.loads(amendment_path.read_text())
    old_path, new_path = (Path(amendment[key]) for key in ('original_manifest', 'new_manifest'))
    if not old_path.is_file() or not new_path.is_file():
        pytest.skip(f'private archived amended contracts are unavailable: {old_path}, {new_path}')
    old, new = (yaml.safe_load(path.read_text()) for path in (old_path, new_path))
    for item in old['submission']['code_files']:
        assert (old_path.parent / item['path']).read_bytes() == (
            new_path.parent / item['path']).read_bytes()
    restored = copy.deepcopy(new)
    restored['candidate']['root'] = old['candidate']['root']
    restored['submission']['paths'] = old['submission']['paths']
    assert restored['submission']['settings'].pop('cpu_execute_full_workflow') is True
    assert restored['submission'].pop('workflow')['native_program']['kind'] == 'neural_training'
    assert restored['execution']['maximum_output_bytes'] == 16 * 1024**2
    restored['execution']['maximum_output_bytes'] = 1_000_000
    assert restored == old
    assert amendment['runtime_status'] == 'NOT_RUN' and amendment['checker_outcome'] is None
    budget = amendment['output_budget']
    assert budget['declared_model_tensor_bytes'] == 4 * 371998 > 1_000_000
    assert budget['upper_model_and_two_adam_moments_bytes'] == 12 * 372510
    assert budget['remaining_headroom_bytes'] > 12_000_000
