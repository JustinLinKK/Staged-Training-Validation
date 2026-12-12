"""Source-only archive fixtures and small synthetic runtime bindings; no archived runs."""

import ast
import hashlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from model_preflight.execution.neural_program_profile import (
    SplitProgramProfile,
    extract_split_program_profile,
)
from model_preflight.execution.pinned_workflow import (
    PinnedProgram,
    _code_sha256,
    capture_native_batch,
)

CONTRACTS = Path("/mnt/d/MLEvolve/preflight_current_1000/contracts/astra_quest_feature_v1")
NODES = ("021e147336ed4d11b755353d4d0f66f2", "3d1cb2ec8aef494696c54df3c76a03f6")


def source_fixture(tmp_path, node=NODES[1]):
    if os.environ.get("MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS") != "1":
        pytest.skip("private archive sources require MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS=1")
    original = CONTRACTS / node
    if not (original / "manifest.yaml").is_file():
        pytest.skip(f"private archived source fixture is unavailable: {original}")
    submission = yaml.safe_load((original / "manifest.yaml").read_text())["submission"]
    missing = [original / item["path"] for item in submission["code_files"]
               if not (original / item["path"]).is_file()]
    if missing:
        pytest.skip(f"private archived source files are unavailable: {missing}")
    for item in submission["code_files"]:
        source = original / item["path"]
        destination = tmp_path / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        item["path"] = str(destination)
    submission["code_root"] = str(tmp_path)
    submission["workflow"] = {"native_program": {
        "kind": "neural_training", "loader": {"path": str(tmp_path / "pipeline.py"),
                                                "symbol": "_stage"},
        "preparation_program": {"path": str(tmp_path / "preparation.py")},
        "program": {"path": str(tmp_path / "remaining.py")},
    }}
    return submission


def edit_source(submission, filename, before, after, *, repin=True):
    path = Path(submission["code_root"]) / filename
    text = path.read_text()
    assert before in text
    path.write_text(text.replace(before, after))
    if repin:
        item = next(item for item in submission["code_files"] if item["path"] == str(path))
        item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("node", NODES)
def test_actual_pinned_source_grammar_without_import_or_execution(tmp_path, node):
    profile = extract_split_program_profile(source_fixture(tmp_path, node))
    assert (profile.seed, profile.folds, profile.epochs, profile.patience) == (2026, 5, 12, 4)
    assert (profile.cpu_batch, profile.target_batch, profile.validation_multiplier) == (32, 64, 2)
    assert profile.features == (("question_features", "answer_features", "metadata")
                                if node == NODES[0] else ("features",))
    assert {site["role"] for site in profile.call_sites} >= {
        "forward", "loss", "backward", "optimizer_step", "scheduler", "output"}
    assert len([site for site in profile.call_sites if site["role"] == "checkpoint_save"]) == 2
    assert "rng_numpy" in profile.checkpoint_keys


def test_renamed_identifiers_and_changed_native_literals_are_derived(tmp_path):
    submission = source_fixture(tmp_path)
    names = {"SEED": "TRIAL_SEED", "FeatureRegressor": "RenamedNetwork",
             "ArrayDataset": "RenamedRows", "fold": "partition_id", "epoch": "round_id"}

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            node.id = names.get(node.id, node.id)
            return node

        def visit_ClassDef(self, node):
            node.name = names.get(node.name, node.name)
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            node.attr = names.get(node.attr, node.attr)
            return self.generic_visit(node)

        def visit_Constant(self, node):
            if type(node.value) is int:
                node.value = {2026: 2031, 12: 9}.get(node.value, node.value)
            return node

        def visit_keyword(self, node):
            if node.arg == "n_splits":
                node.value = ast.Constant(3)
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if any(isinstance(target, ast.Name) and target.id == "patience"
                   for target in node.targets):
                node.value = ast.Constant(2)
            return self.generic_visit(node)

    for item in submission["code_files"]:
        path = Path(item["path"])
        if path.name not in {"candidate.py", "pipeline.py", "preparation.py", "remaining.py"}:
            continue
        tree = ast.fix_missing_locations(Rename().visit(ast.parse(path.read_text())))
        path.write_text(ast.unparse(tree) + "\n")
        item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    submission["settings"]["seed"] = 2031
    profile = extract_split_program_profile(submission)
    assert (profile.seed, profile.folds, profile.epochs, profile.patience) == (2031, 3, 9, 2)
    assert profile.names["model_class"] == "RenamedNetwork"
    assert profile.names["dataset_class"] == "RenamedRows"
    assert profile.names["fold"] == "partition_id"
    assert profile.names["epoch"] == "round_id"


@pytest.mark.parametrize("filename,before,after", [
    ("remaining.py", "optimizer.step()", "optimizer.zero_grad()"),
    ("remaining.py", "bad_epochs >= patience", "bad_epochs >= 1"),
    ("remaining.py", "scheduler.load_state_dict(checkpoint['scheduler'])", "pass"),
    ("remaining.py", "for epoch in range(12):", "for epoch in range(6):"),
    ("remaining.py", "with TrainingDiagnostics", "exec('extra = 1')\nwith TrainingDiagnostics"),
    ("preparation.py", "splitter = GroupKFold(n_splits=5)", "splitter = GroupKFold(n_splits=1)"),
    ("pipeline.py", "_stage('remaining.py', values)", "_stage(context['program'], values)"),
    ("pipeline.py", "import torch", "import torch\ntorch = object()"),
    ("pipeline.py", "values[-1]", "values[0]"),
    ("pipeline.py", "max_norm=1.0", "max_norm=0.5"),
])
def test_changed_or_unsupported_structure_is_rejected(tmp_path, filename, before, after):
    submission = source_fixture(tmp_path)
    edit_source(submission, filename, before, after)
    with pytest.raises(ValueError, match="unsupported split-program binding"):
        extract_split_program_profile(submission)


def test_source_hash_mutation_is_rejected_before_extraction(tmp_path):
    submission = source_fixture(tmp_path)
    edit_source(submission, "remaining.py", "range(12)", "range(9)", repin=False)
    with pytest.raises(ValueError, match="source hash mismatch"):
        extract_split_program_profile(submission)


@pytest.mark.parametrize("mutation", ["seed", "batch", "features", "missing_program"])
def test_contract_must_match_supported_source(tmp_path, mutation):
    submission = source_fixture(tmp_path)
    if mutation == "seed":
        submission["settings"]["seed"] += 1
    elif mutation == "batch":
        submission["settings"]["train_batch_size"] = 128
    elif mutation == "features":
        submission["inputs"]["features"] = {"other": {"shape": ["batch", 451]}}
    else:
        submission["workflow"]["native_program"]["program"]["path"] = str(tmp_path / "missing.py")
    with pytest.raises(ValueError, match="unsupported split-program binding"):
        extract_split_program_profile(submission)


SYNTHETIC = """import torch
class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
    def forward(self, features):
        return self.layer(features)
class TinyRows(torch.utils.data.Dataset):
    def __init__(self, features, targets):
        self.features, self.targets = features, targets
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, index):
        return self.features[index], self.targets[index]
def clip_hook(optimizer, args, kwargs):
    torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]['params'], 1.0)
"""


def runtime_fixture(tmp_path):
    # Only these small synthetic definitions execute; no archive source is imported.
    path = tmp_path / "synthetic.py"
    path.write_text(SYNTHETIC)
    namespace = {}
    exec(compile(SYNTHETIC, str(path), "exec"), namespace)
    model = namespace["TinyModel"]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.02)
    optimizer.register_step_pre_hook(namespace["clip_hook"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
    pin = PinnedProgram(path, hashes[str(path)], "loader", path, hashes[str(path)])
    names = {name: name for name in ("model", "optimizer", "scheduler", "train_loader",
                                    "valid_loader", "test_loader", "fold", "train_indices",
                                    "valid_indices", "population")}
    codes = {
        "model": {name: _code_sha256(getattr(namespace["TinyModel"], name).__code__)
                  for name in ("__init__", "forward")},
        "dataset": {name: _code_sha256(getattr(namespace["TinyRows"], name).__code__)
                    for name in ("__init__", "__len__", "__getitem__")},
        "optimizer_hook": {"code": _code_sha256(namespace["clip_hook"].__code__)},
    }
    profile = SplitProgramProfile(hashes, pin, pin, names, ("features",), ("features", "targets"),
                                  23, 2, 3, 1, 2, 4, 2, 0, 0.01, 0.02, 1.0, {}, "", "", (), codes)
    values = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "fold": 0,
              "train_indices": np.arange(4), "valid_indices": np.arange(4, 8),
              "population": range(8)}
    expected = {}
    for offset, role, shuffle in ((0, "train_loader", True), (8, "valid_loader", False),
                                  (16, "test_loader", False)):
        features = torch.arange(offset, offset + 8, dtype=torch.float32).reshape(4, 2)
        targets = torch.arange(4, dtype=torch.float32).reshape(4, 1)
        dataset = namespace["TinyRows"](features, targets)
        values[role] = DataLoader(dataset, batch_size=2 if shuffle else 4, shuffle=shuffle)
        if role != "test_loader":
            identity = tuple(range(4)) if shuffle else tuple(range(4, 8))
            binding_role = "fit" if shuffle else "heldout"
            expected[binding_role] = capture_native_batch(
                binding_role, {"features": {"features": features.numpy()},
                               "target": targets.numpy()}, model, identity)
    return profile, values, expected


def verify_runtime(profile, values, expected):
    return profile.verify_runtime(values, values["model"], values["optimizer"], values["scheduler"],
                                  expected_batches=expected)


def test_full_synthetic_runtime_binding_preserves_unresolved_scope(tmp_path):
    profile, values, expected = runtime_fixture(tmp_path)
    result = verify_runtime(profile, values, expected)
    assert result["complete_workflow"] is False
    assert result["static_resolutions"] == []
    assert result["data_bindings"]["fit"]["rows"] == 4
    assert result["data_bindings"]["heldout"]["rows"] == 4
    assert result["unresolved"]


@pytest.mark.parametrize("mutation", ["shortened", "reordered", "target", "indices", "batch",
                                      "model_code", "optimizer", "scheduler", "hook", "source"])
def test_runtime_binding_mismatches_remain_rejected(tmp_path, mutation):
    profile, values, expected = runtime_fixture(tmp_path)
    loader = values["train_loader"]
    if mutation == "shortened":
        loader.dataset.features = loader.dataset.features[:2]
        loader.dataset.targets = loader.dataset.targets[:2]
    elif mutation == "reordered":
        loader.dataset.features = loader.dataset.features.flip(0)
    elif mutation == "target":
        loader.dataset.targets[0, 0] += 1
    elif mutation == "indices":
        values["train_indices"] = values["train_indices"][::-1]
    elif mutation == "batch":
        values["train_loader"] = DataLoader(loader.dataset, batch_size=1, shuffle=True)
    elif mutation == "model_code":
        type(values["model"]).forward = lambda self, features: features
    elif mutation == "optimizer":
        values["optimizer"].param_groups[0]["params"] = [torch.nn.Parameter(torch.ones(1))]
    elif mutation == "scheduler":
        values["scheduler"].T_max += 1
    elif mutation == "hook":
        values["optimizer"]._optimizer_step_pre_hooks.clear()
    else:
        Path(next(iter(profile.source_hashes))).write_text("changed = True\n")
    with pytest.raises(ValueError):
        verify_runtime(profile, values, expected)


@pytest.mark.parametrize("mutation", [None, "code", "filename", "additional_target"])
def test_actual_loader_frame_requires_exact_recursive_program_identity(tmp_path, mutation):
    profile, _values, _expected = runtime_fixture(tmp_path)
    loader = tmp_path / "loader.py"
    loader.write_text("from pathlib import Path\n"
                      "def _stage(name, values):\n"
                      "    path = Path(__file__).with_name(name)\n"
                      "    exec(compile(path.read_text(), str(path), 'exec'), values)\n")
    program = tmp_path / "program.py"
    program.write_text("value = 1\n")
    pin = PinnedProgram(loader, hashlib.sha256(loader.read_bytes()).hexdigest(), "_stage",
                         program, hashlib.sha256(program.read_bytes()).hexdigest())
    profile = replace(profile, preparation=pin, program=pin)
    namespace = {"__file__": str(loader)}
    exec(compile(loader.read_bytes(), str(loader), "exec"), namespace)
    if mutation == "code":
        namespace["compile"] = lambda text, filename, mode: compile("value = 2", filename, mode)
    elif mutation == "filename":
        namespace["compile"] = lambda text, filename, mode: compile(text, "spoof.py", mode)
    elif mutation == "additional_target":
        program = tmp_path / "extra.py"
        program.write_text("value = 1\n")
    proofs, errors = [], []

    def trace(frame, event, arg):
        if (event == "call" and frame.f_code.co_name == "<module>" and frame.f_back is not None
                and frame.f_back.f_code.co_name == "_stage"):
            try:
                proofs.append(profile.verify_execution(frame))
            except ValueError as exc:
                errors.append(str(exc))
        return trace

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        namespace["_stage"](program.name, {})
    finally:
        sys.settrace(previous)
    assert bool(errors) == (mutation is not None)
    assert len(proofs) == int(mutation is None)
