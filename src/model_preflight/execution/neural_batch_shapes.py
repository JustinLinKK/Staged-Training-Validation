"""A narrow batch-axis proof for the reviewed split-program MLP grammars.

This reads source and completed observations only. It is not a numerical-quality
proof, a GPU execution, or a substitute for the native workflow/target witnesses.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

from model_preflight.execution.neural_original_workflow import prove_original_split
from model_preflight.execution.neural_program_profile import (
    SplitProgramProfile,
    _functions,
    _one,
    _require,
    _same,
    _stable_symbols,
    _value,
)


def _imports(tree: ast.Module, *, mean_mse: bool = False) -> None:
    expected = {"torch": "torch", "nn": "torch.nn", "F": "torch.nn.functional",
                "np": "numpy", "spearmanr": "scipy.stats.spearmanr"}
    if mean_mse:
        del expected["F"]
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if name in expected:
                    origin = ((node.module or "") + "." + alias.name
                              if isinstance(node, ast.ImportFrom) else alias.name)
                    _require(name not in found and origin == expected[name],
                             "batch proof has an ambiguous library import")
                    found[name] = origin
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _require(node.id not in expected, "batch proof library was rebound")
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            base: ast.AST = node
            while isinstance(base, ast.Attribute):
                base = base.value
            _require(not isinstance(base, ast.Name) or base.id not in expected,
                     "batch proof library object was changed")
        if isinstance(node, ast.arg):
            _require(node.arg not in expected, "batch proof library argument was shadowed")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _require(node.name not in expected, "batch proof library definition was shadowed")
    _require(found == expected, "batch proof lacks direct standard-library bindings")


def prove_batch_grammar(submission: dict[str, Any],
                        profile: SplitProgramProfile) -> dict[str, Any]:
    """Recognize shape rules; do not accept caller-supplied algorithm attestations."""
    original = prove_original_split(submission, profile)
    three_feature = profile.features == ("question_features", "answer_features", "metadata")
    _require(three_feature or profile.features == ("features",),
             "batch proof requires a reviewed feature binding")
    tree = ast.parse(Path(original["original_source"]).read_bytes())
    _imports(tree, mean_mse=profile.single_holdout)
    functions = _functions(tree)
    model = _one([node for node in tree.body if isinstance(node, ast.ClassDef)
                  and node.name == profile.names["model_class"]], "native MLP class")
    methods = _functions(ast.Module(body=model.body, type_ignores=[]))
    _require(not model.decorator_list and not model.keywords
             and len(model.bases) == 1 and ast.unparse(model.bases[0]) == "nn.Module"
             and len(model.body) == 2 and set(methods) == {"__init__", "forward"},
             "batch proof requires an ordinary two-method MLP")
    init = methods["__init__"]
    _require(len(init.args.defaults) == 1 and isinstance(init.args.defaults[0], ast.Name),
             "MLP target dimension must refer to a literal module constant")
    assert isinstance(init.args.defaults[0], ast.Name)
    target_name = init.args.defaults[0].id
    targets = ast.literal_eval(_value(tree.body, target_name))
    _require(type(targets) is int and targets > 0, "MLP target dimension is not positive")
    if three_feature:
        _stable_symbols(tree, {"min"})
        _require(targets == 30, "three-feature proof requires the native 21/9 target heads")
        _three_feature_model(init, methods["forward"], model.name, target_name)
    else:
        _require(len(init.body) == 2 and isinstance(init.body[1], ast.Assign),
                 "MLP construction contains additional effects")
        assert isinstance(init.body[1], ast.Assign)
        network = init.body[1].value
        _require(isinstance(network, ast.Call) and ast.unparse(network.func) == "nn.Sequential"
                 and not network.keywords and len(network.args) == 9,
                 "batch proof supports the declared sequential feature MLP")
        assert isinstance(network, ast.Call)
        first, last = network.args[0], network.args[4]
        _require(isinstance(first, ast.Call) and len(first.args) == 1
                 and isinstance(last, ast.Call) and len(last.args) == 2,
                 "MLP hidden dimensions are not explicit")
        assert isinstance(first, ast.Call) and isinstance(last, ast.Call)
        width1, width2 = ast.literal_eval(first.args[0]), ast.literal_eval(last.args[1])
        _require(all(type(value) is int and value > 0 for value in (width1, width2)),
                 "MLP hidden dimensions are not positive")
        dropouts = []
        for node in (network.args[3], network.args[7]):
            _require(isinstance(node, ast.Call) and len(node.args) == 1,
                     "MLP dropout probability is not explicit")
            assert isinstance(node, ast.Call)
            value = ast.literal_eval(node.args[0])
            _require(type(value) in {int, float} and math.isfinite(value) and 0 <= value < 1,
                     "MLP dropout probability is unsupported")
            dropouts.append(value)
        _same(init, f"""def __init__(self, n_targets={target_name}):
    super().__init__()
    self.network = nn.Sequential(
        nn.LazyLinear({width1}), nn.LayerNorm({width1}), nn.GELU(),
        nn.Dropout({dropouts[0]!r}), nn.Linear({width1}, {width2}),
        nn.LayerNorm({width2}), nn.GELU(), nn.Dropout({dropouts[1]!r}),
        nn.Linear({width2}, n_targets))
""")
        _same(methods["forward"], f"""def forward(self, features=None, **kwargs):
    tensors = []
    if features is not None:
        tensors.append(features.float().reshape(features.shape[0], -1))
    for value in kwargs.values():
        if torch.is_tensor(value):
            tensors.append(value.float().reshape(value.shape[0], -1))
    if not tensors:
        raise ValueError("{model.name} requires at least one tensor input")
    x = torch.cat(tensors, dim=1)
    return torch.sigmoid(self.network(x))
""")
    prep = ast.parse(profile.preparation.program_path.read_bytes())
    criterion = _value(prep.body, profile.names["criterion"])
    if profile.single_holdout:
        _require(not three_feature, "single holdout requires the reviewed feature MLP")
        _same(ast.Expr(criterion), "nn.MSELoss()")
    else:
        _require(isinstance(criterion, ast.Name), "criterion must be a direct native helper")
        assert isinstance(criterion, ast.Name)
        _same(functions[criterion.id], f"""def {criterion.id}(predictions, labels):
    mse_loss = F.mse_loss(predictions, labels)
    prediction_differences = predictions.unsqueeze(1) - predictions.unsqueeze(0)
    label_differences = labels.unsqueeze(1) - labels.unsqueeze(0)
    pair_signs = label_differences.sign()
    valid_pairs = pair_signs.ne(0)
    if valid_pairs.any():
        ranking_loss = F.softplus(-prediction_differences * pair_signs)[valid_pairs].mean()
        return mse_loss + 0.1 * ranking_loss
    return mse_loss
""")
    _same(functions[profile.names["metric"]], f"""def {profile.names['metric']}(y_true, y_pred):
    correlations = []
    for column in range(y_true.shape[1]):
        value = spearmanr(y_true[:, column], y_pred[:, column]).statistic
        if np.isfinite(value):
            correlations.append(value)
    return float(np.mean(correlations)) if correlations else 0.0
""")
    predict_name = profile.names["predict"]
    if three_feature:
        _same(functions[predict_name], f"""def {predict_name}(model, loader, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for question_features, answer_features, metadata, _ in loader:
            outputs.append(model(question_features=question_features.to(device),
                                 answer_features=answer_features.to(device),
                                 metadata=metadata.to(device)).cpu().numpy())
    return np.vstack(outputs)
""")
        return {"status": "PASS", "targets": targets, "feature_names": list(profile.features),
                "source_hashes": profile.source_hashes,
                "scope": "three-feature tower batch-axis and guarded scalar-loss shape rules",
                "rules": ["positive B,Fq,Fa,Fm; exact three named tensors and no extra inputs",
                          "question/answer towers B,128; metadata tower B,64",
                          "feature-axis concatenations B,192 -> heads B,21 and B,9 -> B,30",
                          "B,T pairs broadcast to B,B,T; empty valid pairs return scalar MSE",
                          "heldout metric uses the complete nonempty population",
                          "native vstack concatenates nonempty B,30 batches along rows"],
                "limits": ["Optional/missing/extra model inputs are not covered",
                           "No numerical training equivalence, GPU kernel or capacity proof",
                           "Requires observed full native folds and fresh target-size evidence"]}
    _same(functions[predict_name], f"""def {predict_name}(model, loader, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for features, _ in loader:
            outputs.append(model(features=features.to(device)).cpu().numpy())
    return np.vstack(outputs)
""")
    return {"status": "PASS", "targets": targets, "hidden_widths": [width1, width2],
            "source_hashes": profile.source_hashes,
            "scope": "single-feature MLP batch-axis and guarded scalar-loss shape rules",
            "rules": ["positive B,F -> LazyLinear B,H1 -> LayerNorm/GELU/Dropout B,H1",
                      "Linear/LayerNorm/GELU/Dropout -> B,H2 -> Linear/sigmoid B,T",
                      ("default mean MSE of equal positive B,T tensors returns a scalar"
                       if profile.single_holdout else
                       "B,T pairs broadcast to B,B,T; empty valid-pair set returns scalar MSE"),
                      "heldout metric uses the complete nonempty population, not each tail",
                      "native prediction concatenates nonempty B,T batches along the row axis"],
            "limits": ["No proof of model quality, numerical equality across batch sizes, "
                       "GPU kernels or GPU capacity", "Requires observed native full folds "
                       "and fresh target-size update/validation evidence"]}


def _three_feature_model(init: ast.FunctionDef, forward: ast.FunctionDef,
                         model_name: str, target_name: str) -> None:
    _same(init, f"""def __init__(self, n_targets={target_name}):
    super().__init__()
    self.n_question_targets = min(21, n_targets)
    self.n_answer_targets = n_targets - self.n_question_targets
    self.question_tower = nn.Sequential(
        nn.LazyLinear(256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.18),
        nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU())
    self.answer_tower = nn.Sequential(
        nn.LazyLinear(256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.18),
        nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU())
    self.metadata_tower = nn.Sequential(
        nn.LazyLinear(64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.12))
    self.question_head = nn.Sequential(
        nn.Linear(192, 128), nn.GELU(), nn.Dropout(0.12),
        nn.Linear(128, self.n_question_targets))
    self.answer_head = nn.Sequential(
        nn.Linear(192, 128), nn.GELU(), nn.Dropout(0.12),
        nn.Linear(128, self.n_answer_targets))
""")
    _same(forward, f"""def forward(self, question_features=None, answer_features=None,
                                metadata=None, features=None, **kwargs):
    supplied_tensors = [value for value in (question_features, answer_features, metadata,
                                          features, *kwargs.values()) if torch.is_tensor(value)]
    if not supplied_tensors:
        raise ValueError("{model_name} requires at least one tensor input")
    reference = supplied_tensors[0]
    flatten = lambda value: value.float().reshape(value.shape[0], -1)
    question_input = (flatten(question_features) if question_features is not None
                      else reference.new_zeros((reference.shape[0], 1)))
    answer_input = (flatten(answer_features) if answer_features is not None
                    else reference.new_zeros((reference.shape[0], 1)))
    metadata_inputs = [flatten(value) for value in (metadata, features, *kwargs.values())
                       if torch.is_tensor(value)]
    metadata_input = (torch.cat(metadata_inputs, dim=1) if metadata_inputs
                      else reference.new_zeros((reference.shape[0], 1)))
    shared_metadata = self.metadata_tower(metadata_input)
    question_output = self.question_head(
        torch.cat([self.question_tower(question_input), shared_metadata], dim=1))
    answer_output = self.answer_head(
        torch.cat([self.answer_tower(answer_input), shared_metadata], dim=1))
    return torch.sigmoid(torch.cat([question_output, answer_output], dim=1))
""")


def bind_batch_shapes(profile: SplitProgramProfile, grammar: dict[str, Any],
                      native: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Combine symbolic batch independence with actual native widths and fresh updates."""
    if "feature_names" in grammar:
        return _bind_three_feature_shapes(profile, grammar, native, target)
    _require(grammar.get("status") == "PASS" and target.get("status") == "PASS"
             and native.get("native_execution_status") == "PASS", "batch evidence is incomplete")
    targets = grammar["targets"]
    _require(grammar.get("source_hashes") == profile.source_hashes
             and target.get("source_hashes") == profile.source_hashes
             and target.get("train_batch_size") == profile.target_batch
             and target.get("validation_batch_size")
             == profile.target_batch * profile.validation_multiplier,
             "target witness differs from source or target counts")
    signature = target["model_signature"]
    _require(signature["model_code"] == profile.class_codes["model"],
             "target witness model code changed")
    witnesses = target["batch_bindings"]
    width = None
    for role, count in (("training", profile.target_batch),
                        ("validation", profile.target_batch * profile.validation_multiplier)):
        receipt = witnesses[role]
        shape = receipt["feature_shapes"]["features"]
        _require(receipt["full_content_order_targets_match"] is True
                 and receipt["model_identity_matches"] is True and receipt["rows"] == count
                 and set(receipt["feature_shapes"]) == {"features"}
                 and len(shape) == 2 and shape[0] == count and type(shape[1]) is int
                 and shape[1] > 0 and receipt["target_shape"] == [count, targets]
                 and receipt["dtypes"] == {"features": "float32"}
                 and receipt["strides"] == {"features": [4 * shape[1], 4]},
                 "target witness lacks full float32 row-major feature/target binding")
        _require(width is None or width == shape[1], "target train/heldout widths differ")
        width = shape[1]
    folds = native["folds"]
    _require([fold["fold"] for fold in folds] == list(range(profile.folds)),
             "native fold inventory is incomplete")
    covered = []
    for fold in folds:
        layouts = fold["native_dataset_layouts"]
        _require(len(layouts) == 2, "native MLP has additional feature tensors")
        features, labels = layouts
        rows, feature_width = features["shape"]
        _require(type(feature_width) is int and feature_width > 0
                 and labels["shape"] == [rows, targets]
                 and all(item["dtype"] in {"<f4", "=f4", "float32"} for item in layouts),
                 "native fold width/dtype is not covered by the batch grammar")
        counts = fold["construction"]["dataset_rows"]
        _require(set(counts) == {"train_loader", "valid_loader", "test_loader"}
                 and rows == counts["train_loader"]
                 and all(type(value) is int and value > 0 for value in counts.values()),
                 "native fold has an empty or inconsistent population")
        for batch in fold["native_batch_layouts"]:
            _require(len(batch) == 2 and len(batch[0]["shape"]) == 2
                     and type(batch[0]["shape"][0]) is int and batch[0]["shape"][0] > 0
                     and batch[0]["shape"][1:] == [feature_width]
                     and batch[1]["shape"] == [batch[0]["shape"][0], targets]
                     and all(item["c_contiguous"] and item["dtype"] in {"<f4", "=f4"}
                             for item in batch), "native collated layout is unsupported")
        _require(bool(fold["native_batch_layouts"]), "native batch layouts were not observed")
        sizes = {}
        for role, count in counts.items():
            batch = profile.target_batch * (1 if role == "train_loader"
                                             else profile.validation_multiplier)
            sizes[role] = sorted({min(count, batch), count % batch} - {0})
        covered.append({"fold": fold["fold"], "feature_width": feature_width,
                        "target_width": targets, "native_rows": counts,
                        "target_batch_sizes_including_tail": sizes})
    return {"status": "PASS", "scope": "all observed native fold widths and positive target "
            "tail shapes, by exact batch-axis source rules plus fresh target-size execution",
            "folds": covered, "executed_target_feature_width": width, "grammar": grammar,
            "numerical_training_equivalence_claimed": False, "gpu_execution": "NOT_RUN"}


def _bind_three_feature_shapes(profile: SplitProgramProfile, grammar: dict[str, Any],
                               native: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    names = ("question_features", "answer_features", "metadata")
    _require(profile.features == names and grammar.get("feature_names") == list(names)
             and grammar.get("targets") == 30, "three-feature grammar binding changed")
    _require(grammar.get("status") == "PASS" and target.get("status") == "PASS"
             and native.get("native_execution_status") == "PASS", "batch evidence is incomplete")
    _require(grammar.get("source_hashes") == profile.source_hashes
             and target.get("source_hashes") == profile.source_hashes
             and target.get("train_batch_size") == profile.target_batch
             and target.get("validation_batch_size")
             == profile.target_batch * profile.validation_multiplier,
             "target witness differs from source or target counts")
    _require(target["model_signature"]["model_code"] == profile.class_codes["model"],
             "target witness model code changed")
    widths: dict[str, int] = {}
    for role, count in (("training", profile.target_batch),
                        ("validation", profile.target_batch * profile.validation_multiplier)):
        receipt = target["batch_bindings"][role]
        _require(receipt["full_content_order_targets_match"] is True
                 and receipt["model_identity_matches"] is True and receipt["rows"] == count
                 and set(receipt["feature_shapes"]) == set(names)
                 and receipt["target_shape"] == [count, 30]
                 and receipt["dtypes"] == dict.fromkeys(names, "float32")
                 and set(receipt["strides"]) == set(names),
                 "target witness lacks exact three-feature content/order binding")
        observed = {}
        for name in names:
            shape = receipt["feature_shapes"][name]
            _require(len(shape) == 2 and shape[0] == count and type(shape[1]) is int
                     and shape[1] > 0 and receipt["strides"][name] == [4 * shape[1], 4],
                     "target feature width/layout differs from the batch grammar")
            observed[name] = shape[1]
        _require(not widths or widths == observed, "target train/heldout widths differ")
        widths = observed
    folds = native["folds"]
    _require([fold["fold"] for fold in folds] == list(range(profile.folds)),
             "native fold inventory is incomplete")
    covered = []
    for fold in folds:
        layouts = fold["native_dataset_layouts"]
        _require(len(layouts) == 4, "native three-feature layout inventory changed")
        counts = fold["construction"]["dataset_rows"]
        _require(set(counts) == {"train_loader", "valid_loader", "test_loader"}
                 and all(type(value) is int and value > 0 for value in counts.values()),
                 "native fold has an empty or inconsistent population")
        rows = counts["train_loader"]
        _require(layouts[-1]["shape"] == [rows, 30]
                 and all(item["dtype"] in {"<f4", "=f4", "float32"} for item in layouts),
                 "native fold target/dtype differs from the batch grammar")
        feature_widths = {}
        for name, layout in zip(names, layouts[:-1], strict=True):
            shape = layout["shape"]
            _require(len(shape) == 2 and shape[0] == rows and type(shape[1]) is int
                     and shape[1] > 0, "native feature population/width changed")
            feature_widths[name] = shape[1]
        _require(fold["fold"] != 0 or widths == feature_widths,
                 "target witness differs from the native first-fold widths")
        batches = fold["native_batch_layouts"]
        _require(bool(batches), "native batch layouts were not observed")
        for batch in batches:
            _require(len(batch) == 4 and len(batch[0]["shape"]) == 2,
                     "native collated feature inventory changed")
            batch_rows = batch[0]["shape"][0]
            _require(type(batch_rows) is int and batch_rows > 0
                     and batch[-1]["shape"] == [batch_rows, 30]
                     and all(item["c_contiguous"] and item["dtype"] in {"<f4", "=f4"}
                             for item in batch), "native collated layout is unsupported")
            for name, layout in zip(names, batch[:-1], strict=True):
                _require(layout["shape"] == [batch_rows, feature_widths[name]],
                         "native collated feature width/order changed")
        sizes = {}
        for role, count in counts.items():
            batch_size = profile.target_batch * (1 if role == "train_loader"
                                                else profile.validation_multiplier)
            sizes[role] = sorted({min(count, batch_size), count % batch_size} - {0})
        covered.append({"fold": fold["fold"], "feature_widths": feature_widths,
                        "target_width": 30, "native_rows": counts,
                        "target_batch_sizes_including_tail": sizes})
    return {"status": "PASS", "scope": "all observed native three-feature fold widths and "
            "positive target tails, by exact source rules plus fresh target-size execution",
            "folds": covered, "executed_target_feature_widths": widths, "grammar": grammar,
            "numerical_training_equivalence_claimed": False, "gpu_execution": "NOT_RUN"}
