"""Extract a bounded split-program loop profile; never certify or execute a workflow.

All source identities come from the resolved contract. The accepted grammar is a
tuple dataset, GroupKFold, AdamW, cosine schedule and finite-score early stopping.
Preprocessing, model semantics, blends, metrics and output values remain separate
obligations even when extraction succeeds. This module is not wired into admission.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

from model_preflight.execution.pinned_workflow import (
    NativeBatchBinding,
    PinnedProgram,
    _code_sha256,
    _compiled,
    capture_native_batch,
    verify_native_batch,
    verify_pinned_execution,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("unsupported split-program binding: " + message)


def _name(node: ast.AST | None) -> str:
    _require(isinstance(node, ast.Name), "expected a direct identifier")
    assert isinstance(node, ast.Name)
    return node.id


def _assigned(node: ast.AST) -> str:
    _require(isinstance(node, ast.Assign) and len(node.targets) == 1,
             "expected one assignment target")
    assert isinstance(node, ast.Assign)
    return _name(node.targets[0])


def _same(node: ast.AST, source: str) -> None:
    expected = ast.parse(source).body[0]
    _require(ast.dump(node) == ast.dump(expected), "statement differs: " + source.splitlines()[0])


def _one(nodes: list[Any], label: str) -> Any:
    _require(len(nodes) == 1, "expected exactly one " + label)
    return nodes[0]


def _call(node: ast.AST, function: str) -> ast.Call:
    _require(isinstance(node, ast.Call) and ast.unparse(node.func) == function,
             "expected call to " + function)
    assert isinstance(node, ast.Call)
    return node


def _literal(node: ast.AST, *, integer: bool = False) -> int | float:
    _require(isinstance(node, ast.Constant) and type(node.value) in {int, float},
             "expected a numeric literal")
    assert isinstance(node, ast.Constant)
    value: Any = node.value
    _require(value > 0 and value < float("inf") and (not integer or type(value) is int),
             "expected a positive finite literal")
    return value  # type: ignore[no-any-return]


def _value(body: list[ast.stmt], name: str) -> ast.expr:
    assignments = [node for node in body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == name
                           for target in node.targets)]
    node = _one(assignments, "assignment for " + name)
    _require(len(node.targets) == 1, "ambiguous assignment for " + name)
    return node.value  # type: ignore[no-any-return]


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    result = {node.name: node for node in functions}
    _require(len(functions) == len(result), "duplicate function definitions")
    return result


def _span(path: Path, node: ast.AST, role: str) -> dict[str, Any]:
    return {"path": str(path), "role": role, "line": node.lineno,  # type: ignore[attr-defined]
            "column": node.col_offset, "end_line": node.end_lineno,  # type: ignore[attr-defined]
            "end_column": node.end_col_offset}  # type: ignore[attr-defined]


@dataclass(frozen=True)
class SplitProgramProfile:
    source_hashes: dict[str, str]
    preparation: PinnedProgram
    program: PinnedProgram
    names: dict[str, str]
    features: tuple[str, ...]
    dataset_attributes: tuple[str, ...]
    seed: int
    folds: int
    epochs: int
    patience: int
    cpu_batch: int
    target_batch: int
    validation_multiplier: int
    num_workers: int
    learning_rate: float
    weight_decay: float
    clip_norm: float
    checkpoint_keys: dict[str, str]
    checkpoint_expression: str
    output_expression: str
    call_sites: tuple[dict[str, Any], ...]
    class_codes: dict[str, dict[str, str]]
    single_holdout: bool = False

    def fold_index(self, values: dict[str, Any]) -> Any:
        return 0 if self.single_holdout else values[self.names["fold"]]

    def output_paths(self, context: dict[str, Any]) -> list[Path]:
        """Interpret only the path grammar already validated by the extractor."""
        def resolve(expression: str, key: str, fold: int | None = None) -> Path:
            tree = ast.parse(expression, mode="eval").body
            _path_expression(tree, key, self.names["fold"] if fold is not None else None)

            def value(node: ast.AST) -> str | int:
                if isinstance(node, ast.Constant) and type(node.value) is str:
                    return node.value
                if isinstance(node, ast.Name) and node.id == self.names.get("fold"):
                    assert fold is not None
                    return fold
                if isinstance(node, ast.Subscript):
                    return str(context["paths"][key])
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                    left, right = value(node.left), value(node.right)
                    _require(type(left) is str and type(right) is str, "non-string path addition")
                    return str(left) + str(right)
                if isinstance(node, ast.JoinedStr):
                    return "".join(str(value(part)) for part in node.values)
                if isinstance(node, ast.FormattedValue):
                    return value(node.value)
                raise ValueError("unsupported bound path expression")

            path = Path(str(value(tree))).resolve()
            _require(path.is_relative_to(Path(context["paths"][key]).resolve()),
                     "native output escaped its private directory")
            return path

        paths = [resolve(self.output_expression, "output_dir")]
        if self.single_holdout:
            paths.append(resolve(self.checkpoint_expression, "scratch_dir"))
        else:
            paths.extend(resolve(self.checkpoint_expression, "scratch_dir", fold)
                         for fold in range(self.folds))
        _require(len(set(paths)) == len(paths), "native output/checkpoint paths collide")
        return paths

    def native_arrays(self, values: dict[str, Any], role: str) -> dict[str, Any]:
        """Copy the source constructor inputs; do not derive expectations from its dataset."""
        import numpy as np

        _require(role in {"train_loader", "valid_loader"}, "unsupported native array role")
        features = {feature: values[self.names[role + ":" + feature]].astype(np.float32)
                    for feature in self.features}
        target = values[self.names[role + ":target"]].astype(np.float32)
        indices = values[self.names["train_indices" if role == "train_loader"
                                    else "valid_indices"]]
        expected = values[self.names["targets"]][indices].astype(np.float32)
        _require(target.dtype == expected.dtype and target.shape == expected.shape
                 and np.array_equal(target, expected), "native targets changed population order")
        return {"features": features, "target": target}

    def capture_batches(self, values: dict[str, Any], model: Any) -> dict[str, NativeBatchBinding]:
        return {role: capture_native_batch(
            role, self.native_arrays(values, loader), model,
            tuple(map(int, values[self.names[index]])))
            for role, loader, index in (("fit", "train_loader", "train_indices"),
                                         ("heldout", "valid_loader", "valid_indices"))}

    def verify_execution(self, frame: FrameType) -> dict[str, Any]:
        """Check every observed module call at the loader, including extra targets."""
        pins = {str(pin.program_path): pin for pin in (self.preparation, self.program)}
        _require(frame.f_code.co_filename in pins, "additional dynamic program target")
        return verify_pinned_execution(pins[frame.f_code.co_filename], frame)

    def verify_runtime(self, values: dict[str, Any], model: Any, optimizer: Any,
                       scheduler: Any, *, expected_batches: dict[str, NativeBatchBinding],
                       ) -> dict[str, Any]:
        """Verify observed construction, not epoch completion or numerical correctness."""
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

        _require(set(expected_batches) == {"fit", "heldout"}
                 and all(isinstance(value, NativeBatchBinding)
                         for value in expected_batches.values()),
                 "checker-held full training and held-out snapshots are required")
        required = {"model", "optimizer", "scheduler", "train_loader", "valid_loader",
                    "test_loader", "train_indices", "valid_indices", "population"}
        if not self.single_holdout:
            required.add("fold")
        _require(required <= set(self.names)
                 and all(self.names[role] in values for role in required),
                 "observed native runtime bindings are incomplete")
        for filename, digest in self.source_hashes.items():
            _require(hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest,
                     "source changed after extraction")
        for role, value in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler)):
            _require(values[self.names[role]] is value, "runtime " + role + " identity changed")
        fold = self.fold_index(values)
        if self.single_holdout:
            criterion = values[self.names["criterion"]]
            loss_module = torch.nn.modules.loss
            _require(type(torch.nn.MSELoss) is type
                     and torch.nn.MSELoss is loss_module.MSELoss
                     and torch.nn.MSELoss.__bases__ == (loss_module._Loss,)
                     and loss_module._Loss.__bases__ == (torch.nn.Module,)
                     and torch.nn.MSELoss.__new__ is object.__new__
                     and torch.nn.MSELoss.__init__ is loss_module._Loss.__init__,
                     "single-holdout MSE constructor binding changed")
            for label, function in (("constructor", loss_module._Loss.__init__),
                                    ("forward", loss_module.MSELoss.forward),
                                    ("module_init", torch.nn.Module.__init__)):
                code = getattr(function, "__code__", None)
                _require(isinstance(code, CodeType) and _code_sha256(code)
                         == self.class_codes["mean_mse"][label],
                         "single-holdout MSE callable changed")
            constructor: Any = loss_module._Loss.__init__
            _require(constructor.__defaults__ == (None, None, "mean")
                     and constructor.__kwdefaults__ is None
                     and constructor.__code__.co_freevars == ("__class__",)
                     and constructor.__closure__ is not None
                     and len(constructor.__closure__) == 1
                     and constructor.__closure__[0].cell_contents is loss_module._Loss,
                     "single-holdout MSE constructor defaults or class cell changed")
            _require(type(criterion) is torch.nn.MSELoss and criterion.reduction == "mean"
                     and not list(criterion.parameters()) and not list(criterion.buffers())
                     and not criterion._forward_hooks and not criterion._forward_pre_hooks
                     and not criterion._backward_hooks and not criterion._backward_pre_hooks
                     and not {"forward", "_call_impl", "_compiled_call_impl"}
                     & vars(criterion).keys(),
                     "single-holdout criterion must remain default mean MSE")
        code_role = "model" if fold == 0 else "prepared_model"
        for method, expected in self.class_codes[code_role].items():
            code = getattr(getattr(type(model), method, None), "__code__", None)
            _require(isinstance(code, CodeType) and _code_sha256(code) == expected,
                     "runtime model class code changed")
        _require(type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups) == 1,
                 "runtime optimizer class or parameter groups changed")
        group = optimizer.param_groups[0]
        _require([id(value) for value in group["params"]]
                 == [id(value) for value in model.parameters()],
                 "runtime optimizer parameter membership changed")
        _require(group["initial_lr"] == self.learning_rate
                 and group["lr"] == self.learning_rate
                 and group["weight_decay"] == self.weight_decay,
                 "runtime optimizer settings changed")
        _require(type(scheduler) is torch.optim.lr_scheduler.CosineAnnealingLR
                 and scheduler.optimizer is optimizer and scheduler.T_max == self.epochs
                 and scheduler.last_epoch == 0,
                 "runtime scheduler binding changed")
        hooks = list(optimizer._optimizer_step_pre_hooks.values())
        _require((fold == 0 and len(hooks) == 1 and hasattr(hooks[0], "__code__")
                  and _code_sha256(hooks[0].__code__)
                  == self.class_codes["optimizer_hook"]["code"])
                 or (fold != 0 and not hooks), "native gradient clipping hook changed")
        counts = {}
        data_proofs = {}
        for role, multiplier, sampler in (("train_loader", 1, RandomSampler),
                                          ("valid_loader", self.validation_multiplier,
                                           SequentialSampler),
                                          ("test_loader", self.validation_multiplier,
                                           SequentialSampler)):
            loader = values[self.names[role]]
            _require(type(loader) is DataLoader and type(loader.sampler) is sampler
                     and loader.batch_size == self.cpu_batch * multiplier and not loader.drop_last
                     and loader.num_workers == self.num_workers and not loader.pin_memory
                     and not loader.persistent_workers,
                     "runtime native loader settings changed: " + role)
            for method, expected in self.class_codes["dataset"].items():
                code = getattr(getattr(type(loader.dataset), method, None), "__code__", None)
                _require(isinstance(code, CodeType) and _code_sha256(code) == expected,
                         "runtime dataset code changed")
            counts[role] = len(loader.dataset)
            if role != "test_loader":
                binding_role = "fit" if role == "train_loader" else "heldout"
                index_role = "train_indices" if role == "train_loader" else "valid_indices"
                indices = values[self.names[index_role]]
                _require(all(isinstance(index, (int, np.integer))
                             and not isinstance(index, (bool, np.bool_)) for index in indices),
                         "native row indices must remain integers")
                actual = {"features": {
                    feature: getattr(loader.dataset, attribute).detach().numpy()
                    for feature, attribute in zip(self.features, self.dataset_attributes[:-1],
                                                  strict=True)},
                          "target": getattr(loader.dataset,
                                            self.dataset_attributes[-1]).detach().numpy()}
                data_proofs[binding_role] = verify_native_batch(
                    expected_batches[binding_role], actual, model, tuple(map(int, indices)))
        indices = [int(index) for role in ("train_indices", "valid_indices")
                   for index in values[self.names[role]]]
        _require(sorted(indices) == list(range(len(values[self.names["population"]]))),
                 "native split no longer partitions the full population")
        fold = self.fold_index(values)
        _require(type(fold) is int and 0 <= fold < self.folds,
                 "runtime fold is outside the source loop")
        return {"scope": "observed code, native loader and optimizer construction only",
                "fold": fold, "dataset_rows": counts, "data_bindings": data_proofs,
                "complete_workflow": False,
                "static_resolutions": [], "unresolved": [
                    "checker snapshot provenance and model/RNG-state chronology",
                    "all native updates, held-out metrics, checkpoint restores and outputs",
                    "target-device, other-fold and tail-shape software obligations"]}


def extract_split_program_profile(submission: dict[str, Any]) -> SplitProgramProfile:
    """Read pinned source only. Bindings identify syntax; they cannot assert success."""
    try:
        return _extract_profile(submission)
    except (AssertionError, AttributeError, IndexError, KeyError, SyntaxError, TypeError) as exc:
        raise ValueError("unsupported split-program binding: incomplete source grammar") from exc


def _extract_profile(submission: dict[str, Any]) -> SplitProgramProfile:
    binding = submission.get("workflow", {}).get("native_program", {})
    _require(binding.get("kind") == "neural_training", "missing neural program binding")
    root = Path(submission["code_root"]).resolve(strict=True)
    files = submission["code_files"]
    hashes = {item["path"]: item["sha256"].removeprefix("sha256:") for item in files}
    _require(len(hashes) == len(files), "duplicate code declarations")
    trees: dict[str, ast.Module] = {}
    for filename, digest in hashes.items():
        path = Path(filename)
        _require(path.is_relative_to(root), "source is outside the declared code root")
        _compiled(path, digest)
        trees[filename] = ast.parse(path.read_bytes(), filename=filename)
    loader_path = Path(binding["loader"]["path"])
    preparation_path = Path(binding["preparation_program"]["path"])
    program_path = Path(binding["program"]["path"])
    _require(len({loader_path, preparation_path, program_path}) == 3,
             "loader and programs must be distinct")
    _require(all(str(path) in hashes for path in (loader_path, preparation_path, program_path)),
             "bound source is not declared")
    pipeline = _functions(trees[str(loader_path)])
    loader = pipeline[binding["loader"]["symbol"]]
    _require(len(loader.args.args) == 2 and len(loader.body) == 2,
             "loader requires the direct read/compile/exec form")
    filename_arg, namespace_arg = (argument.arg for argument in loader.args.args)
    path_name = _assigned(loader.body[0])
    _same(loader, f"def {loader.name}({filename_arg}, {namespace_arg}):\n"
          f"    {path_name} = Path(__file__).with_name({filename_arg})\n"
          f"    exec(compile({path_name}.read_text(), str({path_name}), 'exec'), {namespace_arg})")
    dynamic_calls = [node for tree in trees.values() for node in ast.walk(tree)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                     and node.func.id in {"exec", "eval", "compile"}]
    _require(len(dynamic_calls) == 2 and all(node in list(ast.walk(loader))
                                           for node in dynamic_calls),
             "additional dynamic code outside the pinned loader")
    loader_calls = [node for node in ast.walk(trees[str(loader_path)])
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == loader.name]
    _require(len(loader_calls) == 2 and all(
        len(node.args) == 2 and not node.keywords and isinstance(node.args[0], ast.Constant)
        and type(node.args[0].value) is str for node in loader_calls)
        and {node.args[0].value for node in loader_calls
             if isinstance(node.args[0], ast.Constant)}
        == {preparation_path.name, program_path.name},
             "loader callers must use exactly the two literal program targets")
    _require(preparation_path.parent == loader_path.parent == program_path.parent,
             "loader filename resolution differs from the declared paths")
    prep, remaining = trees[str(preparation_path)], trees[str(program_path)]
    _stable_symbols(trees[str(loader_path)],
                    {"Path", "exec", "compile", "torch", "default_collate"})
    for tree in (prep, remaining):
        _stable_symbols(tree, {"torch", "np", "GroupKFold", "DataLoader", "range", "iter", "next"})
    first = _one([node for node in remaining.body if isinstance(node, ast.With)],
                 "first-fold diagnostics block")
    later_loops = [node for node in remaining.body if isinstance(node, ast.For)]
    single_holdout = not later_loops
    n = _loop_names(first)
    later: Any
    if single_holdout:
        later = _holdout_scope(prep, pipeline, trees, loader_path, submission, n)
        folds = 1
    else:
        later = _one(later_loops, "remaining-fold loop")
        n["iterator"] = _name(later.iter)
        _require(isinstance(later.target, ast.Tuple) and len(later.target.elts) == 2,
                 "fold loop target is not a split pair")
        n["fold"] = _name(later.target.elts[0])
        indices = later.target.elts[1]
        _require(isinstance(indices, ast.Tuple) and len(indices.elts) == 2,
                 "fold loop needs train and held-out indices")
        assert isinstance(indices, ast.Tuple)
        n["train_indices"], n["valid_indices"] = map(_name, indices.elts)
        iterator = _call(_value(prep.body, n["iterator"]), "iter")
        enumerator = _call(iterator.args[0], "enumerate")
        split = enumerator.args[0]
        _require(isinstance(split, ast.Call) and isinstance(split.func, ast.Attribute)
                 and split.func.attr == "split" and len(split.args) == 3 and not split.keywords,
                 "splitter must receive full population, targets and groups")
        assert isinstance(split, ast.Call) and isinstance(split.func, ast.Attribute)
        n["splitter"] = _name(split.func.value)
        n["population"], n["targets"], n["groups"] = map(_name, split.args)
        split_constructor = _call(_value(prep.body, n["splitter"]), "GroupKFold")
        _require(not split_constructor.args and len(split_constructor.keywords) == 1
                 and split_constructor.keywords[0].arg == "n_splits",
                 "unsupported splitter arguments")
        folds = int(_literal(split_constructor.keywords[0].value, integer=True))
        _require(folds >= 2, "GroupKFold requires at least two folds")
        _same(_one([node for node in prep.body if isinstance(node, ast.Assign)
                    and isinstance(node.targets[0], ast.Tuple) and isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func) == "next"], "first fold unpacking"),
              f"{n['fold']}, ({n['train_indices']}, {n['valid_indices']}) = next({n['iterator']})")
        seed_call = _one([node for node in later.body if isinstance(node, ast.Expr)
                         and isinstance(node.value, ast.Call) and len(node.value.args) == 1
                         and isinstance(node.value.args[0], ast.BinOp)
                         and isinstance(node.value.args[0].right, ast.Name)
                         and node.value.args[0].right.id == n["fold"]], "fold seed call")
        seed_expr = seed_call.value.args[0]
        n["seed"] = _name(seed_expr.left)
        _same(seed_call, f"{_name(seed_call.value.func)}({n['seed']} + {n['fold']})")
    seed = int(_literal(_value(prep.body, n["seed"]), integer=True))
    patience = int(_literal(_value(prep.body, n["patience"]), integer=True))
    epoch = first.body[0]
    assert isinstance(epoch, ast.For)
    epoch_range = _call(epoch.iter, "range")
    _require(len(epoch_range.args) == 1 and not epoch_range.keywords, "unsupported epoch range")
    epochs = int(_literal(epoch_range.args[0], integer=True))
    later_with = _one([node for node in later.body if isinstance(node, ast.With)],
                      "later-fold diagnostics block")
    later_epoch = later_with.body[0]
    assert isinstance(later_epoch, ast.For)
    batch_loop = epoch.body[3]
    assert isinstance(batch_loop, ast.For) and isinstance(batch_loop.target, ast.Tuple)
    batch_names = tuple(map(_name, batch_loop.target.elts))
    features, forward_symbol, loss_symbol = _feature_binding(batch_loop, batch_names)
    n["shared_forward"], n["shared_loss"] = forward_symbol, loss_symbol
    for feature, variable in zip(features, batch_names[:-1], strict=True):
        n["batch:" + feature] = variable
    native_batch = later_epoch.body[3]
    assert isinstance(native_batch, ast.For)
    n["criterion"] = _name(native_batch.body[-2].value.func)  # type: ignore[attr-defined]
    if single_holdout:
        _require(features == ("features",), "single holdout requires one native feature tensor")
        _same(ast.Expr(_value(prep.body, n["criterion"])), "nn.MSELoss()")
        _same(ast.Expr(_value(later.body, n["criterion"])), "nn.MSELoss()")
    clip = native_batch.body[-1].body[1]  # type: ignore[attr-defined]
    clip_call = _call(clip.value, "torch.nn.utils.clip_grad_norm_")
    _require(len(clip_call.args) == 1 and len(clip_call.keywords) == 1
             and clip_call.keywords[0].arg == "max_norm", "unsupported gradient clipping")
    clip_norm = float(_literal(clip_call.keywords[0].value))
    keys = _checkpoint_keys(epoch.body[8], n)
    for block, shared in ((first, True), (later_with, False)):
        _validate_loop(block, n, batch_names, features, epochs, clip_norm, keys, shared)
    model_call = _value(later.body, n["model"])
    _require(isinstance(model_call, ast.Call) and isinstance(model_call.func, ast.Attribute)
             and model_call.func.attr == "to", "model must use the native device mapping")
    assert isinstance(model_call, ast.Call) and isinstance(model_call.func, ast.Attribute)
    constructor = model_call.func.value
    _require(isinstance(constructor, ast.Call)
             and not constructor.args and not constructor.keywords,
             "model construction must have unchanged default arguments")
    assert isinstance(constructor, ast.Call)
    n["model_class"] = _name(constructor.func)
    _same(ast.Expr(model_call), f"{n['model_class']}().to({n['device']})")
    adam = _call(_value(later.body, n["optimizer"]), "torch.optim.AdamW")
    options = {keyword.arg: keyword.value for keyword in adam.keywords}
    _require(len(adam.args) == 1 and len(options) == len(adam.keywords)
             and set(options) == {"lr", "weight_decay"}, "unsupported optimizer arguments")
    rate, decay = float(_literal(options["lr"])), float(_literal(options["weight_decay"]))
    _same(ast.Expr(adam), f"torch.optim.AdamW({n['model']}.parameters(), "
          f"lr={rate!r}, weight_decay={decay!r})")
    _same(ast.Expr(_value(later.body, n["scheduler"])),
          f"torch.optim.lr_scheduler.CosineAnnealingLR({n['optimizer']}, T_max={epochs})")
    cpu_batch, target_batch, multiplier, workers, attributes = _datasets(prep, later, n, features)
    settings = submission["settings"]
    _require(submission["kind"] == "pytorch" and settings["seed"] == seed
             and settings["train_batch_size"] == target_batch and settings["precision"] == "fp32"
             and settings.get("parameters", {}) == {}, "contract differs from native settings")
    _require(set(submission["inputs"]["features"]) == set(features),
             "contract feature names differ from native batches")
    checkpoint = _value(prep.body, n["checkpoint_path"])
    if not single_holdout:
        _same(ast.Expr(_value(later.body, n["checkpoint_path"])), ast.unparse(checkpoint))
    _path_expression(checkpoint, "scratch_dir", n.get("fold"))
    output = _one([node for node in remaining.body if isinstance(node, ast.Expr)
                   and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Attribute)
                   and node.value.func.attr == "to_csv"], "native output call")
    _require(len(output.value.args) == 1 and len(output.value.keywords) == 1
             and output.value.keywords[0].arg == "index"
             and isinstance(output.value.keywords[0].value, ast.Constant)
             and output.value.keywords[0].value.value is False, "unsupported CSV write")
    _path_expression(output.value.args[0], "output_dir")
    n["output_frame"] = _name(output.value.func.value)
    output_frame = _call(_value(remaining.body, n["output_frame"]), "pd.DataFrame")
    _require(len(output_frame.args) == 1 and len(output_frame.keywords) == 1
             and output_frame.keywords[0].arg == "columns", "unsupported output frame")
    n["test_prediction"] = _name(output_frame.args[0])
    n["target_columns"] = _name(output_frame.keywords[0].value)
    inserts = [node for node in remaining.body if isinstance(node, ast.Expr)
               and isinstance(node.value, ast.Call)
               and ast.unparse(node.value.func) == n["output_frame"] + ".insert"]
    insert = _one(inserts, "output ID insertion").value
    _require(len(insert.args) == 3 and not insert.keywords
             and isinstance(insert.args[0], ast.Constant) and insert.args[0].value == 0
             and isinstance(insert.args[1], ast.Constant)
             and type(insert.args[1].value) is str, "unsupported output ID column")
    n["id_column"] = insert.args[1].value
    ids = insert.args[2]
    _require(isinstance(ids, ast.Attribute) and ids.attr == "values"
             and isinstance(ids.value, ast.Subscript), "unsupported output row IDs")
    n["test_population"] = _name(ids.value.value)
    _same(ast.Expr(ids), f"{n['test_population']}[{n['id_column']!r}].values")
    if single_holdout:
        metric = _call(_value(remaining.body, n["score"]), n["metric"])
        _require(len(metric.args) == 2 and not metric.keywords,
                 "single-holdout final metric requires both full arrays")
        prediction = _name(metric.args[1])
        expected_suffix = ast.parse(f"""
{prediction} = {n['predict']}({n['model']}, {n['valid_loader']}, {n['device']})
{n['score']} = {n['metric']}({n['valid_target']}, {prediction})
{n['test_prediction']} = np.clip({n['predict']}(
    {n['model']}, {n['test_loader']}, {n['device']}), 0.0, 1.0)
{n['output_frame']} = pd.DataFrame({n['test_prediction']}, columns={n['target_columns']})
{n['output_frame']}.insert(0, {n['id_column']!r},
                         {n['test_population']}[{n['id_column']!r}].values)
{n['output_frame']}.to_csv({ast.unparse(output.value.args[0])}, index=False)
print(f'Final Validation Score: {{{n['score']}}}')
""")
        _require(remaining.body[0] is first and ast.dump(ast.Module(
            body=remaining.body[1:], type_ignores=[])) == ast.dump(expected_suffix),
                 "single-holdout suffix differs from full heldout/test/output sequence")
    _bridge(pipeline, submission, loader_path, preparation_path, program_path, n,
            features, rate, decay, epochs, clip_norm)
    class_codes = _class_codes(trees, hashes, loader_path, submission, n)
    if single_holdout:
        class_codes["mean_mse"] = _mean_mse_codes(submission)
    sites = _observer_sites(remaining, program_path, first,
                            None if single_holdout else later_with, n)
    prep_pin = PinnedProgram(loader_path, hashes[str(loader_path)], loader.name,
                             preparation_path, hashes[str(preparation_path)])
    tail_pin = PinnedProgram(loader_path, hashes[str(loader_path)], loader.name,
                             program_path, hashes[str(program_path)])
    return SplitProgramProfile(hashes, prep_pin, tail_pin, n, features, attributes,
                               seed, folds, epochs, patience, cpu_batch, target_batch,
                               multiplier, workers, rate, decay, clip_norm, keys,
                               ast.unparse(checkpoint), ast.unparse(output.value.args[0]),
                               sites, class_codes, single_holdout)


def _mean_mse_codes(submission: dict[str, Any]) -> dict[str, str]:
    """Bind the no-argument MSE constructor to installed, declared Torch source."""
    import base64
    import importlib.metadata

    declared = _one([item for item in submission["dependencies"] if item["name"] == "torch"],
                    "declared Torch dependency")
    package = importlib.metadata.distribution("torch")
    _require(package.version == declared["version"], "MSE dependency version differs")
    result = {}
    for relative, methods in (
            ("torch/nn/modules/loss.py", (("_Loss", "__init__", "constructor"),
                                          ("MSELoss", "forward", "forward"))),
            ("torch/nn/modules/module.py", (("Module", "__init__", "module_init"),))):
        item = _one([item for item in package.files or [] if str(item) == relative],
                    "installed MSE source record")
        path = Path(str(package.locate_file(item))).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).digest()
        _require(item.hash is not None and item.hash.mode == "sha256"
                 and item.hash.value == base64.urlsafe_b64encode(digest).rstrip(b"=").decode(),
                 "MSE dependency source differs from installed RECORD")
        module, _ = _compiled(path, digest.hex())
        for class_name, method, label in methods:
            cls = _one([code for code in module.co_consts if isinstance(code, CodeType)
                        and code.co_name == class_name], "installed MSE class")
            function = _one([code for code in cls.co_consts if isinstance(code, CodeType)
                             and code.co_name == method], "installed MSE method")
            result[label] = _code_sha256(function)
    return result


def _holdout_scope(prep: ast.Module, pipeline: dict[str, ast.FunctionDef],
                   trees: dict[str, ast.Module], loader: Path,
                   submission: dict[str, Any], n: dict[str, str]) -> ast.If:
    """Recognize one original group holdout; do not turn a truncated CV into one."""
    _stable_symbols(prep, {"GroupShuffleSplit", "nn"})
    split_assignment = _one([node for node in prep.body if isinstance(node, ast.Assign)
                            and isinstance(node.targets[0], ast.Tuple)
                            and isinstance(node.value, ast.Call)
                            and ast.unparse(node.value.func) == "next"], "single split unpacking")
    indices = split_assignment.targets[0]
    _require(isinstance(indices, ast.Tuple) and len(indices.elts) == 2,
             "single holdout needs two actual index arrays")
    n["train_indices"], n["valid_indices"] = map(_name, indices.elts)
    split = split_assignment.value.args[0]
    _require(isinstance(split, ast.Call) and isinstance(split.func, ast.Attribute)
             and split.func.attr == "split" and len(split.args) == 1
             and len(split.keywords) == 1 and split.keywords[0].arg == "groups",
             "single holdout must split the full population by actual groups")
    assert isinstance(split, ast.Call) and isinstance(split.func, ast.Attribute)
    n["splitter"], n["population"] = _name(split.func.value), _name(split.args[0])
    n["groups"] = _name(split.keywords[0].value)
    constructor = _call(_value(prep.body, n["splitter"]), "GroupShuffleSplit")
    options = {item.arg: item.value for item in constructor.keywords}
    _require(not constructor.args and len(options) == len(constructor.keywords) == 3
             and set(options) == {"n_splits", "test_size", "random_state"},
             "unsupported single-holdout splitter settings")
    n["seed"] = _name(options["random_state"])
    _same(ast.Expr(constructor),
          f"GroupShuffleSplit(n_splits=1, test_size=0.18, random_state={n['seed']})")
    _same(split_assignment,
          f"{n['train_indices']}, {n['valid_indices']} = "
          f"next({n['splitter']}.split({n['population']}, groups={n['groups']}))")
    _same(_one([node for node in prep.body if isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "set_seed"], "single native seed call"),
          f"set_seed({n['seed']})")
    target = _value(prep.body, n["valid_target"])
    _require(isinstance(target, ast.Subscript), "single held-out targets must retain row indices")
    assert isinstance(target, ast.Subscript)
    n["targets"] = _name(target.value)
    _same(ast.Expr(target), f"{n['targets']}[{n['valid_indices']}]")
    model = pipeline[submission["pipeline"]["model"].split(":")[1]]
    returned = model.body[0]
    _require(isinstance(returned, ast.Return) and isinstance(returned.value, ast.Call)
             and isinstance(returned.value.func, ast.Attribute), "unsupported model bridge")
    assert isinstance(returned, ast.Return) and isinstance(returned.value, ast.Call)
    assert isinstance(returned.value.func, ast.Attribute)
    call = returned.value.func.value
    _require(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute),
             "native model must come from its pinned source module")
    assert isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
    alias = _name(call.func.value)
    imports = [item for node in trees[str(loader)].body if isinstance(node, ast.Import)
               for item in node.names if (item.asname or item.name) == alias]
    imported = _one(imports, "original source import")
    source = str(loader.with_name(imported.name + ".py"))
    _require(source in trees, "single-holdout original source is not pinned")
    original = trees[source]
    main = _one([node for node in original.body if isinstance(node, ast.If)
                 and ast.dump(node.test) == ast.dump(ast.parse(
                     "__name__ == '__main__'", mode="eval").body)], "original main guard")
    assert isinstance(main, ast.If)
    _require(not main.orelse and original.body[-1] is main
             and not any(isinstance(node, (ast.For, ast.While)) for node in main.body),
             "single holdout cannot omit original outer training loops")
    _one([node for node in main.body if isinstance(node, ast.With)], "native holdout training")
    return main


def _loop_names(block: ast.With) -> dict[str, str]:
    _require(len(block.items) == 1 and len(block.body) == 6,
             "diagnostics block must contain epoch loop and five restore statements")
    context = block.items[0].context_expr
    _require(isinstance(context, ast.Call) and len(context.args) == 2
             and len(context.keywords) == 2, "unsupported diagnostics context")
    assert isinstance(context, ast.Call)
    n = {"diagnostics_class": _name(context.func), "model": _name(context.args[0]),
         "optimizer": _name(context.args[1]), "diagnostics": _name(block.items[0].optional_vars)}
    options = {item.arg: item.value for item in context.keywords}
    _require(set(options) == {"scaler", "settings"}, "unsupported diagnostics options")
    n["settings"] = _name(options["settings"])
    epoch = block.body[0]
    _require(isinstance(epoch, ast.For) and len(epoch.body) == 12 and not epoch.orelse,
             "unsupported epoch loop structure")
    assert isinstance(epoch, ast.For)
    n["epoch"] = _name(epoch.target)
    n["total_loss"], n["seen"] = _assigned(epoch.body[1]), _assigned(epoch.body[2])
    batch = epoch.body[3]
    _require(isinstance(batch, ast.For) and isinstance(batch.target, ast.Tuple)
             and len(batch.body) == len(batch.target.elts) + 4 and not batch.orelse,
             "unsupported tuple minibatch loop")
    assert isinstance(batch, ast.For) and isinstance(batch.target, ast.Tuple)
    n["train_loader"], n["labels"] = _name(batch.iter), _name(batch.target.elts[-1])
    n["prediction"], n["loss"] = _assigned(batch.body[-3]), _assigned(batch.body[-2])
    prediction = batch.body[-3]
    assert isinstance(prediction, ast.Assign) and isinstance(prediction.value, ast.Call)
    n["contract"] = _name(prediction.value.args[-1])
    step = epoch.body[4]
    _require(isinstance(step, ast.Expr) and isinstance(step.value, ast.Call)
             and isinstance(step.value.func, ast.Attribute), "missing scheduler step")
    assert isinstance(step, ast.Expr) and isinstance(step.value, ast.Call)
    assert isinstance(step.value.func, ast.Attribute)
    n["scheduler"] = _name(step.value.func.value)
    validation = epoch.body[5]
    assert isinstance(validation, ast.Assign) and isinstance(validation.value, ast.Call)
    n["valid_prediction"], n["predict"] = _assigned(validation), _name(validation.value.func)
    _require(len(validation.value.args) == 3, "prediction requires model/loader/device")
    n["valid_loader"], n["device"] = map(_name, validation.value.args[1:])
    score = epoch.body[6]
    assert isinstance(score, ast.Assign) and isinstance(score.value, ast.Call)
    n["score"], n["metric"] = _assigned(score), _name(score.value.func)
    n["valid_target"] = _name(score.value.args[0])
    n["train_loss"] = _assigned(epoch.body[7])
    guard = epoch.body[8]
    _require(isinstance(guard, ast.If) and len(guard.body) == 3
             and isinstance(guard.test, ast.BoolOp) and len(guard.test.values) == 2
             and isinstance(guard.test.values[1], ast.Compare), "unsupported score guard")
    assert isinstance(guard, ast.If) and isinstance(guard.test, ast.BoolOp)
    comparison = guard.test.values[1]
    assert isinstance(comparison, ast.Compare)
    n["best_score"] = _name(comparison.comparators[0])
    n["bad_epochs"] = _assigned(guard.body[1])
    save = guard.body[2]
    assert isinstance(save, ast.Expr) and isinstance(save.value, ast.Call)
    n["checkpoint_path"] = _name(save.value.args[1])
    stop = epoch.body[11]
    _require(isinstance(stop, ast.If) and isinstance(stop.test, ast.Compare),
             "unsupported stopping condition")
    assert isinstance(stop, ast.If) and isinstance(stop.test, ast.Compare)
    n["patience"] = _name(stop.test.comparators[0])
    n["checkpoint"] = _assigned(block.body[1])
    return n


def _feature_binding(batch: ast.For, names: tuple[str, ...]) -> tuple[tuple[str, ...], str, str]:
    forward, loss = batch.body[-3], batch.body[-2]
    assert isinstance(forward, ast.Assign) and isinstance(loss, ast.Assign)
    _require(isinstance(forward.value, ast.Call) and len(forward.value.args) == 3,
             "shared forward must receive model, feature dictionary and context")
    assert isinstance(forward.value, ast.Call)
    outer = forward.value.args[1]
    _require(isinstance(outer, ast.Dict) and len(outer.keys) == 1
             and isinstance(outer.keys[0], ast.Constant) and outer.keys[0].value == "features"
             and isinstance(outer.values[0], ast.Dict), "missing named feature mapping")
    assert isinstance(outer, ast.Dict) and isinstance(outer.values[0], ast.Dict)
    values = outer.values[0]
    _require(all(isinstance(key, ast.Constant) and type(key.value) is str
                 for key in values.keys), "feature names must be literal strings")
    features = tuple(key.value for key in values.keys
                     if isinstance(key, ast.Constant) and isinstance(key.value, str))
    _require(len(features) == len(set(features)) == len(names) - 1
             and tuple(map(_name, values.values)) == names[:-1],
             "feature mapping dropped or reordered native minibatch values")
    _require(isinstance(loss.value, ast.Call), "missing shared loss")
    assert isinstance(loss.value, ast.Call)
    return features, _name(forward.value.func), _name(loss.value.func)


def _checkpoint_keys(guard: ast.stmt, n: dict[str, str]) -> dict[str, str]:
    assert isinstance(guard, ast.If)
    save = guard.body[2]
    assert isinstance(save, ast.Expr) and isinstance(save.value, ast.Call)
    _call(save.value, "torch.save")
    state = save.value.args[0]
    _require(isinstance(state, ast.Dict) and len(state.keys) == 6,
             "unsupported checkpoint state mapping")
    assert isinstance(state, ast.Dict)
    expected = {f"{n[role]}.state_dict()": role
                for role in ("model", "optimizer", "scheduler", "diagnostics")}
    expected.update({"np.random.get_state()": "rng_numpy", "torch.get_rng_state()": "rng_torch"})
    result: dict[str, str] = {}
    for key, value in zip(state.keys, state.values, strict=True):
        _require(isinstance(key, ast.Constant) and type(key.value) is str
                 and ast.unparse(value) in expected, "unknown checkpoint state")
        assert isinstance(key, ast.Constant) and isinstance(key.value, str)
        role = expected[ast.unparse(value)]
        _require(role not in result and key.value not in result.values(),
                 "duplicate checkpoint key")
        result[role] = key.value
    _require(len(result) == 6, "checkpoint dropped native state")
    return result


def _validate_loop(block: ast.With, n: dict[str, str], batch: tuple[str, ...],
                   features: tuple[str, ...], epochs: int, clip: float,
                   keys: dict[str, str], shared: bool) -> None:
    epoch = block.body[0]
    assert isinstance(epoch, ast.For)
    print_statement = epoch.body[10]
    _require(isinstance(print_statement, ast.Expr) and isinstance(print_statement.value, ast.Call),
             "unsupported progress statement")
    assert isinstance(print_statement, ast.Expr)
    progress = _call(print_statement.value, "print")
    _require(len(progress.args) == 1 and not progress.keywords
             and isinstance(progress.args[0], ast.JoinedStr), "unsupported progress formatting")
    allowed = {ast.dump(ast.parse(value, mode="eval").body) for value in (
        n["epoch"] + " + 1", n["train_loss"], n["score"])}
    if "fold" in n:
        allowed.add(ast.dump(ast.parse(n["fold"], mode="eval").body))
    for value in ast.walk(progress.args[0]):
        if isinstance(value, ast.FormattedValue):
            _require(ast.dump(value.value) in allowed and value.conversion == -1
                     and (value.format_spec is None or isinstance(value.format_spec, ast.JoinedStr)
                          and all(isinstance(item, ast.Constant)
                                  for item in value.format_spec.values)),
                     "dynamic progress expression")
    native = ", ".join(f"{key}={value}" for key, value in zip(features, batch, strict=False))
    mapping = "{" + ", ".join(f"{key!r}: {value}"
                               for key, value in zip(features, batch, strict=False)) + "}"
    prediction = (f"{n['shared_forward']}({n['model']}, {{'features': {mapping}}}, {n['contract']})"
                  if shared else f"{n['model']}({native})")
    loss = (f"{n['shared_loss']}({n['prediction']}, {{'target': {n['labels']}}}, {n['contract']})"
            if shared else f"{n['criterion']}({n['prediction']}, {n['labels']})")
    clipping = ("pass" if shared else
                f"torch.nn.utils.clip_grad_norm_({n['model']}.parameters(), max_norm={clip!r})")
    checkpoint = ", ".join(f"{keys[role]!r}: {n[role]}.state_dict()"
                           for role in ("model", "optimizer", "scheduler", "diagnostics"))
    checkpoint += (f", {keys['rng_numpy']!r}: np.random.get_state(), "
                   f"{keys['rng_torch']!r}: torch.get_rng_state()")
    batch_node = epoch.body[3]
    assert isinstance(batch_node, ast.For) and isinstance(batch_node.body[-1], ast.If)
    finite = batch_node.body[-1]
    _require(len(finite.body) == 6, "unsupported finite-update body")
    counter = finite.body[-1]
    _require(isinstance(counter, ast.AugAssign) and isinstance(counter.value, ast.Call)
             and len(counter.value.args) == 1, "missing native row counter")
    assert isinstance(counter, ast.AugAssign) and isinstance(counter.value, ast.Call)
    count_name = _name(counter.value.args[0])
    _require(count_name in batch, "row counter is not tied to the native batch")
    moves = "\n".join(f"            {value} = {value}.to({n['device']}, non_blocking=True)"
                      for value in batch)
    restore = "\n".join(f"    {n[role]}.load_state_dict({n['checkpoint']}[{keys[role]!r}])"
                        for role in ("model", "optimizer", "scheduler", "diagnostics"))
    source = f"""with {n['diagnostics_class']}(
    {n['model']}, {n['optimizer']}, scaler=None, settings={n['settings']},
) as {n['diagnostics']}:
    for {n['epoch']} in range({epochs}):
        {n['model']}.train()
        {n['total_loss']} = 0.0
        {n['seen']} = 0
        for {', '.join(batch)} in {n['train_loader']}:
{moves}
            {n['optimizer']}.zero_grad(set_to_none=True)
            {n['prediction']} = {prediction}
            {n['loss']} = {loss}
            if torch.isfinite({n['loss']}):
                {n['loss']}.backward()
                {clipping}
                {n['optimizer']}.step()
                {n['diagnostics']}.after_update()
                {n['total_loss']} += {n['loss']}.item() * len({count_name})
                {n['seen']} += len({count_name})
            else:
                {n['diagnostics']}.after_update()
        {n['scheduler']}.step()
        {n['valid_prediction']} = {n['predict']}({n['model']}, {n['valid_loader']}, {n['device']})
        {n['score']} = {n['metric']}({n['valid_target']}, {n['valid_prediction']})
        {n['train_loss']} = {n['total_loss']} / max({n['seen']}, 1)
        if np.isfinite({n['score']}) and {n['score']} > {n['best_score']}:
            {n['best_score']} = {n['score']}
            {n['bad_epochs']} = 0
            torch.save({{{checkpoint}}}, {n['checkpoint_path']})
        else:
            {n['bad_epochs']} += 1
        {n['diagnostics']}.report(epoch={n['epoch']} + 1)
        {ast.unparse(print_statement)}
        if {n['bad_epochs']} >= {n['patience']}:
            break
    {n['checkpoint']} = torch.load(
        {n['checkpoint_path']}, map_location={n['device']}, weights_only=False)
{restore}
"""
    _same(block, source)


def _datasets(prep: ast.Module, later: ast.For | ast.If, n: dict[str, str],
              features: tuple[str, ...]) -> tuple[int, int, int, int, tuple[str, ...]]:
    loaders = {_assigned(node): node.value for node in prep.body
               if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
               and ast.unparse(node.value.func) == "DataLoader"}
    _require(len(loaders) == 3, "expected train, held-out and test loaders")
    n["test_loader"] = _one([name for name in loaders
                             if name not in {n["train_loader"], n["valid_loader"]}], "test loader")
    train = loaders[n["train_loader"]]
    options = {item.arg: item.value for item in train.keywords}
    n["batch_size"] = _name(options["batch_size"])
    branch = _value(prep.body, n["batch_size"])
    _require(isinstance(branch, ast.IfExp), "native batch requires an explicit CPU/CUDA choice")
    assert isinstance(branch, ast.IfExp)
    cpu = int(_literal(branch.orelse, integer=True))
    target = int(_literal(branch.body, integer=True))
    _same(ast.Expr(branch), f"{target} if {n['device']}.type == 'cuda' else {cpu}")
    workers = int(_literal(options["num_workers"], integer=True))
    n["pin_memory"] = _name(options["pin_memory"])
    _same(ast.Expr(_value(prep.body, n["pin_memory"])), f"{n['device']}.type == 'cuda'")
    valid = {item.arg: item.value for item in loaders[n["valid_loader"]].keywords}
    size = valid["batch_size"]
    _require(isinstance(size, ast.BinOp) and isinstance(size.op, ast.Mult),
             "held-out batch requires a literal native multiplier")
    assert isinstance(size, ast.BinOp)
    multiplier = int(_literal(size.right, integer=True))
    dataset_call = train.args[0]
    _require(isinstance(dataset_call, ast.Call), "loader dataset must be directly constructed")
    assert isinstance(dataset_call, ast.Call)
    n["dataset_class"] = _name(dataset_call.func)
    for role, factor, shuffle in (("train_loader", 1, True), ("valid_loader", multiplier, False),
                                  ("test_loader", multiplier, False)):
        call = loaders[n[role]]
        _require(len(call.args) == 1 and isinstance(call.args[0], ast.Call),
                 "unsupported loader dataset")
        data = call.args[0]
        assert isinstance(data, ast.Call)
        _require(ast.unparse(data.func) == n["dataset_class"]
                 and len(data.args) == len(features) + 1 and not data.keywords,
                 "dataset dropped or changed native feature fields")
        for feature, argument in zip(features, data.args[:-1], strict=True):
            n[role + ":" + feature] = _name(argument)
        if role != "test_loader":
            n[role + ":target"] = _name(data.args[-1])
        batch = n["batch_size"] if factor == 1 else f"{n['batch_size']} * {factor}"
        _same(ast.Expr(call), f"DataLoader({ast.unparse(data)}, batch_size={batch}, "
              f"shuffle={shuffle}, num_workers={workers}, pin_memory={n['pin_memory']})")
        _same(ast.Expr(_value(later.body, n[role])), ast.unparse(call))
    cls = _one([node for node in prep.body if isinstance(node, ast.ClassDef)
                and node.name == n["dataset_class"]], "dataset class")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    _require(len(methods) == len(cls.body) == 3
             and set(methods) == {"__init__", "__len__", "__getitem__"},
             "unsupported dataset methods or class effects")
    getitem = methods["__getitem__"]
    _require(len(getitem.body) == 1 and isinstance(getitem.body[0], ast.Return)
             and isinstance(getitem.body[0].value, ast.Tuple),
             "dataset must return an ordered tuple")
    assert isinstance(getitem.body[0], ast.Return)
    output = getitem.body[0].value
    assert isinstance(output, ast.Tuple)
    attrs = tuple(value.value.attr for value in output.elts
                  if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Attribute))
    _require(len(attrs) == len(features) + 1 and len(set(attrs)) == len(attrs),
             "dataset tuple must expose distinct native arrays and targets")
    self_name, index = (arg.arg for arg in getitem.args.args)
    _same(getitem, f"def __getitem__({self_name}, {index}):\n    return "
          + ", ".join(f"{self_name}.{attr}[{index}]" for attr in attrs))
    init = methods["__init__"]
    _require(len(init.args.args) == len(attrs) + 1, "dataset constructor arity differs")
    parameters = [arg.arg for arg in init.args.args[1:]]
    assignments = "\n".join(f"    {self_name}.{attr} = torch.from_numpy({arg}.astype(np.float32))"
                             for attr, arg in zip(attrs, parameters, strict=True))
    _same(init, f"def __init__({self_name}, {', '.join(parameters)}):\n{assignments}")
    length = methods["__len__"]
    _require(any(ast.dump(length) == ast.dump(ast.parse(
        f"def __len__({self_name}):\n    return len({self_name}.{attr})").body[0])
        for attr in attrs), "dataset length is not a native array length")
    return cpu, target, multiplier, workers, attrs


def _path_expression(node: ast.AST, path_key: str, fold: str | None = None) -> None:
    count = {"path": 0, "fold": 0}
    expected = ast.dump(ast.parse(f"_contract['paths'][{path_key!r}]", mode="eval").body)

    def visit(value: ast.AST) -> None:
        if ast.dump(value) == expected:
            count["path"] += 1
        elif isinstance(value, ast.Constant) and type(value.value) is str:
            _require(".." not in Path(value.value).parts and "\x00" not in value.value,
                     "output path can escape its bound directory")
        elif isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            visit(value.left)
            visit(value.right)
        elif isinstance(value, ast.JoinedStr):
            for part in value.values:
                visit(part)
        elif isinstance(value, ast.FormattedValue) and value.conversion == -1:
            _require(value.format_spec is None, "dynamic path format specifier")
            visit(value.value)
        elif isinstance(value, ast.Name) and fold is not None and value.id == fold:
            count["fold"] += 1
        else:
            raise ValueError("unsupported split-program binding: dynamic output path")

    visit(node)
    _require(count == {"path": 1, "fold": int(fold is not None)}, "unbound native output path")


def _bridge(pipeline: dict[str, ast.FunctionDef], submission: dict[str, Any],
            loader_path: Path, prep: Path, program: Path, n: dict[str, str],
            features: tuple[str, ...], rate: float, decay: float, epochs: int, clip: float) -> None:
    roles = {role: reference.split(":")[1] for role, reference in submission["pipeline"].items()}
    model = pipeline[roles["model"]]
    _require(len(model.body) == 1 and isinstance(model.body[0], ast.Return),
             "model bridge must be a direct native constructor")
    assert isinstance(model.body[0], ast.Return)
    expression = model.body[0].value
    assert isinstance(expression, ast.Call) and isinstance(expression.func, ast.Attribute)
    constructor = expression.func.value
    assert isinstance(constructor, ast.Call) and isinstance(constructor.func, ast.Attribute)
    n["original_alias"] = _name(constructor.func.value)
    ctx = model.args.args[0].arg
    _same(model, f"def {model.name}({ctx}):\n"
          f"    return {n['original_alias']}.{n['model_class']}().to({ctx}['device'])")
    collate = pipeline[roles["collate"]]
    args = [arg.arg for arg in collate.args.args]
    buffer = _assigned(collate.body[0])
    mapping = "{" + ", ".join(f"{key!r}: {buffer}[{index}]"
                               for index, key in enumerate(features)) + "}"
    _same(collate, f"def {collate.name}({', '.join(args)}):\n"
          f"    {buffer} = default_collate({args[0]})\n"
          f"    return {{'features': {mapping}, 'target': {buffer}[-1]}}")
    optimizer = pipeline[roles["optimizer"]]
    model_arg, context_arg = (arg.arg for arg in optimizer.args.args)
    variable = _assigned(optimizer.body[0])
    hook = optimizer.body[2]
    _require(isinstance(hook, ast.FunctionDef),
             "gradient clipping must be the native pre-step hook")
    assert isinstance(hook, ast.FunctionDef)
    signature = ", ".join(arg.arg for arg in hook.args.args)
    source = f"""def {optimizer.name}({model_arg}, {context_arg}):
    {variable} = torch.optim.AdamW({model_arg}.parameters(), lr={rate!r}, weight_decay={decay!r})
    {context_arg}['scheduler'] = torch.optim.lr_scheduler.CosineAnnealingLR(
        {variable}, T_max={epochs})
    def {hook.name}({signature}):
        torch.nn.utils.clip_grad_norm_({model_arg}.parameters(), max_norm={clip!r})
    {variable}.register_step_pre_hook({hook.name})
    return {variable}
"""
    _same(optimizer, source)
    entrypoint = submission["entrypoint"].split(":")[1]
    train = pipeline[entrypoint]
    state, ctx = (arg.arg for arg in train.args.args)
    values = _assigned(train.body[0])
    assert isinstance(train.body[0], ast.Assign)
    prepare = train.body[0].value
    assert isinstance(prepare, ast.Call)
    prepare_name = _name(prepare.func)
    loader = submission["workflow"]["native_program"]["loader"]["symbol"]
    _same(train, f"def {entrypoint}({state}, {ctx}):\n"
          f"    {values} = {prepare_name}({ctx})\n"
          f"    {values}.update({n['model']}={state}.model, {n['optimizer']}={state}.optimizer, "
          f"{n['scheduler']}={ctx}['scheduler'], {n['shared_forward']}={roles['forward']}, "
          f"{n['shared_loss']}={roles['loss']})\n"
          f"    {loader}({program.name!r}, {values})")
    # The preparation helper is pinned but not certified here. Its entire body,
    # imported dependencies, CSV provenance and RNG chronology still need evidence.
    _require(prepare_name in pipeline and prep.name != program.name
             and loader_path.name in {Path(item["path"]).name for item in submission["code_files"]},
             "preparation bridge is not declared")


def _class_codes(trees: dict[str, ast.Module], hashes: dict[str, str], loader: Path,
                 submission: dict[str, Any],
                 n: dict[str, str]) -> dict[str, dict[str, str]]:
    imports = [alias for node in trees[str(loader)].body if isinstance(node, ast.Import)
               for alias in node.names if (alias.asname or alias.name) == n["original_alias"]]
    original = _one(imports, "native model import")
    _require("." not in original.name, "native class must come from one pinned local module")
    path = loader.with_name(original.name + ".py")
    _require(str(path) in hashes, "native model module is not pinned")
    binding = submission["workflow"]["native_program"]
    prep = Path(binding["preparation_program"]["path"])
    result = {}
    for role, source, class_name in (("model", path, n["model_class"]),
                                      ("dataset", prep, n["dataset_class"])):
        cls = _one([node for node in trees[str(source)].body
                    if isinstance(node, ast.ClassDef) and node.name == class_name], role + " class")
        reference = _one([node for node in trees[str(prep)].body
                          if isinstance(node, ast.ClassDef) and node.name == class_name],
                         "preparation " + role + " class")
        _require(ast.dump(cls) == ast.dump(reference),
                 "native/preparation class definitions differ")
        code, _ = _compiled(source, hashes[str(source)])
        compiled_class = _one([item for item in code.co_consts
                               if isinstance(item, CodeType) and item.co_name == class_name],
                              "compiled " + role + " class")
        methods = {item.co_name: _code_sha256(item) for item in compiled_class.co_consts
                   if isinstance(item, CodeType)}
        required = {"__init__", "forward"} if role == "model" else {
            "__init__", "__len__", "__getitem__"}
        _require(required <= set(methods), "missing native class methods")
        result[role] = {name: methods[name] for name in required}
    code, _ = _compiled(loader, hashes[str(loader)])
    optimizer_name = submission["pipeline"]["optimizer"].split(":")[1]
    optimizer = _one([item for item in code.co_consts
                      if isinstance(item, CodeType) and item.co_name == optimizer_name],
                     "compiled optimizer bridge")
    hook = _one([item for item in optimizer.co_consts if isinstance(item, CodeType)],
                "compiled native clipping hook")
    result["optimizer_hook"] = {"code": _code_sha256(hook)}
    prep_code, _ = _compiled(prep, hashes[str(prep)])
    prep_model = _one([item for item in prep_code.co_consts if isinstance(item, CodeType)
                       and item.co_name == n["model_class"]], "prepared model class")
    result["prepared_model"] = {item.co_name: _code_sha256(item)
                                for item in prep_model.co_consts
                                if isinstance(item, CodeType)
                                and item.co_name in {"__init__", "forward"}}
    result["helpers"] = {item.co_name: _code_sha256(item) for item in prep_code.co_consts
                          if isinstance(item, CodeType)
                          and item.co_name in {n["predict"], n["metric"]}}
    _require(set(result["helpers"]) == {n["predict"], n["metric"]},
             "native predictor/metric definitions are not directly pinned")
    return result


def _stable_symbols(tree: ast.Module, names: set[str]) -> None:
    origins = {"torch": "torch", "np": "numpy", "Path": "pathlib.Path",
               "GroupKFold": "sklearn.model_selection.GroupKFold",
               "GroupShuffleSplit": "sklearn.model_selection.GroupShuffleSplit",
               "nn": "torch.nn",
               "DataLoader": "torch.utils.data.DataLoader",
               "default_collate": "torch.utils.data.default_collate"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound in names:
                    origin = ((node.module + "." if node.module else "") + alias.name
                              if isinstance(node, ast.ImportFrom) else alias.name)
                    _require(origin == origins.get(bound), "unexpected library import origin")
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _require(node.id not in names, "rebound library or grammar symbol: " + node.id)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            _require(node.name not in names, "shadowed library or grammar definition")
        if isinstance(node, ast.arg):
            _require(node.arg not in names, "shadowed library or grammar argument")
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            base: ast.AST = node
            while isinstance(base, ast.Attribute):
                base = base.value
            _require(not isinstance(base, ast.Name) or base.id not in names,
                     "mutated library or grammar object")


def _role_calls(block: ast.With, n: dict[str, str]) -> list[tuple[str, ast.Call]]:
    functions = {f"{n[role]}.{operation}": label for role, operation, label in (
        ("model", "train", "training_mode"), ("optimizer", "step", "optimizer_step"),
        ("loss", "backward", "backward"), ("scheduler", "step", "scheduler"),
        ("model", "load_state_dict", "restore_model"),
        ("optimizer", "load_state_dict", "restore_optimizer"),
        ("scheduler", "load_state_dict", "restore_scheduler"),
        ("diagnostics", "load_state_dict", "restore_diagnostics"))}
    functions.update({n["shared_forward"]: "forward", n["model"]: "forward",
                      n["shared_loss"]: "loss", n["criterion"]: "loss",
                      "torch.save": "checkpoint_save", "torch.load": "checkpoint_load",
                      n["predict"]: "validation_prediction", n["metric"]: "validation_metric"})
    return [(functions[ast.unparse(node.func)], node) for node in ast.walk(block)
            if isinstance(node, ast.Call) and ast.unparse(node.func) in functions]


def _observer_sites(tree: ast.Module, path: Path, first: ast.With, later: ast.With | None,
                    names: dict[str, str]) -> tuple[dict[str, Any], ...]:
    sites = {id(node): (role, node) for block in (first, later) if block is not None
             for role, node in _role_calls(block, names)}
    training_nodes = set(ast.walk(first))
    assignments = {id(node.value): _assigned(node) for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name)}
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call):
                continue
            function = ast.unparse(node.func)
            if function == names["predict"]:
                _require(len(node.args) == 3 and not node.keywords,
                         "unsupported native prediction call")
                loader = _name(node.args[1])
                _require(loader in {names["valid_loader"], names["test_loader"]}
                         and _name(node.args[0]) == names["model"]
                         and _name(node.args[2]) == names["device"],
                         "native prediction uses another model/loader/device")
                role = "validation_predict" if loader == names["valid_loader"] else "test_predict"
                sites[id(node)] = (role, node)
            elif function == names["metric"]:
                _require(len(node.args) == 2 and not node.keywords, "unsupported metric call")
                if later is None and node not in training_nodes:
                    role = "final_metric"
                    _require(_name(node.args[0]) == names["valid_target"],
                             "final holdout metric changed its actual targets")
                    prediction = _name(node.args[1])
                    _same(ast.Expr(_value(tree.body, prediction)),
                          f"{names['predict']}({names['model']}, {names['valid_loader']}, "
                          f"{names['device']})")
                else:
                    role = ("validation_metric" if _name(node.args[0]) == names["valid_target"]
                            else "final_metric")
                    if role == "final_metric":
                        _require(_name(node.args[0]) == names["targets"],
                                 "final metric is not bound to full population targets")
                sites[id(node)] = (role, node)
            elif function == names["output_frame"] + ".to_csv":
                sites[id(node)] = ("output", node)
    result = []
    for role, node in sites.values():
        item = _span(path, node, role)
        item.update(call=ast.unparse(node.func), target=assignments.get(id(node)))
        result.append(item)
    return tuple(result)
