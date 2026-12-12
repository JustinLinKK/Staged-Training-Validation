"""Use supported constructor controls for the active reduced CPU configuration."""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from enum import Enum
from functools import wraps
from typing import Any
from unittest.mock import patch

LIMITS = {"n_estimators": 1, "max_iter": 1, "iterations": 1, "num_iterations": 1,
          "num_boost_round": 1, "max_depth": 2, "num_leaves": 4, "n_jobs": 1,
          "num_workers": 0, "epochs": 1, "num_epochs": 1, "num_train_epochs": 1,
          "n_neighbors": 1}


def _reduced(name: str, value: Any) -> Any:
    if name == "n_jobs" and value is None:
        return 1
    if name == "max_depth" and value is None:
        return LIMITS[name]
    if type(value) is not int:
        return value
    if name == "n_jobs":
        return value if value == 0 else 1
    if name in LIMITS and value > 0:
        return min(value, LIMITS[name])
    return value


@contextmanager
def startup_reductions(submission: dict[str, Any], context: dict[str, Any],
                       evidence: dict[str, Any]) -> Iterator[None]:
    if not context.get("bounded_startup") or not context.get("reduced_workload", True):
        yield
        return
    declaration = submission["settings"]["parameters"].get("bounded_startup", {})
    context["_bounded_startup_contract"] = declaration
    original_parameters = {
        name: value for name, value in submission["settings"]["parameters"].items()
        if name != "bounded_startup"}
    tested_parameters = {name: _reduced(name, value)
                         for name, value in original_parameters.items()}
    # Coupled neural dimensions require an explicit supported configuration override.
    # Arbitrary tensor dimensions and output class counts are never remapped.
    tested_parameters.update(declaration.get("model_overrides", {}))
    context["parameters"] = tested_parameters
    context["settings"] = {**context["settings"], "parameters": tested_parameters}
    evidence["configuration"] = {
        "scope": "recorded reduced startup configuration",
        "original_parameters": original_parameters, "tested_parameters": tested_parameters,
        "startup_model_controls": declaration.get("startup_model_controls", []),
        "constructor_reductions": [], "step_limits": {
            "optimizer_updates": 1 if submission["kind"] == "pytorch" else 0,
            "fit_calls_per_estimator": 1 if submission["kind"] == "cpu" else 0,
            "validation_batches": 1, "epochs": 0, "cross_validation": 0,
            "complete_data_refit": 0, "prediction_export": 0},
        "neural_dimensions": "Original constructor dimensions retained unless supported "
                             "model_overrides are declared; no unrelated model substitution.",
    }
    declared = {item["name"].lower() for item in submission.get("dependencies", [])}
    modules = (["sklearn.ensemble", "sklearn.linear_model", "sklearn.svm",
                "sklearn.tree", "sklearn.neural_network", "sklearn.neighbors"]
               if (submission["kind"] == "cpu" or "scikit-learn" in declared)
               and importlib.util.find_spec("sklearn") is not None else [])
    modules += [name for name in ("lightgbm", "xgboost", "catboost") if name in declared]
    patched = set()
    with ExitStack() as stack:
        if submission["kind"] == "pytorch":
            import torch.hub
            from torch.utils.data import DataLoader

            original_loader = DataLoader.__init__
            loader_signature = inspect.signature(original_loader)

            @wraps(original_loader)
            def initialize_loader(self: Any, *args: Any, **kwargs: Any) -> None:
                bound = loader_signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                original = bound.arguments["batch_size"]
                requested = context.get("batch_size", 1)
                if (bound.arguments["batch_sampler"] is None
                        and type(original) is int and original > 0
                        and type(requested) is int and requested > 0):
                    bound.arguments["batch_size"] = min(original, requested)
                tested = bound.arguments["batch_size"]
                if tested != original:
                    evidence["configuration"]["constructor_reductions"].append({
                        "constructor": "torch.utils.data.DataLoader",
                        "original": {"batch_size": original}, "tested": {"batch_size": tested},
                        "drop_last": bound.arguments["drop_last"],
                        "reason": "couple the original loader to the bounded startup batch; "
                                  "scheduler lengths derive from that loader"})
                original_loader(*bound.args, **bound.kwargs)

            stack.enter_context(patch.object(DataLoader, "__init__", initialize_loader))

            constructors = [(torch.hub, "load")]
            if "timm" in declared:
                constructors.append((importlib.import_module("timm"), "create_model"))
            if "torchvision" in declared:
                module = importlib.import_module("torchvision.models")
                constructors.extend((module, name) for name, value in vars(module).items()
                                    if inspect.isfunction(value)
                                    and "weights" in inspect.signature(value).parameters)
            for module, name in constructors:
                function = getattr(module, name)
                signature = inspect.signature(function)
                weights_type = (module.get_model_weights(function)
                                if module.__name__ == "torchvision.models" else None)

                def without_pretraining(function: Any, signature: Any, identity: str,
                                        weights_type: Any) -> Any:
                    @wraps(function)
                    def construct(*args: Any, **kwargs: Any) -> Any:
                        bound = signature.bind(*args, **kwargs)
                        bound.apply_defaults()
                        mappings = [bound.arguments]
                        mappings += [bound.arguments[key] for key, parameter in
                                     signature.parameters.items()
                                     if parameter.kind == inspect.Parameter.VAR_KEYWORD]
                        original, tested = {}, {}
                        for mapping in mappings:
                            for control in ("pretrained", "weights"):
                                value = mapping.get(control)
                                if control == "pretrained" and value is True:
                                    reduced = False
                                elif control == "weights" and weights_type is not None and (
                                        isinstance(value, weights_type)
                                        or isinstance(value, str) and value == "DEFAULT"):
                                    reduced = None
                                else:
                                    continue
                                original[control] = str(value) if isinstance(value, Enum) else value
                                tested[control] = reduced
                                mapping[control] = reduced
                        if original:
                            evidence["configuration"]["constructor_reductions"].append({
                                "constructor": identity, "original": original, "tested": tested,
                                "reason": "omit optional pretrained weights before allocation"})
                        return function(*bound.args, **bound.kwargs)
                    return construct

                stack.enter_context(patch.object(module, name, without_pretraining(
                    function, signature, f"{module.__name__}.{name}", weights_type)))
        for name in modules:
            module = importlib.import_module(name)
            for cls in vars(module).values():
                if (not inspect.isclass(cls) or cls in patched
                        or cls.__module__.split('.')[0] not in {
                            'sklearn', 'lightgbm', 'xgboost', 'catboost'}):
                    continue
                constructor = cls.__init__
                try:
                    signature = inspect.signature(constructor)
                except (TypeError, ValueError):
                    continue
                names = set(signature.parameters) & set(LIMITS)
                if not names:
                    continue
                patched.add(cls)

                def wrapper(function: Any, parameters: Any, controls: set[str],
                            identity: str) -> Any:
                    @wraps(function)
                    def initialize(self: Any, *args: Any, **kwargs: Any) -> Any:
                        bound = parameters.bind(self, *args, **kwargs)
                        supplied = set(bound.arguments)
                        bound.apply_defaults()
                        original, tested = {}, {}
                        selected_controls = set(controls)
                        if identity.startswith("catboost"):
                            aliases = {"iterations", "n_estimators", "num_iterations",
                                       "num_boost_round"}
                            selected = sorted(supplied & aliases)
                            selected_controls -= aliases - {
                                selected[0] if selected else "iterations"}
                        for control in sorted(selected_controls):
                            value = bound.arguments[control]
                            reduced = _reduced(control, value)
                            if control == "iterations" and value is None:
                                reduced = 1
                            original[control], tested[control] = value, reduced
                            bound.arguments[control] = reduced
                        evidence["configuration"]["constructor_reductions"].append({
                            "constructor": identity, "original": original, "tested": tested})
                        return function(*bound.args, **bound.kwargs)
                    return initialize

                stack.enter_context(patch.object(cls, "__init__", wrapper(
                    constructor, signature, names, f"{cls.__module__}.{cls.__qualname__}")))
        if "scikit-learn" in declared:
            from sklearn.decomposition import TruncatedSVD  # type: ignore[import-untyped]

            original_fit = TruncatedSVD.fit_transform

            @wraps(original_fit)
            def fit_transform(estimator: Any, X: Any, *args: Any, **kwargs: Any) -> Any:
                original = estimator.n_components
                if type(original) is int and original > 0:
                    estimator.n_components = min(original, 8, max(1, min(X.shape) - 1))
                evidence["configuration"]["constructor_reductions"].append({
                    "constructor": "sklearn.decomposition.TruncatedSVD",
                    "original": {"n_components": original},
                    "tested": {"n_components": estimator.n_components},
                    "reason": "sampled feature matrix dimensions; changed before factor "
                              "allocation"})
                return original_fit(estimator, X, *args, **kwargs)

            stack.enter_context(patch.object(TruncatedSVD, "fit_transform", fit_transform))
        yield


@contextmanager
def model_dimensions(state: Any, context: dict[str, Any]) -> Iterator[None]:
    """Keep supported constructor input dimensions coupled to the sampled features."""
    if not context.get("bounded_startup") or not context.get("reduced_workload", True):
        yield
        return
    import torch

    aliases = {"question": ("q_dim", "question_dim"), "q": ("q_dim", "question_dim"),
               "answer": ("a_dim", "answer_dim"), "a": ("a_dim", "answer_dim"),
               "title": ("title_dim",), "body": ("body_dim",),
               "metadata": ("meta_dim", "metadata_dim", "categorical_dim"),
               "meta": ("meta_dim", "metadata_dim"),
               "categorical": ("categorical_dim", "meta_dim")}
    dimensions, original_dimensions = {}, {}
    floating, original_floating = [], []
    original_shapes = context.get("_bounded_startup_contract", {}).get(
        "original_feature_shapes", {name: value["shape"] for name, value in
                                    state.submission["inputs"]["features"].items()})
    for name, value in state.batch["features"].items():
        if getattr(value, "ndim", 0) != 2 or not getattr(value.dtype, "is_floating_point", False):
            continue
        label = name.removesuffix("_features")
        original_width = original_shapes.get(name, [None, None])[-1]
        if (name != "residual_logits"
                and label not in {"metadata", "meta", "categorical", "tabular"}):
            floating.append(value.shape[-1])
            original_floating.append(original_width)
        for parameter in aliases.get(label, ()):
            dimensions[parameter] = value.shape[-1]
            original_dimensions[parameter] = original_width
    if floating and len(set(floating)) == 1:
        dimensions["feature_dim"] = floating[0]
        if len(set(original_floating)) == 1:
            original_dimensions["feature_dim"] = original_floating[0]
    parameters = context["parameters"]
    for name in set(dimensions) & set(parameters):
        if (type(original_dimensions.get(name)) is int
                and type(parameters[name]) is int
                and parameters[name] == original_dimensions[name]):
            parameters[name] = dimensions[name]
    context["settings"]["parameters"] = parameters
    configuration = state.evidence.setdefault("configuration", {"constructor_reductions": []})
    configuration["observed_input_dimensions"] = dimensions
    configuration["tested_parameters"] = dict(parameters)
    declared_files = {item["path"] for item in state.submission["code_files"]}
    patched = set()
    with ExitStack() as stack:
        for module in tuple(sys.modules.values()):
            if getattr(module, "__file__", None) not in declared_files:
                continue
            for cls in tuple(vars(module).values()):
                if (not inspect.isclass(cls) or cls in patched
                        or not issubclass(cls, torch.nn.Module)
                        or inspect.getsourcefile(cls) not in declared_files):
                    continue
                constructor = cls.__init__
                signature = inspect.signature(constructor)
                overrides = {name: value for name, value in dimensions.items()
                             if name in signature.parameters}
                if not overrides:
                    continue
                patched.add(cls)

                def wrapper(function: Any, controls: dict[str, int], signature: Any,
                            identity: str) -> Any:
                    @wraps(function)
                    def initialize(self: Any, *args: Any, **kwargs: Any) -> Any:
                        if sys._getframe(1).f_code.co_name not in {
                                "model", "build_model", "make_model"}:
                            return function(self, *args, **kwargs)
                        bound = signature.bind(self, *args, **kwargs)
                        bound.apply_defaults()
                        selected = {name: value for name, value in controls.items()
                                    if bound.arguments[name] == original_dimensions.get(name)
                                    and type(bound.arguments[name]) is int
                                    and type(original_dimensions.get(name)) is int}
                        original = {name: bound.arguments[name] for name in selected}
                        bound.arguments.update(selected)
                        configuration["constructor_reductions"].append({
                            "constructor": identity, "original": original, "tested": selected,
                            "reason": "coupled to observed sampled feature dimensions"})
                        return function(*bound.args, **bound.kwargs)
                    return initialize

                stack.enter_context(patch.object(cls, "__init__", wrapper(
                    constructor, overrides, signature, f"{cls.__module__}.{cls.__qualname__}")))
        yield
