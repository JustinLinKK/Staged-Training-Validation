"""Read-boundary sampling for declared real-data startup contracts."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from typing import Any
from unittest.mock import patch


def cached_preparation(function: Any) -> Any:
    @wraps(function)
    def prepare(context: dict[str, Any]) -> Any:
        if not context.get("bounded_startup"):
            return function(context)
        key = "_prepared_bounded"
        if key not in context:
            context[key] = function(context)
        return context[key]
    return prepare


@contextmanager
def bounded_preparation(context: dict[str, Any], evidence: dict[str, Any]) -> Iterator[None]:
    declaration = context.get("_bounded_startup_contract",
                              context["parameters"].get("bounded_startup"))
    if (not context.get("bounded_startup") or not context.get("reduced_workload", True)
            or not declaration):
        yield
        return
    from model_preflight.execution.startup_pipeline import StartupFailure, _save_progress

    if declaration.get("unsupported_reason"):
        raise StartupFailure("RUN002", declaration["unsupported_reason"],
                             "contract", "INCONCLUSIVE")
    import pandas as pd  # type: ignore[import-untyped]
    import sklearn.model_selection as splitting  # type: ignore[import-untyped]

    train_count = int(declaration.get("training_records", 1))
    validation_count = int(declaration.get("validation_records", 1))
    sampling = evidence.setdefault("sample", {
        "initial_records": 1, "minimum_reasons": declaration.get("minimum_reasons", []),
        "reads": [], "selection_before_transform": True,
    })
    context["sample_evidence"] = sampling
    original_read = pd.read_csv
    original_split = splitting.train_test_split
    original_group_split = splitting.GroupShuffleSplit.split
    original_stratified_split = splitting.StratifiedShuffleSplit.split
    original_walk = os.walk
    read_cache: dict[str, Any] = {}
    cached_reads: list[str] = []
    context["_bounded_cached_csv_reads"] = lambda: tuple(cached_reads)
    sampled_classes = None

    def read_csv(path: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal sampled_classes, train_count, validation_count
        try:
            resolved = str(Path(path).resolve())
        except TypeError:
            raise StartupFailure("RUN002", "bounded CSV preparation requires a file path",
                                 "contract", "INCONCLUSIVE") from None
        if resolved in read_cache:
            cached_reads.append(resolved)
            sampling["reads"].append({"path": resolved, "reused_preparation": True})
            return read_cache[resolved].copy()
        if kwargs.get("iterator") or kwargs.get("chunksize"):
            raise StartupFailure("RUN002", "contract already supplies a streaming CSV reader",
                                 "contract", "INCONCLUSIVE")
        name = Path(resolved).name
        training = name in declaration.get("training_files", ["train.csv", "train_labels.csv"])
        wanted = train_count + validation_count if training else 1
        group_columns = declaration.get("group_columns", []) if training else []
        if group_columns:
            wanted = 2 * max(train_count, validation_count)
        quantiles = declaration.get("quantile_stratification") if training else None
        label = declaration.get("class_column") if training else None
        per_class = int(declaration.get("records_per_class", 0)) if label else 0
        options = dict(kwargs, chunksize=1)
        if options.get("nrows") is not None:
            limit = int(declaration.get("maximum_metadata_records", 512)) if quantiles else wanted
            options["nrows"] = min(int(options["nrows"]), max(limit, 1))
        frames: list[Any] = []
        indices = []
        classes: dict[str, int] = {}
        groups: set[tuple[str, ...]] = set()
        quantile_counts = None
        quantile_q = None
        scanned = 0
        with original_read(path, *args, **options) as reader:
            for index, frame in enumerate(reader):
                scanned += len(frame)
                if scanned > int(declaration.get("maximum_metadata_records", 512)):
                    sampling["incomplete_read"] = {
                        "path": resolved, "metadata_rows_scanned": scanned,
                        "selected_records": len(frames), "validity": "MINIMUM_NOT_REACHED"}
                    _save_progress(evidence)
                    raise StartupFailure("RUN002", "bounded metadata sampling did not satisfy "
                                         "the declared class/group minimum within its record limit",
                                         "contract", "INCONCLUSIVE")
                if group_columns:
                    group = tuple(str(frame[column].fillna('').iloc[0]) for column in group_columns)
                    if group in groups:
                        continue
                    groups.add(group)
                if label:
                    if label not in frame:
                        raise StartupFailure("RUN002", "declared sample class column is missing: "
                                             + label, "contract", "INCONCLUSIVE")
                    value = str(frame[label].iloc[0])
                    if classes.get(value, 0) >= per_class:
                        continue
                    classes[value] = classes.get(value, 0) + 1
                frames.append(frame)
                indices.append(index)
                if quantiles and len(frames) >= wanted:
                    values = pd.concat(frames, ignore_index=True)[quantiles["column"]]
                    quantile_q = quantiles.get("q")
                    rule = quantiles.get("q_rule")
                    if rule:
                        low, high = rule.get("minimum"), rule.get("maximum")
                        if (type(low) is not int or type(high) is not int
                                or not 2 <= low <= high <= 512):
                            raise StartupFailure("RUN002", "invalid bounded quantile rule",
                                                 "contract", "INCONCLUSIVE")
                        if rule.get("kind") == "records_per_bin":
                            divisor = rule.get("divisor")
                            if type(divisor) is not int or divisor < 1:
                                raise StartupFailure("RUN002", "invalid quantile divisor",
                                                     "contract", "INCONCLUSIVE")
                            size = len(values) // divisor
                        elif rule.get("kind") == "unique_values":
                            size = values.nunique(dropna=False)
                        else:
                            raise StartupFailure("RUN002", "unsupported bounded quantile rule",
                                                 "contract", "INCONCLUSIVE")
                        quantile_q = min(high, max(low, size))
                    if quantiles.get("rank_method") == "first":
                        values = values.rank(method="first")
                    elif quantiles.get("rank_method") is not None:
                        raise StartupFailure("RUN002", "unsupported quantile rank method",
                                             "contract", "INCONCLUSIVE")
                    bins = pd.qcut(values, q=quantile_q, labels=False,
                                   duplicates=quantiles.get("duplicates", "drop"))
                    quantile_counts = pd.Series(bins).value_counts()
                    if (quantile_counts.empty or bins.isna().any()
                            or quantile_counts.min() < quantiles.get("minimum_per_bin", 2)):
                        continue
                    train_count = max(train_count, len(quantile_counts))
                    validation_count = max(validation_count, len(quantile_counts))
                    wanted = train_count + validation_count
                if len(frames) >= wanted and (not label or len(classes) >= 2
                                             and min(classes.values()) >= per_class):
                    break
        if not frames or len(frames) < wanted:
            raise StartupFailure("RUN002", "real data did not provide the declared minimal "
                                 "startup sample", "coverage", "INCONCLUSIVE")
        result = pd.concat(frames, ignore_index=True)
        read_cache[resolved] = result
        if label:
            sampled_classes = result[label].to_numpy()
        if quantiles:
            if (quantile_counts is None or quantile_counts.empty
                    or quantile_counts.min() < quantiles.get("minimum_per_bin", 2)):
                raise StartupFailure("RUN002", "real metadata did not satisfy the original "
                                     "quantile-stratification minimum", "contract", "INCONCLUSIVE")
            sampling["quantile_stratification"] = {
                **quantiles, "evaluated_q": quantile_q, "observed_bin_counts": {
                    str(key): int(value) for key, value in quantile_counts.items()},
                "training_split_records": train_count,
                "validation_split_records": validation_count}
        sampling["reads"].append({"path": resolved, "row_indices": indices,
                                  "records": len(result), "metadata_rows_scanned": scanned,
                                  "role": "training_and_validation" if training else "auxiliary",
                                  "selection_before_transform": True,
                                  "class_counts": classes})
        _save_progress(evidence)
        return result.copy()

    def walk(top: Any, *args: Any, **kwargs: Any) -> Any:
        declaration_view = declaration.get("directory_sampling")
        if not declaration_view:
            yield from original_walk(top, *args, **kwargs)
            return
        resources = context.get("resources", {})
        directory = resources.get(declaration_view.get("directory_resource"))
        csv = resources.get(declaration_view.get("csv_resource"))
        if not directory or not csv or declaration_view.get("suffix") != ".npy":
            raise StartupFailure("RUN002", "invalid directory sampling resources",
                                 "contract", "INCONCLUSIVE")
        if Path(top).resolve() != Path(directory).resolve():
            yield from original_walk(top, *args, **kwargs)
            return
        labels = read_csv(csv)
        column = declaration_view.get("id_column")
        if column not in labels:
            raise StartupFailure("RUN002", "directory sampling ID column is missing",
                                 "contract", "INCONCLUSIVE")
        identifiers = set(labels[column].astype(str))
        observed: set[str] = set()
        for root, directories, files in original_walk(top, *args, **kwargs):
            selected = [name for name in files
                        if name.endswith(".npy") and name[:-4] in identifiers]
            observed.update(name[:-4] for name in selected)
            yield root, directories, selected
        sampling.setdefault("directory_views", []).append({
            "path": str(Path(directory).resolve()), "csv": str(Path(csv).resolve()),
            "id_column": column, "selected_ids": sorted(identifiers),
            "observed_ids": sorted(observed), "selection_before_array_read": True})
        if observed != identifiers:
            raise StartupFailure("RUN002", "sampled labels lack matching directory IDs",
                                 "coverage", "INCONCLUSIVE")

    def train_test_split(*arrays: Any, **kwargs: Any) -> Any:
        options = dict(kwargs, train_size=train_count, test_size=validation_count)
        if sampled_classes is not None and len(arrays[0]) == len(sampled_classes):
            options["stratify"] = sampled_classes
            sampling["split_adjustment"] = "Both real classes retained in each bounded split."
        if len(arrays[0]) < train_count + validation_count:
            raise StartupFailure("RUN002", "an additional split needs more startup records; "
                                 "nested validation is outside bounded startup",
                                 "contract", "INCONCLUSIVE")
        return original_split(*arrays, **options)

    def group_split(splitter: Any, X: Any, y: Any = None, groups: Any = None) -> Any:
        import numpy as np

        available = len(np.unique(groups))
        if available < 2:
            raise StartupFailure("RUN002", "minimal sample has fewer than two real split groups",
                                 "coverage", "INCONCLUSIVE")
        heldout = min(validation_count, available - 1)
        bounded = splitting.GroupShuffleSplit(n_splits=1, test_size=heldout,
                                              random_state=splitter.random_state)
        return original_group_split(bounded, X, y, groups)

    def stratified_split(splitter: Any, X: Any, y: Any = None, groups: Any = None) -> Any:
        if ("quantile_stratification" not in sampling
                or type(splitter.n_splits) is not int or splitter.n_splits < 1):
            yield from original_stratified_split(splitter, X, y, groups)
            return
        from sklearn.model_selection._split import (  # type: ignore[import-untyped]
            _validate_shuffle_split,
        )

        # Validate the original controls before replacing their sample-dependent sizes.
        _validate_shuffle_split(len(X), splitter.test_size, splitter.train_size,
                                default_test_size=splitter._default_test_size)
        bounded = splitting.StratifiedShuffleSplit(
            n_splits=1, train_size=train_count, test_size=validation_count,
            random_state=splitter.random_state)
        sampling.setdefault("split_controls", []).append({
            "splitter": "StratifiedShuffleSplit", "original_n_splits": splitter.n_splits,
            "tested_n_splits": 1, "original_train_size": splitter.train_size,
            "original_test_size": splitter.test_size, "tested_train_size": train_count,
            "tested_test_size": validation_count, "splits_executed": 1,
            "reason": "retain every observed quantile stratum in each bounded split"})
        yield next(original_stratified_split(bounded, X, y, groups))

    with (patch.object(pd, "read_csv", read_csv), patch.object(os, "walk", walk),
          patch.object(splitting, "train_test_split", train_test_split),
          patch.object(splitting.GroupShuffleSplit, "split", group_split),
          patch.object(splitting.StratifiedShuffleSplit, "split", stratified_split),
          ExitStack() as stack):
        for name in ("KFold", "StratifiedKFold", "GroupKFold", "StratifiedGroupKFold"):
            cls = getattr(splitting, name)
            original = cls.split

            def first_split(function: Any, identity: str) -> Any:
                @wraps(function)
                def split(instance: Any, *args: Any, **kwargs: Any) -> Any:
                    original_count = instance.n_splits
                    if original_count >= 2:
                        instance.n_splits = 2
                    sampling.setdefault("split_controls", []).append({
                        "splitter": identity, "original_n_splits": original_count,
                        "tested_n_splits": instance.n_splits, "splits_executed": 1})
                    yield next(function(instance, *args, **kwargs))
                return split

            stack.enter_context(patch.object(cls, "split", first_split(original, name)))
        yield
