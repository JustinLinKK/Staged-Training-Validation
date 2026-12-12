"""Small CPU estimator illustrating shared hooks; CSV rows are synthetic demo data."""

import csv

import numpy as np


def dataset(context):
    with open(context["resources"]["rows"], newline="") as stream:
        return list(csv.DictReader(stream))


def transform(sample, context):
    return float(sample["x"]), float(sample["y"])


def collate(samples, context):
    return {"features": {"x": np.asarray([[x] for x, _ in samples])},
            "target": np.asarray([y for _, y in samples])}


def model(context):
    return {"mean": None}


def fit(model, batch, context):
    model["mean"] = float(batch["target"].mean())


def predict(model, batch, context):
    return np.full(len(batch["features"]["x"]), model["mean"])


def train(state, context):
    """Example entrypoint consumes the same prepared state as the checker."""
    return predict(state.model, state.batch, context)
