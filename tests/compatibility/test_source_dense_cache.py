"""A declared candidate memory cap must catch an oversized dense-cache risk."""

import json
import subprocess

import pytest
from Preflight_checker.plugin import DockerStaticChecker, check_request

DENSE_SOURCE = """
import numpy as np

MAX_TRAIN = 30000

def build_cache(df, root):
    n = len(df)
    images = np.empty((n, 3, 160, 160), dtype=np.float16)
    for row in df:
        images[row.index] = np.load(root / row.name)
    return images

def main(train_df, root):
    train_df = train_df.sample(n=MAX_TRAIN)
    return build_cache(train_df, root)
"""

LIST_STACK_SOURCE = """
import numpy as np

MAX_TRAIN = 14000
OUT_H = 256
OUT_W = 256

def _prep_one(path):
    return np.load(path)

def prefetch_batches(paths):
    def work(chunk):
        arrs = np.zeros((len(chunk), 3, OUT_H, OUT_W), dtype=np.float16)
        for j, path in enumerate(chunk):
            arrs[j] = _prep_one(path)
        return arrs
    for chunk in paths:
        yield work(chunk)

def cache_ids(ids):
    xs = []
    for arrs in prefetch_batches(ids):
        for j in range(len(arrs)):
            xs.append(arrs[j])
    return np.stack(xs, axis=0)

def main(train_df):
    if len(train_df) > MAX_TRAIN:
        train_df = train_df.sample(n=MAX_TRAIN)
    return cache_ids(train_df['id'].tolist())
"""

SPLIT_CAPPED_CACHE_SOURCE = """
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def load_cache(ids, data_dir):
    n = len(ids)
    X = np.empty((n, 3, 273, 256), dtype=np.float16)
    for i, sid in enumerate(ids):
        X[i] = np.load(data_dir / sid)
    return X

def main(input_dir):
    labels = pd.read_csv(input_dir / 'train_labels.csv')
    train_pool, val_df = train_test_split(labels, test_size=6000)
    train_count = min(24000, len(train_pool))
    train_df, _ = train_test_split(train_pool, train_size=train_count)
    X_train = load_cache(train_df['id'].tolist(), input_dir)
    return X_train.shape
"""

LAZY_DATASET_CACHE_SOURCE = """
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

def load_preprocess_np(path):
    x = np.load(path)
    z = x.reshape(6, 136, 2, 128, 2).max(axis=(2, 4))
    return z.astype(np.float16)

class CachedDataset(Dataset):
    def __init__(self, ids, root):
        self.ids = ids
        self.root = root
        self.cache = [None] * len(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        if self.cache[idx] is None:
            self.cache[idx] = load_preprocess_np(self.root / self.ids[idx])
        return self.cache[idx]

def main(labels, root):
    train_df, _ = train_test_split(labels, train_size=28000)
    train_ds = CachedDataset(train_df['id'].values, root)
    train_loader = DataLoader(train_ds, batch_size=64)
    for batch in train_loader:
        pass
"""

CONCAT_CAPPED_SPLIT_CACHE_SOURCE = """
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_SHAPE = (9, 136, 256)

def preprocess_dataframe(df, input_dir):
    X = np.empty((len(df),) + INPUT_SHAPE, dtype=np.float16)
    for i, tid in enumerate(df['id'].values):
        X[i] = np.load(input_dir / (str(tid) + '.npy'))
    return X

def main(input_dir):
    labels = pd.read_csv(input_dir / 'train_labels.csv')
    pos = labels[labels['target'] == 1]
    neg = labels[labels['target'] == 0]
    n_pos = min(len(pos), 6000)
    n_neg = min(len(neg), 9000)
    sample_df = pd.concat([
        pos.sample(n=n_pos), neg.sample(n=n_neg)
    ]).sample(frac=1.0).reset_index(drop=True)
    train_df, val_df = train_test_split(sample_df, test_size=0.15)
    X_train = preprocess_dataframe(train_df, input_dir)
    return X_train.shape
"""


def test_rejects_seti_dense_cache_larger_than_candidate_memory_limit() -> None:
    """Regression: remove the cache-size check and this real admission result flips."""
    report = check_request({
        "version": 1,
        "source": DENSE_SOURCE,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is False
    assert "dense_cache_memory_risk" in report["issues"]


def test_rejects_dense_cache_after_dataframe_index_reset() -> None:
    """The real failed SETI candidate resets the sampled dataframe index."""
    report = check_request({
        "version": 1,
        "source": DENSE_SOURCE.replace(
            "train_df.sample(n=MAX_TRAIN)",
            "train_df.sample(n=MAX_TRAIN).reset_index(drop=True)",
        ),
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert "dense_cache_memory_risk" in report["issues"]


def test_rejects_seti_concatenated_subset_cache_above_memory_limit() -> None:
    """The other observed memory kill preallocates a concatenated label subset."""
    source = """
import numpy as np

def main(rows, root):
    max_total = 5200
    positives = np.where(rows['target'] == 1)[0]
    negatives = np.where(rows['target'] == 0)[0]
    selected = np.concatenate([positives, negatives[:max_total]])
    n = len(selected)
    images = np.empty((n, 6, 273, 256), dtype=np.float16)
    for index in range(n):
        images[index] = np.load(root / str(index))
    return images
"""
    report = check_request({
        "version": 1,
        "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert "dense_cache_memory_risk" in report["issues"]


def test_rejects_guarded_top_level_dense_cache() -> None:
    """The observed first SETI memory kill allocates inside the main guard."""
    source = """
import numpy as np

if __name__ == '__main__':
    max_total = 5200
    positives = np.where(labels == 1)[0]
    negatives = np.where(labels == 0)[0]
    selected = np.concatenate([positives, negatives[:max_total]])
    n = len(selected)
    images = np.empty((n, 6, 273, 256), dtype=np.float16)
    for index in range(n):
        images[index] = np.load(str(index))
"""
    report = check_request({
        "version": 1,
        "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert "dense_cache_memory_risk" in report["issues"]


def test_docker_static_bridge_transmits_candidate_memory_cap(monkeypatch) -> None:
    """A CPU-only checker image must use the GPU candidate's actual memory cap."""
    def fake_docker(command, *, input, **_kwargs):
        report = check_request(json.loads(input))
        return subprocess.CompletedProcess(command, 0, json.dumps(report), "")

    monkeypatch.setattr(subprocess, "run", fake_docker)
    report = DockerStaticChecker()(
        DENSE_SOURCE, candidate_memory_limit_bytes=3 * 1024**3,
    )

    assert "dense_cache_memory_risk" in report["issues"]


def test_small_dense_cache_is_admitted_under_same_cap() -> None:
    source = DENSE_SOURCE.replace("MAX_TRAIN = 30000", "MAX_TRAIN = 2000")

    report = check_request({
        "version": 1, "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_dense_cache_without_declared_candidate_cap_is_not_guessed() -> None:
    report = check_request({"version": 1, "source": DENSE_SOURCE})

    assert report["admitted"] is True


def test_candidate_memory_cap_requires_positive_integer() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        check_request({
            "version": 1, "source": DENSE_SOURCE,
            "candidate_memory_limit_bytes": 0,
        })


def test_rejects_full_size_list_then_stack_cache_above_memory_cap() -> None:
    """Regression: dropping list-stack sizing would admit the observed OOM class."""
    report = check_request({
        "version": 1, "source": LIST_STACK_SOURCE,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is False
    assert "dense_cache_memory_risk" in report["issues"]


def test_admits_small_list_then_stack_cache_under_memory_cap() -> None:
    report = check_request({
        "version": 1,
        "source": LIST_STACK_SOURCE.replace("MAX_TRAIN = 14000", "MAX_TRAIN = 2000"),
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_admits_unused_list_stack_helper() -> None:
    """A dead helper must not make an otherwise streaming candidate ineligible."""
    source = LIST_STACK_SOURCE.replace(
        "return cache_ids(train_df['id'].tolist())", "return train_df",
    )
    report = check_request({
        "version": 1, "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_rejects_capped_split_preallocation_above_candidate_memory_limit() -> None:
    """Regression: the observed SETI split cap feeds a dense helper allocation."""
    report = check_request({
        "version": 1,
        "source": SPLIT_CAPPED_CACHE_SOURCE,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is False
    assert "dense_cache_memory_risk" in report["issues"]


def test_admits_capped_split_cache_when_declared_bound_fits_memory() -> None:
    report = check_request({
        "version": 1,
        "source": SPLIT_CAPPED_CACHE_SOURCE.replace("min(24000,", "min(2000,"),
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_admits_unused_capped_split_cache_helper() -> None:
    report = check_request({
        "version": 1,
        "source": SPLIT_CAPPED_CACHE_SOURCE.replace(
            "X_train = load_cache(train_df['id'].tolist(), input_dir)",
            "X_train = train_df",
        ).replace("return X_train.shape", "return len(X_train)"),
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_rejects_lazy_dataset_cache_above_candidate_memory_limit() -> None:
    """An explicit 28k-item split can fill a retained per-example float16 cache."""
    report = check_request({
        "version": 1,
        "source": LAZY_DATASET_CACHE_SOURCE,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is False
    assert "dense_cache_memory_risk" in report["issues"]


def test_admits_lazy_dataset_cache_with_small_explicit_split() -> None:
    report = check_request({
        "version": 1,
        "source": LAZY_DATASET_CACHE_SOURCE.replace("train_size=28000", "train_size=2000"),
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_admits_lazy_dataset_cache_that_is_never_iterated() -> None:
    report = check_request({
        "version": 1,
        "source": LAZY_DATASET_CACHE_SOURCE.replace(
            "for batch in train_loader:\n        pass", "return train_loader",
        ),
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_admits_lazy_dataset_cache_with_explicit_subset_sampler() -> None:
    source = LAZY_DATASET_CACHE_SOURCE.replace(
        "DataLoader(train_ds, batch_size=64)",
        "DataLoader(train_ds, batch_size=64, sampler=[0, 1])",
    )
    report = check_request({
        "version": 1,
        "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_rejects_concatenated_sample_caps_feeding_split_dense_cache() -> None:
    """Two bounded class samples can still make a dense cache exceed 3 GiB."""
    report = check_request({
        "version": 1,
        "source": CONCAT_CAPPED_SPLIT_CACHE_SOURCE,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is False
    assert "dense_cache_memory_risk" in report["issues"]


def test_rejects_concatenated_split_cache_under_main_guard() -> None:
    """The failed SETI script performs its capped split under __main__."""
    source = CONCAT_CAPPED_SPLIT_CACHE_SOURCE.replace(
        "def main(input_dir):", "if __name__ == '__main__':\n    input_dir = './input'",
    )
    report = check_request({
        "version": 1,
        "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is False
    assert "dense_cache_memory_risk" in report["issues"]


def test_admits_concatenated_sample_caps_when_dense_cache_fits() -> None:
    source = CONCAT_CAPPED_SPLIT_CACHE_SOURCE.replace(
        "min(len(pos), 6000)", "min(len(pos), 2000)",
    ).replace("min(len(neg), 9000)", "min(len(neg), 2000)")
    report = check_request({
        "version": 1,
        "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True


def test_admits_unused_concatenated_split_dense_cache_helper() -> None:
    source = CONCAT_CAPPED_SPLIT_CACHE_SOURCE.replace(
        "X_train = preprocess_dataframe(train_df, input_dir)",
        "X_train = train_df",
    ).replace("return X_train.shape", "return len(X_train)")
    report = check_request({
        "version": 1,
        "source": source,
        "candidate_memory_limit_bytes": 3 * 1024**3,
    })

    assert report["admitted"] is True
