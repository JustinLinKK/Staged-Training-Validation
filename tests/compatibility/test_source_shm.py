"""Bounded checks for the Petfinder DataLoader shared-memory failure."""

import subprocess
import sys
from textwrap import indent
from pathlib import Path

from Preflight_checker.preflight import check_source


PETFINDER_WORKER_PATTERN = """
from torch.utils.data import DataLoader
from torchvision import transforms

batch_size = 32
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.ToTensor(),
])
image = Image.open(path).convert("RGB")
train_loader = DataLoader(dataset, batch_size=batch_size, num_workers=8)
"""


def test_rejects_image_loader_whose_prefetch_exceeds_container_shm() -> None:
    report = check_source(
        PETFINDER_WORKER_PATTERN,
        shared_memory_bytes=64 * 1024 * 1024,
    )

    assert report["admitted"] is False
    assert "dataloader_shm_risk" in report["issues"]
    assert report["assurance"] == "bounded_resource_risk"
    assert "64 MiB" in report["diagnostics"][0]["message"]


def test_same_candidate_admitted_with_adequate_shared_memory() -> None:
    report = check_source(
        PETFINDER_WORKER_PATTERN,
        shared_memory_bytes=2 * 1024 * 1024 * 1024,
    )

    assert report["admitted"] is True


def test_warns_for_observed_dual_persistent_image_loader_ram_limit() -> None:
    source = """
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 4
def image_transform():
    return transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE), transforms.ToTensor()])
class CassavaDataset:
    def __init__(self, rows, image_dir, transform):
        self.transform = transform
    def __getitem__(self, index):
        return self.transform(Image.open(path).convert('RGB'))
if __name__ == '__main__':
    train_ds = CassavaDataset(rows, image_dir, image_transform())
    val_ds = CassavaDataset(rows, image_dir, image_transform())
    train_workers = NUM_WORKERS if len(train_ds) >= BATCH_SIZE else 0
    val_workers = NUM_WORKERS if len(val_ds) >= BATCH_SIZE else 0
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, num_workers=train_workers,
                              persistent_workers=train_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=val_workers,
                            persistent_workers=val_workers > 0)
"""
    constrained = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=3 * 1024**3,
    )
    assert constrained["admitted"] is True
    assert "possible_dataloader_ram_cgroup_oom" in {
        warning["code"] for warning in constrained.get("warnings", [])
    }
    roomy = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=8 * 1024**3,
    )
    assert "possible_dataloader_ram_cgroup_oom" not in {
        warning["code"] for warning in roomy.get("warnings", [])
    }


def test_warns_for_cpu_count_capped_dual_loaders_at_384_pixels() -> None:
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 384
train_transform = transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE), transforms.ToTensor()])
val_transform = transforms.Compose([transforms.CenterCrop(IMG_SIZE), transforms.ToTensor()])
class CassavaDataset:
    def __init__(self, rows, transform):
        self.transform = transform
    def __getitem__(self, index):
        return self.transform(Image.open(path).convert('RGB'))
def train():
    train_ds = CassavaDataset(rows, train_transform)
    val_ds = CassavaDataset(rows, val_transform)
    batch_size = 32
    num_workers = min(4, os.cpu_count() or 4)
    train_loader = DataLoader(train_ds, batch_size=batch_size, num_workers=num_workers,
                              persistent_workers=(num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers,
                            persistent_workers=(num_workers > 0))
"""
    constrained = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=3 * 1024**3,
    )
    assert constrained["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               and warning["line"] == 19
               for warning in constrained.get("warnings", []))
    roomy = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=16 * 1024**3,
    )
    assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                   for warning in roomy.get("warnings", []))


def test_warns_for_large_nonpersistent_loader_prefetch_in_small_ram_cgroup() -> None:
    """Nonpersistent workers still hold batches while the iterator is active."""
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
train_transform = transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE), transforms.ToTensor()])
class CassavaDataset:
    def __init__(self, rows, transform):
        self.transform = transform
    def __getitem__(self, index):
        return self.transform(Image.open(path).convert('RGB'))
def train():
    train_ds = CassavaDataset(rows, train_transform)
    batch_size = 64
    num_workers = min(6, max(2, os.cpu_count() or 4))
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              num_workers=num_workers, persistent_workers=False,
                              prefetch_factor=4)
"""
    constrained = check_source(source, shared_memory_bytes=1024**3,
                               candidate_memory_limit_bytes=3 * 1024**3)
    assert constrained["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               and warning["line"] == 17
               for warning in constrained.get("warnings", []))
    for alternative in (
        check_source(source, shared_memory_bytes=1024**3,
                     candidate_memory_limit_bytes=16 * 1024**3),
        check_source(source.replace("IMG_SIZE = 224", "IMG_SIZE = 32"),
                     shared_memory_bytes=1024**3, candidate_memory_limit_bytes=3 * 1024**3),
        check_source(source.replace("min(6, max(2, os.cpu_count() or 4))", "2"),
                     shared_memory_bytes=1024**3, candidate_memory_limit_bytes=3 * 1024**3),
    ):
        assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                       for warning in alternative.get("warnings", []))


def test_warns_for_dual_loaders_using_transform_factory_image_size() -> None:
    """Resolve the image size passed into a transform factory before estimating RAM."""
    source = """
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
def build_transform(img_size=IMG_SIZE):
    return transforms.Compose([transforms.RandomResizedCrop(img_size), transforms.ToTensor()])
class CassavaDataset:
    def __init__(self, rows, transform):
        self.transform = transform
    def __getitem__(self, index):
        return self.transform(Image.open(path).convert('RGB'))
def train():
    train_tfms = build_transform(IMG_SIZE)
    val_tfms = build_transform(IMG_SIZE)
    train_ds = CassavaDataset(rows, transform=train_tfms)
    val_ds = CassavaDataset(rows, transform=val_tfms)
    batch_size = 64
    num_workers = 4
    train_loader = DataLoader(train_ds, batch_size=batch_size, num_workers=num_workers,
                              persistent_workers=True, prefetch_factor=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers,
                            persistent_workers=True, prefetch_factor=4)
"""
    constrained = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert constrained["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               and warning["line"] == 20
               for warning in constrained.get("warnings", []))
    roomy = check_source(source, candidate_memory_limit_bytes=16 * 1024**3)
    assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                   for warning in roomy.get("warnings", []))
    small_images = check_source(source.replace("build_transform(IMG_SIZE)", "build_transform(32)"),
                                candidate_memory_limit_bytes=3 * 1024**3)
    assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                   for warning in small_images.get("warnings", []))


def test_warns_for_two_shared_persistent_loader_kwargs() -> None:
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 8
def build_transform(img_size=IMG_SIZE):
    return transforms.Compose([transforms.RandomResizedCrop(img_size), transforms.ToTensor()])
class CassavaDataset:
    def __init__(self, rows, path, transform):
        self.transform = transform
    def __getitem__(self, index):
        return self.transform(Image.open(path).convert('RGB'))
def train(device):
    n_workers = 0 if device.type == 'cpu' else min(NUM_WORKERS, os.cpu_count() or 4)
    train_ds = CassavaDataset(rows, path, build_transform())
    val_ds = CassavaDataset(rows, path, build_transform())
    loader_kw = dict(num_workers=n_workers)
    if n_workers > 0:
        loader_kw['persistent_workers'] = True
        loader_kw['prefetch_factor'] = 4
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, **loader_kw)
"""
    constrained = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=3 * 1024**3,
    )
    assert constrained["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               for warning in constrained.get("warnings", []))
    roomy = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=16 * 1024**3,
    )
    assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                   for warning in roomy.get("warnings", []))


def test_warns_for_observed_reused_loader_factory_ram_limit() -> None:
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = max(2, min(8, os.cpu_count() or 4))
def image_transform():
    return transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE), transforms.ToTensor()])
class CassavaDataset:
    def __init__(self, rows, image_dir, transform):
        self.transform = transform
    def __getitem__(self, index):
        return self.transform(Image.open(path).convert('RGB'))
if __name__ == '__main__':
    train_ds = CassavaDataset(rows, image_dir, image_transform())
    val_ds = CassavaDataset(rows, image_dir, image_transform())
    monitor_ds = CassavaDataset(rows, image_dir, image_transform())
    def make_loader(ds, shuffle, workers):
        kw = dict(batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=workers)
        if workers > 0:
            kw['persistent_workers'] = True
            kw['prefetch_factor'] = 4
        return DataLoader(ds, **kw)
    train_loader = make_loader(train_ds, True, NUM_WORKERS)
    val_loader = make_loader(val_ds, False, NUM_WORKERS)
    monitor_loader = make_loader(monitor_ds, False, NUM_WORKERS)
"""
    constrained = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=3 * 1024**3,
    )
    assert constrained["admitted"] is True
    assert "possible_dataloader_ram_cgroup_oom" in {
        warning["code"] for warning in constrained.get("warnings", [])
    }


def test_warns_for_observed_three_loader_prefetch_two_cgroup_oom() -> None:
    source = """
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
BATCH_SIZE = 64
def image_transform():
    return transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE), transforms.ToTensor()])
class CassavaDataset:
    def __getitem__(self, index):
        return image_transform()(Image.open(path).convert('RGB'))
def main():
    def make_loader(ds, workers):
        kw = dict(batch_size=BATCH_SIZE, num_workers=workers)
        if workers > 0:
            kw['persistent_workers'] = True
            kw['prefetch_factor'] = 2
        return DataLoader(ds, **kw)
    train_loader = make_loader(train_ds, 2)
    val_loader = make_loader(val_ds, 2)
    monitor_loader = make_loader(monitor_ds, 2)
"""
    constrained = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=3 * 1024**3,
    )
    assert constrained["admitted"] is True
    assert "possible_dataloader_ram_cgroup_oom" in {
        warning["code"] for warning in constrained.get("warnings", [])
    }
    roomy = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=8 * 1024**3,
    )
    assert "possible_dataloader_ram_cgroup_oom" not in {
        warning["code"] for warning in roomy.get("warnings", [])
    }


def test_warns_for_direct_persistent_loaders_with_capped_worker_expression() -> None:
    """Observed Cassava node 33 used two live loaders plus a train factory."""
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
CACHE_SIZE = 256
def image_transform():
    return transforms.CenterCrop(CACHE_SIZE)
class Images:
    def __getitem__(self, index):
        return Image.open(path).convert('RGB')
def main():
    batch_size = 64
    num_workers = max(2, min(8, os.cpu_count() or 4))
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers,
                            persistent_workers=True, prefetch_factor=2)
    preview_loader = DataLoader(preview_ds, batch_size=batch_size, num_workers=num_workers,
                                persistent_workers=True, prefetch_factor=2)
"""
    report = check_source(source, shared_memory_bytes=1024**3,
                          candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               and warning["line"] == 15 for warning in report.get("warnings", []))
    for variant, limit in ((source, 8 * 1024**3),
                           (source.replace('persistent_workers=True', 'persistent_workers=False'), 3 * 1024**3),
                           (source.replace('Image.open(path)', 'load_tabular_row(path)'), 3 * 1024**3)):
        result = check_source(variant, shared_memory_bytes=1024**3,
                              candidate_memory_limit_bytes=limit)
        assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                       for warning in result.get("warnings", []))


def test_warns_for_nested_shared_loader_kwargs_with_minimum_cuda_workers() -> None:
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
BATCH_SIZE = 64
def build_train_transform(img_size=IMG_SIZE):
    return transforms.Compose([transforms.RandomResizedCrop(img_size), transforms.ToTensor()])
def main():
    device = object()
    n_workers = 0 if device.type == 'cpu' else max(4, min(12, os.cpu_count() or 4))
    train_tf = build_train_transform(IMG_SIZE)
    sample = Image.open(path).convert('RGB')
    loader_kw = dict(num_workers=n_workers, pin_memory=True)
    if n_workers > 0:
        loader_kw['persistent_workers'] = True
        loader_kw['prefetch_factor'] = 3
    def build_train_loader(img_size):
        return DataLoader(train_ds, batch_size=BATCH_SIZE, **loader_kw)
    train_loader = build_train_loader(IMG_SIZE)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, **loader_kw)
"""
    report = check_source(
        source, shared_memory_bytes=1024**3,
        candidate_memory_limit_bytes=3 * 1024**3,
    )
    assert report["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               for warning in report.get("warnings", []))


def test_warns_for_main_guard_gpu_branch_shared_loader_kwargs_with_dict_batch() -> None:
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
train_transform = transforms.RandomResizedCrop(IMG_SIZE)
sample = Image.open(path).convert('RGB')
if __name__ == '__main__':
    device = object()
    batch_size = 64 if device.type == 'cuda' else 8
    num_workers = min(8, os.cpu_count() or 4) if device.type == 'cuda' else 0
    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers)
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = True
        loader_kwargs['prefetch_factor'] = 4
    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_loader = DataLoader(val_ds, **loader_kwargs)
"""
    constrained = check_source(source, shared_memory_bytes=1024**3,
                               candidate_memory_limit_bytes=3 * 1024**3)
    assert constrained["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               for warning in constrained.get("warnings", []))
    roomy = check_source(source, shared_memory_bytes=1024**3,
                         candidate_memory_limit_bytes=16 * 1024**3)
    assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                   for warning in roomy.get("warnings", []))


def test_warns_for_three_nonpersistent_image_loaders_under_small_ram_cap() -> None:
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
BATCH_SIZE = 64
def build_transform():
    return transforms.RandomResizedCrop(IMG_SIZE)
def read_image(path):
    return Image.open(path).convert('RGB')
def main():
    n_workers = max(2, min(8, os.cpu_count() or 4))
    loader_kw = dict(num_workers=n_workers, pin_memory=True)
    if n_workers > 0:
        loader_kw['prefetch_factor'] = 2
    def build_train_loader():
        return DataLoader(train_ds, batch_size=BATCH_SIZE, **loader_kw)
    train_loader = build_train_loader()
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, **loader_kw)
    selection_loader = DataLoader(selection_ds, batch_size=BATCH_SIZE, **loader_kw)
"""
    constrained = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert constrained["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               for warning in constrained.get("warnings", []))
    roomy = check_source(source, candidate_memory_limit_bytes=8 * 1024**3)
    assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                   for warning in roomy.get("warnings", []))


def test_warns_when_cuda_worker_branch_precedes_zero_worker_cpu_branch() -> None:
    """Cassava node 48's shared kwargs hid the CUDA count behind a CPU zero."""
    source = """
import os
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
IMG_SIZE = 224
def make_transform():
    return transforms.RandomResizedCrop(IMG_SIZE)
def read(path):
    return Image.open(path).convert('RGB')
def main(device):
    batch_size = 64 if device.type == 'cuda' else 8
    if device.type == 'cuda':
        num_workers = min(4, max(3, os.cpu_count() or 4))
    else:
        num_workers = 0
    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers)
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = 2
    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_loader = DataLoader(val_ds, **loader_kwargs)
    preview_loader = DataLoader(preview_ds, **loader_kwargs)
"""
    constrained = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert constrained["admitted"] is True
    assert any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
               for warning in constrained.get("warnings", []))
    roomy = check_source(source, candidate_memory_limit_bytes=8 * 1024**3)
    assert not any(warning["code"] == "possible_dataloader_ram_cgroup_oom"
                   for warning in roomy.get("warnings", []))


def test_tiny_loader_does_not_get_rejected_by_resource_heuristic() -> None:
    source = PETFINDER_WORKER_PATTERN.replace("batch_size = 32", "batch_size = 1").replace(
        "num_workers=8", "num_workers=1"
    )
    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert report["admitted"] is True


def test_rejects_exhausted_shared_memory() -> None:
    report = check_source(PETFINDER_WORKER_PATTERN, shared_memory_bytes=0)

    assert report["admitted"] is False


def test_rejects_known_batch_under_environment_override() -> None:
    source = PETFINDER_WORKER_PATTERN.replace(
        "batch_size=batch_size, num_workers=8",
        "batch_size=int(override) if override is not None else batch_size, num_workers=8",
    )
    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert report["admitted"] is False


def test_rejects_local_batch_assignment_variant_of_buggy_node() -> None:
    source = "def main():\n" + indent(PETFINDER_WORKER_PATTERN, "    ")

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert "dataloader_shm_risk" in report["issues"]


def test_rejects_fixed_size_resize_without_crop() -> None:
    source = PETFINDER_WORKER_PATTERN.replace(
        "transforms.RandomResizedCrop(224)", "transforms.Resize((224, 224))"
    )

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert "dataloader_shm_risk" in report["issues"]


def test_uses_final_crop_size_instead_of_earlier_resize() -> None:
    source = PETFINDER_WORKER_PATTERN.replace("batch_size = 32", "batch_size = 16")
    source = source.replace(
        "transforms.RandomResizedCrop(224)",
        "transforms.Resize((256, 256)),\n    transforms.CenterCrop(224)",
    )

    report = check_source(source, shared_memory_bytes=80 * 1024 * 1024)

    assert report["admitted"] is True


def test_rejects_cfg_class_image_size_in_generated_node() -> None:
    source = """
from PIL import Image
from torch.utils.data import DataLoader
import torchvision.transforms as T
class CFG:
    img_size = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
transform = T.Compose([T.RandomResizedCrop(CFG.img_size), T.ToTensor()])
image = Image.open(path).convert("RGB")
loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
"""

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert "dataloader_shm_risk" in report["issues"]


def test_uses_batch_value_at_loader_instead_of_later_reassignment() -> None:
    source = PETFINDER_WORKER_PATTERN + "\nbatch_size = 1\n"

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert "dataloader_shm_risk" in report["issues"]


def test_does_not_pair_unrelated_image_pipeline_with_tabular_loader() -> None:
    source = PETFINDER_WORKER_PATTERN.replace(
        "train_loader = DataLoader(dataset, batch_size=batch_size, num_workers=8)",
        "class TabularDataset:\n"
        "    def __getitem__(self, index):\n"
        "        return torch.tensor([index])\n"
        "tabular_dataset = TabularDataset()\n"
        "train_loader = DataLoader(tabular_dataset, batch_size=batch_size, num_workers=8)",
    )

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert report["admitted"] is True


def test_does_not_reject_numpy_backed_tabular_loader_for_unrelated_image_helper() -> None:
    source = """
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
image_transform = transforms.Compose([transforms.RandomResizedCrop(512), transforms.ToTensor()])
def unused_image_helper(path):
    return image_transform(Image.open(path).convert("RGB"))
class TabularDataset:
    def __getitem__(self, index):
        return torch.tensor(np.asarray([index], dtype=np.float32))
dataset = TabularDataset()
loader = DataLoader(dataset, batch_size=32, num_workers=8)
"""

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert report["admitted"] is True


def test_does_not_reject_tensor_dataset_for_unrelated_image_helper() -> None:
    source = """
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from PIL import Image
unused_transform = transforms.Compose([transforms.RandomResizedCrop(512), transforms.ToTensor()])
def unused_image_helper(path):
    return unused_transform(Image.open(path).convert("RGB"))
dataset = TensorDataset(torch.zeros(100, 4), torch.zeros(100))
loader = DataLoader(dataset, batch_size=32, num_workers=8)
"""

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert report["admitted"] is True


def test_uses_the_loaded_dataset_transform_not_a_different_image_pipeline() -> None:
    source = """
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader
class ImageDataset:
    def __init__(self, transform):
        self.transform = transform
    def __getitem__(self, index):
        image = Image.open(path).convert("RGB")
        return self.transform(image)
small = transforms.Compose([transforms.RandomResizedCrop(64), transforms.ToTensor()])
large = transforms.Compose([transforms.RandomResizedCrop(512), transforms.ToTensor()])
train_dataset = ImageDataset(transform=small)
loader = DataLoader(train_dataset, batch_size=32, num_workers=8)
"""

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert report["admitted"] is True


def test_uses_positional_dataset_transform_not_an_unrelated_large_pipeline() -> None:
    source = """
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader
class ImageDataset:
    def __init__(self, frame, transform):
        self.transform = transform
    def __getitem__(self, index):
        return self.transform(Image.open(path).convert("RGB"))
small = transforms.Compose([transforms.RandomResizedCrop(64), transforms.ToTensor()])
large = transforms.Compose([transforms.RandomResizedCrop(512), transforms.ToTensor()])
dataset = ImageDataset(frame, small)
loader = DataLoader(dataset, batch_size=32, num_workers=8)
"""

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert report["admitted"] is True


def test_missing_default_manifest_reports_actionable_cli_error() -> None:
    script = Path(__file__).resolve().parents[2] / "preflight.py"

    result = subprocess.run(
        [sys.executable, str(script), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "supply node paths" in result.stderr
    assert "Traceback" not in result.stderr


def test_preloaded_image_tensors_are_not_misclassified_as_tabular() -> None:
    source = PETFINDER_WORKER_PATTERN.replace(
        "train_loader = DataLoader(dataset, batch_size=batch_size, num_workers=8)",
        "class ImageDataset:\n"
        "    def __init__(self, transform):\n"
        "        self.images = [transform(Image.open(path).convert('RGB'))]\n"
        "    def __getitem__(self, index):\n"
        "        return self.images[index]\n"
        "dataset = ImageDataset(transform=train_transform)\n"
        "train_loader = DataLoader(dataset, batch_size=batch_size, num_workers=8)",
    )

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert "dataloader_shm_risk" in report["issues"]


def test_images_preloaded_outside_dataset_are_not_misclassified_as_tabular() -> None:
    source = """
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import torch
transform = transforms.Compose([transforms.RandomResizedCrop(224), transforms.ToTensor()])
images = torch.stack([transform(Image.open(path).convert("RGB")) for path in paths])
class ImageDataset:
    def __init__(self, images):
        self.images = images
    def __getitem__(self, index):
        return self.images[index]
dataset = ImageDataset(images)
loader = DataLoader(dataset, batch_size=32, num_workers=8)
"""

    report = check_source(source, shared_memory_bytes=64 * 1024 * 1024)

    assert "dataloader_shm_risk" in report["issues"]
