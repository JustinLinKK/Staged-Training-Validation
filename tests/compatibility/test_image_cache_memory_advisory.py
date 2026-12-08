"""Warn about observed dataset-wide image caches without rejecting code."""

from Preflight_checker.preflight import check_source


def test_image_list_then_stack_warns_about_transient_duplicate():
    source = '''
import numpy as np
def decode_images(ids, folder, size=224):
    arrs = []
    for i, pid in enumerate(ids):
        arrs.append(load_image(folder / pid, size))
    return np.stack(arrs, axis=0)
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_image_list_stack_memory" for w in report.get("warnings", []))


def test_fixed_small_loop_or_no_stack_does_not_warn():
    for source in (
        'import numpy as np\ndef f():\n a=[]\n for i in range(4):\n  a.append(load_image(i))\n return np.stack(a)',
        'import numpy as np\ndef f(ids):\n a=[]\n for i in ids:\n  a.append(load_image(i))\n return a',
    ):
        assert not any(w["code"] == "possible_image_list_stack_memory"
                       for w in check_source(source).get("warnings", []))


def test_dataset_sized_torch_image_tensor_warns_when_size_unknown():
    source = 'import torch\ndef preload(ids, size):\n return torch.empty(len(ids), 3, size, size, dtype=torch.uint8)'
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_dataset_image_tensor_memory" for w in report.get("warnings", []))


def test_dataset_sized_torch_image_tensor_warns_through_local_length_alias():
    source = '''
import torch
def load_image_cache(df, size):
    n = len(df)
    arr = torch.empty(n, 3, size, size, dtype=torch.uint8)
    return arr
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_dataset_image_tensor_memory" for w in report.get("warnings", []))


def test_fixed_batch_tensor_is_not_dataset_cache_warning():
    source = 'import torch\ndef batch(size):\n return torch.empty(32, 3, size, size, dtype=torch.uint8)'
    assert not any(w["code"] == "possible_dataset_image_tensor_memory"
                   for w in check_source(source).get("warnings", []))


def test_indirect_image_loader_does_not_crash_static_checker():
    source = 'import numpy as np\ndef f(ids):\n a=[]\n for i in ids:\n  a.append(factory()(i))\n return np.stack(a)'
    assert check_source(source)["admitted"]


def test_torch_stack_of_transformed_images_warns_without_rejecting():
    source = '''
import torch
from PIL import Image
def load_images(frame, transform):
    images = []
    for pet_id in frame["Id"]:
        with Image.open(pet_id) as image:
            images.append(transform(image.convert("RGB")))
    return torch.stack(images)
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_image_list_stack_memory" for w in report.get("warnings", []))
    unrelated = source.replace('transform(image.convert("RGB"))', 'transform(pet_id)')
    assert not any(w["code"] == "possible_image_list_stack_memory" for w in check_source(unrelated).get("warnings", []))


def test_numpy_full_csv_image_array_warns_without_rejection():
    source = '''
import numpy as np
import pandas as pd
def load_train_arrays(csv_path, size):
    df = pd.read_csv(csv_path)
    n = len(df)
    X = np.zeros((n, size, size, 3), dtype=np.uint8)
    return X
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_dataset_image_tensor_memory" for w in report.get("warnings", []))


def test_dataset_image_array_reports_ram_threshold_through_default_size():
    """The observed Cassava preload had a known per-image cost and a 3-GiB cap."""
    source = '''
import numpy as np
CACHE_SIZE = 184
def preload_images(ids, size=CACHE_SIZE):
    n = len(ids)
    arr = np.empty((n, size, size, 3), dtype=np.uint8)
    return arr
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    warnings = [w for w in report.get("warnings", [])
                if w["code"] == "possible_dataset_image_tensor_memory"]
    assert report["admitted"] and len(warnings) == 1
    assert warnings[0]["line"] == 6
    assert warnings[0]["bytes_per_image"] == 101568
    assert warnings[0]["examples_using_half_ram"] == 15858
    assert "15,858" in warnings[0]["message"]

    unknown = check_source(source.replace("size=CACHE_SIZE", "size"),
                           candidate_memory_limit_bytes=3 * 1024**3)
    warning = next(w for w in unknown["warnings"]
                   if w["code"] == "possible_dataset_image_tensor_memory")
    assert "bytes_per_image" not in warning


def test_numpy_fixed_batch_image_array_does_not_warn():
    source = 'import numpy as np\ndef f(size):\n return np.zeros((32, size, size, 3), dtype=np.uint8)'
    assert not any(w["code"] == "possible_dataset_image_tensor_memory"
                   for w in check_source(source).get("warnings", []))


def test_numpy_direct_dataset_length_image_array_warns_without_rejection():
    source = '''
import numpy as np
def load_images(paths, size=224):
    return np.empty((len(paths), size, size, 3), dtype=np.uint8)
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_dataset_image_tensor_memory" for w in report.get("warnings", []))


def test_numpy_full_image_array_in_main_guard_warns():
    source = '''
import numpy as np
if __name__ == "__main__":
    df = read_train_csv()
    n = len(df)
    arr = np.zeros((n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_dataset_image_tensor_memory" and w["line"] == 6
               for w in report.get("warnings", []))


def test_per_row_decoded_image_cache_warns_only_when_enabled():
    source = '''
from PIL import Image
class Images:
    def __init__(self, frame, cache_images=False):
        self.cache = [None] * len(frame) if cache_images else None
    def __getitem__(self, idx):
        image = Image.open(idx).convert("RGB")
        self.cache[idx] = image
train = Images(frame, cache_images=True)
validation = Images(frame, cache_images=False)
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    matching = [w for w in report.get("warnings", [])
                if w["code"] == "possible_dataset_image_cache_memory"]
    assert len(matching) == 1 and matching[0]["line"] == 9


def test_capped_image_array_warns_against_small_ram_cgroup():
    source = '''
import numpy as np
IMG_SIZE = 224
def load_images(df):
    n_total = len(df)
    N_MAX = min(16000, n_total)
    imgs = np.empty((N_MAX, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    return imgs
'''
    report = check_source(source, candidate_memory_limit_bytes=3 * 1024**3)
    assert report["admitted"]
    assert any(w["code"] == "possible_capped_image_cache_ram_oom" and w["line"] == 7
               for w in report.get("warnings", []))
    for limit, cap in ((16 * 1024**3, 16000), (3 * 1024**3, 2000)):
        safe = check_source(source.replace("16000", str(cap)),
                            candidate_memory_limit_bytes=limit)
        assert not any(w["code"] == "possible_capped_image_cache_ram_oom"
                       for w in safe.get("warnings", []))
