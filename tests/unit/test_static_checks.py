import json
from pathlib import Path

from model_preflight import check
from model_preflight.checks.source import run_static_checks
from model_preflight.manifest import load_manifest
from model_preflight.reporting.json_report import render_json


def _manifest(tmp_path: Path, source: str, task_name: str = "test"):
    root = tmp_path / "candidate"
    root.mkdir()
    (root / "adapter.py").write_text(source, encoding="utf-8")
    path = tmp_path / "preflight.yaml"
    path.write_text(
        """
schema_version: 1
candidate: {id: static, root: ./candidate, adapter: adapter:CandidateAdapter}
task: {name: TASK_NAME}
scenarios: {train_batch_sizes: [8]}
target: {profile: nvidia/a10_24gb}
""".replace("TASK_NAME", task_name),
        encoding="utf-8",
    )
    return load_manifest(path)


def test_static_cuda_and_batch_findings(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        """
class CandidateAdapter:
    def build_model(self, context):
        value = tensor.cuda()
        return value.reshape(8, -1)
""",
    )
    result = run_static_checks(manifest)
    assert {item.code for item in result.diagnostics} == {"DEV002", "BAT001"}


def test_seti_full_test_after_multiepoch_warns_but_bounded_work_does_not(tmp_path: Path) -> None:
    source = '''
import pandas as pd
def main():
    epochs = 3
    for epoch in range(epochs):
        loss.backward()
    sub = pd.read_csv(INPUT_DIR / "sample_submission.csv")
    test_ids = sub["id"].astype(str).values
    test_pred = predict(model, test_ids, labels, device)
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(tmp_path, source, "seti-breakthrough-listen"))
    assert any(item.code == "SETI_TIME001" and item.line == 9
               for item in result.diagnostics)
    other = source.replace("epochs = 3", "epochs = 1")
    (tmp_path / "candidate/adapter.py").write_text(other, encoding="utf-8")
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "SETI_TIME001" for item in result.diagnostics)
    bounded = source.replace("model, test_ids,", "model, test_ids[:100],")
    (tmp_path / "candidate/adapter.py").write_text(bounded, encoding="utf-8")
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "SETI_TIME001" for item in result.diagnostics)
    (tmp_path / "unrelated").mkdir()
    assert not any(item.code == "SETI_TIME001" for item in
                   run_static_checks(_manifest(tmp_path / "unrelated", source)).diagnostics)


def test_seti_module_epoch_count_with_test_loader_warns(tmp_path: Path) -> None:
    source = '''
EPOCHS = 4
def train_and_predict():
    for epoch in range(1, EPOCHS + 1):
        loss.backward()
    test_loader = DataLoader(test_dataset)
    test_probs = predict_loader(model, test_loader, device)
    sample = pd.read_csv(input_dir / "sample_submission.csv")
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(tmp_path, source, "seti-breakthrough-listen"))
    assert any(item.code == "SETI_TIME001" and item.line == 7
               for item in result.diagnostics)
    (tmp_path / "candidate/adapter.py").write_text(
        source.replace("EPOCHS = 4", "EPOCHS = 2"), encoding="utf-8"
    )
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "SETI_TIME001" for item in result.diagnostics)


def test_seti_nested_training_and_test_prediction_warns(tmp_path: Path) -> None:
    source = '''
def main():
    sample = pd.read_csv(INPUT / "sample_submission.csv")
    test_ids = sample["id"].astype(str).tolist()
    epochs = 5
    try:
        for ep in range(epochs):
            loss.backward()
    except Exception:
        pass
    try:
        test_pred = predict_ids(model, test_ids, "test", device)
    except Exception:
        test_pred = []
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(tmp_path, source, "seti-breakthrough-listen"))
    assert any(item.code == "SETI_TIME001" and item.line == 12
               for item in result.diagnostics)


def test_seti_inlined_full_test_loop_warns_but_bounded_loop_does_not(tmp_path: Path) -> None:
    source = '''
def main():
    epochs = 6
    for epoch in range(epochs):
        loss.backward()
    sample = pd.read_csv(INPUT / "sample_submission.csv")
    test_ids = sample["id"].values
    for start in range(0, len(test_ids), 128):
        path = INPUT / "test" / str(test_ids[start])
        output = model(load_processed(path))
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(tmp_path, source, "seti-breakthrough-listen"))
    assert any(item.code == "SETI_TIME001" and item.line == 8
               for item in result.diagnostics)
    bounded = source.replace("len(test_ids), 128", "min(len(test_ids), 100), 128")
    (tmp_path / "candidate/adapter.py").write_text(bounded, encoding="utf-8")
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "SETI_TIME001" for item in result.diagnostics)


def test_seti_time_gated_constant_tail_warns_but_full_inference_does_not(tmp_path: Path) -> None:
    source = '''
def fill_tail(preds, done):
    if done < len(preds):
        preds[done:] = float(np.median(preds[:done]))
    return preds
def run_inference(model, ids, t0):
    for start in range(0, len(ids), 128):
        if time.time() - t0 > 575:
            break
        model(ids[start:start+128])
def main():
    sample = pd.read_csv(INPUT / "sample_submission.csv")
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(tmp_path, source, "seti-breakthrough-listen"))
    assert any(item.code == "SETI_INF001" and item.line == 4
               for item in result.diagnostics)
    (tmp_path / "candidate/adapter.py").write_text(
        source.replace("        if time.time() - t0 > 575:\n            break\n", ""),
        encoding="utf-8",
    )
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "SETI_INF001" for item in result.diagnostics)


def test_uw_training_clock_after_data_load_warns(tmp_path: Path) -> None:
    source = '''
if __name__ == "__main__":
    prepared = load_competition_data("./input")
    epochs = 20
    start_time = time.monotonic()
    budget = float(os.environ.get("TRAINING_TIME_BUDGET_SECONDS", 480))
    for epoch in range(epochs):
        loss.backward()
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_TIME002" and item.line == 5
               for item in result.diagnostics)
    (tmp_path / "candidate/adapter.py").write_text(
        source.replace("prepared = load_competition_data(\"./input\")\n    epochs = 20\n    start_time = time.monotonic()",
                       "start_time = time.monotonic()\n    prepared = load_competition_data(\"./input\")\n    epochs = 20"),
        encoding="utf-8",
    )
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "UW_TIME002" for item in result.diagnostics)


def test_uw_module_training_limit_after_preparation_warns(tmp_path: Path) -> None:
    source = '''
MAX_EPOCHS = 8
TRAIN_TIME_LIMIT_SECONDS = 420
if __name__ == "__main__":
    preparation = GastroDataPreparation()
    training_started = time.monotonic()
    for epoch in range(1, MAX_EPOCHS + 1):
        if time.monotonic() - training_started >= TRAIN_TIME_LIMIT_SECONDS:
            break
        loss.backward()
    test_predictions = predict_ids(model, test_ids)
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_TIME002" and item.line == 6
               for item in result.diagnostics)
    (tmp_path / "candidate/adapter.py").write_text(
        source.replace("TRAIN_TIME_LIMIT_SECONDS = 420", "TRAIN_TIME_LIMIT_SECONDS = 900"),
        encoding="utf-8",
    )
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "UW_TIME002" for item in result.diagnostics)


def test_uw_repeated_full_inference_after_training_warns(tmp_path: Path) -> None:
    source = '''
if __name__ == "__main__":
    validation_targets = _collect_validation_targets(root, validation_ids, lookup)
    for epoch in range(1):
        loss.backward()
        validation_score = _predict(model, validation_loader, device, len(validation_ids))
    validation_score = _predict(model, validation_loader, device, len(validation_ids))
    test_score = _predict(model, test_loader, device, len(test_ids))
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_TIME003" and item.line == 8
               for item in result.diagnostics)
    (tmp_path / "candidate/adapter.py").write_text(
        source.replace("len(test_ids))", "min(len(test_ids), 100))"),
        encoding="utf-8",
    )
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "UW_TIME003" for item in result.diagnostics)


def test_uw_shape_derived_hausdorff_spacing_warns_but_physical_spacing_does_not(
    tmp_path: Path,
) -> None:
    source = '''
def score(true_volume, pred_volume):
    scale = np.maximum(np.asarray(true_volume.shape) - 1, 1).astype(float)
    spacing = 1.0 / scale
    dt_true = distance_transform_edt(~true_volume, sampling=spacing)
    return dt_true[pred_volume].max()
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_MET001" and item.line == 4
               for item in result.diagnostics)
    physical = source.replace("spacing = 1.0 / scale", "spacing = physical_spacing")
    (tmp_path / "candidate/adapter.py").write_text(physical, encoding="utf-8")
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "UW_MET001" for item in result.diagnostics)


def test_uw_training_clock_default_exceeding_runner_limit_warns(tmp_path: Path) -> None:
    source = '''
import os
training_budget_seconds = float(os.environ.get("TRAINING_TIME_BUDGET_SECONDS", 21600))
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_TIME001" and item.line == 3
               for item in result.diagnostics)
    safe = source.replace("21600", "600")
    (tmp_path / "candidate/adapter.py").write_text(safe, encoding="utf-8")
    result = run_static_checks(load_manifest(tmp_path / "preflight.yaml"))
    assert not any(item.code == "UW_TIME001" for item in result.diagnostics)


def test_uw_id_parser_rejects_png_only_regex_on_public_csv_id(tmp_path: Path) -> None:
    bad = r'''
import re
import pandas as pd
def parse_id(value):
    match = re.search(r"(case\d+)/(case\d+_day\d+)/(slice_[^/]+\.png)$", value)
    if match:
        return match.group(1), match.group(2), match.group(3)
    case = re.search(r"(case\d+)", value)
    day = re.search(r"(case\d+_day\d+)", value)
    slice_match = re.search(r"(slice_[^/]+?\.png)", value)
    if not (case and day and slice_match):
        raise ValueError("bad id")
    return case.group(1), day.group(1), slice_match.group(1)
def scan_path(row, root):
    case, day, name = parse_id(row["id"])
    return root / case / day / "scans" / name
def load_labels(csv_path, root):
    df = pd.read_csv(csv_path)
    for sid, group in df.groupby("id"):
        row = {"id": sid}
        scan_path(row, root)
def main():
    load_labels(INPUT / "train.csv", INPUT / "train")
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, bad, "uw-madison-gi-tract-image-segmentation"
    ))
    assert result.status.value == "FAIL"
    assert any(item.code == "UW_ID001" and item.line == 5 for item in result.diagnostics)


def test_uw_id_parser_allows_plain_id_or_unrelated_task(tmp_path: Path) -> None:
    source = r'''
import re
def parse_id(value):
    match = re.search(r"(case\d+_day\d+)_slice_(\d+)$", value)
    if not match:
        raise ValueError("bad id")
    return match.group(1), match.group(2)
def scan_path(row, root):
    return parse_id(row["id"])
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert not any(item.code == "UW_ID001" for item in result.diagnostics)
    fallback = r'''
import re
def parse_id(value):
    match = re.search(r"(slice_[^/]+\.png)$", value)
    if match:
        return match.group(1)
    return str(value).split("_slice_")[-1]
def scan_path(row):
    return parse_id(row["id"])
class CandidateAdapter:
    pass
'''
    fallback_root = tmp_path / "fallback"
    fallback_root.mkdir()
    result = run_static_checks(_manifest(
        fallback_root, fallback, "uw-madison-gi-tract-image-segmentation"
    ))
    assert not any(item.code == "UW_ID001" for item in result.diagnostics)
    unrelated_root = tmp_path / "unrelated"
    unrelated_root.mkdir()
    result = run_static_checks(_manifest(unrelated_root, fallback, "other-task"))
    assert not any(item.code == "UW_ID001" for item in result.diagnostics)
    custom_paths = r'''
import re
def parse_id(value):
    match = re.search(r"(slice_[^/]+\.png)$", value)
    return match.group(1)
def scan_path(row):
    return parse_id(row["id"])
class CandidateAdapter:
    pass
'''
    custom_root = tmp_path / "custom_paths"
    custom_root.mkdir()
    result = run_static_checks(_manifest(
        custom_root, custom_paths, "uw-madison-gi-tract-image-segmentation"
    ))
    assert not any(item.code == "UW_ID001" for item in result.diagnostics)
    unrelated_row = r'''
import re
import pandas as pd
def parse_path(value):
    match = re.search(r"(slice_[^/]+\.png)$", value)
    return match.group(1)
def scan_path(row):
    return parse_path(row["id"])
def load_labels(csv_path, custom_paths):
    df = pd.read_csv(csv_path)
    for sid, group in df.groupby("id"):
        custom_row = {"id": custom_paths[sid]}
        scan_path(custom_row)
def main():
    load_labels(INPUT / "train.csv", custom_paths)
class CandidateAdapter:
    pass
'''
    unrelated_root = tmp_path / "unrelated_row"
    unrelated_root.mkdir()
    result = run_static_checks(_manifest(
        unrelated_root, unrelated_row, "uw-madison-gi-tract-image-segmentation"
    ))
    assert not any(item.code == "UW_ID001" for item in result.diagnostics)


def test_uw_full_table_decoded_mask_cache_warns_before_execution(tmp_path: Path) -> None:
    source = '''
import numpy as np
def decode_rle(rle, height, width):
    return np.zeros(height * width, dtype=np.uint8).reshape(height, width)
def load_competition_data(train_table, train_paths):
    masks = {}
    image_shapes = {}
    for image_id, class_name, segmentation in (
        train_table[["id", "class", "segmentation"]].itertuples(index=False, name=None)
    ):
        if image_id not in image_shapes:
            image_shapes[image_id] = read_grayscale_png(train_paths[image_id]).shape
        height, width = image_shapes[image_id]
        masks[(image_id, class_name)] = decode_rle(segmentation, height, width)
    return {"train_masks": masks}
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_MEM001" and item.line == 14 for item in result.diagnostics)


def test_uw_lazy_mask_decoding_does_not_warn(tmp_path: Path) -> None:
    source = '''
def load_competition_data(train_table):
    masks = {}
    for image_id, class_name, segmentation in (
        train_table[["id", "class", "segmentation"]].itertuples(index=False, name=None)
    ):
        masks[(image_id, class_name)] = segmentation
    return {"train_masks": masks}
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, source, "uw-madison-gi-tract-image-segmentation"
    ))
    assert not any(item.code == "UW_MEM001" for item in result.diagnostics)


def test_uw_eager_validation_mask_cache_warns_but_lazy_rle_does_not(tmp_path: Path) -> None:
    eager = '''
import numpy as np
import torch
def train_and_submit(validation_records):
    validation_targets = []
    for record in validation_records:
        masks = np.stack([
            decode_rle(record["segmentations"][name], 266, 266)
            for name in CLASS_NAMES
        ]).astype(np.float32)
        validation_targets.append({"id": record["id"], "mask": torch.from_numpy(masks)})
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, eager, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_MEM002" and item.severity.value == "warning"
               for item in result.diagnostics)
    lazy = '''
def train_and_submit(validation_records):
    validation_targets = []
    for record in validation_records:
        validation_targets.append({"id": record["id"], "rle": record["segmentations"]})
class CandidateAdapter:
    pass
'''
    lazy_root = tmp_path / "lazy_validation"
    lazy_root.mkdir()
    result = run_static_checks(_manifest(
        lazy_root, lazy, "uw-madison-gi-tract-image-segmentation"
    ))
    assert not any(item.code == "UW_MEM002" for item in result.diagnostics)


def test_uw_validation_helper_retaining_decoded_masks_warns(tmp_path: Path) -> None:
    eager = '''
import numpy as np
def _collect_validation_targets(root, image_ids, lookup):
    results = []
    for image_id in image_ids:
        masks = np.stack([
            decode_rle(lookup.get((str(image_id), name), ""), 266, 266)
            for name in CLASS_NAMES
        ])
        results.append(masks.astype(bool))
    return results
class CandidateAdapter:
    pass
'''
    result = run_static_checks(_manifest(
        tmp_path, eager, "uw-madison-gi-tract-image-segmentation"
    ))
    assert any(item.code == "UW_MEM002" and item.severity.value == "warning"
               for item in result.diagnostics)

    unrelated = '''
import numpy as np
def _collect_training_targets(root, image_ids, lookup):
    results = []
    for image_id in image_ids:
        masks = np.stack([
            decode_rle(lookup.get((str(image_id), name), ""), 266, 266)
            for name in CLASS_NAMES
        ])
        results.append(masks.astype(bool))
    return results
class CandidateAdapter:
    pass
'''
    other_root = tmp_path / "training_only"
    other_root.mkdir()
    result = run_static_checks(_manifest(
        other_root, unrelated, "uw-madison-gi-tract-image-segmentation"
    ))
    assert not any(item.code == "UW_MEM002" for item in result.diagnostics)


def test_static_rejects_nonexistent_torch_backends_cuda_is_available(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        """
import torch

def configure_tf32():
    if torch.backends.cuda.is_available():
        return True
    return False

class CandidateAdapter:
    pass
""",
    )
    result = run_static_checks(manifest)
    assert result.status.value == "FAIL"
    assert any(item.code == "SRC_TORCH_API001" for item in result.diagnostics)


def test_static_rejects_cuda_transfer_inside_multiprocess_dataloader_collate(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        tmp_path,
        """
import torch
from torch.utils.data import DataLoader

NUM_WORKERS = 4

def collate(samples, device):
    return torch.stack(samples).to(device)

def make_loader(dataset, device):
    return DataLoader(
        dataset,
        num_workers=NUM_WORKERS,
        collate_fn=lambda samples: collate(samples, device),
    )

class CandidateAdapter:
    pass
""",
    )
    result = run_static_checks(manifest)
    assert result.status.value == "FAIL"
    assert any(item.code == "SRC_DATALOADER_CUDA001" for item in result.diagnostics)


def test_syntax_error_is_confirmed(tmp_path: Path) -> None:
    result = run_static_checks(_manifest(tmp_path, "class CandidateAdapter(:\n"))
    assert result.status.value == "FAIL"
    assert result.diagnostics[0].code == "SRC001"


def test_raw_memmap_npy_cache_reopened_by_numpy_load_is_rejected(tmp_path: Path) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import numpy as np
from pathlib import Path

WORKING = Path('/tmp/cache')

def extract_and_cache(paths, mm_path):
    mm = np.memmap(mm_path, dtype=np.uint8, mode='w+', shape=(len(paths), 3))
    del mm

def prepare(paths):
    train_mm = str(WORKING / 'train_images.npy')
    extract_and_cache(paths, train_mm)

def train():
    train_mm, test_mm = (
        WORKING / 'train_images.npy', WORKING / 'test_images.npy'
    )
    return np.load(train_mm, mmap_mode='r')

if __name__ == '__main__':
    prepare(['image.jpg'])
    train()

class CandidateAdapter:
    pass
"""))
    assert result.status.value == "FAIL"
    assert any(item.code == "NUMPY_MEMMAP_LOAD001" for item in result.diagnostics)


def test_numpy_format_open_memmap_cache_remains_valid(tmp_path: Path) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import numpy as np
from pathlib import Path

WORKING = Path('/tmp/cache')

def extract_and_cache(paths, mm_path):
    mm = np.lib.format.open_memmap(
        mm_path, dtype=np.uint8, mode='w+', shape=(len(paths), 3)
    )
    del mm

def prepare(paths):
    train_mm = str(WORKING / 'train_images.npy')
    extract_and_cache(paths, train_mm)

def train():
    train_mm = WORKING / 'train_images.npy'
    return np.load(train_mm, mmap_mode='r')

if __name__ == '__main__':
    prepare(['image.jpg'])
    train()

class CandidateAdapter:
    pass
"""))
    assert result.status.value == "PASS"


def test_unreached_raw_memmap_writer_is_not_confirmed(tmp_path: Path) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import numpy as np
from pathlib import Path

WORKING = Path('/tmp/cache')

def extract_and_cache(mm_path):
    mm = np.memmap(mm_path, dtype=np.uint8, mode='w+', shape=(2, 3))
    del mm

def prepare():
    train_mm = WORKING / 'train_images.npy'
    if False:
        extract_and_cache(train_mm)

def train():
    train_mm = WORKING / 'train_images.npy'
    return np.load(train_mm, mmap_mode='r')

if __name__ == '__main__':
    prepare()
    train()

class CandidateAdapter:
    pass
"""))
    assert result.status.value == "PASS"


def test_sequential_memory_mapped_numpy_access_warns_without_rejecting(tmp_path: Path) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import numpy as np
def load_cache(path, ids):
    mm = np.load(path, mmap_mode="r")
    for i in range(len(ids)):
        image = np.asarray(mm[i])
        consume(image)
class CandidateAdapter: pass
"""))
    assert result.status.value == "PASS"
    warning = next(item for item in result.diagnostics if item.code == "HOST_MMAP001")
    assert warning.severity.value == "warning"
    assert warning.classification.value == "risk"


def test_memory_map_open_without_iteration_is_not_flagged(tmp_path: Path) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import numpy as np
def load_cache(path):
    mm = np.load(path, mmap_mode="r")
    return mm[0]
class CandidateAdapter: pass
"""))
    assert not any(item.code == "HOST_MMAP001" for item in result.diagnostics)


def test_cuda_autocast_rejects_called_loss_using_binary_cross_entropy(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        tmp_path,
        """
import torch
import torch.nn as nn
import torch.nn.functional as F

class CombinedLoss(nn.Module):
    def forward(self, prediction, target):
        return F.binary_cross_entropy(prediction, target)

def train(model, batch):
    cuda = torch.cuda.is_available()
    criterion = CombinedLoss()
    with torch.cuda.amp.autocast(enabled=cuda):
        output = model(batch)
        return criterion(output, batch)

class CandidateAdapter:
    pass
""",
    )

    result = run_static_checks(manifest)

    assert result.status.value == "FAIL"
    assert any(item.code == "AMP001" for item in result.diagnostics)
    report = check(manifest.source_path, only={"static_source"}, use_cache=False)
    assert json.loads(render_json(report))["overall_status"] == "FAIL"


def test_cuda_autocast_rejects_functional_loss_through_context_helper(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import contextlib
import torch
import torch.nn.functional as F

def pawpularity_loss(prediction, target):
    return F.binary_cross_entropy(prediction, target)

def train(prediction, target):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    def amp_ctx():
        if amp_enabled:
            return torch.cuda.amp.autocast(enabled=True)
        return contextlib.nullcontext()

    with amp_ctx():
        return pawpularity_loss(prediction, target)

class CandidateAdapter:
    pass
"""))

    assert result.status.value == "FAIL"
    assert any(item.code == "AMP001" for item in result.diagnostics)


def test_context_helper_that_disables_gpu_autocast_does_not_reject(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import contextlib
import torch
import torch.nn.functional as F

def loss(prediction, target):
    return F.binary_cross_entropy(prediction, target)

def train(prediction, target):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    def amp_ctx():
        if amp_enabled:
            return contextlib.nullcontext()
        return torch.cuda.amp.autocast(enabled=True)

    with amp_ctx():
        return loss(prediction, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_local_safe_loss_shadows_unsafe_global_loss_under_autocast(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import torch
import torch.nn.functional as F

def loss(prediction, target):
    return F.binary_cross_entropy(prediction, target)

def train(prediction, target):
    def loss(prediction, target):
        return F.mse_loss(prediction, target)
    with torch.cuda.amp.autocast(enabled=True):
        return loss(prediction, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_disabled_cuda_autocast_does_not_reject_binary_cross_entropy(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import torch
import torch.nn.functional as F

def train(prediction, target):
    with torch.cuda.amp.autocast(enabled=False):
        return F.binary_cross_entropy(prediction, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_binary_cross_entropy_outside_autocast_does_not_reject(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import torch
import torch.nn.functional as F

def train(model, prediction, target):
    with torch.cuda.amp.autocast(enabled=True):
        output = model(prediction)
    return F.binary_cross_entropy(output, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_logits_binary_cross_entropy_under_autocast_remains_allowed(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import torch
import torch.nn.functional as F

def train(logits, target):
    with torch.cuda.amp.autocast(enabled=True):
        return F.binary_cross_entropy_with_logits(logits, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_conditional_loss_reassignment_is_not_a_confirmed_autocast_failure(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import torch
import torch.nn.functional as F

class SafeLoss:
    def forward(self, prediction, target):
        return F.mse_loss(prediction, target)

class UnsafeLoss:
    def forward(self, prediction, target):
        return F.binary_cross_entropy(prediction, target)

def train(prediction, target):
    criterion = SafeLoss()
    if False:
        criterion = UnsafeLoss()
    with torch.cuda.amp.autocast(enabled=True):
        return criterion(prediction, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_unreachable_binary_cross_entropy_in_loss_is_not_confirmed(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import torch
import torch.nn.functional as F

class Loss:
    def forward(self, prediction, target):
        if False:
            return F.binary_cross_entropy(prediction, target)
        return F.mse_loss(prediction, target)

def train(prediction, target):
    criterion = Loss()
    with torch.cuda.amp.autocast(enabled=True):
        return criterion(prediction, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_unreachable_unsafe_call_inside_autocast_is_not_confirmed(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import torch
import torch.nn.functional as F

def train(prediction, target):
    with torch.cuda.amp.autocast(enabled=True):
        if False:
            return F.binary_cross_entropy(prediction, target)
        return F.mse_loss(prediction, target)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "AMP001" for item in result.diagnostics)


def test_static_rejects_gpu_ensemble_efficientnet_with_unsupported_img_size(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import timm

DEFAULT_BACKBONE = "swin_tiny_patch4_window7_224"

class PetPawModel:
    def __init__(self, backbone_name=DEFAULT_BACKBONE, img_size=256):
        self.backbone = timm.create_model(
            backbone_name, pretrained=False, num_classes=0, img_size=img_size
        )

def train(device):
    if device.type == "cpu":
        BACKBONES = [DEFAULT_BACKBONE]
    else:
        BACKBONES = ["swin_tiny_patch4_window7_224", "efficientnet_b0"]
    for backbone_name in BACKBONES:
        PetPawModel(backbone_name=backbone_name)

class CandidateAdapter:
    pass
"""))

    assert result.status.value == "FAIL"
    assert any(item.code == "TIM001" for item in result.diagnostics)


def test_static_rejects_main_guard_gpu_ensemble_efficientnet_factory_failure(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import timm

class PetPawModel:
    def __init__(self, backbone_name, img_size=256):
        try:
            self.backbone = timm.create_model(backbone_name, pretrained=True, img_size=img_size)
        except Exception:
            self.backbone = timm.create_model(backbone_name, pretrained=False, img_size=img_size)

if __name__ == "__main__":
    if device.type == "cpu":
        BACKBONES = ["swin_tiny_patch4_window7_224"]
    else:
        BACKBONES = ["swin_tiny_patch4_window7_224", "efficientnet_b0"]
    for index, backbone_name in enumerate(BACKBONES):
        PetPawModel(backbone_name=backbone_name)

class CandidateAdapter:
    pass
"""))

    assert result.status.value == "FAIL"
    assert any(item.code == "TIM001" for item in result.diagnostics)


def test_static_does_not_reject_unreachable_ensemble_constructor(
    tmp_path: Path,
) -> None:
    result = run_static_checks(_manifest(tmp_path, """
import timm

class PetPawModel:
    def __init__(self, backbone_name, img_size=256):
        self.backbone = timm.create_model(backbone_name, img_size=img_size)

if __name__ == "__main__":
    if device.type == "cpu":
        BACKBONES = ["swin_tiny_patch4_window7_224"]
    else:
        BACKBONES = ["swin_tiny_patch4_window7_224", "efficientnet_b0"]
    for backbone_name in BACKBONES:
        if False:
            PetPawModel(backbone_name=backbone_name)

class CandidateAdapter:
    pass
"""))

    assert not any(item.code == "TIM001" for item in result.diagnostics)
