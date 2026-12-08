"""Static preflight for declared model nodes and dataset contracts.

The module has five sections: dataset formats, TensorFlow Record parsing,
competition fixtures, source rules, and command-line entry points. ``check``
applies the controlled-corpus rules; ``check_source`` checks syntax and bounded
static resource hazards in arbitrary agent code. Neither function imports or
executes candidate code.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import csv
import importlib
import importlib.util
import io
import itertools
import json
import math
import os
import pickletools
import struct
import subprocess
import sys
import time
import wave
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
BUILTINS = set(dir(builtins))
BUILTINS.add("__file__")
FUNCTIONAL = {
    "relu",
    "gelu",
    "avg_pool2d",
    "interpolate",
    "elu",
    "scaled_dot_product_attention",
    "cross_entropy",
    "softmax",
    "one_hot",
}


# Dataset contracts and format-specific validators.
@dataclass(frozen=True)
class DatasetContract:
    kind: str
    classes: int = 2
    min_rows: int = 25
    feature_columns: tuple[str, ...] = ()
    label_column: str = "label"
    text_column: str = "text"
    image_size: tuple[int, int] = (16, 16)
    image_mode: str = "RGB"
    sample_rate: int = 8000
    channels: int = 1
    sample_width: int = 2
    frame_count: int = 256


Checker = Callable[[Path, DatasetContract], set[str]]
CHECKERS: dict[str, Checker] = {}


def register_checker(kind: str):
    def register(checker: Checker) -> Checker:
        if kind in CHECKERS:
            raise ValueError(f"duplicate dataset checker: {kind}")
        CHECKERS[kind] = checker
        return checker

    return register


def dataset_issues(path: Path, contract: DatasetContract, cache: dict) -> set[str]:
    """Validate one dataset under its declared contract, caching within a run."""
    path = Path(path)
    key = (path.resolve(), contract)
    if key not in cache:
        try:
            checker = CHECKERS[contract.kind]
        except KeyError as exc:
            raise ValueError(f"unsupported dataset kind: {contract.kind}") from exc
        cache[key] = checker(path, contract)
    return cache[key]


class DatasetValidator:
    """Validate one declared dataset using a format-specific check."""

    def __init__(self, path: Path, contract: DatasetContract):
        self.path = Path(path)
        self.contract = contract

    def _label(self, raw, issues: set[str], prefix: str) -> None:
        if raw is None or raw == "":
            issues.add(
                "missing_label_csv" if prefix == "tabular" else f"{prefix}_bad_label"
            )
            return
        if isinstance(raw, str) and raw.lower() in ("inf", "+inf", "-inf", "infinity"):
            issues.add(
                "inf_label_csv" if prefix == "tabular" else f"{prefix}_bad_label"
            )
            return
        if isinstance(raw, (bool, float)):
            issues.add(
                "invalid_label_csv" if prefix == "tabular" else f"{prefix}_bad_label"
            )
            return
        try:
            label = int(raw)
            if not 0 <= label < self.contract.classes:
                issues.add(
                    "out_of_range_label_csv"
                    if prefix == "tabular"
                    else f"{prefix}_bad_label"
                )
        except (TypeError, ValueError):
            issues.add(
                "invalid_label_csv" if prefix == "tabular" else f"{prefix}_bad_label"
            )

    def _scan_csv(self, path: Path, kind: str, required: tuple[str, ...], on_row):
        if not path.is_file():
            return (
                {"missing_file" if kind == "tabular" else f"{kind}_missing_index"},
                0,
                [],
            )
        issues = set()
        rows = 0
        fields = []
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames or []
                if len(fields) != len(set(fields)):
                    issues.add(
                        "duplicate_csv_column"
                        if kind == "tabular"
                        else f"{kind}_duplicate_index_column"
                    )
                for field in required:
                    if field not in fields:
                        issues.add(
                            ("wrong_column" if field == "label" else "wrong_feature")
                            if kind == "tabular"
                            else f"{kind}_wrong_index_column"
                        )
                for row in reader:
                    rows += 1
                    on_row(row, issues)
        except (OSError, UnicodeError, csv.Error):
            issues.add(
                "unreadable_csv"
                if kind == "tabular"
                else (
                    "text_invalid_utf8"
                    if kind == "text"
                    else f"{kind}_unreadable_index"
                )
            )
        return issues, rows, fields

    def check_tabular_csv(self) -> set[str]:
        def on_row(row, issues):
            for column in self.contract.feature_columns:
                raw = row.get(column)
                if raw is None or raw == "":
                    issues.add("missing_value_csv")
                    continue
                try:
                    number = float(raw)
                except (TypeError, ValueError):
                    issues.add("nonnumeric_csv")
                    continue
                if math.isnan(number):
                    issues.add("nan_csv")
                elif math.isinf(number):
                    issues.add("inf_csv")
            self._label(row.get(self.contract.label_column), issues, "tabular")

        issues, rows, _ = self._scan_csv(
            self.path,
            "tabular",
            (*self.contract.feature_columns, self.contract.label_column),
            on_row,
        )
        if rows < self.contract.min_rows and "missing_file" not in issues:
            issues.add("too_few_rows")
        return issues

    def _asset(self, root: Path, relative, issues: set[str], kind: str) -> Path | None:
        if not isinstance(relative, str) or not relative:
            issues.add(f"{kind}_missing_asset")
            return None
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
            issues.add(f"{kind}_missing_asset")
            return None
        return candidate

    def _image_file(self, path: Path, issues: set[str]) -> None:
        try:
            with Image.open(path) as image:
                if image.size != self.contract.image_size:
                    issues.add("image_wrong_size")
                if image.mode != self.contract.image_mode:
                    issues.add("image_wrong_mode")
                image.verify()
        except (OSError, ValueError, UnidentifiedImageError):
            issues.add("image_corrupt_asset")

    def check_image_index(self) -> set[str]:
        files = set()

        def on_row(row, issues):
            self._label(row.get(self.contract.label_column), issues, "image")
            asset = self._asset(self.path.parent, row.get("file"), issues, "image")
            if asset is not None:
                if asset in files:
                    issues.add("image_duplicate_asset")
                files.add(asset)
                self._image_file(asset, issues)

        issues, rows, _ = self._scan_csv(
            self.path, "image", ("file", self.contract.label_column), on_row
        )
        if rows and rows < self.contract.min_rows:
            issues.add("image_wrong_row_count")
        return issues

    def check_image_directory(self) -> set[str]:
        issues = set()
        if not self.path.is_dir():
            return {"image_missing_directory"}
        if any(
            child.name not in {str(label) for label in range(self.contract.classes)}
            for child in self.path.iterdir()
        ):
            issues.add("image_unexpected_asset")
        count = 0
        for label in range(self.contract.classes):
            class_dir = self.path / str(label)
            if not class_dir.is_dir():
                issues.add("image_missing_class_directory")
                continue
            for asset in class_dir.iterdir():
                if not asset.is_file() or asset.suffix.lower() not in (
                    ".png",
                    ".jpg",
                    ".jpeg",
                ):
                    issues.add("image_unexpected_asset")
                    continue
                count += 1
                self._image_file(asset, issues)
        if count < self.contract.min_rows:
            issues.add("image_wrong_row_count")
        return issues

    def check_text_csv(self) -> set[str]:
        def on_row(row, issues):
            raw = row.get(self.contract.text_column)
            if not isinstance(raw, str) or not raw.strip():
                issues.add("text_missing_value")
            self._label(row.get(self.contract.label_column), issues, "text")

        issues, rows, _ = self._scan_csv(
            self.path,
            "text",
            (self.contract.text_column, self.contract.label_column),
            on_row,
        )
        if rows and rows < self.contract.min_rows:
            issues.add("text_wrong_row_count")
        return issues

    def check_text_jsonl(self) -> set[str]:
        if not self.path.is_file():
            return {"text_missing_file"}
        issues = set()
        rows = 0
        try:
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    rows += 1
                    try:
                        record = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        issues.add("text_invalid_jsonl")
                        continue
                    if not isinstance(record, dict):
                        issues.add("text_invalid_jsonl")
                        continue
                    raw = record.get(self.contract.text_column)
                    if not isinstance(raw, str) or not raw.strip():
                        issues.add("text_missing_value")
                    self._label(record.get(self.contract.label_column), issues, "text")
        except (OSError, UnicodeError):
            issues.add("text_invalid_utf8")
        if rows < self.contract.min_rows:
            issues.add("text_wrong_row_count")
        return issues

    def _audio_file(self, path: Path, issues: set[str]) -> None:
        try:
            with wave.open(str(path), "rb") as handle:
                if handle.getframerate() != self.contract.sample_rate:
                    issues.add("audio_bad_rate")
                if handle.getnchannels() != self.contract.channels:
                    issues.add("audio_stereo")
                if handle.getsampwidth() != self.contract.sample_width:
                    issues.add("audio_bad_width")
                if handle.getnframes() != self.contract.frame_count:
                    issues.add("audio_truncated")
        except (OSError, ValueError, EOFError, wave.Error):
            issues.add("audio_corrupt")

    def check_audio_index(self) -> set[str]:
        def on_row(row, issues):
            self._label(row.get(self.contract.label_column), issues, "audio")
            asset = self._asset(self.path.parent, row.get("file"), issues, "audio")
            if asset is not None:
                self._audio_file(asset, issues)

        issues, rows, _ = self._scan_csv(
            self.path, "audio", ("file", self.contract.label_column), on_row
        )
        if rows and rows < self.contract.min_rows:
            issues.add("audio_wrong_row_count")
        return issues

    def check_audio_directory(self) -> set[str]:
        issues = set()
        if not self.path.is_dir():
            return {"audio_missing_directory"}
        if any(
            child.name not in {str(label) for label in range(self.contract.classes)}
            for child in self.path.iterdir()
        ):
            issues.add("audio_unexpected_asset")
        count = 0
        for label in range(self.contract.classes):
            class_dir = self.path / str(label)
            if not class_dir.is_dir():
                issues.add("audio_missing_class_directory")
                continue
            for asset in class_dir.iterdir():
                if not asset.is_file() or asset.suffix.lower() != ".wav":
                    issues.add("audio_unexpected_asset")
                    continue
                count += 1
                self._audio_file(asset, issues)
        if count < self.contract.min_rows:
            issues.add("audio_wrong_row_count")
        return issues


CHECKERS.update(
    {
        "tabular_csv": lambda path, contract: DatasetValidator(
            path, contract
        ).check_tabular_csv(),
        "image_csv_index": lambda path, contract: DatasetValidator(
            path, contract
        ).check_image_index(),
        "image_directory": lambda path, contract: DatasetValidator(
            path, contract
        ).check_image_directory(),
        "text_csv": lambda path, contract: DatasetValidator(
            path, contract
        ).check_text_csv(),
        "text_jsonl": lambda path, contract: DatasetValidator(
            path, contract
        ).check_text_jsonl(),
        "audio_csv_index": lambda path, contract: DatasetValidator(
            path, contract
        ).check_audio_index(),
        "audio_directory": lambda path, contract: DatasetValidator(
            path, contract
        ).check_audio_directory(),
    }
)

check_tabular_csv = CHECKERS["tabular_csv"]
check_image_index = CHECKERS["image_csv_index"]
check_image_directory = CHECKERS["image_directory"]
check_text_csv = CHECKERS["text_csv"]
check_text_jsonl = CHECKERS["text_jsonl"]
check_audio_index = CHECKERS["audio_csv_index"]
check_audio_directory = CHECKERS["audio_directory"]


_MASK = 0xFFFFFFFF
# TensorFlow Record framing and minimal Example decoding.
_POLYNOMIAL = 0x82F63B78
_MAX_RECORD_BYTES = 128 * 1024 * 1024


def _table():
    values = []
    for start in range(256):
        value = start
        for _ in range(8):
            value = (value >> 1) ^ (_POLYNOMIAL if value & 1 else 0)
        values.append(value)
    return tuple(values)


_CRC_TABLE = _table()


def masked_crc32c(data):
    crc = _MASK
    for byte in data:
        crc = _CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    crc ^= _MASK
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & _MASK


def records(path: Path):
    """Yield complete payloads; reject truncated or checksum-failing records."""
    with path.open("rb") as handle:
        while True:
            length_bytes = handle.read(8)
            if not length_bytes:
                return
            if len(length_bytes) != 8:
                raise ValueError("truncated TFRecord length")
            length_crc = handle.read(4)
            if len(length_crc) != 4 or struct.unpack("<I", length_crc)[
                0
            ] != masked_crc32c(length_bytes):
                raise ValueError("invalid TFRecord length checksum")
            length = struct.unpack("<Q", length_bytes)[0]
            if length > _MAX_RECORD_BYTES:
                raise ValueError("oversized TFRecord")
            payload = handle.read(length)
            data_crc = handle.read(4)
            if len(payload) != length or len(data_crc) != 4:
                raise ValueError("truncated TFRecord payload")
            if struct.unpack("<I", data_crc)[0] != masked_crc32c(payload):
                raise ValueError("invalid TFRecord payload checksum")
            yield payload


def _varint(data, offset):
    result = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError("truncated protobuf varint")
        byte = data[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, offset
    raise ValueError("oversized protobuf varint")


def _fields(data):
    offset = 0
    while offset < len(data):
        tag, offset = _varint(data, offset)
        number, wire = tag >> 3, tag & 7
        if number == 0:
            raise ValueError("invalid protobuf field")
        if wire == 0:
            value, offset = _varint(data, offset)
        elif wire == 2:
            length, offset = _varint(data, offset)
            end = offset + length
            if end > len(data):
                raise ValueError("truncated protobuf bytes")
            value = data[offset:end]
            offset = end
        elif wire in (1, 5):
            end = offset + (8 if wire == 1 else 4)
            if end > len(data):
                raise ValueError("truncated protobuf fixed field")
            value = data[offset:end]
            offset = end
        else:
            raise ValueError("unsupported protobuf wire type")
        yield number, wire, value


def _only(fields, number, wire):
    matches = [
        value for field, kind, value in fields if field == number and kind == wire
    ]
    if len(matches) != 1:
        raise ValueError("missing or repeated protobuf feature")
    return matches[0]


def cassava_example(payload):
    """Read image bytes and integer target from a tf.train.Example payload."""
    features_blob = _only(list(_fields(payload)), 1, 2)
    features = {}
    for number, wire, entry in _fields(features_blob):
        if (number, wire) != (1, 2):
            continue
        parts = list(_fields(entry))
        key = _only(parts, 1, 2).decode("utf-8")
        if key in features:
            raise ValueError("duplicate protobuf feature")
        features[key] = _only(parts, 2, 2)
    image_feature = _only(list(_fields(features["image"])), 1, 2)
    image = _only(list(_fields(image_feature)), 1, 2)
    target_feature = _only(list(_fields(features["target"])), 3, 2)
    target_fields = list(_fields(target_feature))
    unpacked = [
        value for number, wire, value in target_fields if (number, wire) == (1, 0)
    ]
    packed = [
        value for number, wire, value in target_fields if (number, wire) == (1, 2)
    ]
    if packed:
        if len(packed) != 1 or unpacked:
            raise ValueError("repeated target")
        offset = 0
        unpacked = []
        while offset < len(packed[0]):
            value, offset = _varint(packed[0], offset)
            unpacked.append(value)
    if len(unpacked) != 1:
        raise ValueError("missing or repeated target")
    target = unpacked[0]
    if target >= 1 << 63:
        target -= 1 << 64
    return image, target


# Competition-specific dataset and source checks.
TASKS = {
    "petfinder-pawpularity-score": ("Id", "Pawpularity", "regression", 1),
    "cassava-leaf-disease-classification": ("image_id", "label", "classification", 5),
    "uw-madison-gi-tract-image-segmentation": (
        "id",
        "segmentation",
        "segmentation",
        768,
    ),
    "aptos2019-blindness-detection": ("id_code", "diagnosis", "classification", 5),
    "seti-breakthrough-listen": ("id", "target", "classification", 2),
    "freesound-audio-tagging-2019": ("fname", "labels", "multilabel", 3),
    "google-quest-challenge": (
        "qa_id",
        "question_asker_intent_understanding",
        "regression",
        30,
    ),
    "jigsaw-toxic-comment-classification-challenge": ("id", "toxic", "multilabel", 6),
    "chaii-hindi-and-tamil-question-answering": ("id", "answer_start", "regression", 2),
}
PHOTO = "Focus Eyes Face Near Action Accessory Group Collage Human Occlusion Info Blur".split()
ORGANS = ("large_bowel", "small_bowel", "stomach")
JIGSAW = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")

QUEST_FIRST = "question_asker_intent_understanding"


class MissingZipCSV(Exception):
    pass


@contextmanager
def _csv_stream(path):
    if path.suffix.lower() != ".zip":
        with path.open(newline="", encoding="utf-8") as handle:
            yield handle
        return
    with zipfile.ZipFile(path) as archive:
        csv_names = [
            item.filename
            for item in archive.infolist()
            if not item.is_dir() and item.filename.lower().endswith(".csv")
        ]
        preferred = path.name[:-4]
        if preferred in csv_names:
            member = preferred
        elif len(csv_names) == 1:
            member = csv_names[0]
        else:
            raise MissingZipCSV(path)
        with archive.open(member) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8", newline="") as handle:
                yield handle


def assignment(tree, key):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == key for t in node.targets
        ):
            try:
                return ast.literal_eval(node.value)
            except (TypeError, ValueError):
                return None
    return None


def _number(raw, low, high):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and low <= value <= high


def _kaggle_asset(root, relative, issues):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        issues.add("missing_asset")
        return None
    return path


def _image(path, issues, grayscale=False):
    try:
        with Image.open(path) as image:
            if (
                min(image.size) < 1
                or (grayscale and image.mode not in ("I;16", "I;16B", "I"))
                or (not grayscale and image.mode != "RGB")
            ):
                issues.add("bad_asset_shape_or_type")
            dimensions = image.size
            image.load()
            return dimensions
    except (OSError, ValueError, UnidentifiedImageError):
        issues.add("corrupt_asset")
        return None


def _image_in_archive(root, archive_name, filename, issues):
    archive_path = root / archive_name
    if not archive_path.is_file():
        issues.add("missing_asset")
        return
    try:
        with zipfile.ZipFile(archive_path) as archive:
            matches = [
                item
                for item in archive.infolist()
                if not item.is_dir() and Path(item.filename).name == filename
            ]
            if len(matches) != 1:
                issues.add("missing_asset" if not matches else "ambiguous_asset")
                return
            with archive.open(matches[0]) as raw:
                _image(io.BytesIO(raw.read()), issues)
    except zipfile.BadZipFile:
        issues.add("zip_corrupt")
    except (OSError, ValueError):
        issues.add("corrupt_asset")


def _rle(raw, size, issues):
    if raw in (None, ""):
        return
    try:
        values = [int(v) for v in raw.split()]
    except (AttributeError, ValueError):
        issues.add("invalid_target")
        return
    if len(values) % 2 or any(
        start < 1 or length < 1 or start + length - 1 > size
        for start, length in zip(values[::2], values[1::2])
    ):
        issues.add("invalid_target")


def _audio_info(root, folder, filename, issues):
    import soundfile as sf

    path = root / folder / filename
    try:
        if path.is_file():
            info = sf.info(path)
        else:
            archive_path = root / f"{folder}.zip"
            if not archive_path.is_file():
                issues.add("missing_asset")
                return
            with zipfile.ZipFile(archive_path) as archive:
                matches = [
                    item
                    for item in archive.infolist()
                    if not item.is_dir() and Path(item.filename).name == filename
                ]
                if len(matches) != 1:
                    issues.add("missing_asset" if not matches else "ambiguous_asset")
                    return
                with archive.open(matches[0]) as raw:
                    info = sf.info(io.BytesIO(raw.read()))
        if info.frames < 1 or info.samplerate < 1 or info.channels not in (1, 2):
            issues.add("bad_asset_shape_or_type")
    except zipfile.BadZipFile:
        issues.add("zip_corrupt")
    except (OSError, ValueError, RuntimeError):
        issues.add("corrupt_asset")


def _cassava_tfrecord_issues(index, issues):
    shards = sorted(
        path
        for path in index.iterdir()
        if path.is_file() and path.suffix.lower() in (".tfrec", ".tfrecord")
    )
    if not shards:
        issues.add("missing_file")
        return
    count = 0
    for shard in shards:
        try:
            for payload in records(shard):
                count += 1
                try:
                    image, target = cassava_example(payload)
                except (KeyError, UnicodeError, ValueError):
                    issues.add("invalid_record_schema")
                    continue
                if target not in range(5):
                    issues.add("invalid_target")
                _image(io.BytesIO(image), issues)
        except (OSError, ValueError):
            issues.add("corrupt_tfrecord")
    if count < 6:
        issues.add("too_few_rows")


class CompetitionValidator:
    """Check one competition index and its referenced assets."""

    def __init__(self, task, index, root, cache):
        self.task = task
        self.index = index
        self.root = root
        self.cache = cache
        self.issues = set()
        self.required = set()
        self.vocabulary = set()
        self.organ_seen = {}
        self.target_field = None

    def _schema(self):
        """Return required columns and optional label vocabulary."""
        input_field, target_field, _, _ = TASKS[self.task]
        required = {input_field, target_field}
        vocabulary = set()
        if self.task == "petfinder-pawpularity-score":
            required.update(PHOTO)
        elif self.task == "uw-madison-gi-tract-image-segmentation":
            required.add("class")
        elif self.task == "google-quest-challenge":
            required.update(("question_title", "question_body", "answer"))
            sample = self.root / "sample_submission.csv"
            if sample.is_file():
                with sample.open(newline="", encoding="utf-8") as handle:
                    targets = (csv.reader(handle).__next__())[1:]
                required.update(targets)
                if len(targets) != 30 or targets[0] != QUEST_FIRST:
                    self.issues.add("wrong_target_schema")
            else:
                self.issues.add("missing_target_schema")
        elif self.task == "jigsaw-toxic-comment-classification-challenge":
            required.update(JIGSAW)
            required.add("comment_text")
        elif self.task == "chaii-hindi-and-tamil-question-answering":
            required.update(("context", "question", "answer_text", "language"))
        if self.task == "freesound-audio-tagging-2019":
            try:
                with (self.root / "sample_submission.csv").open(
                    newline="", encoding="utf-8"
                ) as handle:
                    vocabulary = set(next(csv.reader(handle))[1:])
            except (OSError, UnicodeError, StopIteration):
                self.issues.add("missing_target_schema")
        return required, vocabulary

    def _check_petfinder_row(self, row, ident):
        if not _number(row.get(self.target_field), 0, 100) or any(
            not _number(row.get(column), 0, 1) for column in PHOTO
        ):
            self.issues.add("invalid_target")
        path = _kaggle_asset(self.root, f"train/{ident}.jpg", self.issues)
        if path:
            _image(path, self.issues)

    def _check_cassava_row(self, row, ident):
        target = row.get(self.target_field)
        if not _number(target, 0, 4) or not str(target).isdigit():
            self.issues.add("invalid_target")
        path = _kaggle_asset(self.root, f"train_images/{ident}", self.issues)
        if path:
            _image(path, self.issues)

    def _check_gi_tract_row(self, row, ident):
        organ = row.get("class")
        if organ not in ORGANS:
            self.issues.add("invalid_target")
        self.organ_seen.setdefault(ident, set()).add(organ)
        try:
            case, day, _, slice_id = str(ident).split("_")
            scans = list(
                (self.root / "train" / case / f"{case}_{day}" / "scans").glob(
                    f"slice_{slice_id}_*.png"
                )
            )
        except ValueError:
            self.issues.add("missing_asset")
            return
        if len(scans) != 1:
            self.issues.add("missing_asset" if not scans else "ambiguous_asset")
            return
        dimensions = _image(scans[0], self.issues, grayscale=True)
        if dimensions:
            _rle(row.get(self.target_field), dimensions[0] * dimensions[1], self.issues)

    def _check_aptos_row(self, row, ident):
        target = row.get(self.target_field)
        if not str(target).isdigit() or not _number(target, 0, 4):
            self.issues.add("invalid_target")
        path = self.root / "train_images" / f"{ident}.png"
        if path.is_file():
            _image(path, self.issues)
        else:
            _image_in_archive(self.root, "train.zip", f"{ident}.png", self.issues)

    def _check_seti_row(self, row, ident):
        if str(row.get(self.target_field)) not in ("0", "1"):
            self.issues.add("invalid_target")
        path = _kaggle_asset(
            self.root, f"train/{str(ident)[0]}/{ident}.npy", self.issues
        )
        if path:
            try:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if array.shape != (6, 273, 256) or array.dtype != np.float16:
                    self.issues.add("bad_asset_shape_or_type")
            except (OSError, ValueError, EOFError):
                self.issues.add("corrupt_asset")

    def _check_freesound_row(self, row, ident):
        labels = str(row.get(self.target_field, "")).split(",")
        if not labels or any(label not in self.vocabulary for label in labels):
            self.issues.add("invalid_target")
        folder = (
            "train_noisy"
            if self.index.name.startswith("train_noisy")
            else "train_curated"
        )
        _audio_info(self.root, folder, str(ident), self.issues)

    def _check_quest_row(self, row, ident):
        if any(
            not str(row.get(column, "")).strip()
            for column in ("question_title", "question_body", "answer")
        ):
            self.issues.add("missing_text")
        if any(
            not _number(row.get(column), 0, 1)
            for column in self.required
            if column.startswith(("question_", "answer_"))
            and column not in ("question_title", "question_body", "answer")
        ):
            self.issues.add("invalid_target")

    def _check_jigsaw_row(self, row, ident):
        if not str(row.get("comment_text", "")).strip():
            self.issues.add("missing_text")
        if any(row.get(column) not in ("0", "1") for column in JIGSAW):
            self.issues.add("invalid_target")

    def _check_chaii_row(self, row, ident):
        context = row.get("context") or ""
        question = row.get("question") or ""
        answer = row.get("answer_text") or ""
        if not context.strip() or not question.strip() or not answer.strip():
            self.issues.add("missing_text")
        if row.get("language") not in ("hindi", "tamil"):
            self.issues.add("invalid_language")
        try:
            start = int(row.get(self.target_field))
            if start < 0 or (
                context[start : start + len(answer)] != answer and answer not in context
            ):
                self.issues.add("invalid_target")
        except (ValueError, TypeError):
            self.issues.add("invalid_target")

    _ROW_CHECKERS = {
        "petfinder-pawpularity-score": _check_petfinder_row,
        "cassava-leaf-disease-classification": _check_cassava_row,
        "uw-madison-gi-tract-image-segmentation": _check_gi_tract_row,
        "aptos2019-blindness-detection": _check_aptos_row,
        "seti-breakthrough-listen": _check_seti_row,
        "freesound-audio-tagging-2019": _check_freesound_row,
        "google-quest-challenge": _check_quest_row,
        "jigsaw-toxic-comment-classification-challenge": _check_jigsaw_row,
        "chaii-hindi-and-tamil-question-answering": _check_chaii_row,
    }

    def _rows(self):
        """Stream rows and report index read failures as findings."""
        try:
            with _csv_stream(self.index) as handle:
                yield from csv.DictReader(handle)
        except MissingZipCSV:
            self.issues.add("zip_missing_csv")
        except zipfile.BadZipFile:
            self.issues.add("zip_corrupt")
        except (OSError, UnicodeError, csv.Error):
            self.issues.add("unreadable_index")

    def check(self):
        key = (self.task, self.index.resolve(), self.root.resolve())
        if key in self.cache:
            return self.cache[key]
        if self.task == "cassava-leaf-disease-classification" and self.index.is_dir():
            _cassava_tfrecord_issues(self.index, self.issues)
            self.cache[key] = self.issues
            return self.issues
        if not self.index.is_file():
            return {"missing_file"}
        try:
            with _csv_stream(self.index) as handle:
                fields = csv.DictReader(handle).fieldnames or []
        except MissingZipCSV:
            return {"zip_missing_csv"}
        except zipfile.BadZipFile:
            return {"zip_corrupt"}
        except (OSError, UnicodeError, csv.Error):
            return {"unreadable_index"}

        input_field, self.target_field, _, _ = TASKS[self.task]
        self.required, self.vocabulary = self._schema()
        if len(fields) != len(set(fields)):
            self.issues.add("duplicate_column")
        if not self.required.issubset(fields):
            self.issues.add("wrong_header")

        check_row = self._ROW_CHECKERS[self.task]
        seen = set()
        row_count = 0
        for row in self._rows():
            row_count += 1
            ident = row.get(input_field)
            unique_key = (
                (ident, row.get("class"))
                if self.task == "uw-madison-gi-tract-image-segmentation"
                else ident
            )
            if unique_key in seen:
                self.issues.add("duplicate_id")
            seen.add(unique_key)
            if ident in (None, ""):
                self.issues.add(
                    "missing_text"
                    if self.task
                    in (
                        "google-quest-challenge",
                        "jigsaw-toxic-comment-classification-challenge",
                        "chaii-hindi-and-tamil-question-answering",
                    )
                    else "missing_asset"
                )
                continue
            check_row(self, row, ident)

        if self.task == "uw-madison-gi-tract-image-segmentation" and any(
            value != set(ORGANS) for value in self.organ_seen.values()
        ):
            self.issues.add("missing_organ_mask")
        if row_count < 6:
            self.issues.add("too_few_rows")
        self.cache[key] = self.issues
        return self.issues


def kaggle_dataset_issues(task, index, root, cache):
    """Compatibility entry point for competition dataset validation."""
    return CompetitionValidator(task, index, root, cache).check()


def check_kaggle(path, tree, cache):
    task = assignment(tree, "TASK")
    issues = set()
    if task not in TASKS:
        return ["unknown_task"]
    expected_input, expected_target, expected_type, expected_dim = TASKS[task]
    if assignment(tree, "INPUT_FIELD") != expected_input:
        issues.add("wrong_input_field")
    if assignment(tree, "TARGET_FIELD") != expected_target:
        issues.add("wrong_target_field")
    if (
        assignment(tree, "TASK_TYPE") != expected_type
        or assignment(tree, "OUT_DIM") != expected_dim
    ):
        issues.add("wrong_task_shape")
    index = assignment(tree, "DATA_INDEX")
    root = assignment(tree, "ASSET_ROOT")
    base = Path(__file__).resolve().parent
    if not isinstance(index, str) or not isinstance(root, str):
        issues.add("missing_file")
    else:
        index_path = (base / index).resolve()
        root_path = (base / root).resolve()
        if not index_path.is_relative_to(base) or not root_path.is_relative_to(base):
            issues.add("unsafe_path")
        else:
            issues.update(kaggle_dataset_issues(task, index_path, root_path, cache))
    run = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run"
        ),
        None,
    )
    if run is None:
        return sorted(issues | {"missing_pipeline"})
    for node in ast.walk(run):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "loss" for t in node.targets
        ):
            if any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "detach"
                for n in ast.walk(node.value)
            ):
                issues.add("detached_loss")
        if isinstance(node, ast.With) and any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "no_grad"
            for item in node.items
            for n in ast.walk(item.context_expr)
        ):
            if any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "model"
                and any(
                    isinstance(arg, ast.Name) and arg.id == "xtrain" for arg in n.args
                )
                for n in ast.walk(node)
            ):
                issues.add("no_grad_train")
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Tuple)
            and {elt.id for elt in t.elts if isinstance(elt, ast.Name)}
            == {"xval", "yval"}
            for t in node.targets
        ):
            if "features[:4]" in ast.unparse(
                node.value
            ) or "targets[:4]" in ast.unparse(node.value):
                issues.add("validation_on_train")
    return sorted(issues)


# Image, text, and audio source contracts.
def constants(tree):
    values = {}
    for n in tree.body:
        if (
            isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
        ):
            try:
                values[n.targets[0].id] = ast.literal_eval(n.value)
            except (ValueError, TypeError):
                pass
    return values


def check_modality(path, tree, cache):
    values = constants(tree)
    modality = values.get("MODALITY")
    issues = set()
    if modality not in ("image", "text", "audio"):
        return ["unknown_modality"]
    index_name = values.get("INDEX_FILE")
    if not isinstance(index_name, str) or Path(index_name).name != index_name:
        issues.add(f"{modality}_missing_index")
    else:
        index = ROOT / "data" / index_name
        kind = {
            "image": "image_csv_index",
            "text": "text_csv",
            "audio": "audio_csv_index",
        }[modality]
        issues.update(dataset_issues(index, DatasetContract(kind, min_rows=32), cache))

    # Canonicalized syntax ignores quote style and ordinary whitespace.
    code = ast.unparse(tree).replace('"', "'").replace(" ", "").replace("\n", "")
    if modality == "image":
        if "image.convert('L')" in code:
            issues.add("image_grayscale")
        if "dtype=np.uint8" in code:
            issues.add("image_uint8_tensor")
        elif "np.asarray(image,dtype=np.float32)/255.0" not in code:
            issues.add("image_unnormalized")
        if "permute(2,0,1)" not in code:
            issues.add("image_channel_order")
        if "table['class']" in code:
            issues.add("image_wrong_label_column")
        if "root/'absent'" in code:
            issues.add("image_wrong_root")
        if "resize((8,8))" in code:
            issues.add("image_bad_resize")
        if "[::-1].copy()" in code:
            issues.add("image_label_permutation")
        if values.get("IMAGE_SIZE") != (16, 16):
            issues.add("image_wrong_size_contract")
    elif modality == "text":
        if "VOCAB.get(word,len(VOCAB))" in code:
            issues.add("text_oov_bad_id")
        if "ids+[-1]*" in code:
            issues.add("text_negative_pad")
        if "str(text).split()" in code:
            issues.add("text_no_lower")
        if "split(',')" in code:
            issues.add("text_wrong_split")
        if (
            "str(text).lower().split()" in code
            and "str(text).lower().split()[:MAX_TOKENS]" not in code
        ):
            issues.add("text_no_truncate")
        if "dtype=torch.float32" in code:
            issues.add("text_float_ids")
        if "mask=(x==0)" in code:
            issues.add("text_invert_mask")
        if "table['sentence']" in code:
            issues.add("text_wrong_column")
        if "[::-1].copy()" in code:
            issues.add("text_label_permutation")
        if values.get("MAX_TOKENS") != 8:
            issues.add("text_wrong_length_contract")
    else:
        for key, expected, bug in (
            ("SAMPLE_RATE", 8000, "audio_wrong_rate_constant"),
            ("CHANNELS", 1, "audio_wrong_channels_constant"),
            ("SAMPLE_WIDTH", 2, "audio_wrong_width_constant"),
            ("FRAME_COUNT", 256, "audio_wrong_frames_constant"),
        ):
            if values.get(key) != expected:
                issues.add(bug)
        if "dtype='>i2'" in code:
            issues.add("audio_endian")
        if "/32768.0" not in code:
            issues.add("audio_no_normalize")
        if "table['class']" in code:
            issues.add("audio_wrong_label_column")
        if "[::-1].copy()" in code:
            issues.add("audio_label_permutation")
    return sorted(issues)


# Shared abstract-syntax-tree helpers and controlled model-node rules.
def name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def target_names(node):
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        return set().union(*(target_names(e) for e in node.elts))
    return set()


def assigned(tree, variable):
    if not hasattr(tree, "_assignment_index"):
        index = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                targets = n.targets
            elif isinstance(n, ast.AnnAssign):
                targets = [n.target]
            else:
                continue
            for target in targets:
                for target_name in target_names(target):
                    index.setdefault(target_name, []).append(n)
        tree._assignment_index = index
    return tree._assignment_index.get(variable, [])


def value(statement):
    return statement.value


def unparse(node):
    return ast.unparse(node) if node is not None else ""


def has_call(node, call_name):
    return any(
        isinstance(n, ast.Call) and name(n.func) == call_name for n in ast.walk(node)
    )


def literal_assignment(tree, variable):
    matches = assigned(tree, variable)
    if not matches:
        return None
    try:
        return ast.literal_eval(value(matches[0]))
    except (ValueError, TypeError, MemoryError):
        return None


def local_unknowns(function, global_names):
    local = {
        a.arg
        for a in function.args.posonlyargs
        + function.args.args
        + function.args.kwonlyargs
    }
    if function.args.vararg:
        local.add(function.args.vararg.arg)
    if function.args.kwarg:
        local.add(function.args.kwarg.arg)
    nodes = list(ast.walk(function))
    local.update(
        n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    unknown = set()
    for n in nodes:
        if (
            isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Load)
            and n.id not in local | global_names | BUILTINS
        ):
            unknown.add(n.id)
    return unknown


class SourceResourceChecker:
    """Detect one high-confidence container resource hazard without running code."""

    def __init__(self, tree: ast.AST, shared_memory_bytes: int | None):
        self.tree = tree
        self.shared_memory_bytes = shared_memory_bytes
        self.parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        self.class_constants = {}
        for statement in getattr(tree, "body", []):
            if not isinstance(statement, ast.ClassDef):
                continue
            for member in statement.body:
                if not isinstance(member, ast.Assign):
                    continue
                if not isinstance(member.value, ast.Constant) or type(member.value.value) is not int:
                    continue
                for target in member.targets:
                    if isinstance(target, ast.Name):
                        self.class_constants[f"{statement.name}.{target.id}"] = member.value.value
        self.assignments = {}
        for scope in ast.walk(tree):
            main_guard = (
                isinstance(scope, ast.If)
                and isinstance(scope.test, ast.Compare)
                and isinstance(scope.test.left, ast.Name)
                and scope.test.left.id == "__name__"
                and len(scope.test.ops) == 1
                and isinstance(scope.test.ops[0], ast.Eq)
                and len(scope.test.comparators) == 1
                and isinstance(scope.test.comparators[0], ast.Constant)
                and scope.test.comparators[0].value == "__main__"
            )
            if not isinstance(scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)) and not main_guard:
                continue
            values = {}
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for argument in scope.args.posonlyargs + scope.args.args + scope.args.kwonlyargs:
                    values[argument.arg] = [(0, None)]
            for statement in scope.body:
                if isinstance(statement, ast.Assign):
                    for target in statement.targets:
                        if isinstance(target, ast.Name):
                            values.setdefault(target.id, []).append((statement.lineno, statement.value))
            self.assignments[scope] = values

    def _binding(self, name: str, context: ast.AST) -> ast.AST | None:
        line = getattr(context, "lineno", 0)
        scope = context
        while scope is not None:
            assignments = self.assignments.get(scope, {})
            if name in assignments:
                earlier = [value for assigned_line, value in assignments[name] if assigned_line <= line]
                return earlier[-1] if earlier else None
            scope = self.parents.get(scope)
        return None

    def _integer(self, node: ast.AST | None, context: ast.AST) -> int | None:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            bound = self._binding(node.id, context)
            if isinstance(bound, (ast.Constant, ast.Attribute, ast.IfExp)):
                return self._integer(bound, context)
            return None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return self.class_constants.get(f"{node.value.id}.{node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "int" and len(node.args) == 1:
            return self._integer(node.args[0], context)
        if isinstance(node, ast.IfExp):
            values = [self._integer(node.body, context), self._integer(node.orelse, context)]
            known = [value for value in values if value is not None]
            return max(known) if known else None
        return None

    def _dataset_constructor(self, loader: ast.Call) -> ast.Call | None:
        dataset = loader.args[0] if loader.args else next(
            (item.value for item in loader.keywords if item.arg == "dataset"), None
        )
        if isinstance(dataset, ast.Name):
            dataset = self._binding(dataset.id, loader)
        return dataset if isinstance(dataset, ast.Call) else None

    def _image_area(self, loader: ast.Call) -> int | None:
        calls = [node for node in ast.walk(self.tree) if isinstance(node, ast.Call)]
        pil_rgb = any(
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "convert"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value == "RGB"
            for call in calls
        )
        cv2_rgb = any(
            name(call.func) == "cv2.cvtColor"
            and len(call.args) > 1
            and name(call.args[1]) == "cv2.COLOR_BGR2RGB"
            for call in calls
        ) and any(name(call.func) == "Image.fromarray" for call in calls)
        if not (pil_rgb or cv2_rgb):
            return None
        dataset = self._dataset_constructor(loader)
        factory_sizes: dict[str, int] = {}
        if dataset is not None:
            transform = next(
                (item.value for item in dataset.keywords if item.arg == "transform"),
                None,
            )
            if transform is None and isinstance(dataset.func, ast.Name):
                dataset_class = next(
                    (statement for statement in getattr(self.tree, "body", [])
                     if isinstance(statement, ast.ClassDef)
                     and statement.name == dataset.func.id),
                    None,
                )
                constructor = next(
                    (member for member in dataset_class.body
                     if isinstance(member, ast.FunctionDef)
                     and member.name == "__init__"),
                    None,
                ) if dataset_class is not None else None
                if constructor is not None:
                    parameters = [argument.arg for argument in constructor.args.args[1:]]
                    if "transform" in parameters:
                        index = parameters.index("transform")
                        if index < len(dataset.args):
                            transform = dataset.args[index]
            if isinstance(transform, ast.Name):
                transform = self._binding(transform.id, dataset)
            if isinstance(transform, ast.Call):
                calls = [transform]
                if isinstance(transform.func, ast.Name):
                    factory = next((statement for statement in getattr(self.tree, "body", [])
                                    if isinstance(statement, ast.FunctionDef)
                                    and statement.name == transform.func.id), None)
                    if factory is not None:
                        if (not factory.args.vararg and not factory.args.kwarg
                                and not any(isinstance(arg, ast.Starred) for arg in transform.args)
                                and not any(keyword.arg is None for keyword in transform.keywords)):
                            parameters = factory.args.posonlyargs + factory.args.args
                            defaults = [None] * (len(parameters) - len(factory.args.defaults)) + list(factory.args.defaults)
                            explicit = {keyword.arg: keyword.value for keyword in transform.keywords}
                            for index, parameter in enumerate(parameters):
                                supplied = (transform.args[index] if index < len(transform.args)
                                            else explicit.get(parameter.arg, defaults[index]))
                                value = self._integer(supplied, transform)
                                rebound = any(isinstance(item, ast.Name)
                                              and isinstance(item.ctx, ast.Store)
                                              and item.id == parameter.arg
                                              for statement in factory.body for item in ast.walk(statement))
                                if value is not None and not rebound:
                                    factory_sizes[parameter.arg] = value
                        returned = [statement.value for statement in factory.body
                                    if isinstance(statement, ast.Return)
                                    and isinstance(statement.value, ast.Call)]
                        if returned:
                            calls = returned
        areas = []
        for call in calls:
            if not isinstance(call.func, ast.Attribute) or call.func.attr != "Compose" or not call.args:
                continue
            transforms = call.args[0]
            if not isinstance(transforms, (ast.List, ast.Tuple)):
                continue
            area = None
            for transform in transforms.elts:
                if not isinstance(transform, ast.Call) or not isinstance(transform.func, ast.Attribute):
                    continue
                transform_name = transform.func.attr
                if transform_name == "ToTensor":
                    if area is not None:
                        areas.append(area)
                    break
                if transform_name not in {"RandomResizedCrop", "CenterCrop", "RandomCrop", "Resize"} or not transform.args:
                    continue
                size = transform.args[0]
                if isinstance(size, (ast.Tuple, ast.List)) and len(size.elts) == 2:
                    height, width = (factory_sizes.get(item.id) if isinstance(item, ast.Name)
                                     and item.id in factory_sizes else self._integer(item, transform)
                                     for item in size.elts)
                    area = height * width if height is not None and width is not None else None
                elif transform_name != "Resize":
                    side = (factory_sizes.get(size.id) if isinstance(size, ast.Name)
                            and size.id in factory_sizes else self._integer(size, transform))
                    area = side * side if side is not None else None
                else:
                    area = None
        return max(areas) if areas else None

    def _non_image_dataset(self, loader: ast.Call) -> bool:
        dataset = self._dataset_constructor(loader)
        if not isinstance(dataset, ast.Call) or not isinstance(dataset.func, ast.Name):
            return False
        if any(
            isinstance(statement, ast.ImportFrom)
            and statement.module == "torch.utils.data"
            and any(
                imported.name == "TensorDataset"
                and (imported.asname or imported.name) == dataset.func.id
                for imported in statement.names
            )
            for statement in getattr(self.tree, "body", [])
        ):
            return True
        for statement in getattr(self.tree, "body", []):
            if not isinstance(statement, ast.ClassDef) or statement.name != dataset.func.id:
                continue
            getter = next(
                (member for member in statement.body
                 if isinstance(member, ast.FunctionDef) and member.name == "__getitem__"),
                None,
            )
            if getter is None:
                return False
            if any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"open", "convert"}
                for node in ast.walk(statement)
            ):
                return False
            inputs = [*dataset.args, *(item.value for item in dataset.keywords)]
            for argument in inputs:
                origin = self._binding(argument.id, dataset) if isinstance(argument, ast.Name) else argument
                if origin is not None and any(
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "convert"
                    and len(node.args) == 1
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "RGB"
                    for node in ast.walk(origin)
                ):
                    return False
            return all(
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and (
                    (node.func.value.id == "torch" and node.func.attr == "tensor")
                    or (node.func.value.id == "np" and node.func.attr == "asarray")
                )
                for node in ast.walk(getter)
                if isinstance(node, ast.Call)
            )
        return False

    def diagnostics(self) -> list[dict]:
        if self.shared_memory_bytes is None or self.shared_memory_bytes < 0:
            return []
        for call in (node for node in ast.walk(self.tree) if isinstance(node, ast.Call)):
            func_name = call.func.attr if isinstance(call.func, ast.Attribute) else (
                call.func.id if isinstance(call.func, ast.Name) else ""
            )
            if func_name != "DataLoader":
                continue
            if self._non_image_dataset(call):
                continue
            image_area = self._image_area(call)
            if image_area is None:
                continue
            keywords = {item.arg: item.value for item in call.keywords}
            workers = self._integer(keywords.get("num_workers"), call)
            batch = self._integer(keywords.get("batch_size"), call)
            prefetch = self._integer(keywords.get("prefetch_factor"), call) or 2
            if not workers or not batch or workers < 2 or batch < 2:
                continue
            estimated_bytes = workers * prefetch * batch * 3 * image_area * 4
            if estimated_bytes > 2 * self.shared_memory_bytes:
                return [{
                    "code": "dataloader_shm_risk",
                    "line": call.lineno,
                    "message": (
                        f"DataLoader may need about {estimated_bytes // (1024 * 1024)} MiB "
                        f"of shared-memory image buffers, but only "
                        f"{self.shared_memory_bytes // (1024 * 1024)} MiB is available; "
                        "reduce workers/batch/prefetch or enlarge Docker --shm-size before execution"
                    ),
                }]
        return []


class SourceDenseCacheMemoryChecker:
    """Bound a full-dataset NumPy cache when its cardinality is explicit."""

    def __init__(self, tree: ast.AST, candidate_memory_limit_bytes: int | None):
        self.tree = tree
        self.limit = candidate_memory_limit_bytes

    def diagnostics(self) -> list[dict]:
        if self.limit is None:
            return []
        constants = {
            target.id: statement.value.value
            for statement in getattr(self.tree, "body", [])
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Constant)
            and type(statement.value.value) is int
            for target in statement.targets if isinstance(target, ast.Name)
        }
        list_stack_risk = self._list_stack_diagnostics(constants)
        if list_stack_risk:
            return list_stack_risk
        split_cache_risk = self._capped_split_cache_diagnostics(constants)
        if split_cache_risk:
            return split_cache_risk
        concat_cache_risk = self._sampled_concat_split_cache_diagnostics()
        if concat_cache_risk:
            return concat_cache_risk
        lazy_cache_risk = self._lazy_dataset_cache_diagnostics(constants)
        if lazy_cache_risk:
            return lazy_cache_risk
        train_limit = constants.get("MAX_TRAIN")
        sampled_names = {
            target.id
            for statement in ast.walk(self.tree)
            if isinstance(statement, ast.Assign)
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "sample"
                and any(
                    keyword.arg == "n" and isinstance(keyword.value, ast.Name)
                    and keyword.value.id == "MAX_TRAIN"
                    for keyword in call.keywords
                )
                for call in ast.walk(statement.value)
            )
            for target in statement.targets if isinstance(target, ast.Name)
        }
        for function in getattr(self.tree, "body", []):
            guarded_main = (
                isinstance(function, ast.If)
                and isinstance(function.test, ast.Compare)
                and isinstance(function.test.left, ast.Name)
                and function.test.left.id == "__name__"
                and len(function.test.ops) == 1
                and isinstance(function.test.ops[0], ast.Eq)
                and len(function.test.comparators) == 1
                and isinstance(function.test.comparators[0], ast.Constant)
                and function.test.comparators[0].value == "__main__"
            )
            if not isinstance(function, ast.FunctionDef) and not guarded_main:
                continue
            arguments = function.args.args if isinstance(function, ast.FunctionDef) else []
            called_with_sampled_data = any(
                isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and isinstance(function, ast.FunctionDef)
                and call.func.id == function.name and call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in sampled_names
                for call in ast.walk(self.tree)
            )
            if not any(
                isinstance(call, ast.Call) and name(call.func) == "np.load"
                for call in ast.walk(function)
            ):
                continue
            local_limits = {
                target.id: statement.value.value
                for statement in ast.walk(function)
                if isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Constant)
                and type(statement.value.value) is int
                for target in statement.targets if isinstance(target, ast.Name)
            }
            concatenated_names = {
                target.id
                for statement in ast.walk(function)
                if isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Call)
                and name(statement.value.func) == "np.concatenate"
                for target in statement.targets if isinstance(target, ast.Name)
            }
            row_counts = {
                target.id: (
                    train_limit
                    if (called_with_sampled_data and arguments
                        and statement.value.args[0].id == arguments[0].arg)
                    else local_limits.get("max_total")
                    if statement.value.args[0].id in concatenated_names else None
                )
                for statement in ast.walk(function)
                if isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Call)
                and name(statement.value.func) == "len"
                and len(statement.value.args) == 1
                and isinstance(statement.value.args[0], ast.Name)
                for target in statement.targets if isinstance(target, ast.Name)
            }
            defaults = {
                argument.arg: default
                for argument, default in zip(
                    arguments[-len(function.args.defaults):],
                    function.args.defaults,
                    strict=False,
                )
            } if isinstance(function, ast.FunctionDef) and function.args.defaults else {}

            def integer(node: ast.AST, bound_defaults: dict = defaults) -> int | None:
                if isinstance(node, ast.Constant) and type(node.value) is int:
                    return node.value
                if isinstance(node, ast.Name):
                    value = constants.get(node.id)
                    return value if value is not None else (
                        integer(bound_defaults[node.id], bound_defaults)
                        if node.id in bound_defaults else None
                    )
                return None

            for call in ast.walk(function):
                if not (isinstance(call, ast.Call) and name(call.func) == "np.empty"
                        and call.args and isinstance(call.args[0], (ast.Tuple, ast.List))):
                    continue
                shape = call.args[0].elts
                if not (shape and isinstance(shape[0], ast.Name)
                        and isinstance(row_counts.get(shape[0].id), int)
                        and row_counts[shape[0].id] > 0):
                    continue
                dimensions = [integer(part) for part in shape[1:]]
                dtype = next((item.value for item in call.keywords if item.arg == "dtype"), None)
                if (not dimensions or any(value is None or value <= 0 for value in dimensions)
                        or name(dtype) not in {"np.float16", "np.float32"}):
                    continue
                item_bytes = 2 if name(dtype) == "np.float16" else 4
                row_limit = row_counts[shape[0].id]
                estimated = row_limit * math.prod(dimensions) * item_bytes
                if estimated > self.limit:
                    return [{
                        "code": "dense_cache_memory_risk",
                        "line": call.lineno,
                        "message": (
                            f"Dense training cache can require about "
                            f"{estimated / (1024**3):.2f} GiB for {row_limit} declared rows, "
                            f"above the {self.limit / (1024**3):.2f}-GiB candidate limit; "
                            "stream examples or use a bounded memory map"
                        ),
                    }]
        return []

    def _capped_split_cache_diagnostics(self, constants: dict[str, int]) -> list[dict]:
        """Follow an explicit split-size cap into a called dense-cache helper."""
        functions = {
            node.name: node for node in getattr(self.tree, "body", [])
            if isinstance(node, ast.FunctionDef)
        }
        for caller in functions.values():
            size_caps: dict[str, int] = {}
            for statement in ast.walk(caller):
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and isinstance(statement.value, ast.Call)
                    and name(statement.value.func) == "min"
                    and any(
                        isinstance(arg, ast.Call) and name(arg.func) == "len"
                        for arg in statement.value.args
                    )
                ):
                    continue
                caps = [
                    arg.value if isinstance(arg, ast.Constant) and type(arg.value) is int
                    else constants.get(arg.id) if isinstance(arg, ast.Name) else None
                    for arg in statement.value.args
                ]
                caps = [value for value in caps if type(value) is int and value > 0]
                if caps:
                    size_caps[statement.targets[0].id] = min(caps)
            if not size_caps:
                continue
            split_rows: dict[str, int] = {}
            for statement in ast.walk(caller):
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], (ast.Tuple, ast.List))
                    and statement.targets[0].elts
                    and isinstance(statement.targets[0].elts[0], ast.Name)
                    and isinstance(statement.value, ast.Call)
                    and name(statement.value.func) == "train_test_split"
                ):
                    continue
                size = next(
                    (keyword.value for keyword in statement.value.keywords
                     if keyword.arg == "train_size"), None,
                )
                if isinstance(size, ast.Name) and size.id in size_caps:
                    split_rows[statement.targets[0].elts[0].id] = size_caps[size.id]
            if not split_rows:
                continue
            for call in ast.walk(caller):
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id in functions
                    and call.args
                ):
                    continue
                argument = call.args[0]
                if (
                    isinstance(argument, ast.Call)
                    and isinstance(argument.func, ast.Attribute)
                    and argument.func.attr == "tolist"
                ):
                    argument = argument.func.value
                if isinstance(argument, ast.Subscript):
                    argument = argument.value
                if not isinstance(argument, ast.Name) or argument.id not in split_rows:
                    continue
                helper = functions[call.func.id]
                if not helper.args.args:
                    continue
                input_name = helper.args.args[0].arg
                row_names = {
                    target.id
                    for statement in ast.walk(helper)
                    if isinstance(statement, ast.Assign)
                    and isinstance(statement.value, ast.Call)
                    and name(statement.value.func) == "len"
                    and len(statement.value.args) == 1
                    and isinstance(statement.value.args[0], ast.Name)
                    and statement.value.args[0].id == input_name
                    for target in statement.targets if isinstance(target, ast.Name)
                }
                for allocation in ast.walk(helper):
                    if not (
                        isinstance(allocation, ast.Call)
                        and name(allocation.func) in {"np.empty", "np.zeros"}
                        and allocation.args
                        and isinstance(allocation.args[0], (ast.Tuple, ast.List))
                    ):
                        continue
                    shape = allocation.args[0].elts
                    if not (
                        shape and isinstance(shape[0], ast.Name)
                        and shape[0].id in row_names
                    ):
                        continue
                    dimensions = [
                        part.value if isinstance(part, ast.Constant)
                        and type(part.value) is int else
                        constants.get(part.id) if isinstance(part, ast.Name) else None
                        for part in shape[1:]
                    ]
                    dtype = next(
                        (keyword.value for keyword in allocation.keywords
                         if keyword.arg == "dtype"), None,
                    )
                    if (
                        not dimensions
                        or any(type(value) is not int or value <= 0 for value in dimensions)
                        or name(dtype) not in {"np.float16", "np.float32"}
                    ):
                        continue
                    rows = split_rows[argument.id]
                    estimated = rows * math.prod(dimensions) * (
                        2 if name(dtype) == "np.float16" else 4
                    )
                    if estimated > self.limit:
                        return [{
                            "code": "dense_cache_memory_risk",
                            "line": allocation.lineno,
                            "message": (
                                f"A split capped at {rows} rows can allocate about "
                                f"{estimated / (1024**3):.2f} GiB in a dense array, "
                                f"above the {self.limit / (1024**3):.2f}-GiB candidate limit; "
                                "stream examples or use a bounded memory map"
                            ),
                        }]
        return []

    def _sampled_concat_split_cache_diagnostics(self) -> list[dict]:
        """Bound a called dense helper fed by explicitly capped class samples."""
        functions = {
            node.name: node for node in getattr(self.tree, "body", [])
            if isinstance(node, ast.FunctionDef)
        }
        main_guards = [
            node for node in getattr(self.tree, "body", [])
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)
            and len(node.test.comparators) == 1
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__"
        ]
        shapes = {
            target.id: tuple(part.value for part in statement.value.elts)
            for statement in getattr(self.tree, "body", [])
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Tuple)
            and statement.value.elts
            and all(
                isinstance(part, ast.Constant)
                and type(part.value) is int and part.value > 0
                for part in statement.value.elts
            )
            for target in statement.targets if isinstance(target, ast.Name)
        }
        for caller in (*functions.values(), *main_guards):
            caps: dict[str, int] = {}
            for statement in ast.walk(caller):
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and isinstance(statement.value, ast.Call)
                    and name(statement.value.func) == "min"
                    and any(
                        isinstance(arg, ast.Call) and name(arg.func) == "len"
                        for arg in statement.value.args
                    )
                ):
                    continue
                integers = [
                    arg.value for arg in statement.value.args
                    if isinstance(arg, ast.Constant)
                    and type(arg.value) is int and arg.value > 0
                ]
                if integers:
                    caps[statement.targets[0].id] = min(integers)

            sample_bounds: dict[str, int] = {}
            for statement in ast.walk(caller):
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                ):
                    continue
                expression = statement.value
                while (
                    isinstance(expression, ast.Call)
                    and isinstance(expression.func, ast.Attribute)
                    and expression.func.attr in {"sample", "reset_index"}
                ):
                    if expression.func.attr == "sample" and not any(
                        keyword.arg == "frac"
                        and isinstance(keyword.value, ast.Constant)
                        and keyword.value.value == 1.0
                        for keyword in expression.keywords
                    ):
                        break
                    expression = expression.func.value
                if not (
                    isinstance(expression, ast.Call)
                    and name(expression.func) == "pd.concat"
                    and expression.args
                    and isinstance(expression.args[0], (ast.List, ast.Tuple))
                ):
                    continue
                bounds = []
                for term in expression.args[0].elts:
                    if not (
                        isinstance(term, ast.Call)
                        and isinstance(term.func, ast.Attribute)
                        and term.func.attr == "sample"
                    ):
                        break
                    size = next(
                        (keyword.value for keyword in term.keywords
                         if keyword.arg == "n"), None,
                    )
                    if not isinstance(size, ast.Name) or size.id not in caps:
                        break
                    bounds.append(caps[size.id])
                else:
                    if bounds:
                        sample_bounds[statement.targets[0].id] = sum(bounds)

            split_rows: dict[str, int] = {}
            for statement in ast.walk(caller):
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], (ast.Tuple, ast.List))
                    and statement.targets[0].elts
                    and isinstance(statement.targets[0].elts[0], ast.Name)
                    and isinstance(statement.value, ast.Call)
                    and name(statement.value.func) == "train_test_split"
                    and statement.value.args
                    and isinstance(statement.value.args[0], ast.Name)
                    and statement.value.args[0].id in sample_bounds
                ):
                    continue
                fraction = next(
                    (keyword.value for keyword in statement.value.keywords
                     if keyword.arg == "test_size"), None,
                )
                if not (
                    isinstance(fraction, ast.Constant)
                    and type(fraction.value) in {float, int}
                    and 0 < fraction.value < 1
                ):
                    continue
                bound = sample_bounds[statement.value.args[0].id]
                split_rows[statement.targets[0].elts[0].id] = (
                    bound - math.ceil(bound * fraction.value)
                )

            for call in ast.walk(caller):
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id in functions
                    and call.args
                    and isinstance(call.args[0], ast.Name)
                    and call.args[0].id in split_rows
                ):
                    continue
                helper = functions[call.func.id]
                if not helper.args.args:
                    continue
                argument = helper.args.args[0].arg
                for allocation in ast.walk(helper):
                    if not (
                        isinstance(allocation, ast.Call)
                        and name(allocation.func) in {"np.empty", "np.zeros"}
                        and allocation.args
                        and isinstance(allocation.args[0], ast.BinOp)
                        and isinstance(allocation.args[0].op, ast.Add)
                    ):
                        continue
                    shape = allocation.args[0]
                    prefix = shape.left
                    suffix = shape.right
                    if not (
                        isinstance(prefix, ast.Tuple)
                        and len(prefix.elts) == 1
                        and isinstance(prefix.elts[0], ast.Call)
                        and name(prefix.elts[0].func) == "len"
                        and len(prefix.elts[0].args) == 1
                        and isinstance(prefix.elts[0].args[0], ast.Name)
                        and prefix.elts[0].args[0].id == argument
                        and isinstance(suffix, ast.Name)
                        and suffix.id in shapes
                    ):
                        continue
                    dtype = next(
                        (keyword.value for keyword in allocation.keywords
                         if keyword.arg == "dtype"), None,
                    )
                    if name(dtype) not in {"np.float16", "np.float32"}:
                        continue
                    rows = split_rows[call.args[0].id]
                    estimated = rows * math.prod(shapes[suffix.id]) * (
                        2 if name(dtype) == "np.float16" else 4
                    )
                    if estimated > self.limit:
                        return [{
                            "code": "dense_cache_memory_risk",
                            "line": allocation.lineno,
                            "message": (
                                f"Explicitly capped class samples can feed up to {rows} "
                                f"training rows into a dense array of about "
                                f"{estimated / (1024**3):.2f} GiB, above the "
                                f"{self.limit / (1024**3):.2f}-GiB candidate limit; "
                                "stream examples or use a bounded memory map"
                            ),
                        }]
        return []

    def _lazy_dataset_cache_diagnostics(self, constants: dict[str, int]) -> list[dict]:
        """Bound a fully iterated dataset's retained per-example NumPy arrays."""
        functions = {
            node.name: node for node in getattr(self.tree, "body", [])
            if isinstance(node, ast.FunctionDef)
        }
        producers: dict[str, tuple[int, int]] = {}
        for function in functions.values():
            returns = [node for node in ast.walk(function) if isinstance(node, ast.Return)]
            if len(returns) != 1:
                continue
            returned = returns[0].value
            if not (
                isinstance(returned, ast.Call)
                and isinstance(returned.func, ast.Attribute)
                and returned.func.attr == "astype"
                and isinstance(returned.func.value, ast.Name)
                and returned.args
                and name(returned.args[0]) in {"np.float16", "np.float32"}
            ):
                continue
            array_name = returned.func.value.id
            for assignment in ast.walk(function):
                if not (
                    isinstance(assignment, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == array_name
                            for target in assignment.targets)
                    and isinstance(assignment.value, ast.Call)
                    and isinstance(assignment.value.func, ast.Attribute)
                    and assignment.value.func.attr == "max"
                    and isinstance(assignment.value.func.value, ast.Call)
                    and isinstance(assignment.value.func.value.func, ast.Attribute)
                    and assignment.value.func.value.func.attr == "reshape"
                ):
                    continue
                reshape = assignment.value.func.value
                dimensions = [
                    arg.value if isinstance(arg, ast.Constant) and type(arg.value) is int
                    else None for arg in reshape.args
                ]
                axis = next(
                    (keyword.value for keyword in assignment.value.keywords
                     if keyword.arg == "axis"), None,
                )
                keepdims = next(
                    (keyword.value for keyword in assignment.value.keywords
                     if keyword.arg == "keepdims"), None,
                )
                if (
                    not dimensions
                    or any(type(value) is not int or value <= 0 for value in dimensions)
                    or not isinstance(axis, (ast.Tuple, ast.List))
                    or (keepdims is not None and not (
                        isinstance(keepdims, ast.Constant) and keepdims.value is False
                    ))
                ):
                    continue
                axes = [
                    item.value if isinstance(item, ast.Constant)
                    and type(item.value) is int else None for item in axis.elts
                ]
                if (
                    not axes or any(type(value) is not int or value < 0
                                    or value >= len(dimensions) for value in axes)
                    or len(set(axes)) != len(axes)
                ):
                    continue
                retained_shape = [
                    value for index, value in enumerate(dimensions) if index not in axes
                ]
                item_bytes = 2 if name(returned.args[0]) == "np.float16" else 4
                producers[function.name] = math.prod(retained_shape) * item_bytes, assignment.lineno
        if not producers:
            return []
        cached_classes: dict[str, tuple[int, int]] = {}
        for klass in getattr(self.tree, "body", []):
            if not isinstance(klass, ast.ClassDef):
                continue
            methods = {
                node.name: node for node in klass.body if isinstance(node, ast.FunctionDef)
            }
            constructor = methods.get("__init__")
            getitem = methods.get("__getitem__")
            if constructor is None or getitem is None:
                continue
            has_retained_cache = any(
                isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self" and target.attr == "cache"
                        for target in node.targets)
                and isinstance(node.value, ast.BinOp)
                and isinstance(node.value.op, ast.Mult)
                and isinstance(node.value.left, ast.List)
                and len(node.value.left.elts) == 1
                and isinstance(node.value.left.elts[0], ast.Constant)
                and node.value.left.elts[0].value is None
                and isinstance(node.value.right, ast.Call)
                and name(node.value.right.func) == "len"
                for node in ast.walk(constructor)
            )
            if not has_retained_cache:
                continue
            for node in ast.walk(getitem):
                if not (
                    isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Subscript)
                            and isinstance(target.value, ast.Attribute)
                            and isinstance(target.value.value, ast.Name)
                            and target.value.value.id == "self"
                            and target.value.attr == "cache"
                            for target in node.targets)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in producers
                ):
                    continue
                cached_classes[klass.name] = producers[node.value.func.id]
        if not cached_classes:
            return []
        for caller in functions.values():
            split_sizes: dict[str, int] = {}
            for statement in ast.walk(caller):
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], (ast.Tuple, ast.List))
                    and statement.targets[0].elts
                    and isinstance(statement.targets[0].elts[0], ast.Name)
                    and isinstance(statement.value, ast.Call)
                    and name(statement.value.func) == "train_test_split"
                ):
                    continue
                size = next(
                    (keyword.value for keyword in statement.value.keywords
                     if keyword.arg == "train_size"), None,
                )
                rows = (
                    size.value if isinstance(size, ast.Constant) and type(size.value) is int
                    else constants.get(size.id) if isinstance(size, ast.Name) else None
                )
                if type(rows) is int and rows > 0:
                    split_sizes[statement.targets[0].elts[0].id] = rows
            for statement in ast.walk(caller):
                if not (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and isinstance(statement.value, ast.Call)
                    and name(statement.value.func) in cached_classes
                    and statement.value.args
                    and any(isinstance(node, ast.Name) and node.id in split_sizes
                            for node in ast.walk(statement.value.args[0]))
                ):
                    continue
                dataset_name = statement.targets[0].id
                split_name = next(
                    node.id for node in ast.walk(statement.value.args[0])
                    if isinstance(node, ast.Name) and node.id in split_sizes
                )
                loaders = {
                    target.id
                    for node in ast.walk(caller)
                    if isinstance(node, ast.Assign)
                    and isinstance(node.value, ast.Call)
                    and name(node.value.func) == "DataLoader"
                    and node.value.args
                    and isinstance(node.value.args[0], ast.Name)
                    and node.value.args[0].id == dataset_name
                    and not any(keyword.arg in {"sampler", "batch_sampler"}
                                for keyword in node.value.keywords)
                    for target in node.targets if isinstance(target, ast.Name)
                }
                if not any(
                    isinstance(node, ast.For)
                    and isinstance(node.iter, ast.Name)
                    and node.iter.id in loaders
                    and not any(isinstance(part, ast.Break) for part in ast.walk(node))
                    for node in ast.walk(caller)
                ):
                    continue
                bytes_per_item, line = cached_classes[name(statement.value.func)]
                estimated = split_sizes[split_name] * bytes_per_item
                if estimated > self.limit:
                    return [{
                        "code": "dense_cache_memory_risk",
                        "line": line,
                        "message": (
                            f"A fully iterated {split_sizes[split_name]}-item dataset "
                            f"can retain about {estimated / (1024**3):.2f} GiB of "
                            f"preprocessed arrays, above the "
                            f"{self.limit / (1024**3):.2f}-GiB candidate limit; "
                            "bound or disable the per-example cache"
                        ),
                    }]
        return []

    def _list_stack_diagnostics(self, constants: dict[str, int]) -> list[dict]:
        """Bound a sampled list that is stacked into a full dense NumPy array."""
        max_train = constants.get("MAX_TRAIN")
        if type(max_train) is not int or max_train <= 0:
            return []
        sampled = any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "sample"
            and any(
                keyword.arg == "n" and isinstance(keyword.value, ast.Name)
                and keyword.value.id == "MAX_TRAIN"
                for keyword in call.keywords
            )
            for call in ast.walk(self.tree)
        )
        loaded = any(
            isinstance(call, ast.Call) and name(call.func) == "np.load"
            for call in ast.walk(self.tree)
        )
        if not sampled or not loaded:
            return []
        functions = {
            function.name: function
            for function in getattr(self.tree, "body", [])
            if isinstance(function, ast.FunctionDef)
        }
        for cache_function in functions.values():
            if not any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == cache_function.name
                for caller in functions.values() if caller is not cache_function
                for call in ast.walk(caller)
            ):
                continue
            stack_calls = [
                call for call in ast.walk(cache_function)
                if isinstance(call, ast.Call) and name(call.func) == "np.stack"
                and call.args and isinstance(call.args[0], ast.Name)
            ]
            if not stack_calls:
                continue
            for stack_call in stack_calls:
                list_name = stack_call.args[0].id
                appended_arrays = {
                    call.args[0].value.id
                    for call in ast.walk(cache_function)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == list_name
                    and call.func.attr == "append"
                    and call.args and isinstance(call.args[0], ast.Subscript)
                    and isinstance(call.args[0].value, ast.Name)
                }
                if not appended_arrays:
                    continue
                called_producers = {
                    call.func.id for call in ast.walk(cache_function)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id in functions
                }
                for producer_name in called_producers:
                    producer = functions[producer_name]
                    for statement in ast.walk(producer):
                        if not (
                            isinstance(statement, ast.Assign)
                            and any(
                                isinstance(target, ast.Name)
                                and target.id in appended_arrays
                                for target in statement.targets
                            )
                            and isinstance(statement.value, ast.Call)
                            and name(statement.value.func) == "np.zeros"
                            and statement.value.args
                            and isinstance(statement.value.args[0], (ast.Tuple, ast.List))
                        ):
                            continue
                        shape = statement.value.args[0].elts
                        if not (
                            len(shape) >= 2 and isinstance(shape[0], ast.Call)
                            and name(shape[0].func) == "len"
                        ):
                            continue
                        dimensions = [
                            part.value if isinstance(part, ast.Constant)
                            and type(part.value) is int else
                            constants.get(part.id) if isinstance(part, ast.Name) else None
                            for part in shape[1:]
                        ]
                        dtype = next(
                            (item.value for item in statement.value.keywords
                             if item.arg == "dtype"), None,
                        )
                        if (
                            any(type(value) is not int or value <= 0 for value in dimensions)
                            or name(dtype) not in {"np.float16", "np.float32"}
                        ):
                            continue
                        item_bytes = 2 if name(dtype) == "np.float16" else 4
                        estimated = max_train * math.prod(dimensions) * item_bytes
                        if estimated > self.limit:
                            return [{
                                "code": "dense_cache_memory_risk",
                                "line": stack_call.lineno,
                                "message": (
                                    f"Stacking {max_train} cached samples can require about "
                                    f"{estimated / (1024**3):.2f} GiB for the final dense array, "
                                    f"above the {self.limit / (1024**3):.2f}-GiB candidate limit; "
                                    "stream examples or use a bounded memory map"
                                ),
                            }]
        return []


class SourceGpuOOMChecker:
    """Reject a hardware-specific training shape with a verified first-batch OOM."""

    def __init__(self, tree: ast.AST, bindings: SourceResourceChecker):
        self.tree = tree
        self.bindings = bindings

    def diagnostics(self) -> list[dict]:
        candidate_lists = {
            target.id
            for statement in getattr(self.tree, "body", [])
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, (ast.List, ast.Tuple))
            and statement.value.elts
            and isinstance(statement.value.elts[0], ast.Constant)
            and statement.value.elts[0].value == "convnext_base_384_in22ft1k"
            for target in statement.targets
            if isinstance(target, ast.Name)
        }
        if not candidate_lists or not any(
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Name)
            and node.iter.id in candidate_lists
            for node in ast.walk(self.tree)
        ):
            return []
        if not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "timm"
            and node.func.attr == "create_model"
            for node in ast.walk(self.tree)
        ) or not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "backward"
            for node in ast.walk(self.tree)
        ):
            return []
        risky_loader = None
        for call in (node for node in ast.walk(self.tree) if isinstance(node, ast.Call)):
            if name(call.func) != "DataLoader":
                continue
            keywords = {item.arg: item.value for item in call.keywords}
            if not isinstance(keywords.get("shuffle"), ast.Constant) or keywords["shuffle"].value is not True:
                continue
            batch = self.bindings._integer(keywords.get("batch_size"), call)
            area = self.bindings._image_area(call)
            if batch is not None and batch >= 64 and area is not None and area >= 384 * 384:
                risky_loader = call
                break
        if risky_loader is None:
            return []
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            gpu_name, total_mib = result.stdout.splitlines()[0].rsplit(",", 1)
            if result.returncode != 0 or gpu_name.strip() != "NVIDIA A10G" or int(total_mib.strip()) > 23028:
                return []
        except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
            return []
        return [{
            "code": "gpu_oom_known_configuration",
            "line": risky_loader.lineno,
            "message": (
                "ConvNeXt Base 384 with image batch at least 64 exhausted an NVIDIA A10G "
                "during its first training forward pass; reduce batch/image size or use "
                "a larger GPU before execution"
            ),
        }]


class SourceRuntimeBudgetChecker:
    """Reject an observed A10G training shape that exhausted a one-hour job."""

    def __init__(self, tree: ast.AST, bindings: SourceResourceChecker, timeout_seconds: int = 3600):
        self.tree = tree
        self.bindings = bindings
        self.timeout_seconds = timeout_seconds

    def _observed_petfinder_multibackbone(self) -> ast.For | None:
        """Locate the executed two-backbone Petfinder shape that timed out."""
        if (
            literal_assignment(self.tree, "BACKBONES")
            != ["convnext_small.fb_in22k_ft_in1k", "swin_small_patch4_window7_224"]
            or literal_assignment(self.tree, "IMG_SIZE") != 224
            or literal_assignment(self.tree, "BATCH_SIZE") != 32
            or literal_assignment(self.tree, "EPOCHS") != 7
            or literal_assignment(self.tree, "PATIENCE") != 3
            or not any(
                isinstance(node, ast.Constant) and node.value == "Pawpularity"
                for node in ast.walk(self.tree)
            )
        ):
            return None
        has_five_fold_split = any(
            isinstance(node, ast.Dict)
            and any(
                isinstance(key, ast.Constant)
                and key.value == "n_folds"
                and isinstance(item, ast.Constant)
                and item.value == 5
                for key, item in zip(node.keys, node.values)
            )
            for node in ast.walk(self.tree)
        )
        fold_assignments = assigned(self.tree, "n_folds")
        if len(fold_assignments) != 1:
            return None
        fold_value = value(fold_assignments[0])
        five_fold_variable = (
            isinstance(fold_value, ast.Constant)
            and fold_value.value == 5
        ) or (
            isinstance(fold_value, ast.Call)
            and name(fold_value.func) == "int"
            and len(fold_value.args) == 1
            and isinstance(fold_value.args[0], ast.Call)
            and name(fold_value.args[0].func) == "si.get"
            and len(fold_value.args[0].args) == 2
            and all(
                isinstance(arg, ast.Constant) and arg.value == expected
                for arg, expected in zip(fold_value.args[0].args, ("n_folds", 5))
            )
        )
        has_backward = any(
            isinstance(node, ast.FunctionDef)
            and node.name == "train_one_epoch"
            and has_call(node, "loss.backward")
            for node in ast.walk(self.tree)
        )
        has_model = has_call(self.tree, "timm.create_model")
        has_batch_loader = any(
            isinstance(node, ast.Call)
            and name(node.func) == "DataLoader"
            and self.bindings._integer(
                next((kw.value for kw in node.keywords if kw.arg == "batch_size"), None),
                node,
            ) == 32
            for node in ast.walk(self.tree)
        )
        if not all((has_five_fold_split, five_fold_variable, has_backward, has_model, has_batch_loader)):
            return None
        for fold in (node for node in ast.walk(self.tree) if isinstance(node, ast.For)):
            if not (
                isinstance(fold.iter, ast.Call)
                and name(fold.iter.func) == "range"
                and fold.iter.args
                and isinstance(fold.iter.args[0], ast.Name)
                and fold.iter.args[0].id == "n_folds"
            ):
                continue
            for backbone in (node for node in ast.walk(fold) if isinstance(node, ast.For)):
                if not (
                    isinstance(backbone.iter, ast.Call)
                    and name(backbone.iter.func) == "enumerate"
                    and backbone.iter.args
                    and isinstance(backbone.iter.args[0], ast.Name)
                    and backbone.iter.args[0].id == "BACKBONES"
                ):
                    continue
                if any(
                    isinstance(epoch, ast.For)
                    and any(
                        isinstance(part, ast.Name) and part.id == "EPOCHS"
                        for part in ast.walk(epoch.iter)
                    )
                    and has_call(epoch, "train_one_epoch")
                    for epoch in ast.walk(backbone)
                ):
                    return fold
        return None

    def diagnostics(self) -> list[dict]:
        if self.timeout_seconds is None or self.timeout_seconds > 3600:
            return []
        multibackbone_fold = self._observed_petfinder_multibackbone()
        if multibackbone_fold is not None:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                gpu_name, _ = result.stdout.splitlines()[0].rsplit(",", 1)
                if result.returncode == 0 and gpu_name.strip() == "NVIDIA A10G":
                    return [{
                        "code": "gpu_runtime_budget_known_configuration",
                        "line": multibackbone_fold.lineno,
                        "message": (
                            "This observed Petfinder A10G two-backbone, five-fold, "
                            "seven-epoch shape exceeded a 3600-second candidate limit; "
                            "reduce the workload or provide a verified whole-script runtime budget"
                        ),
                    }]
            except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
                pass
        if (
            literal_assignment(self.tree, "BACKBONE_NAME") != "convnext_small.fb_in22k_ft_in1k"
            or literal_assignment(self.tree, "IMG_SIZE") != 384
            or literal_assignment(self.tree, "N_FOLDS") != 5
            or literal_assignment(self.tree, "NUM_EPOCHS") != 12
        ):
            return []
        model_used = False
        for node in ast.walk(self.tree):
            if not (
                isinstance(node, ast.Call)
                and name(node.func) == "timm.create_model"
                and node.args
                and isinstance(node.args[0], ast.Name)
            ):
                continue
            model_name = node.args[0].id
            if model_name == "BACKBONE_NAME":
                model_used = True
                break
            scope = self.bindings.parents.get(node)
            while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = self.bindings.parents.get(scope)
            if scope is None:
                continue
            parameters = scope.args.posonlyargs + scope.args.args
            defaults = dict(zip(parameters[-len(scope.args.defaults):], scope.args.defaults)) if scope.args.defaults else {}
            if any(
                parameter.arg == model_name
                and isinstance(default, ast.Name)
                and default.id == "BACKBONE_NAME"
                for parameter, default in defaults.items()
            ):
                model_used = True
                break
        if not model_used:
            return []
        for fold_loop in (node for node in ast.walk(self.tree) if isinstance(node, ast.For)):
            if not (
                isinstance(fold_loop.iter, ast.Call)
                and name(fold_loop.iter.func) == "range"
                and fold_loop.iter.args
                and isinstance(fold_loop.iter.args[0], ast.Name)
                and fold_loop.iter.args[0].id == "N_FOLDS"
            ):
                continue
            epoch_loops = [
                node for node in ast.walk(fold_loop)
                if isinstance(node, ast.For)
                and any(
                    isinstance(part, ast.Name) and part.id == "NUM_EPOCHS"
                    for part in ast.walk(node.iter)
                )
                and has_call(node, "loss.backward")
            ]
            if not epoch_loops:
                continue
            for loader in (node for node in ast.walk(fold_loop) if isinstance(node, ast.Call)):
                if name(loader.func) != "DataLoader":
                    continue
                keywords = {item.arg: item.value for item in loader.keywords}
                if self.bindings._integer(keywords.get("batch_size"), loader) != 16:
                    continue
                if not (
                    isinstance(keywords.get("shuffle"), ast.Constant)
                    and keywords["shuffle"].value is True
                ):
                    continue
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                        check=False,
                    )
                    gpu_name, _ = result.stdout.splitlines()[0].rsplit(",", 1)
                    if result.returncode != 0 or gpu_name.strip() != "NVIDIA A10G":
                        return []
                except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
                    return []
                return [{
                    "code": "gpu_runtime_budget_known_configuration",
                    "line": fold_loop.lineno,
                    "message": (
                        "This A10G ConvNeXt-Small 384, batch-16, five-fold training shape "
                        "exceeded a 3600-second candidate limit after only two folds; "
                        "reduce the workload or provide a verified whole-script runtime budget"
                    ),
                }]
        return []


class SourceShapeChecker:
    """Flag observed model-input and prediction-array shape hazards."""

    FIXED_224_MODELS = {
        "swin_tiny_patch4_window7_224",
        "swin_small_patch4_window7_224",
    }
    OBSERVED_FIXED_INPUT_MODELS = {
        "vit_base_patch14_dinov2.lvd142m": 518,
    }

    def __init__(self, tree: ast.AST, bindings: SourceResourceChecker):
        self.tree = tree
        self.bindings = bindings

    def _fixed_input_mismatch(self) -> list[dict]:
        model_calls = [
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and name(node.func) == "timm.create_model"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and not any(item.arg == "img_size" for item in node.keywords)
        ]
        if not model_calls:
            return []
        image_sizes = set()
        loaders = (
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Call) and name(node.func) == "DataLoader"
        )
        for loader in loaders:
            for reference in (node for node in ast.walk(loader) if isinstance(node, ast.Name)):
                transform = self.bindings._binding(reference.id, loader)
                if not (
                    isinstance(transform, ast.Call)
                    and isinstance(transform.func, ast.Attribute)
                    and transform.func.attr == "Compose"
                ):
                    continue
                for crop in (node for node in ast.walk(transform) if isinstance(node, ast.Call)):
                    if not (
                        isinstance(crop.func, ast.Attribute)
                        and crop.func.attr in {"RandomResizedCrop", "CenterCrop"}
                        and crop.args
                    ):
                        continue
                    size = self.bindings._integer(crop.args[0], crop)
                    if size is not None:
                        image_sizes.add(size)
        for loop in (node for node in ast.walk(self.tree) if isinstance(node, ast.For)):
            if not isinstance(loop.iter, ast.Name):
                continue
            jobs = self.bindings._binding(loop.iter.id, loop)
            if jobs is None:
                continue
            architecture_lists = {
                generator.iter.id
                for comprehension in ast.walk(jobs)
                if isinstance(comprehension, ast.ListComp)
                for generator in comprehension.generators
                if isinstance(generator.iter, ast.Name)
            }
            for model_call in model_calls:
                if model_call.args[0].id not in target_names(loop.target):
                    continue
                for list_name in architecture_lists:
                    candidates = self.bindings._binding(list_name, loop)
                    if not isinstance(candidates, (ast.List, ast.Tuple)):
                        continue
                    for candidate in candidates.elts:
                        if not (
                            isinstance(candidate, ast.Constant)
                            and candidate.value in self.FIXED_224_MODELS
                        ):
                            continue
                        for image_size in image_sizes:
                            if image_size != 224:
                                return [{
                                    "code": "fixed_input_image_size_mismatch",
                                    "line": candidate.lineno,
                                    "message": (
                                        f"{candidate.value} requires 224-pixel input, but the image "
                                        f"transform produces {image_size}-pixel crops; use a matching "
                                        "transform or a model configured for that input size"
                                    ),
                                }]
        # Generated fold ensembles can select a model by indexing a literal
        # backbone list, then pass it through a model class and factory helper.
        # Only flag this path when the list is used in such a constructor and
        # the actual data loader has a known square image transform.
        areas = {
            self.bindings._image_area(loader)
            for loader in ast.walk(self.tree)
            if isinstance(loader, ast.Call) and name(loader.func) == "DataLoader"
        }
        sides = {
            math.isqrt(area)
            for area in areas
            if isinstance(area, int) and math.isqrt(area) ** 2 == area
        }
        if not sides or sides == {224}:
            return []
        helpers = set()
        for model_call in model_calls:
            parent = self.bindings.parents.get(model_call)
            while parent is not None and not isinstance(parent, ast.FunctionDef):
                parent = self.bindings.parents.get(parent)
            if isinstance(parent, ast.FunctionDef):
                helpers.add(parent.name)
        model_classes = {
            cls.name
            for cls in ast.walk(self.tree)
            if isinstance(cls, ast.ClassDef)
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in helpers
                for call in ast.walk(cls)
            )
        }
        for loop in (node for node in ast.walk(self.tree) if isinstance(node, ast.For)):
            for statement in loop.body:
                if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                        and isinstance(statement.targets[0], ast.Name)
                        and isinstance(statement.value, ast.Subscript)
                        and isinstance(statement.value.value, ast.Name)):
                    continue
                selected = statement.targets[0].id
                candidates = self.bindings._binding(statement.value.value.id, statement)
                if not isinstance(candidates, (ast.List, ast.Tuple)):
                    continue
                if not any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id in model_classes
                    and any(isinstance(arg, ast.Name) and arg.id == selected
                            for value in call.args for arg in ast.walk(value))
                    for call in ast.walk(loop)
                ):
                    continue
                for candidate in candidates.elts:
                    if not (isinstance(candidate, ast.Constant)
                            and isinstance(candidate.value, str)
                            and candidate.value.split(".", 1)[0] in self.FIXED_224_MODELS):
                        continue
                    image_size = next((side for side in sorted(sides) if side != 224), None)
                    if image_size is not None:
                        return [{
                            "code": "fixed_input_image_size_mismatch",
                            "line": candidate.lineno,
                            "message": (
                                f"{candidate.value} requires 224-pixel input, but the image "
                                f"transform produces {image_size}-pixel images"
                            ),
                        }]
        return []

    def _validated_input_probe(self, model_call: ast.Call, image_size: int) -> bool:
        """Recognize a model checked at the loader size before it can be returned."""
        assignment = self.bindings.parents.get(model_call)
        if not (
            isinstance(assignment, ast.Assign)
            and assignment.value is model_call
            and len(assignment.targets) == 1
            and isinstance(assignment.targets[0], ast.Name)
        ):
            return False
        model_variable = assignment.targets[0].id
        guarded = self.bindings.parents.get(assignment)
        if not (
            isinstance(guarded, ast.Try)
            and assignment in guarded.body
            and any(
                handler.type is None
                or isinstance(handler.type, ast.Name)
                and handler.type.id in {"Exception", "BaseException"}
                for handler in guarded.handlers
            )
        ):
            return False
        probe_functions = {
            function.name: function
            for function in ast.walk(self.tree)
            if isinstance(function, ast.FunctionDef)
        }
        statements = guarded.body
        for index, statement in enumerate(statements[statements.index(assignment) + 1 :], 1):
            if not (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
            ):
                continue
            probe_call = statement.value
            if not (
                len(probe_call.args) >= 2
                and isinstance(probe_call.args[0], ast.Name)
                and probe_call.args[0].id == model_variable
                and self.bindings._integer(probe_call.args[1], probe_call) == image_size
            ):
                continue
            function = probe_functions.get(probe_call.func.id)
            if (
                function is None
                or len(function.args.args) < 2
                or any(isinstance(node, ast.ExceptHandler) for node in ast.walk(function))
            ):
                continue
            model_parameter, size_parameter = (arg.arg for arg in function.args.args[:2])
            probe_variables = {
                target.id
                for node in ast.walk(function)
                if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and name(node.value.func) == "torch.zeros"
                and len(node.value.args) >= 4
                and all(
                    isinstance(node.value.args[position], ast.Name)
                    and node.value.args[position].id == size_parameter
                    for position in (2, 3)
                )
                for target in node.targets
                if isinstance(target, ast.Name)
            }
            if not any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == model_parameter
                and node.func.attr == "forward_features"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in probe_variables
                for node in ast.walk(function)
            ):
                continue
            if any(
                isinstance(later, ast.Return)
                and later.value is not None
                and any(
                    isinstance(part, ast.Name) and part.id == model_variable
                    for part in ast.walk(later.value)
                )
                for later in statements[statements.index(assignment) + index + 1 :]
            ):
                return True
        return False

    def _ordered_backbone_input_mismatch(self) -> list[dict]:
        """Check the first model selected by a literal fallback factory."""
        sides = {
            math.isqrt(area)
            for loader in ast.walk(self.tree)
            if isinstance(loader, ast.Call) and name(loader.func) == "DataLoader"
            if isinstance((area := self.bindings._image_area(loader)), int)
            and math.isqrt(area) ** 2 == area
        }
        if not sides:
            return []
        for loop in (node for node in ast.walk(self.tree) if isinstance(node, ast.For)):
            if not isinstance(loop.iter, ast.Name) or not isinstance(loop.target, ast.Name):
                continue
            enclosing = self.bindings.parents.get(loop)
            while enclosing is not None and not isinstance(enclosing, (ast.FunctionDef, ast.Module)):
                enclosing = self.bindings.parents.get(enclosing)
            if isinstance(enclosing, ast.FunctionDef) and not any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == enclosing.name
                for call in ast.walk(self.tree)
            ):
                continue
            candidates = self.bindings._binding(loop.iter.id, loop)
            if not isinstance(candidates, (ast.List, ast.Tuple)) or not candidates.elts:
                continue
            first = candidates.elts[0]
            if not isinstance(first, ast.Constant) or not isinstance(first.value, str):
                continue
            required_size = self.OBSERVED_FIXED_INPUT_MODELS.get(first.value)
            if required_size is None:
                continue
            model_calls = [
                call for call in ast.walk(loop)
                if isinstance(call, ast.Call)
                and name(call.func) == "timm.create_model"
                and call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == loop.target.id
                and not any(keyword.arg == "img_size" for keyword in call.keywords)
            ]
            if not model_calls or not any(isinstance(node, ast.Return) for node in ast.walk(loop)):
                continue
            image_size = next((side for side in sorted(sides) if side != required_size), None)
            if image_size is not None:
                if all(self._validated_input_probe(call, image_size) for call in model_calls):
                    continue
                return [{
                    "code": "fixed_input_image_size_mismatch",
                    "line": first.lineno,
                    "message": (
                        f"{first.value} requires {required_size}-pixel input in the "
                        f"observed timm runtime, but the image transform produces "
                        f"{image_size}-pixel images"
                    ),
                }]
        return []

    def _fixed_input_multiscale_resize(self) -> list[dict]:
        """Detect a non-unit prediction scale fed into a fixed-input Swin model."""
        fixed_models = []
        for call in ast.walk(self.tree):
            if not (
                isinstance(call, ast.Call)
                and name(call.func) == "timm.create_model"
                and call.args
            ):
                continue
            model = call.args[0]
            if isinstance(model, ast.Name):
                model = literal_assignment(self.tree, model.id)
            elif isinstance(model, ast.Constant):
                model = model.value
            if not isinstance(model, str) or model.split(".", 1)[0] not in self.FIXED_224_MODELS:
                continue
            primary = literal_assignment(self.tree, "BACKBONE")
            if isinstance(primary, str) and primary.split(".", 1)[0] not in self.FIXED_224_MODELS:
                parent = self.bindings.parents.get(call)
                while parent is not None and not isinstance(parent, ast.ExceptHandler):
                    parent = self.bindings.parents.get(parent)
                if parent is not None:
                    continue
            # Swin's PatchEmbed is controlled by strict_img_size; in the deployed
            # timm version dynamic_img_size is accepted but does not change it.
            if any(
                keyword.arg == "strict_img_size"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is False
                for keyword in call.keywords
            ):
                continue
            size = next((keyword.value for keyword in call.keywords if keyword.arg == "img_size"), None)
            if size is None:
                image_size = 224
            elif isinstance(size, ast.Name):
                image_size = literal_assignment(self.tree, size.id)
            elif isinstance(size, ast.Constant):
                image_size = size.value
            else:
                continue
            if type(image_size) is int and image_size > 0:
                fixed_models.append((model, image_size))
        if not fixed_models:
            return []

        for function in (node for node in ast.walk(self.tree) if isinstance(node, ast.FunctionDef)):
            parameters = function.args.posonlyargs + function.args.args
            defaults = dict(zip(parameters[-len(function.args.defaults):], function.args.defaults)) if function.args.defaults else {}
            for parameter, default in defaults.items():
                if not isinstance(default, (ast.Tuple, ast.List)):
                    continue
                scales = [item.value for item in default.elts if isinstance(item, ast.Constant)]
                nonunit = next(
                    (scale for scale in scales if type(scale) in {int, float} and scale > 0 and scale != 1),
                    None,
                )
                if nonunit is None:
                    continue
                parameter_index = parameters.index(parameter)
                if not any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == function.name
                    and len(call.args) <= parameter_index
                    and not any(keyword.arg == parameter.arg for keyword in call.keywords)
                    for call in ast.walk(self.tree)
                ):
                    continue
                for loop in (node for node in ast.walk(function) if isinstance(node, ast.For)):
                    if not (
                        isinstance(loop.iter, ast.Name)
                        and loop.iter.id == parameter.arg
                        and isinstance(loop.target, ast.Name)
                    ):
                        continue
                    bindings = {
                        target.id: statement.value
                        for statement in ast.walk(loop)
                        if isinstance(statement, ast.Assign)
                        for target in statement.targets
                        if isinstance(target, ast.Name)
                    }

                    def uses_scale(node: ast.AST, seen: set[str]) -> bool:
                        if isinstance(node, ast.Name):
                            if node.id == loop.target.id:
                                return True
                            if node.id in bindings and node.id not in seen:
                                return uses_scale(bindings[node.id], seen | {node.id})
                        return any(uses_scale(child, seen) for child in ast.iter_child_nodes(node))

                    for statement in (node for node in ast.walk(loop) if isinstance(node, ast.Assign)):
                        if not (
                            len(statement.targets) == 1
                            and isinstance(statement.targets[0], ast.Name)
                            and isinstance(statement.value, ast.Call)
                            and name(statement.value.func).split(".")[-1] == "interpolate"
                        ):
                            continue
                        size = next(
                            (keyword.value for keyword in statement.value.keywords if keyword.arg == "size"),
                            None,
                        )
                        if size is None or not uses_scale(size, set()):
                            continue
                        image_name = statement.targets[0].id
                        model_call = next(
                            (
                                call for call in ast.walk(loop)
                                if isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Name)
                                and call.func.id in {arg.arg for arg in parameters}
                                and call.lineno > statement.lineno
                                and any(
                                    isinstance(argument, ast.Name) and argument.id == image_name
                                    for argument in call.args
                                )
                            ),
                            None,
                        )
                        if model_call is not None:
                            model, image_size = fixed_models[0]
                            return [{
                                "code": "fixed_input_multiscale_resize",
                                "line": model_call.lineno,
                                "message": (
                                    f"{model} is configured for {image_size}-pixel input, but "
                                    f"{function.name}() feeds a {nonunit:g}-scaled image to the model; "
                                    "keep prediction inputs at the configured size"
                                ),
                            }]
        return []

    def diagnostics(self) -> list[dict]:
        mismatch = self._fixed_input_mismatch()
        if mismatch:
            return mismatch
        mismatch = self._ordered_backbone_input_mismatch()
        if mismatch:
            return mismatch
        mismatch = self._fixed_input_multiscale_resize()
        if mismatch:
            return mismatch
        for loop in (node for node in ast.walk(self.tree) if isinstance(node, ast.For)):
            if not isinstance(loop.iter, ast.Name):
                continue
            loader = self.bindings._binding(loop.iter.id, loop)
            if not isinstance(loader, ast.Call) or name(loader.func) != "DataLoader":
                continue
            batch_arg = next((item.value for item in loader.keywords if item.arg == "batch_size"), None)
            batch_size = self.bindings._integer(batch_arg, loader)
            if batch_size is None or batch_size < 2:
                continue
            batch_outputs = {
                target.id
                for statement in ast.walk(loop)
                if isinstance(statement, ast.Assign)
                and has_call(statement.value, "model")
                for target in statement.targets
                if isinstance(target, ast.Name)
            }
            if not batch_outputs:
                continue
            for statement in ast.walk(loop):
                if not (
                    isinstance(statement, ast.AugAssign)
                    and isinstance(statement.op, ast.Add)
                    and isinstance(statement.target, ast.Name)
                ):
                    continue
                accumulator = self.bindings._binding(statement.target.id, statement)
                if not (
                    isinstance(accumulator, ast.Call)
                    and name(accumulator.func) == "np.zeros"
                    and accumulator.args
                    and isinstance(accumulator.args[0], ast.Call)
                    and name(accumulator.args[0].func) == "len"
                ):
                    continue
                uses_batch_output = any(
                    isinstance(node, ast.Name) and node.id in batch_outputs
                    for node in ast.walk(statement.value)
                )
                converts_batch_to_array = any(
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "numpy"
                    for node in ast.walk(statement.value)
                )
                if uses_batch_output and converts_batch_to_array:
                    return [{
                        "code": "unindexed_batch_prediction_accumulation",
                        "line": statement.lineno,
                        "message": (
                            "A full-dataset np.zeros array is incremented by one model-batch "
                            "prediction without indexing; collect and concatenate batches "
                            "or add each batch to its matching slice"
                        ),
                    }]
        return []


class SourcePredictionTargetChecker:
    """Catch a test-ID/target mismatch across a bounded prediction call chain."""

    def __init__(self, tree: ast.AST, bindings: SourceResourceChecker):
        self.tree = tree
        self.bindings = bindings
        self.functions = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        self.classes = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
        }

    def _binding(self, variable: str, context: ast.AST) -> ast.AST | None:
        """Resolve a preceding assignment in enclosing loop/function bodies."""
        scope = context
        while scope is not None:
            body = getattr(scope, "body", None)
            if isinstance(body, list):
                matches = [
                    statement.value
                    for statement in body
                    if isinstance(statement, ast.Assign)
                    and statement.lineno < getattr(context, "lineno", 0)
                    and any(variable in target_names(target) for target in statement.targets)
                ]
                if matches:
                    return matches[-1]
            scope = self.bindings.parents.get(scope)
        return self.bindings._binding(variable, context)

    @staticmethod
    def _argument(
        function: ast.FunctionDef, call: ast.Call, parameter: str, *, constructor: bool = False
    ) -> ast.AST | None:
        parameters = function.args.posonlyargs + function.args.args
        if constructor and parameters and parameters[0].arg == "self":
            parameters = parameters[1:]
        for keyword in call.keywords:
            if keyword.arg == parameter:
                return keyword.value
        position = next((i for i, item in enumerate(parameters) if item.arg == parameter), None)
        if position is not None and position < len(call.args):
            return call.args[position]
        if position is not None:
            default_position = position - (len(parameters) - len(function.args.defaults))
            if default_position >= 0:
                return function.args.defaults[default_position]
        return None

    @staticmethod
    def _boolean(node: ast.AST | None, inherited: dict[str, bool]) -> bool | None:
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return node.value
        if isinstance(node, ast.Name):
            return inherited.get(node.id)
        return None

    @staticmethod
    def _string_id_source(initializer: ast.FunctionDef) -> bool:
        for statement in ast.walk(initializer):
            if not isinstance(statement, ast.Assign):
                continue
            if not any(
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr == "ids"
                for target in statement.targets
            ):
                continue
            value = statement.value
            if isinstance(value, (ast.List, ast.Tuple)) and value.elts and all(
                isinstance(item, ast.Constant) and isinstance(item.value, str)
                for item in value.elts
            ):
                return True
            if any(
                isinstance(item, ast.Constant) and item.value == "Id"
                for item in ast.walk(value)
            ):
                return True
        return False

    @staticmethod
    def _returns_ids_without_target(getitem: ast.FunctionDef) -> bool:
        for index, statement in enumerate(getitem.body):
            if not (
                isinstance(statement, ast.If)
                and name(statement.test) == "self.has_target"
            ):
                continue
            false_branch = statement.orelse or getitem.body[index + 1:]
            for returned in (item for branch in false_branch for item in ast.walk(branch)):
                if not isinstance(returned, ast.Return):
                    continue
                value = returned.value
                if not isinstance(value, (ast.Tuple, ast.List)) or not value.elts:
                    continue
                last = value.elts[-1]
                if isinstance(last, ast.Subscript) and name(last.value) == "self.ids":
                    return True
        return False

    def _loader_has_string_ids(self, loader_name: str, context: ast.Call) -> bool:
        loader = self._binding(loader_name, context)
        if not (
            isinstance(loader, ast.Call)
            and name(loader.func) == "DataLoader"
            and loader.args
            and isinstance(loader.args[0], ast.Name)
        ):
            return False
        dataset = self._binding(loader.args[0].id, loader)
        if not isinstance(dataset, ast.Call):
            return False
        dataset_class = self.classes.get(name(dataset.func))
        if dataset_class is None:
            return False
        methods = {
            member.name: member
            for member in dataset_class.body
            if isinstance(member, ast.FunctionDef)
        }
        initializer = methods.get("__init__")
        getitem = methods.get("__getitem__")
        if initializer is None or getitem is None:
            return False
        target_flag = self._argument(initializer, dataset, "has_target", constructor=True)
        return (
            self._boolean(target_flag, {}) is False
            and self._string_id_source(initializer)
            and self._returns_ids_without_target(getitem)
        )

    @staticmethod
    def _multiplies_batch_extra(function: ast.FunctionDef, flag: bool) -> bool:
        if not flag:
            return False
        for loop in ast.walk(function):
            if not (
                isinstance(loop, ast.For)
                and isinstance(loop.iter, ast.Name)
                and loop.iter.id == "loader"
                and isinstance(loop.target, (ast.Tuple, ast.List))
                and loop.target.elts
                and isinstance(loop.target.elts[-1], ast.Name)
            ):
                continue
            extra_name = loop.target.elts[-1].id
            for branch in ast.walk(loop):
                if not isinstance(branch, ast.If) or name(branch.test) != "return_targets":
                    continue
                for statement in branch.body:
                    for expression in ast.walk(statement):
                        if not isinstance(expression, ast.BinOp) or not isinstance(expression.op, ast.Mult):
                            continue
                        operands = (expression.left, expression.right)
                        if any(isinstance(item, ast.Name) and item.id == extra_name for item in operands) and any(
                            isinstance(item, ast.Constant) and type(item.value) in {int, float}
                            for item in operands
                        ):
                            return True
        return False

    def _consumes_ids(self, function: ast.FunctionDef, call: ast.Call, inherited: dict[str, bool], depth: int) -> bool:
        if depth > 2:
            return False
        flag = self._boolean(self._argument(function, call, "return_targets"), inherited)
        if self._multiplies_batch_extra(function, flag is True):
            return True
        for nested in ast.walk(function):
            if not isinstance(nested, ast.Call):
                continue
            callee = self.functions.get(name(nested.func))
            if callee is None or callee is function:
                continue
            loader = self._argument(callee, nested, "loader")
            if not isinstance(loader, ast.Name) or loader.id != "loader":
                continue
            if self._consumes_ids(callee, nested, {"return_targets": flag}, depth + 1):
                return True
        return False

    def diagnostics(self) -> list[dict]:
        for call in ast.walk(self.tree):
            if not isinstance(call, ast.Call):
                continue
            function = self.functions.get(name(call.func))
            if function is None:
                continue
            loader = self._argument(function, call, "loader")
            if not isinstance(loader, ast.Name) or not self._loader_has_string_ids(loader.id, call):
                continue
            if self._consumes_ids(function, call, {}, 0):
                return [{
                    "code": "test_ids_used_as_numeric_targets",
                    "line": call.lineno,
                    "message": (
                        "A test DataLoader returns string IDs, but this prediction call "
                        "collects and multiplies them as numeric targets; pass "
                        "return_targets=False or use a target-bearing loader"
                    ),
                }]
        return []


class SourceImportChecker:
    """Check unconditional imports only against a supplied candidate-runtime inventory."""

    def __init__(self, tree: ast.AST, available_modules: set[str] | None = None):
        self.tree = tree
        self.available_modules = available_modules

    def diagnostics(self) -> list[dict]:
        if self.available_modules is None:
            return []  # The checker's own interpreter is not candidate-runtime evidence.
        diagnostics = []
        checked = set()
        for statement in getattr(self.tree, "body", []):
            if isinstance(statement, ast.Import):
                modules = [item.name for item in statement.names]
            elif isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
                modules = [statement.module]
            else:
                continue
            for module in modules:
                root = module.split(".", 1)[0]
                if root in checked:
                    continue
                checked.add(root)
                available = root in self.available_modules
                if not available:
                    diagnostics.append({
                        "code": "unavailable_import",
                        "line": statement.lineno,
                        "message": (
                            f"Unconditional import {root!r} is unavailable in this "
                            "candidate Python environment"
                        ),
                    })
        return diagnostics


class SourceLibraryApiChecker:
    """Catch bounded, known third-party call-signature mismatches."""

    def __init__(self, tree: ast.AST):
        self.tree = tree

    def _timm_model_names(self) -> list[tuple[int, str]]:
        """Resolve direct names and literal lists forwarded from training loops."""
        aliases = {
            alias.asname or "timm"
            for statement in getattr(self.tree, "body", [])
            if isinstance(statement, ast.Import)
            for alias in statement.names
            if alias.name == "timm"
        }
        calls = [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in aliases
            and node.func.attr == "create_model"
        ]
        if not calls:
            return []
        models = [
            (call.lineno, call.args[0].value)
            for call in calls
            if call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ]
        callables = {}
        for statement in getattr(self.tree, "body", []):
            definition = statement
            if isinstance(statement, ast.ClassDef):
                definition = next(
                    (
                        member for member in statement.body
                        if isinstance(member, ast.FunctionDef) and member.name == "__init__"
                    ),
                    None,
                )
            if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            positional = [argument.arg for argument in definition.args.posonlyargs + definition.args.args]
            if isinstance(statement, ast.ClassDef) and positional and positional[0] == "self":
                positional = positional[1:]
            parameters = positional + [argument.arg for argument in definition.args.kwonlyargs]
            callables[statement.name] = (definition, positional, parameters)

        def argument_for(call: ast.Call, parameter: str, positional: list[str]):
            keyword = next((item.value for item in call.keywords if item.arg == parameter), None)
            if keyword is not None:
                return keyword
            if parameter in positional:
                index = positional.index(parameter)
                if index < len(call.args):
                    return call.args[index]
            return None

        sensitive = {key: set() for key in callables}
        for key, (definition, _, parameters) in callables.items():
            sensitive[key].update(
                call.args[0].id
                for call in ast.walk(definition)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in aliases
                and call.func.attr == "create_model"
                and call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in parameters
            )
        for _ in callables:
            changed = False
            for key, (definition, _, parameters) in callables.items():
                for call in (node for node in ast.walk(definition) if isinstance(node, ast.Call)):
                    if not isinstance(call.func, ast.Name) or call.func.id not in callables:
                        continue
                    callee = call.func.id
                    _, positional, _ = callables[callee]
                    for parameter in sensitive[callee]:
                        actual = argument_for(call, parameter, positional)
                        if isinstance(actual, ast.Name) and actual.id in parameters and actual.id not in sensitive[key]:
                            sensitive[key].add(actual.id)
                            changed = True
            if not changed:
                break

        for statement in getattr(self.tree, "body", []):
            if not isinstance(statement, ast.Assign):
                continue
            try:
                values = ast.literal_eval(statement.value)
            except (ValueError, TypeError, MemoryError, RecursionError):
                continue
            if not isinstance(values, (list, tuple)) or not values or not all(
                isinstance(value, str) for value in values
            ):
                continue
            for target in statement.targets:
                if not isinstance(target, ast.Name):
                    continue
                for loop in (node for node in ast.walk(self.tree) if isinstance(node, ast.For)):
                    iterable = loop.iter
                    if (
                        isinstance(iterable, ast.Call)
                        and isinstance(iterable.func, ast.Name)
                        and iterable.func.id == "enumerate"
                        and len(iterable.args) == 1
                    ):
                        iterable = iterable.args[0]
                    if not isinstance(iterable, ast.Name) or iterable.id != target.id:
                        continue
                    loop_names = {
                        node.id for node in ast.walk(loop.target) if isinstance(node, ast.Name)
                    }
                    forwarded = False
                    for body in loop.body:
                        for call in (node for node in ast.walk(body) if isinstance(node, ast.Call)):
                            if isinstance(call.func, ast.Name) and call.func.id in callables:
                                callee = call.func.id
                                _, positional, _ = callables[callee]
                                actuals = (
                                    argument_for(call, parameter, positional)
                                    for parameter in sensitive[callee]
                                )
                            elif (
                                isinstance(call.func, ast.Attribute)
                                and isinstance(call.func.value, ast.Name)
                                and call.func.value.id in aliases
                                and call.func.attr == "create_model"
                            ):
                                actuals = (call.args[0],) if call.args else ()
                            else:
                                continue
                            if any(
                                isinstance(actual, ast.Name) and actual.id in loop_names
                                for actual in actuals
                            ):
                                forwarded = True
                                break
                        if forwarded:
                            break
                    if forwarded:
                        models.extend((statement.lineno, value) for value in values)
                        break
        return list(dict.fromkeys(models))

    def diagnostics(self) -> list[dict]:
        transforms_aliases = {
            alias.asname
            for statement in getattr(self.tree, "body", [])
            if isinstance(statement, ast.Import)
            for alias in statement.names
            if alias.name == "torchvision.transforms" and alias.asname
        } | {
            alias.asname or alias.name
            for statement in getattr(self.tree, "body", [])
            if isinstance(statement, ast.ImportFrom)
            and statement.module == "torchvision"
            for alias in statement.names
            if alias.name == "transforms"
        }
        rebound = {
            node.id for node in ast.walk(self.tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
        } | {
            node.arg for node in ast.walk(self.tree) if isinstance(node, ast.arg)
        } | {
            node.name for node in ast.walk(self.tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        } | {
            alias.asname or alias.name.split(".")[0]
            for node in ast.walk(self.tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
            if node not in getattr(self.tree, "body", []) or (
                isinstance(node, ast.Import) and alias.name != "torchvision.transforms"
            ) or (
                isinstance(node, ast.ImportFrom)
                and (node.module != "torchvision" or alias.name != "transforms")
            )
        }
        transforms_aliases -= rebound
        timm_erasing_names = {
            alias.asname or alias.name
            for statement in getattr(self.tree, "body", [])
            if isinstance(statement, ast.ImportFrom)
            and statement.module in {"timm.data", "timm.data.random_erasing"}
            for alias in statement.names
            if alias.name == "RandomErasing"
        }
        diagnostics = [
            {
                "code": "timm_random_erasing_invalid_keyword",
                "line": call.lineno,
                "message": (
                    "timm RandomErasing does not accept p=; use probability= "
                    "(torchvision RandomErasing uses p=)"
                ),
            }
            for call in ast.walk(self.tree)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id in timm_erasing_names
            and any(keyword.arg == "p" for keyword in call.keywords)
        ]
        diagnostics.extend(
            {
                "code": "torchvision_transforms_missing_flip",
                "line": call.lineno,
                "message": (
                    "torchvision.transforms has no flip(); use torch.flip() or "
                    "torchvision.transforms.functional.hflip()/vflip()"
                ),
            }
            for call in ast.walk(self.tree)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in transforms_aliases
            and call.func.attr == "flip"
        )
        model_names = self._timm_model_names()
        if model_names:
            try:
                timm = importlib.import_module("timm")
                is_model = timm.is_model
            except (ImportError, AttributeError, RuntimeError):
                is_model = None
            if is_model is not None:
                diagnostics.extend(
                    {
                        "code": "timm_unknown_model",
                        "line": line,
                        "message": (
                            f"timm model {model!r} is not registered in this "
                            "candidate Python environment"
                        ),
                    }
                    for line, model in model_names
                    if not is_model(model)
                )
        return diagnostics


class SourceCachedMetadataChecker:
    """Check a reused local pickle's required keys without unpickling it."""

    def __init__(self, tree: ast.AST, working_directory: str | os.PathLike[str]):
        self.tree = tree
        self.root = Path(working_directory).resolve()
        assignments: dict[str, list[ast.AST]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assignments.setdefault(target.id, []).append(node.value)
        self.assignments = assignments

    def _path(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> Path | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return Path(node.value)
        if isinstance(node, ast.Name) and node.id not in seen:
            values = self.assignments.get(node.id, [])
            if len(values) == 1:
                return self._path(values[0], seen | {node.id})
        if isinstance(node, ast.Call) and name(node.func) == "os.path.join" and node.args:
            parts = [self._path(arg, seen) for arg in node.args]
            if all(part is not None for part in parts):
                result = parts[0]
                for part in parts[1:]:
                    result = result / part
                return result
        return None

    def _within_workspace(self, node: ast.AST) -> Path | None:
        relative = self._path(node)
        if relative is None:
            return None
        path = (self.root / relative).resolve()
        return path if path.is_relative_to(self.root) else None

    def _opened_path(self, node: ast.AST, mode: str) -> Path | None:
        if not isinstance(node, ast.Call) or name(node.func) != "open" or not node.args:
            return None
        actual_mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else "r"
        return self._within_workspace(node.args[0]) if actual_mode == mode else None

    def _existing(self, node: ast.AST) -> bool | None:
        if isinstance(node, ast.BoolOp):
            values = [self._existing(value) for value in node.values]
            if any(value is None for value in values):
                return None
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Call) and name(node.func) == "os.path.exists" and len(node.args) == 1:
            path = self._within_workspace(node.args[0])
            return path.exists() if path is not None else None
        return None

    def _builder_functions(self, path: Path) -> set[str]:
        result = set()
        for function in ast.walk(self.tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if any(
                self._opened_path(item.context_expr, "wb") == path
                for with_node in ast.walk(function)
                if isinstance(with_node, ast.With)
                for item in with_node.items
            ):
                result.add(function.name)
        return result

    def _skips_rebuild(self, path: Path) -> bool:
        builders = self._builder_functions(path)
        if not builders:
            return False
        for branch in ast.walk(self.tree):
            if not isinstance(branch, ast.If) or self._existing(branch.test) is not True:
                continue
            checked_paths = {
                self._within_workspace(call.args[0])
                for call in ast.walk(branch.test)
                if isinstance(call, ast.Call)
                and name(call.func) == "os.path.exists"
                and len(call.args) == 1
            }
            if path not in checked_paths:
                continue
            body_calls = {
                name(call.func) for statement in branch.body
                for call in ast.walk(statement) if isinstance(call, ast.Call)
            }
            else_calls = {
                name(call.func) for statement in branch.orelse
                for call in ast.walk(statement) if isinstance(call, ast.Call)
            }
            if builders & else_calls and not builders & body_calls:
                return True
        return False

    def diagnostics(self) -> list[dict]:
        diagnostics = []
        for with_node in ast.walk(self.tree):
            if not isinstance(with_node, ast.With):
                continue
            for item in with_node.items:
                path = self._opened_path(item.context_expr, "rb")
                if path is None or not path.name.endswith("meta.pkl") or not path.is_file():
                    continue
                if not self._skips_rebuild(path):
                    continue
                handle = item.optional_vars.id if isinstance(item.optional_vars, ast.Name) else None
                loaded_names = {
                    target.id
                    for statement in with_node.body
                    for assign in ast.walk(statement)
                    if isinstance(assign, ast.Assign)
                    and isinstance(assign.value, ast.Call)
                    and name(assign.value.func) == "pickle.load"
                    and assign.value.args
                    and isinstance(assign.value.args[0], ast.Name)
                    and assign.value.args[0].id == handle
                    for target in assign.targets
                    if isinstance(target, ast.Name)
                }
                if not loaded_names:
                    continue
                required = {
                    node.slice.value: node.lineno
                    for node in ast.walk(self.tree)
                    if isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in loaded_names
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)
                }
                if not required:
                    continue
                try:
                    if path.stat().st_size > 4 * 1024 * 1024:
                        continue
                    strings = {
                        argument for opcode, argument, _ in pickletools.genops(path.read_bytes())
                        if isinstance(argument, str) and "UNICODE" in opcode.name
                    }
                except (OSError, ValueError):
                    continue
                for key, line in required.items():
                    if key not in strings:
                        diagnostics.append({
                            "code": "cached_metadata_missing_key",
                            "line": line,
                            "message": (
                                f"existing {path.name} lacks required key {key!r}; "
                                "this candidate skips its cache rebuild"
                            ),
                        })
        return diagnostics


def _possible_image_cache_warnings(
    tree: ast.AST, bindings: SourceResourceChecker,
    candidate_memory_limit_bytes: int | None,
) -> list[dict]:
    """Flag unbounded image preload patterns without assuming dataset cardinality."""
    warnings = []
    imports = {alias.asname or alias.name for statement in getattr(tree, "body", [])
               if isinstance(statement, ast.Import) for alias in statement.names}
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        initialized = {node.targets[0].id for node in function.body
                       if isinstance(node, ast.Assign) and len(node.targets) == 1
                       and isinstance(node.targets[0], ast.Name)
                       and isinstance(node.value, ast.List) and not node.value.elts}
        stacked = {node.args[0].id: node for node in ast.walk(function)
                   if isinstance(node, ast.Call) and (("np" in imports and name(node.func) == "np.stack")
                                                      or ("torch" in imports and name(node.func) == "torch.stack"))
                   and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in initialized}
        for loop in (node for node in ast.walk(function) if isinstance(node, ast.For)):
            iterator = loop.iter
            if (isinstance(iterator, ast.Call) and name(iterator.func) == "range"
                    and all(isinstance(arg, ast.Constant) and type(arg.value) is int for arg in iterator.args)):
                continue
            for call in (node for node in ast.walk(loop) if isinstance(node, ast.Call)):
                if not (isinstance(call.func, ast.Attribute) and call.func.attr == "append"
                        and isinstance(call.func.value, ast.Name) and call.func.value.id in stacked
                        and len(call.args) == 1 and isinstance(call.args[0], ast.Call)
                        and any(isinstance(part, ast.Call) and "image" in (name(part.func) or "").lower()
                                or isinstance(part, ast.Name) and "image" in part.id.lower()
                                for part in ast.walk(call.args[0]))):
                    continue
                warnings.append({"code": "possible_image_list_stack_memory", "line": stacked[call.func.value.id].lineno,
                                 "message": "Image list followed by stack can temporarily retain both copies; verify dataset size and memory limit or stream images."})
                stacked.pop(call.func.value.id)
    if "torch" in imports:
        seen_allocations: set[int] = set()
        for scope in [tree, *(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))]:
            length_names = {
                target.id for assignment in ast.walk(scope)
                if isinstance(assignment, ast.Assign)
                and isinstance(assignment.value, ast.Call)
                and name(assignment.value.func) == "len"
                and len(assignment.value.args) == 1
                for target in assignment.targets if isinstance(target, ast.Name)
            } if isinstance(scope, ast.FunctionDef) else set()
            for node in ast.walk(scope):
                if not (isinstance(node, ast.Call) and id(node) not in seen_allocations
                        and name(node.func) in {"torch.empty", "torch.zeros"} and node.args):
                    continue
                dimensions = (node.args[0].elts if len(node.args) == 1
                              and isinstance(node.args[0], (ast.List, ast.Tuple)) else node.args)
                if len(dimensions) != 4:
                    continue
                count = dimensions[0]
                dataset_length = (isinstance(count, ast.Name) and count.id in length_names
                                  or isinstance(count, ast.Call) and name(count.func) == "len"
                                  and len(count.args) == 1 and not count.keywords)
                if not (dataset_length and any(isinstance(dim, ast.Constant) and dim.value == 3
                                               for dim in dimensions[1:])):
                    continue
                seen_allocations.add(id(node))
                warnings.append({"code": "possible_dataset_image_tensor_memory", "line": node.lineno,
                                 "message": "Dataset-sized image tensor can exceed the candidate memory limit; verify image count, dimensions, dtype, and other live allocations."})
    if "np" in imports:
        dtype_bytes = {"np.uint8": 1, "np.float16": 2, "np.float32": 4, "np.float64": 8}
        scopes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        scopes += [node for node in getattr(tree, "body", [])
                   if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                   and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
                   and any(isinstance(item, ast.Constant) and item.value == "__main__"
                           for item in node.test.comparators)]
        for function in scopes:
            length_names = {
                target.id for assignment in ast.walk(function)
                if isinstance(assignment, ast.Assign)
                and isinstance(assignment.value, ast.Call)
                and name(assignment.value.func) == "len"
                and len(assignment.value.args) == 1
                for target in assignment.targets if isinstance(target, ast.Name)
            }
            for allocation in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
                if not (name(allocation.func) in {"np.zeros", "np.empty"}
                        and allocation.args and isinstance(allocation.args[0], (ast.Tuple, ast.List))):
                    continue
                dims = allocation.args[0].elts
                if len(dims) != 4:
                    continue
                dataset_length = (isinstance(dims[0], ast.Name) and dims[0].id in length_names
                                  or isinstance(dims[0], ast.Call) and name(dims[0].func) == "len"
                                  and len(dims[0].args) == 1 and not dims[0].keywords)
                if not (dataset_length
                        and any(isinstance(dim, ast.Constant) and dim.value == 3 for dim in dims[1:])):
                    continue
                warning = {
                    "code": "possible_dataset_image_tensor_memory",
                    "line": allocation.lineno,
                    "message": (
                        "Dataset-sized image array can exceed the candidate memory limit; "
                        "verify image count, dimensions, dtype, and other live allocations."
                    ),
                }
                if candidate_memory_limit_bytes is not None and candidate_memory_limit_bytes > 0:
                    defaults = {}
                    if isinstance(function, ast.FunctionDef):
                        positional = function.args.posonlyargs + function.args.args
                        defaults = {
                            argument.arg: value
                            for argument, value in zip(
                                positional[-len(function.args.defaults):],
                                function.args.defaults,
                            )
                        } if function.args.defaults else {}

                    def fixed_dimension(dim: ast.AST) -> int | None:
                        value = bindings._integer(dim, allocation)
                        if value is None and isinstance(dim, ast.Name) and dim.id in defaults:
                            value = bindings._integer(defaults[dim.id], allocation)
                        return value

                    fixed = [fixed_dimension(dim) for dim in dims[1:]]
                    dtype = next((item.value for item in allocation.keywords
                                  if item.arg == "dtype"), None)
                    width = dtype_bytes.get(name(dtype)) if dtype is not None else None
                    if (width is not None and all(value is not None and value > 0
                                                  for value in fixed)):
                        per_image = math.prod(fixed) * width
                        half_limit_count = math.ceil(
                            candidate_memory_limit_bytes / (2 * per_image)
                        )
                        warning.update({
                            "bytes_per_image": per_image,
                            "examples_using_half_ram": half_limit_count,
                            "message": (
                                f"Each cached image costs {per_image:,} bytes; "
                                f"{half_limit_count:,} images consume at least half of the "
                                f"{candidate_memory_limit_bytes // (1024 * 1024)} MiB "
                                "candidate RAM limit before model, framework, and temporary "
                                "allocations. Verify image count or stream images."
                            ),
                        })
                warnings.append(warning)
    caching_classes = set()
    for klass in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        has_cache_slot = any(
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id == "self" and target.attr == "cache" for target in node.targets)
            and any(isinstance(part, ast.Call) and name(part.func) == "len"
                    for part in ast.walk(node.value))
            for node in ast.walk(klass)
        )
        has_image_load = any(isinstance(node, ast.Call) and name(node.func) == "Image.open"
                             for node in ast.walk(klass))
        if has_cache_slot and has_image_load:
            caching_classes.add(klass.name)
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        if name(call.func) not in caching_classes or not any(
            keyword.arg == "cache_images" and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True for keyword in call.keywords
        ):
            continue
        warnings.append({
            "code": "possible_dataset_image_cache_memory",
            "line": call.lineno,
            "message": (
                "This image dataset enables a per-row decoded-image cache; a full split can "
                "exceed candidate RAM, especially alongside validation and model allocations. "
                "Estimate image count and size or disable the cache."
            ),
        })
    return warnings[:32]


def _dynamic_dense_cache_warnings(tree: ast.AST, limit: int | None) -> list[dict]:
    """Describe known per-example allocation costs without guessing dataset size."""
    warnings = []
    dtype_bytes = {"np.uint8": 1, "np.float16": 2, "np.float32": 4, "np.float64": 8}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and name(node.func) in {"np.empty", "np.zeros"}
                and node.args and isinstance(node.args[0], (ast.Tuple, ast.List))):
            continue
        dimensions = node.args[0].elts
        if len(dimensions) < 2:
            continue
        count = dimensions[0]
        if not (isinstance(count, ast.Call) and name(count.func) == "len"
                and len(count.args) == 1 and not count.keywords):
            continue
        fixed = dimensions[1:]
        if not all(isinstance(dim, ast.Constant) and type(dim.value) is int and dim.value > 0
                   for dim in fixed):
            continue
        dtype = next((item.value for item in node.keywords if item.arg == "dtype"), None)
        width = dtype_bytes.get(name(dtype)) if dtype is not None else None
        if width is None:
            continue
        per_example = math.prod(dim.value for dim in fixed) * width
        if per_example < 64 * 1024:
            continue
        threshold = limit // per_example + 1 if limit is not None else None
        detail = (f"; more than {threshold - 1} examples exceed the configured limit"
                  if threshold is not None else "; dataset size and memory limit are unknown")
        warnings.append({
            "code": "possible_unbounded_dense_cache", "line": node.lineno,
            "bytes_per_example": per_example, "examples_exceeding_limit": threshold,
            "message": f"Dataset-sized dense array costs {per_example} bytes per example{detail}; verify cardinality or stream data",
        })
        if len(warnings) >= 16:
            break
    return warnings


def _possible_capped_image_cache_ram_warnings(
    tree: ast.AST, bindings: SourceResourceChecker,
    candidate_memory_limit_bytes: int | None,
) -> list[dict]:
    """Estimate image arrays capped by a literal min(count, dataset length)."""
    if candidate_memory_limit_bytes is None or candidate_memory_limit_bytes <= 0:
        return []
    dtype_width = {"np.uint8": 1, "np.float16": 2, "np.float32": 4}

    def upper_count(value: ast.AST, context: ast.AST) -> int | None:
        count = bindings._integer(value, context)
        if count is not None:
            return count
        if isinstance(value, ast.Name):
            value = bindings._binding(value.id, context)
        if isinstance(value, ast.Call) and name(value.func) == "min":
            known = [bindings._integer(arg, context) for arg in value.args]
            known = [number for number in known if number is not None]
            return min(known) if known else None
        return None

    warnings = []
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        if name(call.func) not in {"np.empty", "np.zeros"} or not call.args:
            continue
        shape = call.args[0]
        if not isinstance(shape, (ast.Tuple, ast.List)) or len(shape.elts) != 4:
            continue
        count = upper_count(shape.elts[0], call)
        sides = [bindings._integer(dim, call) for dim in shape.elts[1:]]
        if (count is None or count <= 0 or any(side is None or side <= 0 for side in sides)
                or 3 not in sides):
            continue
        dtype = next((item.value for item in call.keywords if item.arg == "dtype"), None)
        width = dtype_width.get(name(dtype))
        if width is None:
            continue
        estimated = count * math.prod(sides) * width
        if estimated * 2 < candidate_memory_limit_bytes:
            continue
        warnings.append({
            "code": "possible_capped_image_cache_ram_oom",
            "line": call.lineno,
            "message": (
                f"This image array can allocate up to {estimated // (1024 * 1024)} "
                f"MiB within a {candidate_memory_limit_bytes // (1024 * 1024)} MiB "
                "RAM cgroup, before image decoding, model, and framework memory. "
                "Reduce the cap or stream images. This is a risk advisory because "
                "the actual dataset count may be smaller."
            ),
        })
    return warnings[:16]


def _possible_loader_unpack_warnings(tree: ast.AST) -> list[dict]:
    """Warn when an identifiable dataset/loader flows to incompatible unpacking."""
    class_arities = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        getitem = next((x for x in node.body if isinstance(x, ast.FunctionDef) and x.name == "__getitem__"), None)
        init = next((x for x in node.body if isinstance(x, ast.FunctionDef) and x.name == "__init__"), None)
        if getitem is None or init is None:
            continue
        params = [x.arg for x in init.args.args][1:]
        if "targets" not in params:
            continue
        arities = {len(x.value.elts) for x in ast.walk(getitem)
                   if isinstance(x, ast.Return) and isinstance(x.value, (ast.Tuple, ast.List))
                   and not any(isinstance(e, ast.Starred) for e in x.value.elts)}
        none_branches = [x for x in getitem.body if isinstance(x, ast.If)
                         and isinstance(x.test, ast.Compare) and len(x.test.ops) == 1
                         and isinstance(x.test.ops[0], ast.Is)
                         and isinstance(x.test.left, ast.Attribute) and x.test.left.attr == "targets"
                         and isinstance(x.test.left.value, ast.Name) and x.test.left.value.id == "self"
                         and len(x.test.comparators) == 1 and isinstance(x.test.comparators[0], ast.Constant)
                         and x.test.comparators[0].value is None]
        if len(arities) == 2 and len(none_branches) == 1:
            branch_arities = {len(r.value.elts) for r in ast.walk(none_branches[0])
                              if isinstance(r, ast.Return) and isinstance(r.value, (ast.Tuple, ast.List))}
            remaining = arities - branch_arities
            if len(remaining) == 1:
                class_arities[node.name] = (params.index("targets"), remaining)
    warnings = []
    for scope in (x for x in ast.walk(tree) if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))):
        assignments = {}
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assignments.setdefault(node.targets[0].id, []).append(node.value)
        datasets = {}
        for name, values in assignments.items():
            if len(values) != 1 or not isinstance(values[0], ast.Call) or not isinstance(values[0].func, ast.Name):
                continue
            call = values[0]
            info = class_arities.get(call.func.id)
            if info is None:
                continue
            index, arities = info
            target = call.args[index] if len(call.args) > index else next((k.value for k in call.keywords if k.arg == "targets"), None)
            if target is not None and not (isinstance(target, ast.Constant) and target.value is None):
                datasets[name] = arities
        loaders = {}
        for name, values in assignments.items():
            if len(values) != 1 or not isinstance(values[0], ast.Call):
                continue
            call = values[0]
            if (isinstance(call.func, ast.Name) and call.func.id == "DataLoader" and call.args
                    and isinstance(call.args[0], ast.Name) and call.args[0].id in datasets):
                loaders[name] = datasets[call.args[0].id]
        functions = {x.name: x for x in scope.body if isinstance(x, ast.FunctionDef)}
        for call in (x for x in ast.walk(scope) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)):
            function = functions.get(call.func.id)
            if function is None or not call.args or not isinstance(call.args[0], ast.Name) or not function.args.args:
                continue
            arities = loaders.get(call.args[0].id)
            if arities is None:
                continue
            parameter = function.args.args[0].arg
            for loop in (x for x in ast.walk(function) if isinstance(x, (ast.For, ast.AsyncFor))):
                if (not isinstance(loop.iter, ast.Name) or loop.iter.id != parameter
                        or not isinstance(loop.target, (ast.Tuple, ast.List))
                        or any(isinstance(x, ast.Starred) for x in loop.target.elts)):
                    continue
                count = len(loop.target.elts)
                if any(arity != count for arity in arities):
                    warnings.append({"code": "possible_loader_unpack_mismatch", "line": loop.lineno,
                                     "name": call.args[0].id,
                                     "message": f"Loader may yield {sorted(arities)} items but loop unpacks {count}; verify dataset branches and collate behavior."})
    return warnings[:32]


def _possible_unbound_config_warnings(tree: ast.AST) -> list[dict]:
    """Flag potentially unbound uppercase names without rejecting the candidate."""
    nodes = list(ast.walk(tree))
    if any(
        isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
        or isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "exec"
        for node in nodes
    ):
        return []

    bound = set(BUILTINS)
    bound.update(
        node.id for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    )
    bound.update(node.arg for node in nodes if isinstance(node, ast.arg))
    bound.update(
        node.name for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        elif (
            isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del))
            and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
            and node.value.func.id in {"globals", "locals"} and not node.value.args
        ):
            if not isinstance(node.slice, ast.Constant) or not isinstance(node.slice.value, str):
                return []
            bound.add(node.slice.value)
        elif (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update" and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id in {"globals", "locals"}
        ):
            return []

    first_load: dict[str, int] = {}
    for node in nodes:
        if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                and len(node.id) > 1 and node.id.isupper() and node.id not in bound):
            first_load[node.id] = min(node.lineno, first_load.get(node.id, node.lineno))
    return [
        {
            "code": "possible_unbound_config", "name": symbol, "line": line,
            "message": f"{symbol} may be undefined if this code path executes",
        }
        for symbol, line in sorted(first_load.items(), key=lambda item: (item[1], item[0]))[:32]
    ]


def _possible_missing_submission_writer_warnings(tree: ast.AST) -> list[dict]:
    """Flag a direct submission-writer call with no visible binding.

    This is advisory because scripts can install names dynamically. An observed
    Cassava candidate trained four epochs before this exact missing function
    raised NameError during final submission.
    """
    nodes = list(ast.walk(tree))
    if any(
        isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
        or isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "exec"
        for node in nodes
    ):
        return []
    bound = set(BUILTINS)
    bound.update(node.id for node in nodes
                 if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)))
    bound.update(node.arg for node in nodes if isinstance(node, ast.arg))
    bound.update(node.name for node in nodes
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del))
              and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
              and node.value.func.id in {"globals", "locals"} and not node.value.args):
            if not isinstance(node.slice, ast.Constant) or not isinstance(node.slice.value, str):
                return []
            bound.add(node.slice.value)
    if "write_submission" in bound:
        return []
    return [{
        "code": "possible_missing_submission_writer", "name": "write_submission",
        "line": node.lineno,
        "message": "write_submission is called but has no visible definition or import; "
                   "an observed training candidate failed with NameError at final submission",
    } for node in nodes if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
      and node.func.id == "write_submission"][:8]


def _possible_module_name_typo_warnings(tree: ast.AST) -> list[dict]:
    """Flag a narrow module-level use-before-binding with an underscore twin."""
    if not isinstance(tree, ast.Module):
        return []

    class ModuleNames(ast.NodeVisitor):
        def __init__(self) -> None:
            self.loads: dict[str, int] = {}
            self.bindings: dict[str, int] = {}
            self.dynamic = False

        def visit_Name(self, node: ast.Name) -> None:
            target = self.loads if isinstance(node.ctx, ast.Load) else self.bindings
            target[node.id] = min(node.lineno, target.get(node.id, node.lineno))

        def visit_Import(self, node: ast.Import) -> None:
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                self.bindings[name] = min(node.lineno, self.bindings.get(name, node.lineno))

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            if any(alias.name == "*" for alias in node.names):
                self.dynamic = True
            else:
                for alias in node.names:
                    name = alias.asname or alias.name
                    self.bindings[name] = min(node.lineno, self.bindings.get(name, node.lineno))

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name) and node.func.id in {"exec", "globals", "locals"}:
                self.dynamic = True
            self.generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.bindings[node.name] = min(node.lineno, self.bindings.get(node.name, node.lineno))

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.bindings[node.name] = min(node.lineno, self.bindings.get(node.name, node.lineno))

        def visit_Lambda(self, node: ast.Lambda) -> None:
            pass

        def visit_ListComp(self, node: ast.ListComp) -> None:
            pass

        visit_SetComp = visit_ListComp
        visit_DictComp = visit_ListComp
        visit_GeneratorExp = visit_ListComp

    visitor = ModuleNames()
    visitor.visit(tree)
    if visitor.dynamic:
        return []
    warnings = []
    for name, line in sorted(visitor.loads.items(), key=lambda item: (item[1], item[0])):
        twin = name[1:] if name.startswith("_") else f"_{name}"
        if (name not in BUILTINS and twin and visitor.bindings.get(twin, line) < line
                and visitor.bindings.get(name, line + 1) > line):
            warnings.append({
                "code": "possible_unbound_name_typo", "name": name, "line": line,
                "message": f"{name} may be undefined; {twin} was bound earlier",
            })
    return warnings[:32]


def _possible_cross_fold_index_warnings(tree: ast.AST) -> list[dict]:
    """Warn when one split's parent indices are applied to the other subset."""
    warnings = []
    for loop in (node for node in ast.walk(tree) if isinstance(node, ast.For)):
        if not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == "split" for node in ast.walk(loop.iter)):
            continue
        pairs = [node for node in ast.walk(loop.target)
                 if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2
                 and all(isinstance(item, ast.Name) for item in node.elts)]
        for pair in pairs:
            first, second = (item.id for item in pair.elts)
            if first == second:
                continue
            for statement in loop.body:
                if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                        and isinstance(statement.targets[0], ast.Name)):
                    continue
                subset = statement.targets[0].id
                for index in ast.walk(statement.value):
                    if not (isinstance(index, ast.Subscript) and isinstance(index.value, ast.Attribute)
                            and index.value.attr == "iloc" and isinstance(index.value.value, ast.Name)
                            and isinstance(index.slice, ast.Name) and index.slice.id in {first, second}):
                        continue
                    other = second if index.slice.id == first else first
                    for use in ast.walk(loop):
                        if (isinstance(use, ast.Subscript) and isinstance(use.value, ast.Attribute)
                                and use.value.attr == "iloc" and isinstance(use.value.value, ast.Name)
                                and use.value.value.id == subset and isinstance(use.slice, ast.Name)
                                and use.slice.id == other and use.lineno > statement.lineno):
                            warnings.append({"code": "possible_cross_fold_index", "line": use.lineno,
                                             "message": f"{subset} is a split subset but is indexed using {other} from the other split; verify index origin."})
    return sorted(warnings, key=lambda warning: warning["line"])[:32]


def _possible_call_arity_warnings(tree: ast.AST) -> list[dict]:
    """Flag obvious argument mismatches for stable top-level functions."""
    if not isinstance(tree, ast.Module):
        return []
    nodes = list(ast.walk(tree))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}

    def dynamic_namespace(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return False
        if node.func.id in {"exec", "locals"}:
            return True
        if node.func.id != "globals":
            return False
        parent = parents.get(node)
        return not (
            isinstance(parent, ast.Compare)
            and len(parent.ops) == 1 and isinstance(parent.ops[0], (ast.In, ast.NotIn))
            and len(parent.comparators) == 1 and parent.comparators[0] is node
        )

    if any(
        isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
        or dynamic_namespace(node)
        for node in nodes
    ):
        return []
    definitions: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.setdefault(statement.name, []).append(statement)
    shadowed = {
        node.id for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    }
    shadowed.update(
        node.name for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node not in tree.body
    )
    shadowed.update(node.arg for node in nodes if isinstance(node, ast.arg))
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            shadowed.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    limits = {
        name: len(defs[0].args.posonlyargs) + len(defs[0].args.args)
        for name, defs in definitions.items()
        if len(defs) == 1 and not defs[0].decorator_list
        and defs[0].args.vararg is None and name not in shadowed
    }
    warnings = []
    for node in nodes:
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in limits and not any(isinstance(arg, ast.Starred) for arg in node.args)
                and len(node.args) > limits[node.func.id]):
            name = node.func.id
            warnings.append({
                "code": "possible_call_arity_mismatch", "name": name, "line": node.lineno,
                "message": f"{name} accepts at most {limits[name]} positional arguments but receives {len(node.args)}",
            })
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in limits and not any(isinstance(arg, ast.Starred) for arg in node.args)
                and not any(keyword.arg is None for keyword in node.keywords)):
            continue
        name = node.func.id
        args = definitions[name][0].args
        positional = args.posonlyargs + args.args
        required = positional[:len(positional) - len(args.defaults)]
        keywords = {keyword.arg for keyword in node.keywords}
        missing = [argument.arg for index, argument in enumerate(required)
                   if index >= len(node.args)
                   and (index < len(args.posonlyargs) or argument.arg not in keywords)]
        missing += [argument.arg for argument, default in zip(args.kwonlyargs, args.kw_defaults)
                    if default is None and argument.arg not in keywords]
        if missing:
            warnings.append({
                "code": "possible_call_arity_mismatch", "name": name, "line": node.lineno,
                "message": f"{name} call may omit required arguments: {', '.join(missing)}",
            })
    return sorted(warnings, key=lambda warning: (warning["line"], warning["name"]))[:32]


def _possible_filename_float_warnings(tree: ast.AST) -> list[dict]:
    """Warn when a final greedy decimal capture may include a filename's extension dot."""
    warnings = []
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = list(ast.walk(function))
        for assignment in nodes:
            if (not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1
                    or not isinstance(assignment.targets[0], ast.Name)
                    or not isinstance(assignment.value, ast.Call)):
                continue
            call = assignment.value
            if (name(call.func) not in {"re.search", "re.match"} or len(call.args) < 2
                    or not isinstance(call.args[0], ast.Constant)
                    or not isinstance(call.args[0].value, str)
                    or not isinstance(call.args[1], ast.Call)
                    or name(call.args[1].func) != "os.path.basename"):
                continue
            pattern = call.args[0].value
            if (not pattern.endswith((r"([\d.]+)", r"([0-9.]+)"))
                    or "(?" in pattern or r"\(" in pattern):
                continue
            last_group = pattern.count("(")
            match_name = assignment.targets[0].id
            stores = sum(
                isinstance(node, ast.Name) and node.id == match_name and isinstance(node.ctx, ast.Store)
                for node in nodes
            )
            if stores != 1:
                continue
            for conversion in nodes:
                if (not isinstance(conversion, ast.Call) or name(conversion.func) != "float"
                        or len(conversion.args) != 1 or not isinstance(conversion.args[0], ast.Call)):
                    continue
                group = conversion.args[0]
                if (isinstance(group.func, ast.Attribute) and group.func.attr == "group"
                        and isinstance(group.func.value, ast.Name) and group.func.value.id == match_name
                        and len(group.args) == 1 and isinstance(group.args[0], ast.Constant)
                        and type(group.args[0].value) is int and group.args[0].value == last_group):
                    warnings.append({
                        "code": "possible_filename_float_suffix", "line": call.lineno,
                        "message": "A greedy decimal group on a filename may capture its extension dot before float conversion",
                    })
                    break
    return sorted(warnings, key=lambda warning: warning["line"])[:32]


def _possible_bfloat_numpy_warnings(tree: ast.AST) -> list[dict]:
    """Track a bounded autocast-output/list/cat conversion pattern."""
    warnings = []
    for function in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        nodes = list(ast.walk(function))
        outputs = set()
        for context in (n for n in nodes if isinstance(n, ast.With)):
            if not any(isinstance(item.context_expr, ast.Call)
                       and name(item.context_expr.func) == "torch.autocast"
                       and any(k.arg == "dtype" and name(k.value) == "torch.bfloat16"
                               for k in item.context_expr.keywords)
                       for item in context.items):
                continue
            for assignment in (n for stmt in context.body for n in ast.walk(stmt) if isinstance(n, ast.Assign)):
                if isinstance(assignment.value, ast.Call):
                    outputs.update(t.id for t in assignment.targets if isinstance(t, ast.Name))
        collections = set()
        for call in (n for n in nodes if isinstance(n, ast.Call)):
            if not (isinstance(call.func, ast.Attribute) and call.func.attr == "append"
                    and isinstance(call.func.value, ast.Name) and len(call.args) == 1):
                continue
            arg = call.args[0]
            if (any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in outputs for n in ast.walk(arg))
                    and not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                                and n.func.attr in {"float", "double", "to", "type", "type_as"}
                                for n in ast.walk(arg))):
                collections.add(call.func.value.id)
        for call in (n for n in nodes if isinstance(n, ast.Call)):
            if (isinstance(call.func, ast.Attribute) and call.func.attr == "numpy"
                    and isinstance(call.func.value, ast.Call) and name(call.func.value.func) == "torch.cat"
                    and call.func.value.args and isinstance(call.func.value.args[0], ast.Name)
                    and call.func.value.args[0].id in collections):
                warnings.append({"code": "possible_bfloat16_numpy", "line": call.lineno,
                                 "message": "An autocast bfloat16 output may reach NumPy without a supported dtype conversion; check the CUDA path."})
    return warnings


def _possible_shallow_checkpoint_warnings(tree: ast.AST) -> list[dict]:
    """Warn when a shallow state-dictionary copy is later restored to the model."""
    warnings = []
    for function in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        nodes = list(ast.walk(function))
        for assignment in (n for n in nodes if isinstance(n, ast.Assign)):
            value = assignment.value
            if not (isinstance(value, ast.Call) and not value.args and not value.keywords
                    and isinstance(value.func, ast.Attribute) and value.func.attr == "copy"
                    and isinstance(value.func.value, ast.Call) and not value.func.value.args
                    and not value.func.value.keywords and isinstance(value.func.value.func, ast.Attribute)
                    and value.func.value.func.attr == "state_dict"):
                continue
            model = value.func.value.func.value
            names = {target.id for target in assignment.targets if isinstance(target, ast.Name)}
            if any(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                   and call.func.attr == "load_state_dict" and call.lineno > assignment.lineno
                   and ast.dump(call.func.value) == ast.dump(model) and call.args
                   and isinstance(call.args[0], ast.Name) and call.args[0].id in names
                   for call in nodes):
                warnings.append({"code": "possible_shallow_state_checkpoint", "line": assignment.lineno,
                                 "message": "A shallow state_dict copy can share tensor storage with the model; later updates may change the saved checkpoint."})
    return warnings


def _possible_petfinder_target_scale_warnings(tree: ast.AST) -> list[dict]:
    """Identify a narrow observed unit mismatch; dataflow is not fully provable."""
    numpy_aliases = {alias.asname or "numpy" for stmt in getattr(tree, "body", [])
                     if isinstance(stmt, ast.Import) for alias in stmt.names if alias.name == "numpy"}
    normalized = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
        for division in ast.walk(node.value):
            if (isinstance(division, ast.BinOp) and isinstance(division.op, ast.Div)
                    and isinstance(division.right, ast.Constant) and division.right.value == 100
                    and any(isinstance(x, ast.Constant) and x.value == "Pawpularity"
                            for x in ast.walk(division.left))):
                normalized.update(targets)
    if not {"y_mean", "y_std"}.issubset(normalized):
        return []
    warnings = []
    for function in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        assignments = {}
        for statement in function.body:
            for call in (n for n in ast.walk(statement) if isinstance(n, ast.Call)):
                if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                        and call.func.value.id in numpy_aliases and call.func.attr == "clip"
                        and len(call.args) >= 3 and isinstance(call.args[0], ast.Name)
                        and isinstance(call.args[1], ast.Constant) and call.args[1].value == 1
                        and isinstance(call.args[2], ast.Constant) and call.args[2].value == 100):
                    continue
                expression = assignments.get(call.args[0].id)
                if (isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Add)
                        and isinstance(expression.right, ast.Name) and expression.right.id == "y_mean"
                        and isinstance(expression.left, ast.BinOp) and isinstance(expression.left.op, ast.Mult)
                        and isinstance(expression.left.right, ast.Name) and expression.left.right.id == "y_std"):
                    warnings.append({"code": "possible_petfinder_target_scale_mismatch", "line": call.lineno,
                                     "message": "Pawpularity mean/std appear divided by 100, but predictions are clipped to 1–100 before scale restoration; verify validation and submission units."})
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        assignments[target.id] = statement.value
    return warnings


def _possible_timm_convnext_img_size_warnings(tree: ast.AST) -> list[dict]:
    """Flag a bounded known signature mismatch without blocking candidate execution."""
    aliases = {
        alias.asname or "timm"
        for statement in getattr(tree, "body", []) if isinstance(statement, ast.Import)
        for alias in statement.names if alias.name == "timm"
    }
    constants = {}
    writes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            writes[node.id] = writes.get(node.id, 0) + 1
        elif isinstance(node, ast.arg):
            writes[node.arg] = writes.get(node.arg, 0) + 1
    for statement in getattr(tree, "body", []):
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
                and writes.get(statement.targets[0].id) == 1):
            constants[statement.targets[0].id] = statement.value.value
    result = []
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id in aliases
                and not writes.get(call.func.value.id) and call.func.attr == "create_model"
                and call.args and any(k.arg == "img_size" for k in call.keywords)):
            continue
        arg = call.args[0]
        model = arg.value if isinstance(arg, ast.Constant) else constants.get(arg.id) if isinstance(arg, ast.Name) else None
        if isinstance(model, str) and model.startswith("convnext_"):
            result.append({"code": "possible_timm_convnext_img_size", "line": call.lineno,
                           "message": "This timm ConvNeXt constructor may reject img_size; verify the installed model signature."})
    return result


def _possible_groupnorm_warnings(tree):
    """Propagate bounded integer sets through directly called constructors only."""
    aliases = set()
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.module == "torch":
            aliases.update(
                item.asname or item.name for item in statement.names if item.name == "nn"
            )
        if isinstance(statement, ast.Import):
            aliases.update(
                item.asname for item in statement.names if item.name == "torch.nn" and item.asname
            )
    if not aliases:
        return []
    if any(
        isinstance(n, ast.Name)
        and isinstance(n.ctx, (ast.Store, ast.Del))
        and n.id in aliases | {"max", "min"}
        for n in ast.walk(tree)
    ):
        return []
    if any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.name in {"max", "min"}
        for n in ast.walk(tree)
    ):
        return []
    if any(
        (alias.asname or alias.name.split(".")[0]) in {"max", "min"}
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for alias in n.names
    ):
        return []
    if any(
        isinstance(n, ast.Attribute)
        and isinstance(n.ctx, (ast.Store, ast.Del))
        and isinstance(n.value, ast.Name)
        and n.value.id in aliases
        and n.attr == "GroupNorm"
        for n in ast.walk(tree)
    ):
        return []
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    rebound = {
        n.id
        for stmt in tree.body
        if not isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        for n in ast.walk(stmt)
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
    }
    functions = {k: v for k, v in functions.items() if k not in rebound}
    classes = {k: v for k, v in classes.items() if k not in rebound}
    global_env = {}
    warnings = []
    budget = [6000]

    def bounded(values):
        result = frozenset(values)
        return (
            result
            if result and len(result) <= 16 and all(abs(v) <= 1000000 for v in result)
            else None
        )

    def bind_call(definition, args, keywords, caller, depth, is_method=False):
        parameters = definition.args
        if parameters.vararg or parameters.kwarg or parameters.kwonlyargs:
            return None
        names = [p.arg for p in (*parameters.posonlyargs, *parameters.args)]
        if is_method:
            if not names or names[0] != "self":
                return None
            names = names[1:]
        if len(args) > len(names) or any(k.arg is None or k.arg not in names for k in keywords):
            return None
        if len(parameters.defaults) > len(names):
            return None
        result = dict(global_env)
        defaults = [None] * (len(names) - len(parameters.defaults)) + list(parameters.defaults)
        for key, default in zip(names, defaults, strict=True):
            result.pop(key, None)
            if default is not None:
                value = evaluate(default, global_env, depth + 1)
                if value is not None:
                    result[key] = value
        supplied = set()
        for key, arg in zip(names, args, strict=False):
            supplied.add(key)
            value = evaluate(arg, caller, depth + 1)
            if value is None:
                result.pop(key, None)
            else:
                result[key] = value
        for keyword in keywords:
            if keyword.arg in supplied:
                return None
            supplied.add(keyword.arg)
            value = evaluate(keyword.value, caller, depth + 1)
            if value is None:
                result.pop(keyword.arg, None)
            else:
                result[keyword.arg] = value
        return result

    def evaluate(node, env, depth):
        budget[0] -= 1
        if budget[0] < 0 or depth > 18:
            return None
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return bounded([node.value])
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = evaluate(node.operand, env, depth + 1)
            return bounded(-x for x in value) if value is not None else None
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
        ):
            left, right = evaluate(node.left, env, depth + 1), evaluate(node.right, env, depth + 1)
            if left is None or right is None or len(left) * len(right) > 64:
                return None
            if isinstance(node.op, ast.FloorDiv) and 0 in right:
                return None
            op = {
                ast.Add: lambda x, y: x + y,
                ast.Sub: lambda x, y: x - y,
                ast.Mult: lambda x, y: x * y,
                ast.FloorDiv: lambda x, y: x // y,
            }[type(node.op)]
            return bounded(op(x, y) for x, y in itertools.product(left, right))
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "GroupNorm"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in aliases
                and len(node.args) >= 2
                and not node.keywords
            ):
                groups = evaluate(node.args[0], env, depth + 1)
                channels = evaluate(node.args[1], env, depth + 1)
                if groups is not None and channels is not None and len(groups) == 1:
                    group = next(iter(groups))
                    invalid = sorted(c for c in channels if group <= 0 or c <= 0 or c % group != 0)
                    if invalid:
                        warnings.append(
                            {
                                "code": "possible_groupnorm_divisibility",
                                "line": node.lineno,
                                "message": (
                                    f"GroupNorm may receive groups={group} "
                                    f"and incompatible channels {invalid}."
                                ),
                            }
                        )
            else:
                evaluate(node.func.value, env, depth + 1)
                for arg in node.args:
                    evaluate(arg, env, depth + 1)
                for keyword in node.keywords:
                    evaluate(keyword.value, env, depth + 1)
            return None
        if not isinstance(node.func, ast.Name):
            return None
        called = node.func.id
        if called in {"max", "min"} and not node.keywords and 2 <= len(node.args) <= 4:
            values = [evaluate(arg, env, depth + 1) for arg in node.args]
            if any(value is None for value in values) or math.prod(len(v) for v in values) > 64:
                return None
            return bounded(
                (max if called == "max" else min)(items) for items in itertools.product(*values)
            )
        definition = functions.get(called)
        is_method = False
        if called in classes:
            definition = next(
                (
                    n
                    for n in classes[called].body
                    if isinstance(n, ast.FunctionDef) and n.name == "__init__"
                ),
                None,
            )
            is_method = True
        if definition is not None and not definition.decorator_list:
            bound = bind_call(definition, node.args, node.keywords, env, depth + 1, is_method)
            if bound is not None:
                return execute(definition.body, bound, depth + 1)
        return None

    def assign(target, value, env):
        if isinstance(target, ast.Name):
            if value is None:
                env.pop(target.id, None)
            else:
                env[target.id] = value

    def execute(statements, env, depth):
        if depth > 18 or budget[0] < 0:
            return None
        for statement in statements:
            if budget[0] < 0:
                break
            if isinstance(statement, ast.If):
                branches = (
                    (statement.body,)
                    if isinstance(statement.test, ast.Constant) and statement.test.value is True
                    else (
                        (statement.orelse,)
                        if isinstance(statement.test, ast.Constant)
                        and statement.test.value is False
                        else (statement.body, statement.orelse)
                    )
                )
                outcomes = []
                for branch in branches:
                    branch_env = dict(env)
                    execute(branch, branch_env, depth + 1)
                    outcomes.append(branch_env)
                common = set.intersection(*(set(item) for item in outcomes))
                merged = {
                    key: bounded(itertools.chain.from_iterable(item[key] for item in outcomes))
                    for key in common
                }
                env.clear()
                env.update({key: value for key, value in merged.items() if value is not None})
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None:
                targets = (
                    statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                )
                if (
                    len(targets) == 1
                    and isinstance(targets[0], (ast.Tuple, ast.List))
                    and isinstance(statement.value, (ast.Tuple, ast.List))
                    and len(targets[0].elts) == len(statement.value.elts)
                ):
                    vals = [evaluate(item, env, depth + 1) for item in statement.value.elts]
                    for target, value in zip(targets[0].elts, vals, strict=True):
                        assign(target, value, env)
                else:
                    value = evaluate(statement.value, env, depth + 1)
                    for target in targets:
                        assign(target, value, env)
            elif isinstance(statement, ast.Expr):
                evaluate(statement.value, env, depth + 1)
            elif isinstance(statement, ast.Return):
                return evaluate(statement.value, env, depth + 1) if statement.value else None
        return None

    execute(tree.body, global_env, 0)
    unique = {(w["line"], w["message"]): w for w in warnings}
    return sorted(unique.values(), key=lambda warning: warning["line"])[:32]


def _possible_numpy_row_width_warnings(tree):
    """Warn only for a narrowly resolved list-to-array feature assignment."""
    aliases = {a.asname or a.name for s in tree.body if isinstance(s, ast.Import)
               for a in s.names if a.name == "numpy"}
    if not aliases:
        return []
    assigned = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            assigned[node.id] = assigned.get(node.id, 0) + 1
    aliases = {name for name in aliases if assigned.get(name, 0) == 0}
    constants = {s.targets[0].id: s.value.value for s in tree.body
                 if isinstance(s, ast.Assign) and len(s.targets) == 1
                 and isinstance(s.targets[0], ast.Name)
                 and assigned.get(s.targets[0].id) == 1
                 and isinstance(s.value, ast.Constant) and type(s.value.value) is int}

    def numpy_call(node, method):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id in aliases
                and node.func.attr == method)

    def count_updates(statements, name):
        total = 0
        for statement in statements:
            if any(isinstance(n, (ast.Break, ast.Continue, ast.Return, ast.Raise, ast.Yield, ast.YieldFrom))
                   for n in ast.walk(statement)):
                return None
            if isinstance(statement, ast.For) and isinstance(statement.iter, ast.Call) and (
                isinstance(statement.iter.func, ast.Name) and statement.iter.func.id == "range"
                and assigned.get("range", 0) == 0 and len(statement.iter.args) == 1
                and not statement.iter.keywords and isinstance(statement.iter.args[0], ast.Constant)
                and type(statement.iter.args[0].value) is int and 0 <= statement.iter.args[0].value <= 100
                and not statement.orelse
            ):
                count = count_updates(statement.body, name)
                if count is None:
                    return None
                total += statement.iter.args[0].value * count
            elif (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                  and isinstance(statement.value.func, ast.Attribute)
                  and isinstance(statement.value.func.value, ast.Name)
                  and statement.value.func.value.id == name):
                call = statement.value
                if call.keywords or len(call.args) != 1 or any(
                    isinstance(n, ast.Name) and n.id == name for n in ast.walk(call.args[0])
                ):
                    return None
                if call.func.attr == "append":
                    total += 1
                elif call.func.attr == "extend" and isinstance(call.args[0], (ast.List, ast.Tuple)) and not any(
                    isinstance(e, ast.Starred) for e in call.args[0].elts
                ):
                    total += len(call.args[0].elts)
                else:
                    return None
            elif any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(statement)):
                return None
        return total

    widths = {}
    for function in (s for s in tree.body if isinstance(s, ast.FunctionDef) and not s.decorator_list):
        if assigned.get(function.name, 0) or len(function.body) < 2:
            continue
        end = function.body[-1]
        if not (isinstance(end, ast.Return) and numpy_call(end.value, "asarray")
                and len(end.value.args) == 1 and isinstance(end.value.args[0], ast.Name)):
            continue
        name = end.value.args[0].id
        starts = [i for i, s in enumerate(function.body[:-1]) if isinstance(s, ast.Assign)
                  and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                  and s.targets[0].id == name and isinstance(s.value, ast.List) and not s.value.elts]
        if len(starts) != 1 or assigned.get(name) != 1:
            continue
        count = count_updates(function.body[starts[0] + 1:-1], name)
        if count is not None:
            widths[function.name] = count
    warnings = []
    for function in (s for s in tree.body if isinstance(s, ast.FunctionDef)):
        arrays = {}
        for node in ast.walk(function):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and numpy_call(node.value, "zeros")
                    and node.value.args and isinstance(node.value.args[0], ast.Tuple)
                    and len(node.value.args[0].elts) == 2):
                dimension = node.value.args[0].elts[1]
                width = (dimension.value if isinstance(dimension, ast.Constant)
                         and type(dimension.value) is int else constants.get(dimension.id)
                         if isinstance(dimension, ast.Name) else None)
                if width is not None and assigned.get(node.targets[0].id) == 1:
                    arrays[node.targets[0].id] = width
        for node in ast.walk(function):
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Subscript)
                    and isinstance(node.targets[0].value, ast.Name)
                    and isinstance(node.targets[0].slice, (ast.Name, ast.Constant))
                    and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)):
                continue
            destination = arrays.get(node.targets[0].value.id)
            source = widths.get(node.value.func.id)
            if source is not None and destination is not None and source != destination:
                warnings.append({"code": "possible_numpy_row_width_mismatch", "line": node.lineno,
                                 "message": f"Feature array has {source} elements but destination row has {destination}."})
    return warnings


def _possible_convnext_base_gpu_oom_warnings(tree: ast.AST, bindings: SourceResourceChecker) -> list[dict]:
    """Flag the observed shape without claiming a hardware-independent bound."""
    if not any(isinstance(n, ast.Call) and name(n.func) == "timm.create_model"
               and n.args and isinstance(n.args[0], ast.Constant)
               and n.args[0].value == "convnext_base" for n in ast.walk(tree)):
        return []
    large_resize = False
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and (name(n.func) or "").endswith(".Resize") and n.args):
            continue
        shape = n.args[0]
        if isinstance(shape, (ast.Tuple, ast.List)) and len(shape.elts) == 2:
            sides = [bindings._integer(item, n) for item in shape.elts]
            if all(side is not None and side >= 384 for side in sides):
                large_resize = True
                break
    if not large_resize:
        return []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and name(n.func) == "DataLoader"):
            continue
        keywords = {item.arg: item.value for item in n.keywords}
        batch = bindings._integer(keywords.get("batch_size"), n)
        if batch is not None and batch >= 64:
            return [{"code": "possible_convnext_base_gpu_oom", "line": n.lineno,
                     "message": "ConvNeXt Base with 384-pixel images and batch 64 exhausted an A10G in an observed run; check effective batch size and GPU memory. This is a risk advisory, not a guaranteed memory estimate."}]
    return []


def _possible_persistent_loader_ram_oom_warnings(
    tree: ast.AST, bindings: SourceResourceChecker,
    candidate_memory_limit_bytes: int | None,
) -> list[dict]:
    """Warn about the observed dual-loader pressure on a small RAM cgroup."""
    if candidate_memory_limit_bytes is None or candidate_memory_limit_bytes <= 0:
        return []

    def possible_worker_count(value: ast.AST | None, call: ast.Call) -> int | None:
        count = bindings._integer(value, call)
        if count is not None:
            return count
        if isinstance(value, ast.Name):
            value = bindings._binding(value.id, call)
        if isinstance(value, ast.Call) and name(value.func) == "max":
            # max(2, min(8, os.cpu_count() or 4)) guarantees at least two
            # workers even though the nested CPU count is not statically known.
            known = [bindings._integer(arg, call) for arg in value.args]
            known = [number for number in known if number is not None]
            return max(known) if known else None
        if isinstance(value, ast.Call) and name(value.func) == "min":
            # min(4, os.cpu_count() or 4) has an upper bound of four workers.
            # Use that bound only for a nonblocking risk advisory.
            known = [bindings._integer(arg, call) for arg in value.args]
            known = [number for number in known if number is not None]
            return min(known) if known else None
        return None

    image_open = any(isinstance(node, ast.Call) and name(node.func) == "Image.open"
                     for node in ast.walk(tree))
    crop_sizes = [bindings._integer(node.args[0], node) for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and node.args
                  and (name(node.func) or "").endswith(("RandomResizedCrop", "CenterCrop"))]
    known_crop = max((size for size in crop_sizes if size is not None and size >= 192), default=0)
    fallback_area = known_crop**2 if image_open and known_crop else None
    fallback_used = False
    loaders = []
    transient_loaders = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or name(call.func) != "DataLoader":
            continue
        if bindings._non_image_dataset(call):
            continue
        area = bindings._image_area(call)
        imputed_area = False
        if area is None and fallback_area is not None:
            # Transform factories can hide the resolution from _image_area.
            # Use the script's known crop only for a nonblocking RAM advisory.
            area = fallback_area
            imputed_area = True
        keywords = {item.arg: item.value for item in call.keywords}
        workers = possible_worker_count(keywords.get("num_workers"), call)
        batch = bindings._integer(keywords.get("batch_size"), call)
        persistent = keywords.get("persistent_workers")
        if (area is None or workers is None or batch is None
                or workers < 2 or batch < 2):
            continue
        prefetch = bindings._integer(keywords.get("prefetch_factor"), call) or 2
        estimated = workers * prefetch * batch * 3 * area * 4
        if isinstance(persistent, ast.Constant) and persistent.value is False:
            transient_loaders.append((call, estimated))
        else:
            loaders.append((call, estimated))
            fallback_used = fallback_used or imputed_area
    if len(loaders) >= 2:
        estimated_buffers = sum(estimate for _, estimate in loaders)
        if (estimated_buffers * (10 if fallback_used else 20)
                >= candidate_memory_limit_bytes * (1 if fallback_used else 3)):
            return [{
                "code": "possible_dataloader_ram_cgroup_oom",
                "line": loaders[0][0].lineno,
                "message": (
                    f"Two or more image DataLoaders could queue up to about "
                    f"{estimated_buffers // (1024 * 1024)} MiB of prefetched tensor buffers "
                    f"within a {candidate_memory_limit_bytes // (1024 * 1024)} MiB RAM "
                    "cgroup, excluding worker processes and the model. An observed Cassava "
                    "candidate with this pattern was killed by its 3 GiB container limit; "
                    "reduce workers, batch size, prefetch, or concurrent persistent loaders. "
                    "This is a risk advisory, not a guaranteed out-of-memory result."
                ),
            }]
    for call, estimated in transient_loaders:
        if estimated * 4 < candidate_memory_limit_bytes:
            continue
        return [{
            "code": "possible_dataloader_ram_cgroup_oom",
            "line": call.lineno,
            "message": (
                f"A nonpersistent image DataLoader could queue up to about "
                f"{estimated // (1024 * 1024)} MiB of prefetched tensor buffers "
                f"within a {candidate_memory_limit_bytes // (1024 * 1024)} MiB RAM "
                "cgroup while its iterator is active, excluding worker processes and "
                "the model. An observed Cassava candidate with this pattern was killed "
                "by its 3 GiB container limit; reduce workers, batch, or prefetch. "
                "This is a risk advisory, not a guaranteed out-of-memory result."
            ),
        }]
    return []


def _possible_loader_factory_ram_oom_warnings(
    tree: ast.AST, bindings: SourceResourceChecker,
    candidate_memory_limit_bytes: int | None,
) -> list[dict]:
    """Catch repeated image-loader factories with persistent prefetch queues."""
    if candidate_memory_limit_bytes is None or candidate_memory_limit_bytes <= 0:
        return []
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    rgb_images = any(name(call.func) == "Image.open" for call in calls)
    crops = [bindings._integer(call.args[0], call) for call in calls
             if call.args and (name(call.func) or "").endswith(("RandomResizedCrop", "CenterCrop"))]
    crop_size = max((side for side in crops if side is not None), default=0)
    if not rgb_images or crop_size < 192:
        return []
    for factory in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        loader = next((call for call in ast.walk(factory)
                       if isinstance(call, ast.Call) and name(call.func) == "DataLoader"
                       and any(keyword.arg is None for keyword in call.keywords)), None)
        if loader is None:
            continue
        dict_values = [statement.value for statement in factory.body
                       if isinstance(statement, ast.Assign)
                       and isinstance(statement.value, ast.Call)
                       and name(statement.value.func) == "dict"
                       and any(isinstance(target, ast.Name)
                               and target.id == "kw" for target in statement.targets)]
        if not dict_values:
            continue
        parameters = {item.arg: item.value for item in dict_values[0].keywords}
        batch = bindings._integer(parameters.get("batch_size"), dict_values[0])
        if batch is None or batch < 32 or "num_workers" not in parameters:
            continue
        persistent = False
        prefetch = 2
        for assignment in ast.walk(factory):
            if not isinstance(assignment, ast.Assign):
                continue
            for target in assignment.targets:
                if not (isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "kw"
                        and isinstance(target.slice, ast.Constant)):
                    continue
                if target.slice.value == "persistent_workers":
                    persistent = isinstance(assignment.value, ast.Constant) and assignment.value.value is True
                elif target.slice.value == "prefetch_factor":
                    prefetch = bindings._integer(assignment.value, assignment) or 2
        if not persistent:
            continue
        invocations = [call for call in calls if name(call.func) == factory.name]
        if len(invocations) < 2:
            continue
        lower_buffer_bytes = len(invocations) * 2 * prefetch * batch * 3 * crop_size**2 * 4
        # Prefetched tensors are only part of the cgroup footprint. A measured
        # three-loader Cassava candidate crossed 3 GiB after five epochs even
        # though this lower bound was about 14% of the limit.
        if lower_buffer_bytes * 25 < candidate_memory_limit_bytes * 3:
            continue
        return [{
            "code": "possible_dataloader_ram_cgroup_oom",
            "line": loader.lineno,
            "message": (
                f"A persistent image DataLoader factory is called {len(invocations)} times "
                f"with batch {batch}, crop {crop_size}, and prefetch {prefetch}; even two "
                f"workers per loader can queue about {lower_buffer_bytes // (1024 * 1024)} "
                f"MiB within a {candidate_memory_limit_bytes // (1024 * 1024)} MiB "
                "RAM cgroup, excluding model and worker-process memory. An observed "
                "Cassava candidate with this pattern was killed by its 3 GiB container limit. "
                "Reduce concurrent loaders, workers, batch, or prefetch. This is a risk advisory."
            ),
        }]
    return []


def _possible_shared_loader_kwargs_ram_oom_warnings(
    tree: ast.AST, bindings: SourceResourceChecker,
    candidate_memory_limit_bytes: int | None,
) -> list[dict]:
    """Warn about shared image-loader worker settings under a tight RAM cap."""
    if candidate_memory_limit_bytes is None or candidate_memory_limit_bytes <= 0:
        return []
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    if not any(name(call.func) == "Image.open" for call in calls):
        return []
    crops = [bindings._integer(call.args[0], call) for call in calls
             if call.args and (name(call.func) or "").endswith(
                 ("RandomResizedCrop", "CenterCrop"))]
    crop_size = max((side for side in crops if side is not None), default=0)
    if not crop_size and crops:
        crop_size = max((statement.value.value for statement in getattr(tree, "body", [])
                         if isinstance(statement, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == "IMG_SIZE"
                                 for target in statement.targets)
                         and isinstance(statement.value, ast.Constant)
                         and type(statement.value.value) is int), default=0)
    if crop_size < 192:
        return []
    def possible_workers(value: ast.AST | None, context: ast.AST,
                         scope: ast.AST) -> int | None:
        """Use a known branch/cap for a warning, never for hard admission."""
        count = bindings._integer(value, context)
        if isinstance(value, ast.Name):
            variable = value.id
            value = bindings._binding(variable, context)
            # The binding resolver may see only the last assignment (often
            # the CPU branch's zero workers). An image-loader advisory needs
            # the possible CUDA branch too; never use it for hard admission.
            branch_counts = [possible_workers(statement.value, statement, scope)
                             for statement in ast.walk(scope)
                             if isinstance(statement, ast.Assign)
                             and any(isinstance(target, ast.Name) and target.id == variable
                                     for target in statement.targets)
                             and isinstance(statement.value, (ast.Call, ast.Constant))]
            known = [number for number in branch_counts if number is not None]
            if known:
                count = max([count or 0, *known])
        if isinstance(value, ast.IfExp):
            branches = [possible_workers(value.body, context, scope),
                        possible_workers(value.orelse, context, scope)]
            known = [number for number in branches if number is not None]
            return max([count or 0, *known]) if known else count
        if isinstance(value, ast.Call) and name(value.func) in {"min", "max"}:
            known = [bindings._integer(arg, context) for arg in value.args]
            known = [number for number in known if number is not None]
            if known:
                # A fixed min() argument caps workers; a fixed max() argument
                # establishes a minimum. Both justify a nonblocking advisory.
                return max(count or 0, min(known) if name(value.func) == "min" else max(known))
        return count

    scopes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    scopes.extend(node for node in ast.walk(tree)
                  if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Compare)
                  and isinstance(node.test.left, ast.Name)
                  and node.test.left.id == "__name__"
                  and len(node.test.ops) == 1
                  and isinstance(node.test.ops[0], ast.Eq)
                  and len(node.test.comparators) == 1
                  and isinstance(node.test.comparators[0], ast.Constant)
                  and node.test.comparators[0].value == "__main__")
    for scope in scopes:
        loader_calls = [call for call in ast.walk(scope)
                        if isinstance(call, ast.Call) and name(call.func) == "DataLoader"]
        shared_names = {item.value.id for call in loader_calls for item in call.keywords
                        if item.arg is None and isinstance(item.value, ast.Name)}
        for shared_name in shared_names:
            loaders = [call for call in loader_calls if any(
                item.arg is None and isinstance(item.value, ast.Name)
                and item.value.id == shared_name for item in call.keywords)]
            if len(loaders) < 2:
                continue
            settings = next((node.value for node in ast.walk(scope)
                             if isinstance(node, ast.Assign)
                             and any(isinstance(target, ast.Name) and target.id == shared_name
                                     for target in node.targets)
                             and isinstance(node.value, ast.Call)
                             and name(node.value.func) == "dict"), None)
            if settings is None:
                continue
            parameters = {item.arg: item.value for item in settings.keywords}
            workers = possible_workers(parameters.get("num_workers"), settings, scope)
            if workers is None or workers < 2:
                continue
            indexed = {}
            for assignment in ast.walk(scope):
                if not isinstance(assignment, ast.Assign):
                    continue
                for target in assignment.targets:
                    if (isinstance(target, ast.Subscript)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == shared_name
                            and isinstance(target.slice, ast.Constant)):
                        indexed[target.slice.value] = assignment.value
            persistent = (isinstance(indexed.get("persistent_workers"), ast.Constant)
                          and indexed["persistent_workers"].value is True)
            if not persistent and len(loaders) < 3:
                continue
            prefetch = bindings._integer(indexed.get("prefetch_factor"), scope) or 2
            batches = [bindings._integer(next(
                (item.value for item in call.keywords if item.arg == "batch_size"),
                parameters.get("batch_size")), call) for call in loaders]
            if any(batch is None or batch < 2 for batch in batches):
                continue
            estimated_buffers = sum(workers * prefetch * batch * 3 * crop_size**2 * 4
                                    for batch in batches)
            # Three nonpersistent loaders can repeatedly create large worker
            # pools across epochs. Their queues need not coexist, so use this
            # estimate only for a nonblocking risk advisory.
            if persistent:
                risky = estimated_buffers * 4 >= candidate_memory_limit_bytes
            else:
                risky = estimated_buffers * 25 >= candidate_memory_limit_bytes * 3
            if not risky:
                continue
            return [{
                "code": "possible_dataloader_ram_cgroup_oom",
                "line": loaders[0].lineno,
                "message": (
                    f"{len(loaders)} image DataLoaders share "
                    f"{'persistent' if persistent else 'nonpersistent'} worker settings. "
                    f"Their aggregate prefetch estimate is about "
                    f"{estimated_buffers // (1024 * 1024)} MiB of "
                    f"{crop_size}-pixel tensor buffers within a "
                    f"{candidate_memory_limit_bytes // (1024 * 1024)} MiB RAM cgroup, "
                    "excluding worker processes and model memory; transient queues "
                    "need not coexist. Reduce workers, prefetch, or batch size. "
                    "This is a risk advisory, not a guaranteed memory bound."
                ),
            }]
    return []


def _possible_silent_checkpoint_shape_skip_warnings(tree):
    """Flag shape-filtered tensor copies that may omit pretrained parameters."""
    warnings = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        compares_shapes = any(
            isinstance(test, ast.Compare)
            and any(isinstance(op, ast.Eq) for op in test.ops)
            and sum(isinstance(part, ast.Attribute) and part.attr == "shape"
                    for part in [test.left, *test.comparators]) >= 2
            for test in ast.walk(node.test)
        )
        copies_tensor = any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr == "copy_"
            for statement in node.body for call in ast.walk(statement)
        )
        if compares_shapes and copies_tensor:
            warnings.append({"code": "possible_silent_checkpoint_shape_skip", "line": node.lineno,
                             "message": "Shape-filtered checkpoint copies can skip pretrained tensors; verify missing keys and adapt incompatible embeddings."})
    return warnings


def _possible_protected_home_path_warnings(tree):
    """Flag literal root-home paths that a non-root candidate may not stat."""
    warnings = []
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and name(call.func) == "Path"
                and call.args and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, str)):
            continue
        path = call.args[0].value
        if path == "/root" or path.startswith("/root/"):
            warnings.append({
                "code": "possible_protected_home_path",
                "line": call.lineno,
                "message": (
                    "A literal /root path may raise PermissionError even during exists() "
                    "when the candidate runs as a non-root user; use the configured "
                    "model cache or handle PermissionError before training."
                ),
            })
    return warnings


def _possible_weighted_ce_bfloat16_warnings(tree):
    """Flag an observed weighted-loss dtype mismatch under bfloat16 autocast."""
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    weighted_ce = any(
        (name(call.func) or "").endswith("CrossEntropyLoss")
        and any(keyword.arg == "weight" and not (
            isinstance(keyword.value, ast.Constant) and keyword.value.value is None
        ) for keyword in call.keywords)
        for call in calls
    )
    float32_weight = any(
        name(call.func) in {"torch.as_tensor", "torch.tensor"}
        and any(keyword.arg == "dtype" and name(keyword.value) == "torch.float32"
                for keyword in call.keywords)
        for call in calls
    )
    bfloat16 = any(name(node) == "torch.bfloat16" for node in ast.walk(tree))
    if not (weighted_ce and float32_weight and bfloat16):
        return []
    for scope in (node for node in ast.walk(tree) if isinstance(node, ast.With)):
        if not any(isinstance(item.context_expr, ast.Call)
                   and (name(item.context_expr.func) or "").endswith("autocast")
                   for item in scope.items):
            continue
        for call in (node for node in ast.walk(scope) if isinstance(node, ast.Call)):
            if name(call.func) != "criterion" or not call.args:
                continue
            if (isinstance(call.args[0], ast.Call)
                    and isinstance(call.args[0].func, ast.Attribute)
                    and call.args[0].func.attr == "float"):
                continue
            return [{
                "code": "possible_weighted_ce_bfloat16_mismatch",
                "line": call.lineno,
                "message": (
                    "An observed candidate passed bfloat16 logits to a CrossEntropyLoss "
                    "with float32 class weights inside autocast and raised a dtype mismatch. "
                    "Compute this loss in float32 or align logits and weights."
                ),
            }]
    return []


def _possible_batched_crop_advanced_index_warnings(tree: ast.AST) -> list[dict]:
    """Warn about observed crop-index patterns that change NCHW layout."""
    warnings = []
    arange_batch_names = {
        target.id
        for assignment in ast.walk(tree)
        if isinstance(assignment, ast.Assign)
        for target in assignment.targets
        if isinstance(target, ast.Name)
        and isinstance(assignment.value, ast.Subscript)
        and isinstance(assignment.value.value, ast.Call)
        and name(assignment.value.value.func) == "torch.arange"
    }

    def expanded_spatial_index(index: ast.AST) -> bool:
        return (isinstance(index, ast.Subscript)
                and isinstance(index.slice, ast.Tuple)
                and any(isinstance(part, ast.Constant) and part.value is None
                        for part in index.slice.elts))

    for subscript in (node for node in ast.walk(tree) if isinstance(node, ast.Subscript)):
        indices = subscript.slice
        if (isinstance(indices, ast.Tuple) and len(indices.elts) == 4
                and isinstance(indices.elts[0], ast.Name)
                and indices.elts[0].id in arange_batch_names
                and isinstance(indices.elts[1], ast.Slice)
                and indices.elts[1].lower is None
                and indices.elts[1].upper is None
                and indices.elts[1].step is None
                and all(expanded_spatial_index(index) for index in indices.elts[2:])):
            warnings.append({
                "code": "possible_nonadjacent_advanced_index_layout",
                "line": subscript.lineno,
                "message": (
                    "A batch index separated from spatial advanced indices by the "
                    "channel slice can move channels to the last axis. An observed "
                    "Cassava crop produced (batch, height, width, channels), then "
                    "failed NCHW normalization. Verify the gathered shape and "
                    "permute back to (batch, channels, height, width) if needed."
                ),
            })
        if not (isinstance(indices, ast.Tuple) and len(indices.elts) == 4
                and all(isinstance(index, ast.Slice)
                        and index.lower is None and index.upper is None
                        and index.step is None for index in indices.elts[:2])):
            continue
        spatial = indices.elts[2:]
        if not all(isinstance(index, ast.Call)
                   and isinstance(index.func, ast.Attribute)
                   and index.func.attr in {"view", "reshape"}
                   and index.args and isinstance(index.args[0], ast.Name)
                   for index in spatial):
            continue
        if spatial[0].args[0].id != spatial[1].args[0].id:
            continue
        warnings.append({
            "code": "possible_batched_crop_advanced_index",
            "line": subscript.lineno,
            "message": (
                "Two spatial index arrays shaped with the batch size in "
                "x[:, :, rows, cols] can add another batch axis. Select each "
                "sample with an explicit batch index and verify that the "
                "result has shape (batch, channels, height, width)."
            ),
        })
    return warnings


def _possible_cpu_adapter_preprocess_gap_warnings(tree: ast.AST) -> list[dict]:
    """Find an observed CPU adapter that bypasses the real batch transform."""
    if not isinstance(tree, ast.Module):
        return []
    adapter = next((node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "CandidateAdapter"), None)
    if adapter is None:
        return []
    adapter_steps = [node for node in adapter.body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and node.name in {"build_train_batch", "training_step"}]
    train_step = next((node for node in adapter_steps if node.name == "training_step"), None)
    if train_step is None:
        return []
    real_train = [node for node in tree.body
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.name in {"main", "train", "run_training"}]
    transforms = {node.name for node in tree.body
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and "batch" in node.name and node.name.startswith("prepare_")}
    if not transforms:
        return []
    real_calls = {name(call.func) for function in real_train
                  for call in ast.walk(function) if isinstance(call, ast.Call)}
    adapter_calls = {name(call.func) for method in adapter_steps
                     for call in ast.walk(method) if isinstance(call, ast.Call)}
    omitted = sorted((real_calls & transforms) - adapter_calls)
    if not omitted:
        return []
    return [{
        "code": "possible_cpu_adapter_skips_training_preprocess",
        "line": train_step.lineno,
        "message": (
            "The real training loop calls " + ", ".join(omitted) +
            " before its model step, but CandidateAdapter's CPU train path does "
            "not call that transform. A two-epoch CPU smoke may therefore miss "
            "runtime augmentation or normalization bugs. Reuse the same "
            "batch preparation path in the adapter."
        ),
    }]


def _possible_short_probe_epoch_budget_warnings(tree: ast.AST) -> list[dict]:
    """Flag epoch planning from a very short startup-contaminated timing probe."""
    assignments = [node for node in ast.walk(tree)
                   if isinstance(node, (ast.Assign, ast.AnnAssign))]

    def targets(node):
        if isinstance(node, ast.AnnAssign):
            return [node.target]
        return node.targets

    def assigned(name_to_find):
        return [node for node in assignments
                if any(isinstance(target, ast.Name) and target.id == name_to_find
                       for target in targets(node))]

    short_probe = any(
        isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, int)
        and 0 < node.value.value <= 8
        for node in assigned("probe_steps")
    )
    step_estimate = any(
        isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Div)
        and any(isinstance(part, ast.Name) and part.id == "probe_done"
                for part in ast.walk(node.value.right))
        for node in assigned("per_step")
    )
    epoch_estimate = any(
        {"per_step", "steps_per_epoch"}.issubset(
            {part.id for part in ast.walk(node.value) if isinstance(part, ast.Name)}
        ) for node in assigned("epoch_est")
    )
    if not (short_probe and step_estimate and epoch_estimate):
        return []
    for node in assigned("n_epochs"):
        names = {part.id for part in ast.walk(node.value) if isinstance(part, ast.Name)}
        if {"remaining", "epoch_est"}.issubset(names):
            return [{
                "code": "possible_short_probe_epoch_budget",
                "line": node.lineno,
                "message": (
                    "Planning all epochs from eight or fewer startup training steps can "
                    "overestimate steady-state epoch time and collapse training to one "
                    "epoch. Measure warmed-up steps or revise the plan after an epoch."
                ),
            }]
    return []


def _possible_post_training_timeout_warnings(
    tree: ast.AST, execution_timeout_seconds: int | None,
) -> list[dict]:
    """Warn when a late training cutoff precedes repeated inference and submission."""
    train_end = literal_assignment(tree, "TRAIN_END")
    if (type(train_end) not in {int, float} or train_end <= 0
            or type(execution_timeout_seconds) not in {int, float}
            or execution_timeout_seconds <= 0
            or train_end * 20 < execution_timeout_seconds * 17):
        return []
    scopes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    scopes.extend(node for node in ast.walk(tree)
                  if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Compare)
                  and isinstance(node.test.left, ast.Name)
                  and node.test.left.id == "__name__"
                  and len(node.test.ops) == 1
                  and isinstance(node.test.ops[0], ast.Eq)
                  and len(node.test.comparators) == 1
                  and isinstance(node.test.comparators[0], ast.Constant)
                  and node.test.comparators[0].value == "__main__")
    for scope in scopes:
        calls = [node for node in ast.walk(scope) if isinstance(node, ast.Call)]
        for loop in (node for node in ast.walk(scope) if isinstance(node, ast.While)):
            if (not any(isinstance(node, ast.Name) and node.id == "TRAIN_END"
                        for node in ast.walk(loop.test))
                    or not any(isinstance(node, ast.Call) and name(node.func) == "time.time"
                               for node in ast.walk(loop.test))):
                continue
            after = [call for call in calls if call.lineno > loop.end_lineno]
            predictions = [call for call in after if name(call.func) == "predict_probs"]
            submissions = [call for call in after if name(call.func) == "write_submission"]
            if (len(predictions) < 3 or not submissions
                    or not any(submit.lineno > max(call.lineno for call in predictions)
                               for submit in submissions)):
                continue
            reserve = execution_timeout_seconds - train_end
            return [{
                "code": "possible_post_training_timeout",
                "line": loop.lineno,
                "message": (
                    f"Training may run until {train_end:g} seconds of a "
                    f"{execution_timeout_seconds:g}-second candidate limit, leaving at most "
                    f"{reserve:g} seconds for repeated prediction, final validation, and "
                    "submission. An observed Cassava candidate timed out before its final "
                    "score and submission; reserve more whole-script time. This is a risk "
                    "advisory, not a static runtime guarantee."
                ),
            }]
    return []


def _possible_cpu_fixture_in_main_warnings(tree: ast.AST) -> list[dict]:
    """Flag an unconditional CPU-only fixture call in the GPU candidate entrypoint."""
    warnings = []
    for scope in getattr(tree, "body", ()):
        if (not isinstance(scope, ast.If) or not isinstance(scope.test, ast.Compare)
                or not isinstance(scope.test.left, ast.Name)
                or scope.test.left.id != "__name__"
                or len(scope.test.ops) != 1 or not isinstance(scope.test.ops[0], ast.Eq)
                or len(scope.test.comparators) != 1
                or not isinstance(scope.test.comparators[0], ast.Constant)
                or scope.test.comparators[0].value != "__main__"):
            continue
        for statement in scope.body:
            call = statement.value if isinstance(statement, ast.Expr) else None
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "run_cpu_fixture"):
                warnings.append({
                    "code": "possible_cpu_fixture_in_gpu_main",
                    "line": statement.lineno,
                    "message": (
                        "The candidate's main entrypoint runs its CPU-only fixture before "
                        "training. The GPU candidate may hide that fixture, causing an "
                        "early FileNotFoundError; run it only in the preflight service."
                    ),
                })
    return warnings


def _possible_repeated_full_training_timeout_warnings(
    tree: ast.AST, execution_timeout_seconds: int | None,
) -> list[dict]:
    """Warn when a short candidate budget covers holdout training and a full refit."""
    if (type(execution_timeout_seconds) is not int
            or execution_timeout_seconds > 900):
        return []
    image_size = literal_assignment(tree, "IMG_SIZE")
    if type(image_size) is not int:
        image_size = literal_assignment(tree, "IMAGE_SIZE")
    full_resolution_image_training = (
        type(image_size) is int and image_size >= 224
        and has_call(tree, "Image.open") and has_call(tree, "DataLoader")
    )

    def bounded_epochs(expression: ast.AST) -> int | None:
        if isinstance(expression, ast.Constant) and type(expression.value) is int:
            return expression.value
        if isinstance(expression, ast.Name):
            matches = assigned(tree, expression.id)
            if len(matches) == 1:
                value_node = value(matches[0])
                if (isinstance(value_node, ast.Constant)
                        and type(value_node.value) is int):
                    return value_node.value
        return None

    for scope in ast.walk(tree):
        if not isinstance(scope, ast.FunctionDef):
            continue
        loops = [node for node in scope.body if isinstance(node, ast.For)
                 and isinstance(node.iter, ast.Call)
                 and name(node.iter.func) == "range" and len(node.iter.args) == 1]
        for first, second in zip(loops, loops[1:]):
            first_epochs = bounded_epochs(first.iter.args[0])
            second_epochs = bounded_epochs(second.iter.args[0])
            same_expression = (ast.dump(first.iter.args[0])
                               == ast.dump(second.iter.args[0]))
            if first_epochs is not None and second_epochs is not None:
                total_epochs = first_epochs + second_epochs
                if total_epochs < 6 and not (
                    total_epochs >= 4 and first_epochs >= 2
                    and second_epochs >= 2 and full_resolution_image_training
                ):
                    continue
            elif not same_expression:
                continue
            if (not any(isinstance(node, ast.Name) and node.id == "train_loader"
                               for node in ast.walk(first))
                    or not any(isinstance(node, ast.Name) and node.id == "full_loader"
                               for node in ast.walk(second))
                    or not any(isinstance(node, ast.Call)
                               and isinstance(node.func, ast.Attribute)
                               and node.func.attr == "to_csv"
                               and node.lineno > second.end_lineno
                               for node in ast.walk(scope))):
                continue
            epoch_description = (f"({first_epochs}+{second_epochs} epochs)"
                                 if first_epochs is not None and second_epochs is not None
                                 else "with a repeated epoch count")
            return [{
                "code": "possible_repeated_full_training_timeout",
                "line": second.lineno,
                "message": (
                    f"A holdout training phase is followed by a full-data refit "
                    f"{epoch_description}, then submission inference, inside "
                    f"a {execution_timeout_seconds}-second candidate limit. A matching "
                    "Cassava candidate timed out after reporting holdout accuracy; "
                    "budget the entire script or reduce the second phase."
                ),
            }]
    return []


def _possible_full_image_epoch_timeout_warnings(
    tree: ast.AST, execution_timeout_seconds: int | None,
) -> list[dict]:
    """Advise on many full image epochs within a short script limit."""
    if (type(execution_timeout_seconds) is not int
            or execution_timeout_seconds > 900):
        return []
    image_size = literal_assignment(tree, "IMG_SIZE")

    def possible_epoch_count(variable: str) -> int | None:
        assignments = assigned(tree, variable)
        if len(assignments) != 1:
            return None
        expression = value(assignments[0])
        if isinstance(expression, ast.Constant) and type(expression.value) is int:
            return expression.value
        if isinstance(expression, ast.IfExp):
            branches = (expression.body, expression.orelse)
            if all(isinstance(branch, ast.Constant) and type(branch.value) is int
                   for branch in branches):
                return max(branch.value for branch in branches)
        return None

    epoch_variable = next((variable for variable in ("epochs", "MAX_EPOCHS", "EPOCHS")
                           if possible_epoch_count(variable) is not None), None)
    epochs = possible_epoch_count(epoch_variable) if epoch_variable else None
    if (type(image_size) is not int or image_size < 224
            or type(epochs) is not int
            or epochs < (3 if image_size >= 448 else 5 if image_size >= 320 else 8)
            or not has_call(tree, "Image.open")
            or not has_call(tree, "DataLoader")):
        return []
    for scope in ast.walk(tree):
        if not isinstance(scope, (ast.FunctionDef, ast.If)):
            continue
        for loop in scope.body:
            if (not isinstance(loop, ast.For)
                    or not isinstance(loop.iter, ast.Call)
                    or name(loop.iter.func) != "range"
                    or len(loop.iter.args) != 1
                    or not isinstance(loop.iter.args[0], ast.Name)
                    or loop.iter.args[0].id != epoch_variable
                    or not any((isinstance(node, ast.Name) and node.id == "train_loader")
                               or (isinstance(node, ast.Constant) and node.value == "train_loader")
                               for node in ast.walk(loop))
                    or not any((isinstance(node, ast.Name)
                                and node.id in {"validation_loader", "valid_loader"})
                               or (isinstance(node, ast.Constant)
                                   and node.value in {"validation_loader", "valid_loader"})
                               for node in ast.walk(loop))
                    or not any(isinstance(node, ast.Call)
                               and isinstance(node.func, ast.Attribute)
                               and node.func.attr == "to_csv"
                               and node.lineno > loop.end_lineno
                               for node in ast.walk(scope))):
                continue
            return [{
                "code": "possible_full_image_epoch_timeout",
                "line": loop.lineno,
                "message": (
                    f"This script may schedule up to {epochs} full training and validation epochs "
                    f"at {image_size}-pixel image resolution before writing a submission "
                    f"within a {execution_timeout_seconds}-second candidate limit. "
                    "Matching candidates timed out after three epochs; early stopping "
                    "does not guarantee an earlier exit. Shorten the training plan or "
                    "reserve more whole-script time. This is a runtime "
                    "risk advisory, not a static proof of timeout."
                ),
            }]
    return []


def _possible_per_epoch_tta_timeout_warnings(
    tree: ast.AST, execution_timeout_seconds: int | None,
) -> list[dict]:
    """Warn about repeated full validation with two forwards per image."""
    if (type(execution_timeout_seconds) is not int
            or execution_timeout_seconds > 900
            or not has_call(tree, "DataLoader")):
        return []
    epochs = literal_assignment(tree, "EPOCHS")
    if type(epochs) is not int or epochs < 3:
        return []
    tta_functions = {
        scope.name for scope in ast.walk(tree)
        if isinstance(scope, ast.FunctionDef)
        and "tta" in scope.name.lower()
        and sum(isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "model"
                for node in ast.walk(scope)) >= 2
    }

    def trains_on_full_loader(loop: ast.For) -> bool:
        return any(
            (isinstance(node, ast.For) and isinstance(node.iter, ast.Name)
             and node.iter.id == "train_loader")
            or (isinstance(node, ast.Call)
                and any(isinstance(arg, ast.Name) and arg.id == "train_loader"
                        for arg in node.args))
            for node in ast.walk(loop)
        )

    def repeats_validation_forward(loop: ast.For) -> bool:
        function_tta = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in tta_functions
            and any(isinstance(arg, ast.Name) and arg.id == "valid_loader"
                    for arg in node.args)
            for node in ast.walk(loop)
        )
        image_size = literal_assignment(tree, "IMG_SIZE")
        inline_tta = (
            type(image_size) is int and image_size >= 224
            and has_call(tree, "Image.open")
            and any(
                isinstance(node, ast.For)
                and isinstance(node.iter, ast.Name)
                and node.iter.id in {"valid_loader", "validation_loader"}
                and sum(isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == "model"
                        for call in ast.walk(node)) >= 2
                for node in ast.walk(loop)
            )
        )
        return function_tta or inline_tta

    for scope in ast.walk(tree):
        if not isinstance(scope, ast.FunctionDef):
            continue
        for loop in scope.body:
            if (not isinstance(loop, ast.For)
                    or not isinstance(loop.iter, ast.Call)
                    or name(loop.iter.func) != "range"
                    or len(loop.iter.args) != 1
                    or not isinstance(loop.iter.args[0], ast.Name)
                    or loop.iter.args[0].id != "EPOCHS"
                    or not trains_on_full_loader(loop)
                    or not repeats_validation_forward(loop)
                    or not any(isinstance(node, ast.Call)
                               and isinstance(node.func, ast.Attribute)
                               and node.func.attr == "to_csv"
                               and node.lineno > loop.end_lineno
                               for node in ast.walk(scope))):
                continue
            return [{
                "code": "possible_per_epoch_tta_timeout",
                "line": loop.lineno,
                "message": (
                    f"This script plans {epochs} full training epochs and repeated "
                    "validation with at least two model forward passes per image "
                    f"before submission under a {execution_timeout_seconds}-second "
                    "candidate limit. An observed Cassava candidate timed out after "
                    "two epochs. Shorten or sample per-epoch validation, or budget "
                    "the entire script. This is a runtime risk advisory."
                ),
            }]
    return []


def _possible_scheduler_prestep_warmup_warnings(tree: ast.AST) -> list[dict]:
    """Flag LambdaLR warmup steps consumed before the matching optimizer steps."""
    warnings = []

    def calls(statement: ast.stmt) -> list[ast.Call]:
        found = []
        pending = [statement]
        while pending:
            current = pending.pop()
            if current is not statement and isinstance(
                current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                continue
            if isinstance(current, ast.Call):
                found.append(current)
            pending.extend(ast.iter_child_nodes(current))
        return found

    scopes = [tree] if isinstance(tree, ast.Module) else []
    scopes.extend(node for node in ast.walk(tree)
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.If)))
    for scope in scopes:
        body = scope.body
        for index, statement in enumerate(body):
            if isinstance(statement, ast.Assign):
                targets = statement.targets
                value = statement.value
            elif isinstance(statement, ast.AnnAssign):
                targets = [statement.target]
                value = statement.value
            else:
                continue
            if not (isinstance(value, ast.Call)
                    and name(value.func) in {"LambdaLR", "lr_scheduler.LambdaLR",
                                                  "torch.optim.lr_scheduler.LambdaLR"}
                    and value.args and name(value.args[0])):
                continue
            scheduler_names = {target.id for target in targets if isinstance(target, ast.Name)}
            if len(scheduler_names) != 1:
                continue
            scheduler_name = next(iter(scheduler_names))
            optimizer_name = name(value.args[0])
            first_optimizer = None
            for later in body[index + 1:]:
                for call in calls(later):
                    if name(call.func) == f"{optimizer_name}.step":
                        position = (call.lineno, call.col_offset)
                        if first_optimizer is None or position < first_optimizer:
                            first_optimizer = position
            for later in body[index + 1:]:
                if not isinstance(later, (ast.For, ast.AsyncFor)):
                    continue
                warmup_range = later.iter
                if (not isinstance(warmup_range, ast.Call) or name(warmup_range.func) != "range"
                        or not any(isinstance(part, ast.Name) and "warmup" in part.id.lower()
                                   for argument in warmup_range.args for part in ast.walk(argument))):
                    continue
                for call in calls(later):
                    if name(call.func) != f"{scheduler_name}.step":
                        continue
                    position = (call.lineno, call.col_offset)
                    if first_optimizer is None or position < first_optimizer:
                        warnings.append({
                            "code": "possible_scheduler_prestep_warmup",
                            "line": call.lineno,
                            "message": (
                                "LambdaLR warmup steps run before an optimizer step after scheduler "
                                "construction, consuming the warmup before the main training loop. "
                                "Call optimizer.step() before scheduler.step() on each training step, "
                                "or restore a matching optimizer and scheduler checkpoint."
                            ),
                        })
                    break
    return warnings


def _possible_uncounted_probe_training_warnings(tree: ast.AST) -> list[dict]:
    """Flag a training throughput probe whose weight updates are omitted from the step count."""
    warnings = []

    def calls(statement: ast.stmt) -> list[ast.Call]:
        found = []
        pending = [statement]
        while pending:
            current = pending.pop()
            if current is not statement and isinstance(
                    current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(current, ast.Call):
                found.append(current)
            pending.extend(ast.iter_child_nodes(current))
        return found

    scopes = [tree] if isinstance(tree, ast.Module) else []
    scopes.extend(node for node in ast.walk(tree)
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.If)))
    for scope in scopes:
        body = scope.body
        for index, statement in enumerate(body):
            if not isinstance(statement, (ast.For, ast.AsyncFor)):
                continue
            iterator = statement.iter
            if (not isinstance(iterator, ast.Call) or name(iterator.func) != "range"
                    or not any(isinstance(part, ast.Name) and "probe" in part.id.lower()
                               for argument in iterator.args for part in ast.walk(argument))):
                continue
            probe_steps = [call for call in calls(statement)
                           if (method := name(call.func)) and method.endswith(".step")]
            if len({name(call.func) for call in probe_steps}) != 1:
                continue
            optimizer_method = name(probe_steps[0].func)
            optimizer_name = optimizer_method.removesuffix(".step")
            if not optimizer_name or optimizer_name in {"scheduler", "lr_scheduler"}:
                continue
            after = body[index + 1:]
            reset_index = next((offset for offset, later in enumerate(after)
                                if isinstance(later, ast.Assign)
                                and any(isinstance(target, ast.Name) and target.id == "step"
                                        for target in later.targets)
                                and isinstance(later.value, ast.Constant)
                                and later.value.value == 0), None)
            if reset_index is None:
                continue
            intervening = after[:reset_index + 1]
            methods = {name(call.func) for later in intervening for call in calls(later)}
            if ({"model.load_state_dict", f"{optimizer_name}.load_state_dict"}
                    <= methods):
                continue
            main_loop = any(
                isinstance(later, (ast.For, ast.AsyncFor, ast.While))
                and any(isinstance(part, ast.Name) and part.id == "step"
                        for part in ast.walk(later.iter if isinstance(later, (ast.For, ast.AsyncFor))
                                             else later.test))
                and any(name(call.func) == optimizer_method for call in calls(later))
                for later in after[reset_index + 1:]
            )
            if main_loop:
                warnings.append({
                    "code": "possible_uncounted_probe_training",
                    "line": probe_steps[0].lineno,
                    "message": (
                        "A throughput probe calls optimizer.step(), then resets the main training "
                        "step count to zero without restoring the model and optimizer state. "
                        "Count probe updates in the training budget, or restore both states before "
                        "the main loop."
                    ),
                })
    return warnings


def _possible_single_test_prediction_broadcast_warnings(tree: ast.AST) -> list[dict]:
    """Flag one test-image prediction copied to every submission row."""
    warnings = []
    scopes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    scopes += [node for node in getattr(tree, "body", [])
               if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
               and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
               and any(isinstance(part, ast.Constant) and part.value == "__main__"
                       for part in node.test.comparators)]
    for scope in scopes:
        first_test_id = any(
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant) and node.slice.value == 0
            and isinstance(node.value, ast.Attribute) and node.value.attr == "iloc"
            and isinstance(node.value.value, ast.Subscript)
            and isinstance(node.value.value.slice, ast.Constant)
            and node.value.value.slice.value in {"image_id", "id"}
            for node in ast.walk(scope)
        )
        if not first_test_id:
            continue
        scalar_predictions = {
            target.id for assignment in ast.walk(scope)
            if isinstance(assignment, ast.Assign)
            and isinstance(assignment.value, ast.Call)
            and "predict" in (name(assignment.value.func) or "").lower()
            for target in assignment.targets if isinstance(target, ast.Name)
        }
        for assignment in (node for node in ast.walk(scope) if isinstance(node, ast.Assign)):
            if not (isinstance(assignment.value, ast.Name)
                    and assignment.value.id in scalar_predictions):
                continue
            if any(isinstance(target, ast.Subscript)
                   and isinstance(target.slice, ast.Constant)
                   and target.slice.value == "label"
                   for target in assignment.targets):
                warnings.append({
                    "code": "possible_single_test_prediction_broadcast",
                    "line": assignment.lineno,
                    "message": (
                        "A prediction made from only the first test image is assigned "
                        "to every submission label row. Predict each test image "
                        "individually and preserve the sample-submission order."
                    ),
                })
    return warnings


def _possible_post_inference_fallback_overwrite_warnings(tree: ast.AST) -> list[dict]:
    """Flag an unconditional empty-map submission write after a prediction write."""
    def is_empty_mapping(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Dict):
            return not expr.keys
        if isinstance(expr, ast.Call):
            return isinstance(expr.func, ast.Name) and expr.func.id == "dict" and not expr.args and not expr.keywords
        if isinstance(expr, ast.IfExp) and isinstance(expr.test, ast.Constant):
            if expr.test.value is True:
                return is_empty_mapping(expr.body)
            if expr.test.value is False:
                return is_empty_mapping(expr.orelse)
        return False

    def submission_call(expr: ast.AST) -> ast.Call | None:
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                and expr.func.id == "write_submission" and len(expr.args) == 1):
            return expr
        return None

    scopes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    scopes += [node for node in getattr(tree, "body", [])
               if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
               and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
               and any(isinstance(part, ast.Constant) and part.value == "__main__"
                       for part in node.test.comparators)]
    warnings = []
    for scope in scopes:
        prior_prediction_write = False
        for statement in scope.body:
            direct_value = (statement.value if isinstance(statement, (ast.Expr, ast.Assign, ast.AnnAssign))
                            else None)
            direct_call = submission_call(direct_value) if direct_value is not None else None
            if (prior_prediction_write and direct_call is not None
                    and is_empty_mapping(direct_call.args[0])):
                warnings.append({
                    "code": "possible_post_inference_fallback_overwrite",
                    "line": statement.lineno,
                    "message": (
                        "An unconditional fallback write_submission with an empty label map "
                        "runs after a prediction-based submission write. It can overwrite "
                        "model predictions with majority labels; keep the fallback only before "
                        "inference or in an actual failure branch."
                    ),
                })
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if any(submission_call(call) is not None and not is_empty_mapping(call.args[0])
                   for call in ast.walk(statement) if isinstance(call, ast.Call)):
                prior_prediction_write = True
    return warnings


def _possible_undefined_builder_call_warnings(tree: ast.AST) -> list[dict]:
    """Warn on bare build helpers missing from a candidate's executed entrypoint."""
    body = getattr(tree, "body", [])
    if any(isinstance(node, ast.ImportFrom)
           and any(alias.name == "*" for alias in node.names) for node in body):
        return []
    defined = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            defined.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            defined.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                defined.update(target_names(target))
        elif isinstance(node, ast.AnnAssign):
            defined.update(target_names(node.target))

    scopes = [node for node in body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
              and node.name == "main"]
    scopes += [node for node in body
               if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
               and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
               and any(isinstance(part, ast.Constant) and part.value == "__main__"
                       for part in node.test.comparators)]
    warnings = []
    seen = set()
    for scope in scopes:
        local_names = set()
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    local_names.update(target_names(target))
            elif isinstance(node, (ast.AnnAssign, ast.For, ast.AsyncFor)):
                local_names.update(target_names(node.target))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not scope:
                local_names.add(node.name)
            elif isinstance(node, ast.Import):
                local_names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                local_names.update(alias.asname or alias.name for alias in node.names)

        class EntryCalls(ast.NodeVisitor):
            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                return

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                return

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                return

            def visit_Call(self, node: ast.Call) -> None:
                if isinstance(node.func, ast.Name):
                    called = node.func.id
                    if (called.startswith(("build_", "make_"))
                            and called not in defined and called not in local_names
                            and (node.lineno, called) not in seen):
                        seen.add((node.lineno, called))
                        warnings.append({
                            "code": "possible_undefined_builder_call",
                            "line": node.lineno,
                            "name": called,
                            "message": (
                                f"The entrypoint calls {called}(), but this source has no "
                                "matching definition, import, or assignment. This can raise "
                                "NameError before training; verify the helper exists."
                            ),
                        })
                self.generic_visit(node)

        collector = EntryCalls()
        for statement in scope.body:
            collector.visit(statement)
    return warnings


def check_source(
    source: str,
    filename: str = "<candidate>",
    *,
    shared_memory_bytes: int | None = None,
    candidate_memory_limit_bytes: int | None = None,
    execution_timeout_seconds: int | None = 3600,
    working_directory: str | os.PathLike[str] | None = None,
    available_modules: set[str] | None = None,
) -> dict:
    """Bounded admission check for arbitrary agent-generated Python scripts.

    The corpus-specific model and dataset rules below require a declared task
    contract and must not be applied to unrelated ML-Master/MLEvolve scripts.
    """
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return {
            "status": "rejected",
            "admitted": False,
            "assurance": "syntax_only",
            "issues": ["syntax_error"],
            "diagnostics": [
                {"code": "syntax_error", "message": str(exc), "line": exc.lineno}
            ],
        }
    if shared_memory_bytes is None:
        try:
            stats = os.statvfs("/dev/shm")
            shared_memory_bytes = stats.f_bavail * stats.f_frsize
        except OSError:
            shared_memory_bytes = None
    resource_checker = SourceResourceChecker(tree, shared_memory_bytes)
    diagnostics = (
        resource_checker.diagnostics()
        + SourceDenseCacheMemoryChecker(tree, candidate_memory_limit_bytes).diagnostics()
        + SourceGpuOOMChecker(tree, resource_checker).diagnostics()
        + SourceRuntimeBudgetChecker(
            tree, resource_checker, execution_timeout_seconds
        ).diagnostics()
        + SourceShapeChecker(tree, resource_checker).diagnostics()
        + SourcePredictionTargetChecker(tree, resource_checker).diagnostics()
        + SourceImportChecker(tree, available_modules).diagnostics()
        + SourceLibraryApiChecker(tree).diagnostics()
        + (SourceCachedMetadataChecker(tree, working_directory).diagnostics()
           if working_directory is not None else [])
    )
    warnings = (_possible_loader_unpack_warnings(tree)
                + _possible_unbound_config_warnings(tree)
                + _possible_missing_submission_writer_warnings(tree)
                + _possible_module_name_typo_warnings(tree)
                + _possible_call_arity_warnings(tree)
                + _possible_cross_fold_index_warnings(tree)
                + _possible_filename_float_warnings(tree)
                + _possible_bfloat_numpy_warnings(tree)
                + _possible_shallow_checkpoint_warnings(tree)
                + _possible_petfinder_target_scale_warnings(tree)
                + _possible_timm_convnext_img_size_warnings(tree)
                + _possible_groupnorm_warnings(tree)
                + _possible_convnext_base_gpu_oom_warnings(tree, resource_checker)
                + _possible_persistent_loader_ram_oom_warnings(
                    tree, resource_checker, candidate_memory_limit_bytes
                )
                + _possible_loader_factory_ram_oom_warnings(
                    tree, resource_checker, candidate_memory_limit_bytes
                )
                + _possible_shared_loader_kwargs_ram_oom_warnings(
                    tree, resource_checker, candidate_memory_limit_bytes
                )
                + _possible_capped_image_cache_ram_warnings(
                    tree, resource_checker, candidate_memory_limit_bytes
                )
                + _possible_numpy_row_width_warnings(tree)
                + _possible_image_cache_warnings(
                    tree, resource_checker, candidate_memory_limit_bytes
                )
                + _possible_silent_checkpoint_shape_skip_warnings(tree)
                + _possible_protected_home_path_warnings(tree)
                + _possible_weighted_ce_bfloat16_warnings(tree)
                + _possible_batched_crop_advanced_index_warnings(tree)
                + _possible_cpu_adapter_preprocess_gap_warnings(tree)
                + _possible_short_probe_epoch_budget_warnings(tree)
                + _possible_post_training_timeout_warnings(tree, execution_timeout_seconds)
                + _possible_cpu_fixture_in_main_warnings(tree)
                + _possible_repeated_full_training_timeout_warnings(
                    tree, execution_timeout_seconds)
                + _possible_full_image_epoch_timeout_warnings(
                    tree, execution_timeout_seconds)
                + _possible_per_epoch_tta_timeout_warnings(
                    tree, execution_timeout_seconds)
                + _possible_scheduler_prestep_warmup_warnings(tree)
                + _possible_uncounted_probe_training_warnings(tree)
                + _possible_single_test_prediction_broadcast_warnings(tree)
                + _possible_post_inference_fallback_overwrite_warnings(tree)
                + _possible_undefined_builder_call_warnings(tree)
                + _dynamic_dense_cache_warnings(tree, candidate_memory_limit_bytes))
    if diagnostics:
        result = {
            "status": "rejected",
            "admitted": False,
            "assurance": (
                "bounded_resource_risk"
                if all(
                    item["code"] in {
                        "dataloader_shm_risk", "dense_cache_memory_risk",
                        "gpu_oom_known_configuration", "gpu_runtime_budget_known_configuration",
                    }
                    for item in diagnostics
                )
                else "bounded_static_risk"
            ),
            "issues": [item["code"] for item in diagnostics],
            "diagnostics": diagnostics,
        }
    else:
        result = {
            "status": "syntax_valid",
            "admitted": True,
            "assurance": "syntax_only",
            "issues": [],
            "diagnostics": [],
        }
    if warnings:
        result["warnings"] = warnings
    return result


class NodeValidator:
    """Validate one declared source node without executing it."""

    def __init__(self, path, cache):
        self.path = path
        self.cache = cache
        self.issues = set()

    def _check_names(self, tree):
        """Find unresolved source names before inspecting corpus-specific rules."""
        functions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        globals_ = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }
        globals_.update(
            name
            for node in tree.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            for name in target_names(target)
        )
        for node in tree.body:
            if isinstance(node, ast.Import):
                globals_.update(
                    alias.asname or alias.name.split(".")[0] for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                globals_.update(alias.asname or alias.name for alias in node.names)
        for function in functions:
            if local_unknowns(function, globals_):
                self.issues.add("undefined_variable")
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and name(node.func.value) == "F"
            ):
                if node.func.attr not in FUNCTIONAL:
                    self.issues.add("undefined_function")
        return functions

    def _check_node_data(self, tree):
        """Check the controlled node's declared table and tensor shape."""
        data_file = literal_assignment(tree, "DATA_FILE")
        if literal_assignment(tree, "LABEL_COLUMN") != "label":
            self.issues.add("wrong_column")
        if literal_assignment(tree, "IMAGE_SHAPE") != (1, 16, 16):
            self.issues.add("bad_reshape")
        if literal_assignment(tree, "NUM_CLASSES") != 2:
            self.issues.add("wrong_output_classes")
        if not isinstance(data_file, str) or Path(data_file).name != data_file:
            self.issues.add("missing_file")
            return
        feature_expr = next(
            (value(node) for node in assigned(tree, "FEATURE_COLUMNS")), None
        )
        expected_features = 256 if "range(256)" in unparse(feature_expr) else 257
        if expected_features != 256:
            self.issues.add("wrong_feature")
        contract = DatasetContract(
            "tabular_csv",
            classes=2,
            feature_columns=tuple(
                f"pixel_{index}" for index in range(expected_features)
            ),
        )
        self.issues.update(
            dataset_issues(ROOT / "data" / data_file, contract, self.cache)
        )

    def _check_node_loader(self, load):
        """Check data conversion in load_data()."""
        labels = assigned(load, "labels")
        if not labels or "to_numpy(dtype=np.int64" not in unparse(value(labels[0])):
            text = unparse(value(labels[0])) if labels else ""
            if "nan" in text:
                self.issues.add("nan_to_int")
            elif "inf" in text:
                self.issues.add("inf_to_int")
            else:
                self.issues.add("invalid_label_conversion")
        images = assigned(load, "images")
        image_text = unparse(value(images[0])) if images else ""
        if "torch.from_numpy(features)" not in image_text:
            self.issues.add("numpy_to_model")
        if "reshape(-1, 1, 16, 16)" not in image_text:
            self.issues.add("bad_reshape")
        targets = assigned(load, "targets")
        target_text = unparse(value(targets[0])) if targets else ""
        if "np.asarray" in target_text:
            self.issues.add("torch_to_numpy")
        elif ".float()" in target_text:
            self.issues.add("float_targets")
        elif target_text != "torch.from_numpy(labels)":
            self.issues.add("invalid_target_conversion")

    def _check_training_setup(self, run):
        """Check device placement and the training loss expression."""
        model_assignment = assigned(run, "model")
        if (
            not model_assignment
            or unparse(value(model_assignment[0])) != "Model().to(device)"
        ):
            self.issues.add("model_on_cpu")
        train_move = next(
            (
                node
                for node in run.body
                if isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and target_names(node.targets[0]) == {"xtrain", "ytrain"}
                and ".to(" in unparse(value(node))
            ),
            None,
        )
        if train_move is None or "xtrain.to(device)" not in unparse(value(train_move)):
            self.issues.add("inputs_on_cpu")
        if train_move is None or "ytrain.to(device)" not in unparse(value(train_move)):
            self.issues.add("targets_on_cpu")
        losses = assigned(run, "loss")
        loss_text = unparse(value(losses[0])) if losses else ""
        if ".detach()" in loss_text:
            self.issues.add("detached_loss")
        elif "torch.tensor(" in loss_text or ".item()" in loss_text:
            self.issues.add("reboxed_loss")
        elif "F.one_hot" in loss_text:
            self.issues.add("one_hot_targets")
        elif loss_text != "F.cross_entropy(logits, ytrain)":
            if "cross_entropy_typo" not in loss_text:
                self.issues.add("invalid_train_loss")
        logits = assigned(run, "logits")
        if logits and "F.softmax" in unparse(value(logits[0])):
            self.issues.add("softmax_before_loss")

    def _check_gradient_flow(self, run):
        """Check training calls that can disconnect or disable gradients."""
        for node in ast.walk(run):
            if isinstance(node, ast.Call) and name(node.func) == "torch.autograd":
                self.issues.add("invalid_autograd_context")
            if (
                isinstance(node, ast.Call)
                and name(node.func) == "torch.set_grad_enabled"
                and node.args
                and unparse(node.args[0]) == "False"
            ):
                self.issues.add("global_grad_disabled")
            if isinstance(node, ast.With) and has_call(node, "torch.no_grad"):
                if any(
                    isinstance(child, ast.Call)
                    and name(child.func) == "model"
                    and any(unparse(arg) == "xtrain" for arg in child.args)
                    for child in ast.walk(node)
                ):
                    self.issues.add("no_grad_train")
            if (
                isinstance(node, ast.Call)
                and name(node.func) == "requires_grad_"
                and node.args
                and unparse(node.args[0]) == "False"
            ):
                self.issues.add("all_parameters_frozen")
            if (
                isinstance(node, ast.Call)
                and name(node.func) == "parameter.requires_grad_"
                and node.args
                and unparse(node.args[0]) == "False"
            ):
                self.issues.add("all_parameters_frozen")

    def _check_validation(self, run):
        """Check validation split and target usage."""
        val_split = next(
            (
                node
                for node in run.body
                if isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and target_names(node.targets[0]) == {"xval", "yval"}
            ),
            None,
        )
        if (
            val_split is None
            or "images[24:]" not in unparse(value(val_split))
            or "targets[24:]" not in unparse(value(val_split))
        ):
            self.issues.add("validation_on_train")
        val_losses = assigned(run, "val_loss")
        if not val_losses or "F.cross_entropy(val_logits, yval)" != unparse(
            value(val_losses[0])
        ):
            self.issues.add("wrong_validation_target")

    def _check_model_head(self, tree):
        """Check the classifier output width."""
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Attribute) and target.attr == "head"
                for target in node.targets
            ):
                if (
                    isinstance(node.value, ast.Call)
                    and name(node.value.func) == "nn.Linear"
                    and len(node.value.args) >= 2
                ):
                    if (
                        not isinstance(node.value.args[1], ast.Constant)
                        or node.value.args[1].value != 2
                    ):
                        self.issues.add("wrong_output_classes")

    def _check_optimizer_steps(self, run):
        """Check gradient reset and backward/step ordering."""
        if "optimizer.zero_grad(" not in unparse(run):
            self.issues.add("no_zero_grad")
        backward_line = next(
            (
                node.lineno
                for node in ast.walk(run)
                if isinstance(node, ast.Call) and name(node.func) == "loss.backward"
            ),
            None,
        )
        step_line = next(
            (
                node.lineno
                for node in ast.walk(run)
                if isinstance(node, ast.Call) and name(node.func) == "optimizer.step"
            ),
            None,
        )
        if backward_line is None:
            self.issues.add("missing_backward")
        elif step_line is None or step_line < backward_line:
            self.issues.add("optimizer_before_backward")

    def check(self):
        try:
            source = self.path.read_text()
            tree = ast.parse(source, filename=str(self.path))
        except (OSError, UnicodeError, SyntaxError):
            return ["unreadable_or_syntax_error"]

        if literal_assignment(tree, "TASK") is not None:
            return check_kaggle(self.path, tree, self.cache)
        if literal_assignment(tree, "MODALITY") is not None:
            return check_modality(self.path, tree, self.cache)

        functions = self._check_names(tree)
        self._check_node_data(tree)
        load = next(
            (function for function in functions if function.name == "load_data"), None
        )
        run = next((function for function in functions if function.name == "run"), None)
        if load is None or run is None:
            return sorted(self.issues | {"missing_pipeline"})

        self._check_node_loader(load)
        self._check_training_setup(run)
        self._check_gradient_flow(run)
        self._check_validation(run)
        self._check_model_head(tree)
        self._check_optimizer_steps(run)
        return sorted(self.issues)


def check(path, cache):
    """Compatibility entry point for a declared source node."""
    return NodeValidator(path, cache).check()


class PreflightApp:
    """Parse command-line requests and report bounded validation results."""

    def _run_bounded_competition(self):
        """Run a competition audit in a child process with a hard deadline."""
        args = self.args
        child = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--competition",
            args.competition,
            "--dataset",
            str(args.dataset),
            "--json",
        ]
        if args.asset_root is not None:
            child.extend(("--asset-root", str(args.asset_root)))
        started = time.perf_counter()
        try:
            process = subprocess.run(
                child,
                capture_output=True,
                text=True,
                check=False,
                timeout=args.max_seconds,
            )
        except subprocess.TimeoutExpired:
            report = {
                "competition": args.competition,
                "dataset": str(args.dataset),
                "status": "incomplete",
                "issues": ["audit_incomplete"],
                "assurance": "configured_checks_only",
                "elapsed_seconds": time.perf_counter() - started,
            }
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(
                    f"{args.competition}: INCOMPLETE after {report['elapsed_seconds']:.4f}s"
                )
            raise SystemExit(2)
        try:
            report = json.loads(process.stdout)
            if process.returncode not in (0, 1) or not isinstance(
                report.get("issues"), list
            ):
                raise ValueError("invalid child result")
        except (json.JSONDecodeError, ValueError, AttributeError):
            report = {
                "competition": args.competition,
                "dataset": str(args.dataset),
                "status": "incomplete",
                "issues": ["audit_error"],
                "assurance": "configured_checks_only",
            }
            process = None
        report["elapsed_seconds"] = time.perf_counter() - started
        report["status"] = "incomplete" if process is None else "complete"
        report["assurance"] = "configured_checks_only"
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            suffix = (
                "INCOMPLETE"
                if process is None
                else ", ".join(report["issues"])
                if report["issues"]
                else "clean"
            )
            print(f"{args.competition}: {suffix} ({report['elapsed_seconds']:.4f}s)")
        raise SystemExit(2 if process is None else process.returncode)

    def _run_competition(self):
        """Validate one competition index directly."""
        args = self.args
        asset_root = args.asset_root or args.dataset.parent
        start = time.perf_counter()
        issues = sorted(
            kaggle_dataset_issues(args.competition, args.dataset, asset_root, {})
        )
        report = {
            "competition": args.competition,
            "dataset": str(args.dataset),
            "asset_root": str(asset_root),
            "issues": issues,
            "status": "complete",
            "assurance": "configured_checks_only",
            "elapsed_seconds": time.perf_counter() - start,
        }
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"{args.competition}: {', '.join(issues) if issues else 'clean'} "
                f"({report['elapsed_seconds']:.4f}s)"
            )
        raise SystemExit(1 if issues else 0)

    def _run_dataset_contract(self):
        """Validate a dataset without a model node."""
        args = self.args
        try:
            payload = json.loads(args.contract.read_text())
            for key in ("feature_columns", "image_size"):
                if key in payload:
                    payload[key] = tuple(payload[key])
            contract = DatasetContract(**payload)
            start = time.perf_counter()
            issues = sorted(dataset_issues(args.dataset, contract, {}))
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
        ) as exc:
            self.parser.error(str(exc))
        report = {
            "dataset": str(args.dataset),
            "kind": contract.kind,
            "issues": issues,
            "elapsed_seconds": time.perf_counter() - start,
        }
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"{args.dataset}: {', '.join(issues) if issues else 'clean'} "
                f"({report['elapsed_seconds']:.4f}s)"
            )
        raise SystemExit(1 if issues else 0)

    def _run_nodes(self):
        """Check requested nodes or the controlled corpus manifest."""
        args = self.args
        manifest_path = ROOT / "manifest.json"
        if not args.paths and not manifest_path.is_file():
            self.parser.error("manifest.json is missing; supply node paths")
        paths = args.paths or [
            ROOT / entry["path"]
            for entry in json.loads(manifest_path.read_text())
        ]
        start = time.perf_counter()
        cache = {}
        findings = {
            str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): check(
                path, cache
            )
            for path in paths
        }
        elapsed = time.perf_counter() - start
        report = {
            "nodes": len(paths),
            "flagged": sum(bool(issues) for issues in findings.values()),
            "elapsed_seconds": elapsed,
            "issues": findings,
        }
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"checked={report['nodes']} flagged={report['flagged']} elapsed={elapsed:.4f}s"
            )
            for path, issues in findings.items():
                if issues:
                    print(f"{path}: {', '.join(issues)}")
        raise SystemExit(1 if report["flagged"] else 0)

    def run(self):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "paths",
            nargs="*",
            type=Path,
            help="node files; defaults to every manifest node",
        )
        parser.add_argument(
            "--json", action="store_true", help="print all findings as JSON"
        )
        parser.add_argument(
            "--dataset",
            type=Path,
            help="validate a dataset directly, without a model node",
        )
        parser.add_argument("--contract", type=Path, help="JSON contract for --dataset")
        parser.add_argument(
            "--competition",
            help="Kaggle competition slug for direct dataset validation",
        )
        parser.add_argument(
            "--asset-root", type=Path, help="competition root containing asset folders"
        )
        parser.add_argument(
            "--max-seconds",
            type=float,
            help="time limit for a full competition scan; returns incomplete if exceeded",
        )
        self.parser = parser
        args = self.args = parser.parse_args()
        if args.max_seconds is not None:
            if (
                args.competition is None
                or args.dataset is None
                or args.max_seconds <= 0
                or args.contract is not None
                or args.paths
            ):
                parser.error(
                    "--max-seconds requires --competition and --dataset, without --contract or node paths"
                )
            self._run_bounded_competition()

        if args.competition is not None:
            if args.dataset is None or args.contract is not None or args.paths:
                parser.error(
                    "--competition requires --dataset, without --contract or node paths"
                )
            if args.competition not in TASKS:
                parser.error(f"unknown competition: {args.competition}")
            self._run_competition()

        if args.asset_root is not None:
            parser.error("--asset-root requires --competition")
        if args.dataset is not None or args.contract is not None:
            if args.dataset is None or args.contract is None or args.paths:
                parser.error(
                    "--dataset and --contract must be used together, without node paths"
                )
            self._run_dataset_contract()
        self._run_nodes()


def main():
    """Compatibility command-line entry point."""
    PreflightApp().run()


if __name__ == "__main__":
    main()
