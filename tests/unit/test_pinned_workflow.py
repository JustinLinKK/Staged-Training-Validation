import hashlib
import importlib.util
import sys
from pathlib import Path
from types import CodeType

import numpy as np
import pytest

MODULE = Path(__file__).parents[2] / "src/model_preflight/execution/pinned_workflow.py"
SPEC = importlib.util.spec_from_file_location("pinned_workflow_foundation", MODULE)
assert SPEC is not None and SPEC.loader is not None
pinned = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pinned
SPEC.loader.exec_module(pinned)

LOADER = "def load(code, namespace):\n    exec(code, namespace)\n"
PROGRAM = "def nested():\n    return 7\nvalue = nested()\n"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    loader, program = tmp_path / "loader.py", tmp_path / "program.py"
    loader.write_text(LOADER)
    program.write_text(PROGRAM)
    pin = pinned.PinnedProgram(loader, sha(loader), "load", program, sha(program))
    namespace = {}
    exec(compile(LOADER, str(loader), "exec"), namespace)
    return pin, namespace["load"], compile(PROGRAM, str(program), "exec")


def observed(pin, load, code):
    receipts = []

    def trace(frame, event, arg):
        if event == "call" and frame.f_code is code:
            receipts.append(pinned.verify_pinned_execution(pin, frame))
        return trace

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        load(code, {})
    finally:
        sys.settrace(previous)
    assert len(receipts) == 1
    return receipts[0]


def test_exact_source_and_recursive_module_identity(tmp_path):
    pin, load, code = fixture(tmp_path)
    receipt = observed(pin, load, code)
    assert receipt["program"]["source_sha256"] == pin.program_sha256
    assert receipt["loader"]["source_sha256"] == pin.loader_sha256
    assert "completion is not established" in receipt["scope"]


@pytest.mark.parametrize("target", ["loader", "program"])
def test_changed_pinned_source_rejected(tmp_path, target):
    pin, load, code = fixture(tmp_path)
    path = pin.loader_path if target == "loader" else pin.program_path
    path.write_text(path.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="source hash mismatch"):
        observed(pin, load, code)


def test_same_filename_with_changed_code_rejected(tmp_path):
    pin, load, _ = fixture(tmp_path)
    code = compile(PROGRAM.replace("return 7", "return 8"), str(pin.program_path), "exec")
    with pytest.raises(ValueError, match="program code differs"):
        observed(pin, load, code)


def test_nested_code_mutation_rejected_even_when_module_bytecode_matches(tmp_path):
    pin, load, code = fixture(tmp_path)
    constants = list(code.co_consts)
    index = next(i for i, item in enumerate(constants) if isinstance(item, CodeType))
    nested = constants[index]
    constants[index] = nested.replace(co_consts=tuple(
        99 if type(item) is int and item == 7 else item for item in nested.co_consts))
    altered = code.replace(co_consts=tuple(constants))
    assert altered.co_code == code.co_code
    with pytest.raises(ValueError, match="program code differs"):
        observed(pin, load, altered)


def test_filename_spoof_and_additional_dynamic_target_rejected(tmp_path):
    pin, load, code = fixture(tmp_path)
    for filename in ["<string>", str(tmp_path / "other.py")]:
        with pytest.raises(ValueError, match="pinned program module"):
            observed(pin, load, code.replace(co_filename=filename))


def test_changed_loader_code_and_caller_filename_rejected(tmp_path):
    pin, _, code = fixture(tmp_path)
    namespace = {}
    exec(compile(LOADER.replace("exec(code, namespace)", "exec(code, dict(namespace))"),
                 str(pin.loader_path), "exec"), namespace)
    with pytest.raises(ValueError, match="loader code differs"):
        observed(pin, namespace["load"], code)
    exec(compile(LOADER, str(tmp_path / "other_loader.py"), "exec"), namespace)
    with pytest.raises(ValueError, match="caller filename"):
        observed(pin, namespace["load"], code)


def test_duplicate_loader_definitions_are_not_accepted(tmp_path):
    pin, _, code = fixture(tmp_path)
    pin.loader_path.write_text(LOADER + LOADER)
    pin = pinned.PinnedProgram(pin.loader_path, sha(pin.loader_path), "load",
                               pin.program_path, pin.program_sha256)
    namespace = {}
    exec(compile(pin.loader_path.read_bytes(), str(pin.loader_path), "exec"), namespace)
    with pytest.raises(ValueError, match="one top-level loader"):
        observed(pin, namespace["load"], code)


def native_batch():
    return {"features": {"matrix": np.arange(12, dtype=np.float32).reshape(4, 3)},
            "target": np.array([0, 1, 0, 1], dtype=np.int64)}


def test_value_equivalent_batch_dictionary_and_full_heldout_binding():
    batch, model, ids = native_batch(), object(), ("a", "b", "c", "d")
    expected = pinned.capture_native_batch("heldout", batch, model, ids)
    other = {"features": {"matrix": batch["features"]["matrix"].copy()},
             "target": batch["target"].copy()}
    assert other is not batch
    receipt = pinned.verify_native_batch(expected, other, model, ids)
    assert receipt["rows"] == 4 and receipt["full_content_order_targets_match"]
    assert receipt["role"] == "heldout"


@pytest.mark.parametrize("mutation", [
    "truncated", "reordered", "targets", "features", "row_ids", "model", "dtype", "layout",
])
def test_full_native_data_and_model_mismatches_rejected(mutation):
    batch, model, ids = native_batch(), object(), ("a", "b", "c", "d")
    expected = pinned.capture_native_batch("fit", batch, model, ids)
    other = {"features": {"matrix": batch["features"]["matrix"].copy()},
             "target": batch["target"].copy()}
    if mutation == "truncated":
        other = {"features": {"matrix": other["features"]["matrix"][:2]},
                 "target": other["target"][:2]}
    elif mutation == "reordered":
        other["features"]["matrix"] = other["features"]["matrix"][::-1].copy()
        other["target"] = other["target"][::-1].copy()
    elif mutation == "targets":
        other["target"][0] = 1
    elif mutation == "features":
        other["features"]["matrix"][0, 0] = 99
    elif mutation == "row_ids":
        ids = tuple(reversed(ids))
    elif mutation == "model":
        model = object()
    elif mutation == "dtype":
        other["features"]["matrix"] = other["features"]["matrix"].astype(np.float64)
    elif mutation == "layout":
        other["features"]["matrix"] = np.asfortranarray(other["features"]["matrix"])
    with pytest.raises(ValueError):
        pinned.verify_native_batch(expected, other, model, ids)


def test_binding_snapshot_cannot_follow_later_array_mutation():
    batch, model, ids = native_batch(), object(), (0, 1, 2, 3)
    expected = pinned.capture_native_batch("fit", batch, model, ids)
    batch["features"]["matrix"][0, 0] = 99
    with pytest.raises(ValueError, match="content"):
        pinned.verify_native_batch(expected, batch, model, ids)


def test_fortran_layout_matches_without_changing_native_order():
    batch, model, ids = native_batch(), object(), (0, 1, 2, 3)
    batch["features"]["matrix"] = np.asfortranarray(batch["features"]["matrix"])
    expected = pinned.capture_native_batch("fit", batch, model, ids)
    other = {"features": {"matrix": batch["features"]["matrix"].copy(order="F")},
             "target": batch["target"].copy()}
    assert pinned.verify_native_batch(expected, other, model, ids)["rows"] == 4


def test_unsupported_object_buffers_and_duplicate_row_ids_rejected():
    batch, model, ids = native_batch(), object(), (0, 1, 2, 3)
    batch["features"]["matrix"] = batch["features"]["matrix"].astype(object)
    with pytest.raises(ValueError, match="unsupported layout/type"):
        pinned.capture_native_batch("fit", batch, model, ids)
    with pytest.raises(ValueError, match="unique ordered"):
        pinned.capture_native_batch("fit", native_batch(), model, (0, 1, 1, 3))
