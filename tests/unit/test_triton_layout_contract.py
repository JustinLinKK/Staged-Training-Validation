"""Exact layout declarations remain checked against real CPU tensor storage."""

import ast
import copy
import hashlib
from pathlib import Path

import pytest
import torch

from model_preflight.checks.source.triton import (
    _Evaluator,
    _Ref,
    _Tensor,
    _Unknown,
    analyze_triton,
)
from model_preflight.core.enums import Classification
from model_preflight.execution.submission_operators import _inputs
from model_preflight.manifest.submission import current_worker_identity, validate_submission

SOURCE = '''
import torch
import triton
import triton.language as tl

@triton.jit
def kernel(X, Y, N: tl.constexpr, C: tl.constexpr, S0: tl.constexpr,
           S1: tl.constexpr, B: tl.constexpr):
    offsets = tl.program_id(0) * B + tl.arange(0, B)
    values = tl.load(X + offsets // C * S0 + offsets % C * S1, offsets < N, other=0)
    tl.store(Y + offsets, values, offsets < N)

def wrapper(x):
    output = torch.empty((x.numel(),), dtype=x.dtype, device=x.device)
    kernel[(triton.cdiv(x.numel(), 16),)](x, output, x.numel(), x.size(1), *x.stride(), B=16)
    return output

def reference(x):
    return x.flatten()
'''


def constraint(value, alias_of=None):
    layout = {"stride": list(value.stride()), "storage_offset": value.storage_offset(),
              "storage_size": value.untyped_storage().nbytes() // value.element_size()}
    if alias_of is not None:
        layout["alias_of"] = alias_of
    return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch."),
            "layout": layout}


def analyze(value, source=SOURCE):
    path = Path("/candidate/candidate.py")
    references = ["candidate:wrapper", "candidate:reference", "candidate:kernel"]
    declaration = {
        "backend": "triton", "implementation": references[0], "cpu_reference": references[1],
        "inputs": [value], "gradient_inputs": [], "triton": {"kernels": [references[2]]},
    }
    return analyze_triton({path: ast.parse(source)}, {
        "kind": "triton", "operators": {"operation": declaration},
        "callable_files": dict.fromkeys(references, str(path)),
    })


@pytest.fixture
def submitted(tmp_path):
    source = tmp_path / "candidate.py"
    source.write_text("raise RuntimeError('layout validation must not import candidate code')\n")
    (tmp_path / "output").mkdir()
    (tmp_path / "scratch").mkdir()
    values = torch.arange(24, dtype=torch.float32)
    inputs = [constraint(values[2:14].view(3, 4).t()),
              constraint(values[4:16].view(3, 4).t(), alias_of=0)]
    return {"candidate": {"kind": "pytorch", "root": str(tmp_path)}, "submission": {
        "version": 1, "kind": "pytorch", "entrypoint": "candidate:train",
        "code_files": [{"path": "candidate.py",
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}],
        "worker": current_worker_identity(), "dependencies": [], "resources": [],
        "paths": {"workdir": ".", "output_dir": "output", "scratch_dir": "scratch"},
        "inputs": {"source": "procedural", "features": {
            "x": {"shape": ["batch", 3], "dtype": "float32"}}, "target": None},
        "settings": {"seed": 7, "train_batch_size": 2, "cpu_batch_size": 2,
                     "precision": "fp32", "device": "cpu", "parameters": {}},
        "pipeline": {name: "candidate:" + name for name in (
            "dataset", "transform", "collate", "model", "optimizer", "forward", "loss")},
        "operators": {"operation": {"implementation": "candidate:wrapper",
            "cpu_reference": "candidate:reference", "inputs": inputs, "gradient_inputs": []}},
    }}


def test_complete_layout_contract_resolves_and_preserves_alias_declaration(submitted):
    original = copy.deepcopy(submitted)
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert submitted == original
    assert result.resolved["operators"] == submitted["submission"]["operators"]
    assert validate_submission({**submitted, "submission": result.resolved}).contract_sha256 == (
        result.contract_sha256)


@pytest.mark.parametrize("mutation", [
    lambda inputs: inputs[0]["layout"].pop("stride"),
    lambda inputs: inputs[0]["layout"].update(stride=[1]),
    lambda inputs: inputs[0]["layout"].update(stride=[-1, 4]),
    lambda inputs: inputs[0]["layout"].update(stride=[True, 4]),
    lambda inputs: inputs[0]["layout"].update(storage_offset=-1),
    lambda inputs: inputs[0]["layout"].update(storage_size=13),
    lambda inputs: inputs[0].update(shape=[None, 3]),
    lambda inputs: inputs[0]["layout"].update(alias_of=0),
    lambda inputs: inputs[1]["layout"].update(alias_of=2),
    lambda inputs: inputs[1]["layout"].update(storage_size=25),
    lambda inputs: inputs[1].update(dtype="float64"),
    lambda inputs: inputs[0].pop("layout"),
])
def test_malformed_or_inconsistent_layout_contract_fails_before_import(submitted, mutation):
    mutation(submitted["submission"]["operators"]["operation"]["inputs"])
    result = validate_submission(submitted)
    assert (result.status, result.category) == ("FAIL", "contract")
    assert any("layout" in issue.path for issue in result.issues)


def test_empty_layout_offset_cannot_exceed_storage(submitted):
    inputs = submitted["submission"]["operators"]["operation"]["inputs"]
    inputs[:] = [{"shape": [0], "dtype": "float32",
                  "layout": {"stride": [1], "storage_offset": 4, "storage_size": 4}}]
    assert validate_submission(submitted).status == "PASS"
    inputs[0]["layout"]["storage_offset"] = 5
    assert validate_submission(submitted).category == "contract"


def test_shape_dtype_only_contracts_remain_valid(submitted):
    for value in submitted["submission"]["operators"]["operation"]["inputs"]:
        value.pop("layout")
    assert validate_submission(submitted).status == "PASS"


def test_runtime_checks_noncontiguous_offset_and_shared_storage():
    base = torch.arange(24, dtype=torch.float32)
    args = (base[2:14].view(3, 4).t(), base[4:16].view(3, 4).t())
    declaration = {"inputs": [constraint(args[0]), constraint(args[1], alias_of=0)]}
    _inputs(declaration, args, abstract=False)


@pytest.mark.parametrize("field,value", [
    ("stride", [3, 1]), ("storage_offset", 3), ("storage_size", 25),
])
def test_runtime_rejects_layout_mismatch(field, value):
    tensor = torch.arange(24, dtype=torch.float32)[2:14].view(3, 4).t()
    declared = constraint(tensor)
    declared["layout"][field] = value
    with pytest.raises(ValueError, match="input layout"):
        _inputs({"inputs": [declared]}, (tensor,), abstract=False)


def test_runtime_layout_mismatch_stops_before_candidate_execution():
    from model_preflight.execution.triton_runtime import _ACTIVE, build_triton_operator

    tensor = torch.ones(4)
    declared = constraint(tensor)
    declared["layout"]["stride"] = [2]
    calls = []
    operation = build_triton_operator(
        "operation", {"inputs": [declared]}, lambda *args: calls.append("implementation"),
        lambda *args: calls.append("reference"), [])
    token = _ACTIVE.set(object())
    try:
        with pytest.raises(ValueError, match="input layout"):
            operation(tensor)
    finally:
        _ACTIVE.reset(token)
    assert calls == []


@pytest.mark.parametrize("size", [0, 4])
def test_runtime_alias_check_uses_storage_identity_including_empty_allocations(size):
    first, second = torch.empty(size), torch.empty(size)
    declaration = {"inputs": [constraint(first), constraint(second, alias_of=0)]}
    with pytest.raises(ValueError, match="storage alias"):
        _inputs(declaration, (first, second), abstract=False)
    _inputs(declaration, (first, first.view(size)), abstract=False)


@pytest.mark.parametrize("tensor", [
    torch.arange(24, dtype=torch.float32)[2:14].view(3, 4).t(),
    torch.arange(24, dtype=torch.float32)[3:21:2].view(3, 3),
    torch.arange(24, dtype=torch.float32)[2:5].expand(4, 3),
])
def test_static_layout_resolves_strides_without_claiming_gpu_or_memory_safety(tensor):
    result = analyze(constraint(tensor))
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"
    assert result["memory_safety"] == "NOT_ESTABLISHED"
    assert result["gpu_execution"] is False


def test_missing_layout_keeps_stride_dependent_launch_unknown():
    result = analyze({"shape": [4, 3], "dtype": "float32"})
    assert any("stride" in item.message for item in result["diagnostics"])
    assert all(item.classification == Classification.INCONCLUSIVE for item in result["diagnostics"])


@pytest.mark.parametrize("pointer", ["X - 3", "X + 22"])
def test_declared_offset_and_full_storage_bound_detect_active_invalid_load(pointer):
    tensor = torch.arange(24, dtype=torch.float32)[2:14].view(3, 4).t()
    source = SOURCE.replace("X + offsets // C * S0 + offsets % C * S1", pointer + " + offsets * 0")
    result = analyze(constraint(tensor), source)
    assert any(item.code == "TRITON005" and item.classification == Classification.CONFIRMED
               for item in result["diagnostics"])


@pytest.mark.parametrize("pointer", ["X - 2", "X + 21"])
def test_accesses_within_storage_outside_logical_view_are_not_falsely_rejected(pointer):
    tensor = torch.arange(24, dtype=torch.float32)[2:14].view(3, 4).t()
    source = SOURCE.replace("X + offsets // C * S0 + offsets % C * S1", pointer + " + offsets * 0")
    assert analyze(constraint(tensor), source)["diagnostics"] == []


@pytest.mark.parametrize("expression", [
    "x.transpose(0, 1)", "x.permute(1, 0)", "x.permute((1, 0))", "x.t()", "x.T",
    "x[1:, ::2]", "x[-1, :]", "x[:, None, 1:]", "x.contiguous()",
    "x.contiguous().reshape(2, 6)", "x.contiguous().view((12,))",
])
def test_supported_layout_transforms_match_real_tensor_metadata(expression):
    tensor = torch.arange(24, dtype=torch.float32)[2:14].view(3, 4).t()
    evaluator = _Evaluator({})
    evaluator.env["x"] = _Tensor(tuple(tensor.shape), "float32", 24,
                                  tensor.stride(), tensor.storage_offset())
    result = evaluator.expression(ast.parse(expression, mode="eval").body)
    actual = eval(expression, {"x": tensor})
    assert result.shape == tuple(actual.shape)
    assert result.stride == actual.stride()
    assert result.storage_offset == actual.storage_offset()
    assert result.allocation == actual.untyped_storage().nbytes() // actual.element_size()


@pytest.mark.parametrize("expression", ["x.reshape(12)", "x.view(12)", "x[..., 1]", "x[::-1]"])
def test_unsupported_layout_transforms_remain_unknown(expression):
    evaluator = _Evaluator({})
    evaluator.env["x"] = _Tensor((4, 3), "float32", 24, (1, 4), 2)
    with pytest.raises(_Unknown):
        evaluator.expression(ast.parse(expression, mode="eval").body)


@pytest.mark.parametrize("tensor,expected_stride", [
    (torch.arange(24, dtype=torch.float32)[2:14].view(3, 4).t(), (1, 4)),
    (torch.arange(24, dtype=torch.float32)[3:21:2].view(3, 3), None),
    (torch.arange(24, dtype=torch.float32)[2:5].expand(4, 3), None),
    (torch.empty_strided((0, 3), (99, 2)), (99, 2)),
])
def test_empty_like_uses_new_capacity_and_preserves_only_dense_layouts(tensor, expected_stride):
    evaluator = _Evaluator({"torch": _Ref("torch")})
    evaluator.env["x"] = _Tensor(tuple(tensor.shape), "float32",
                                  tensor.untyped_storage().nbytes() // tensor.element_size(),
                                  tensor.stride(), tensor.storage_offset())
    result = evaluator.expression(ast.parse("torch.empty_like(x)", mode="eval").body)
    actual = torch.empty_like(tensor)
    assert result.stride == expected_stride
    if expected_stride is not None:
        assert result.stride == actual.stride()
    assert result.storage_offset == 0
    assert result.allocation == actual.untyped_storage().nbytes() // actual.element_size()


@pytest.mark.parametrize("factory", ["empty_like", "zeros_like"])
def test_dynamic_like_allocation_does_not_invent_capacity_or_stride(factory):
    evaluator = _Evaluator({"torch": _Ref("torch")})
    evaluator.env["x"] = _Tensor((None, 8), "float32")
    evaluator.env["y"] = evaluator.expression(ast.parse(f"torch.{factory}(x)", mode="eval").body)
    assert evaluator.env["y"].allocation is None
    assert evaluator.expression(ast.parse("y.size(1)", mode="eval").body) == 8
    for call in ("y.stride()", "y.numel()"):
        with pytest.raises(_Unknown):
            evaluator.expression(ast.parse(call, mode="eval").body)


def test_empty_like_nondense_order_does_not_invent_contiguous_strides():
    tensor = torch.empty_strided((2, 2, 2), (3, 7, 1))
    assert torch.empty_like(tensor).stride() == (2, 4, 1)
    evaluator = _Evaluator({"torch": _Ref("torch")})
    evaluator.env["x"] = _Tensor((2, 2, 2), "float32", 12, (3, 7, 1), 0)
    expression = ast.parse("torch.empty_like(x)", mode="eval").body
    result = evaluator.expression(expression)
    assert (result.allocation, result.storage_offset, result.stride) == (8, 0, None)
    with pytest.raises(_Unknown, match="stride"):
        evaluator.expression(ast.parse("torch.empty_like(x).stride()", mode="eval").body)
    contiguous = evaluator.expression(ast.parse(
        "torch.empty_like(x, memory_format=torch.contiguous_format)", mode="eval").body)
    assert contiguous.stride == (4, 2, 1)


@pytest.mark.parametrize("method", ["view", "reshape"])
def test_reshape_noncanonical_singleton_strides_remains_unknown(method):
    tensor = torch.empty_strided((2, 1, 1), (1, 3, 7))
    assert getattr(tensor, method)(2, 1, 1).stride() == (1, 7, 7)
    evaluator = _Evaluator({})
    evaluator.env["x"] = _Tensor((2, 1, 1), "float32", 2, (1, 3, 7), 0)
    with pytest.raises(_Unknown, match="noncanonical singleton strides"):
        evaluator.expression(ast.parse(f"x.{method}(2, 1, 1)", mode="eval").body)
