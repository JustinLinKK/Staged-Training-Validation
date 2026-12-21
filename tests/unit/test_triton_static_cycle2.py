"""Bounded forwarding and conservative UNKNOWN regression tests."""

import ast
import sys
from pathlib import Path

import pytest

from model_preflight.checks.source.triton import analyze_triton
from model_preflight.core.enums import Classification

SOURCE = '''
import torch
import triton
import triton.language as tl

@triton.jit
def kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
    offsets = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, value, offsets < N)

def run_kernel(x):
    y = torch.empty((x.numel(),), dtype=x.dtype, device=x.device)
    kernel[(triton.cdiv(x.numel(), 32),)](x, y, x.numel(), B=32)
    return y

def wrapper(x):
    return run_kernel(x)

def reference(x):
    return x
'''

AUTOGRAD = '''
class Actual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        output = run_kernel(x)
        ctx.save_for_backward(x, output)
        return output

    @staticmethod
    def backward(ctx, gradient):
        return gradient
'''


def analyze(source=SOURCE, helpers=()):
    path = Path("/candidate/candidate.py")
    kernels = ["candidate:kernel", *("candidate:" + helper for helper in helpers)]
    references = ["candidate:wrapper", "candidate:reference", *kernels]
    submission = {
        "kind": "triton", "callable_files": dict.fromkeys(references, str(path)),
        "operators": {"operation": {
            "backend": "triton", "implementation": "candidate:wrapper",
            "cpu_reference": "candidate:reference",
            "inputs": [{"shape": [17], "dtype": "float32"}], "gradient_inputs": [],
            "triton": {"kernels": kernels},
        }},
    }
    return analyze_triton({path: ast.parse(source)}, submission)


def autograd_source():
    return SOURCE.replace("return run_kernel(x)", "return Actual.apply(x)") + AUTOGRAD


@pytest.mark.parametrize("source", [SOURCE, autograd_source()])
def test_resolved_forwarding_reaches_launch_without_importing_source(source):
    before = ("torch" in sys.modules, "triton" in sys.modules, "candidate" in sys.modules)
    result = analyze(source)
    assert result["diagnostics"] == []
    assert result["kernels"][0]["status"] == "PASS"
    assert result["memory_safety"] == "NOT_ESTABLISHED"
    assert before == ("torch" in sys.modules, "triton" in sys.modules, "candidate" in sys.modules)


@pytest.mark.parametrize("source", [SOURCE, autograd_source()])
def test_forwarding_preserves_proven_invalid_kernel_arguments(source):
    result = analyze(source.replace("B=32)", "B=24)"))
    assert any(d.code == "TRITON002" and d.classification == Classification.CONFIRMED
               for d in result["diagnostics"])


@pytest.mark.parametrize("extra", [
    "    @staticmethod\n    def apply(x):\n        return x\n",
    "    @staticmethod\n    def setup_context(ctx, inputs, output):\n        pass\n",
    "    def __init__(self):\n        mutate()\n",
])
def test_custom_autograd_dispatch_is_not_assumed_when_methods_override_it(extra):
    result = analyze(autograd_source().replace("B=32)", "B=24)") + extra)
    assert result["diagnostics"]
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])


@pytest.mark.parametrize("setup,expression", [
    ("", "Actual(x)"),
    ("alias = Actual\n", "alias(x)"),
    ("alias = Actual\n", "alias.apply(x)"),
    ("alias = Actual.apply\n", "alias(x)"),
    ("alias = Actual.apply\n", "alias.apply(x)"),
    ("", "Actual.apply.apply(x)"),
    ("Actual = Actual.apply\n", "Actual.apply(x)"),
])
def test_autograd_construction_and_aliases_do_not_infer_forward_execution(setup, expression):
    source = autograd_source().replace(
        "    return Actual.apply(x)",
        "    " + setup.replace("\n", "\n    ") + expression + "\n    return run_kernel(x)",
    )
    result = analyze(source.replace("B=32)", "B=24)"))
    assert any("direct unshadowed Class.apply" in d.message for d in result["diagnostics"])
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])


@pytest.mark.parametrize("binding", ["Actual", "Actual.apply"])
@pytest.mark.parametrize("expression", ["alias(x)", "alias.apply(x)"])
def test_module_class_attribute_aliases_do_not_recover_autograd_forwarding(binding, expression):
    source = autograd_source().replace("return Actual.apply(x)",
                                       expression + "\n    return run_kernel(x)")
    source += "\nalias = " + binding + "\n"
    result = analyze(source.replace("B=32)", "B=24)"))
    assert result["diagnostics"]
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])


@pytest.mark.parametrize("prefix", ["ctx.mark_dirty(x)", "unknown_side_effect(x)"])
def test_opaque_forward_side_effect_stops_before_a_later_invalid_launch(prefix):
    source = autograd_source().replace("output = run_kernel(x)",
                                       prefix + "\n        output = run_kernel(x)")
    result = analyze(source.replace("B=32)", "B=24)"))
    assert result["diagnostics"]
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])


def test_direct_recursion_is_bounded_before_a_later_invalid_launch():
    source = SOURCE.replace("    y = torch.empty", "    x = recurse(x)\n    y = torch.empty")
    source += "\ndef recurse(x):\n    return recurse(x)\n"
    result = analyze(source.replace("B=32)", "B=24)"))
    assert any("call-depth budget" in d.message for d in result["diagnostics"])
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])


def test_shared_expression_budget_bounds_acyclic_call_expansion():
    source = SOURCE.replace("    y = torch.empty", "    x = tree(x, 14)\n    y = torch.empty")
    source += '''
def tree(x, depth):
    if depth == 0:
        return x
    first = tree(x, depth - 1)
    return tree(first, depth - 1)
'''
    result = analyze(source.replace("B=32)", "B=24)"))
    assert any("expression budget" in d.message for d in result["diagnostics"])
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])


def test_resolved_tuple_expansion_and_unpacking_preserve_shape_checks():
    source = SOURCE.replace("(x, y, x.numel(), B=32)", "(x, y, *x.shape, B=32)")
    source = source.replace("    value = tl.load", "    row, col = offsets // 17, offsets % 17\n"
                                                "    value = tl.load")
    assert analyze(source)["diagnostics"] == []


def test_unresolved_stride_is_not_inferred_from_logical_shape():
    source = SOURCE.replace("(x, y, x.numel(), B=32)", "(x, y, x.stride(0), B=24)")
    result = analyze(source)
    assert any("stride" in d.message for d in result["diagnostics"])
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])


@pytest.mark.parametrize("body", [
    "a = tl.full((), 16777216, tl.float32)\n"
    "    b = tl.full((), 1, tl.float32)\n    active = -(a + b) != -a",
    "a = tl.full((), 1, tl.int32)\n    active = a / 3 * 3 != a",
    "a = tl.full((), 1, tl.float32)\n    active = tl.exp(a) < tl.rsqrt(a)",
])
def test_shape_only_floating_operations_do_not_invent_active_memory_lanes(body):
    start, end = SOURCE.index("    offsets ="), SOURCE.index("\ndef run_kernel")
    source = SOURCE[:start] + "    " + body + "\n    tl.store(Y + 256, 1, active)\n" + SOURCE[end:]
    result = analyze(source)
    assert result["diagnostics"] == []
    assert result["memory_safety"] == "NOT_ESTABLISHED"


def test_declared_jit_helpers_use_bounded_static_calls():
    source = SOURCE.replace("tl.store(Y + offsets, value, offsets < N)",
                            "tl.store(Y + offsets, helper(value), offsets < N)")
    source += "\n@triton.jit\ndef helper(value):\n    return tl.exp(-value)\n"
    result = analyze(source, helpers=("helper",))
    assert result["diagnostics"] == []
    assert any(k.get("kind") == "device_function" and k["kernel"] == "candidate:helper"
               for k in result["kernels"])


@pytest.mark.parametrize("decorator,helpers", [("@triton.jit\n", ()), ("", ("helper",))])
def test_undeclared_or_non_jit_kernel_helpers_remain_unknown(decorator, helpers):
    source = SOURCE.replace("    value = tl.load", "    bad = helper()\n    value = tl.load")
    source += "\n" + decorator + "def helper():\n    return tl.arange(0, 24)\n"
    result = analyze(source, helpers=helpers)
    assert result["diagnostics"]
    assert all(d.classification != Classification.CONFIRMED for d in result["diagnostics"])
