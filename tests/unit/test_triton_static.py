import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_preflight.checks.source import run_static_checks
from model_preflight.checks.source.triton import analyze_triton
from model_preflight.core.enums import Classification

SOURCE = '''
import torch
import triton as tr
import triton.language as tl

@tr.jit
def kernel(X, Y, N, B: tl.constexpr):
    offsets = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(X + offsets, mask=offsets < N, other=0)
    tl.store(Y + offsets, value, mask=offsets < N)

def wrapper(x):
    n = x.numel()
    y = torch.empty((n,), dtype=x.dtype, device=x.device)
    kernel[(tr.cdiv(n, 128),)](x, y, n, B=128)
    return y

def reference(x):
    return x
'''


def analyze(source=SOURCE, *, configuration=None, kind="triton"):
    path = Path("/candidate/kernels.py")
    declaration = {
        "backend": "triton", "implementation": "kernels:wrapper",
        "cpu_reference": "kernels:reference",
        "inputs": [{"shape": [129], "dtype": "float32"}], "gradient_inputs": [],
        "triton": {"kernels": ["kernels:kernel"], **(configuration or {})},
    }
    submission = {"kind": kind, "operators": {"custom": declaration},
                  "callable_files": {reference: str(path) for reference in
                                     ("kernels:kernel", "kernels:wrapper", "kernels:reference")}}
    return analyze_triton({path: ast.parse(source)}, submission)


@pytest.mark.parametrize("kind", ["triton", "pytorch"])
def test_declared_triton_launch_is_import_free_and_scoped(kind):
    before = ("triton" in sys.modules, "torch" in sys.modules)
    result = analyze(kind=kind)
    assert not result["diagnostics"], result
    assert result["kernels"][0]["status"] == "PASS"
    assert result["kernels"][0]["grid"] == [2]
    assert result["kernels"][0]["constexpr"] == {"B": 128}
    assert result["memory_safety"] == "NOT_ESTABLISHED"
    assert result["requirements"]["features"] == [
        {"name": "jit", "backend": "triton", "operation": "forward"}]
    assert before == ("triton" in sys.modules, "torch" in sys.modules)


@pytest.mark.parametrize("old,new,code", [
    ("B=128)", "B=96)", "TRITON002"),
    ("B=128)", "B=128, num_warps=3)", "TRITON001"),
    ("B=128)", "B=128, unknown_option=1)", "TRITON001"),
    ("(x, y, n, B=128)", "(x, y, n)", "TRITON001"),
    ("tr.cdiv(n, 128)", "-1", "TRITON001"),
    ("tl.arange(0, B)", "tl.arange(0, N)", "TRITON002"),
    ("tl.program_id(0)", "tl.program_id(3)", "TRITON001"),
    ("value = tl.load", "mismatch = tl.arange(0, 32) + tl.arange(0, 64)\n    value = tl.load",
     "TRITON003"),
    ("tl.store(Y + offsets, value, mask=offsets < N)",
     "tl.store(Y + offsets, value, mask=offsets <= N)", "TRITON005"),
])
def test_proven_kernel_defects_are_confirmed_shared_pipeline_findings(old, new, code):
    result = analyze(SOURCE.replace(old, new))
    failures = [item for item in result["diagnostics"]
                if item.classification == Classification.CONFIRMED]
    assert [item.code for item in failures] == [code], result
    assert failures[0].evidence["pipeline_scope"] == "shared_pipeline"


@pytest.mark.parametrize("body,code", [
    ("a = tl.zeros((16, 32), dtype=tl.float16)\n"
     "    b = tl.zeros((16, 16), dtype=tl.float16)\n    c = tl.dot(a, b)", "TRITON004"),
    ("a = tl.zeros((16, 32), dtype=tl.float16)\n    b = tl.sum(a, axis=2)", "TRITON003"),
])
def test_dot_and_reduction_static_dimensions(body, code):
    source = SOURCE.replace("offsets = tl.program_id(0) * B + tl.arange(0, B)", body)
    assert code in [item.code for item in analyze(source)["diagnostics"]]


def test_valid_dot_broadcast_and_reduction_have_bounded_coverage():
    start = SOURCE.index("    offsets =")
    end = SOURCE.index("\ndef wrapper")
    source = SOURCE[:start] + '''    a = tl.zeros((16, 32), dtype=tl.float16)
    b = tl.zeros((32, 16), dtype=tl.float16)
    c = tl.dot(a, b)
    d = tl.sum(c, axis=1)
    e = d[:, None] + c
''' + SOURCE[end:]
    result = analyze(source)
    assert not result["diagnostics"], result


@pytest.mark.parametrize("replacement", [
    "offsets = unknown_helper(B)",
    "offsets = tl.inline_asm_elementwise('unknown', constraints='', args=[], dtype=tl.int32)",
    "for i in range(N):\n        value = 0\n    offsets = tl.arange(0, B)",
])
def test_unknown_paths_do_not_become_confirmed_failures(replacement):
    result = analyze(SOURCE.replace(
        "offsets = tl.program_id(0) * B + tl.arange(0, B)", replacement))
    assert result["diagnostics"]
    assert all(item.classification == Classification.INCONCLUSIVE
               for item in result["diagnostics"])


def test_heuristic_and_pinned_autotune_configuration():
    source = SOURCE.replace("@tr.jit", '''@tr.autotune(configs=[tr.Config({'B': 128})], key=['N'])
@tr.heuristics({'B': lambda args: tr.next_power_of_2(128)})
@tr.jit''').replace("(x, y, n, B=128)", "(x, y, n)")
    assert analyze(source)["diagnostics"][0].classification == Classification.INCONCLUSIVE
    result = analyze(source, configuration={"configurations": {"kernels:kernel": {"B": 128}}})
    assert not result["diagnostics"], result


def test_alias_imports_and_module_kernel_aliases_resolve():
    source = SOURCE.replace("import triton as tr",
                            "import triton as tr\nfrom triton import jit as jit_alias")
    source = source.replace("@tr.jit", "@jit_alias")
    source = source.replace("def wrapper(x):", "kernel_alias = kernel\n\ndef wrapper(x):")
    source = source.replace("kernel[(", "kernel_alias[(")
    assert not analyze(source)["diagnostics"]


def test_unknown_decorator_cannot_create_a_false_failure():
    source = SOURCE.replace("@tr.jit", "@replace_kernel\n@tr.jit").replace("B=128)", "B=96)")
    assert all(item.classification == Classification.INCONCLUSIVE
               for item in analyze(source)["diagnostics"])


def test_unreachable_launch_after_return_is_not_rejected():
    source = SOURCE.replace("    kernel[(", "    return y\n    kernel[(").replace("B=128)", "B=96)")
    assert all(item.classification == Classification.INCONCLUSIVE
               for item in analyze(source)["diagnostics"])


def test_input_storage_size_is_not_inferred_from_tensor_shape():
    source = SOURCE.replace("tl.store(Y + offsets, value, mask=offsets < N)",
                            "tl.store(X + offsets, value)")
    assert not analyze(source)["diagnostics"]
    assert analyze(source)["memory_safety"] == "NOT_ESTABLISHED"


@pytest.mark.parametrize("operation", ["sum", "max", "min", "argmax", "argmin"])
@pytest.mark.parametrize("axis", ["", ", axis=None"])
def test_reduction_default_flattens_all_dimensions(operation, axis):
    start = SOURCE.index("    offsets =")
    end = SOURCE.index("\ndef wrapper")
    source = SOURCE[:start] + (
        "    a = tl.zeros((16, 32), dtype=tl.float32)\n"
        f"    b = tl.{operation}(a{axis})\n    tl.store(Y, b)\n"
    ) + SOURCE[end:]
    assert not analyze(source)["diagnostics"]


@pytest.mark.parametrize("expression", [
    "tl.arange(0, 16) + tl.full((), value=16, dtype=tl.int32) - 16",
    "tl.arange(0, 16) + tl.full((), 256, dtype=tl.uint8)",
])
def test_full_keyword_value_and_narrowing_do_not_invent_out_of_bounds(expression):
    source = SOURCE.replace("tl.program_id(0) * B + tl.arange(0, B)", expression)
    assert not analyze(source)["diagnostics"]


@pytest.mark.parametrize("expression", [
    "tl.full((), 0, dtype=tl.uint8) - tl.full((), 1, dtype=tl.uint8)",
    "-tl.full((), 255, dtype=tl.uint8)",
    "tl.full((), -1, dtype=tl.int32) // 2",
    "tl.full((), 1, dtype=tl.int32) % -2",
], ids=["unsigned_wrap", "unsigned_negation", "signed_division", "signed_remainder"])
def test_typed_lane_arithmetic_does_not_invent_active_out_of_bounds(expression):
    start = SOURCE.index("    offsets =")
    end = SOURCE.index("\ndef wrapper")
    source = SOURCE[:start] + (
        f"    offset = {expression}\n    tl.store(Y + offset, 1)\n"
    ) + SOURCE[end:]
    source = source.replace("torch.empty((n,)", "torch.empty((256,)")
    result = analyze(source)
    assert all(item.classification != Classification.CONFIRMED for item in result["diagnostics"])


def test_float_lane_rounding_cannot_invent_an_active_mask():
    start = SOURCE.index("    offsets =")
    end = SOURCE.index("\ndef wrapper")
    source = SOURCE[:start] + '''    a = tl.full((), 16777216, dtype=tl.float32)
    b = tl.full((), 1, dtype=tl.float32)
    active = a + b != a
    tl.store(Y + 256, 1, mask=active)
''' + SOURCE[end:]
    source = source.replace("torch.empty((n,)", "torch.empty((256,)")
    assert not analyze(source)["diagnostics"]


@pytest.mark.parametrize("definition", [
    "def unrelated() -> mutate():\n    pass\n",
    "def unrelated(x: mutate(), /):\n    pass\n",
    "def unrelated(*, x: mutate()):\n    pass\n",
    "class Extra(torch.nn.Module):\n    def forward(self) -> mutate():\n        pass\n",
])
def test_annotation_side_effects_prevent_confirmed_binding_claims(definition):
    result = analyze(SOURCE.replace("B=128)", "B=96)") + definition)
    assert result["diagnostics"]
    assert all(item.classification == Classification.INCONCLUSIVE
               for item in result["diagnostics"])


def test_demanded_launch_features_do_not_use_transformer_engine_rules():
    source = SOURCE.replace("B=128)", "B=128, num_ctas=2)")
    result = analyze(source)
    assert {item["name"] for item in result["requirements"]["features"]} == {
        "jit", "num_ctas_cluster"}
    assert all(item["backend"] == "triton" for item in result["requirements"]["features"])


def test_static_stage_replaces_only_handled_triton_imports(tmp_path):
    code = tmp_path / "kernels.py"
    code.write_text(SOURCE + "\ndef stream():\n    return torch.cuda.Stream()\n")
    manifest = SimpleNamespace(
        candidate=SimpleNamespace(root=tmp_path, adapter="unused:Adapter", kind="triton"),
        target=SimpleNamespace(profile="unknown"),
        scenarios=SimpleNamespace(train_batch_sizes=[8]),
    )
    submission = {"kind": "triton", "code_files": [{"path": str(code)}],
                  "callable_files": {"kernels:wrapper": str(code), "kernels:kernel": str(code)},
                  "operators": {"custom": {
                      "backend": "triton", "implementation": "kernels:wrapper",
                      "inputs": [{"shape": [129], "dtype": "float32"}],
                      "triton": {"kernels": ["kernels:kernel"]},
                  }}}
    result = run_static_checks(manifest, resolved_submission=submission)
    gpu = [item for item in result.diagnostics if item.code == "GPU003"]
    assert [item.operation for item in gpu] == ["torch.cuda.Stream"]
    assert result.evidence["source_shapes"] == []
    assert result.evidence["triton"]["kernels"][0]["status"] == "PASS"
