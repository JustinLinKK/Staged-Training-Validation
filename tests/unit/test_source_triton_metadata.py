"""Conservative PyTorch metadata rules used by mixed Triton references."""

import ast

import pytest
import torch

from model_preflight.checks.source.shapes import (
    Interpreter,
    ShapeError,
    Tensor,
    Unsupported,
    analyze_shapes,
)


def evaluate(expression, tensor=None):
    interpreter = Interpreter(ast.parse("import torch"))
    environment = interpreter.env | {"x": tensor or Tensor((2, 3), floating=True)}
    return interpreter.expr(ast.parse(expression, mode="eval").body, environment)


@pytest.mark.parametrize("expression", [
    "x.to(torch.float32)", "x.to(dtype=torch.float64)",
    "x.to('cpu', torch.float32, False, True)", "x.to(device='cpu', dtype=torch.int64)",
    "x.to(x.dtype)", "x.to(None)", "x.to('cpu')", "x.to(dtype=torch.bool)",
    "x.to(dtype=torch.float32, memory_format=torch.contiguous_format)",
    "x.t()", "x.transpose(0, 1)", "x.permute(1, 0)",
    "x.square().mean(-1, keepdim=True) + 0.001",
    "x.square().sum(-1, keepdim=True) + 0.001",
    "torch.arange(6, dtype=torch.float32)", "torch.tensor(0.9)",
    "torch.tensor([1, 2])", "torch.tensor([], dtype=torch.float32)",
    "torch.empty((2, 3), dtype=x.dtype)",
])
def test_dtype_metadata_matches_pytorch(expression):
    expected = eval(expression, {"torch": torch, "x": torch.ones(2, 3)})
    actual = evaluate(expression)
    assert actual.shape == tuple(expected.shape)
    assert actual.floating == expected.dtype.is_floating_point


@pytest.mark.parametrize("expression", [
    "x.to(torch.float32, dtype=torch.float64)", "x.to(torch.float32, device='cpu')",
    "x.to(torch.float32, 1)", "x.to(dtype=3)", "x.to(device=3)",
    "x.to('bad_device')", "x.to('cpu:bad')", "x.to(copy=1)",
    "x.to(memory_format=3)", "x.to(invalid=True)",
])
def test_invalid_conversion_arguments_remain_unknown(expression):
    with pytest.raises(Unsupported):
        evaluate(expression)
    with pytest.raises((TypeError, RuntimeError)):
        eval(expression, {"torch": torch, "x": torch.ones(2, 3)})


@pytest.mark.parametrize("expression", [
    "x.sqrt()", "(x.square().mean(-1, keepdim=True) + 0.001).sqrt()",
    "(x.square().sum(-1, keepdim=True) + 0.001).sqrt()",
    "torch.log_softmax(x, -1)", "torch.log_softmax(x, dim=1, dtype=torch.float64)",
    "x.log_softmax(-1)", "x.log_softmax(-1, torch.float64)",
    "torch.nn.functional.log_softmax(x, -1)",
    "torch.nn.functional.log_softmax(input=x, dim=-1, dtype=torch.float32)",
    "torch.nn.functional.layer_norm(x, (3,))",
    "torch.nn.functional.layer_norm(x, [2, 3], eps=0.001)",
    "torch.nn.functional.layer_norm(input=x, normalized_shape=(3,), weight=None, bias=None)",
])
def test_reference_operations_match_cpu_shapes_and_dtype(expression):
    expected = eval(expression, {"torch": torch, "x": torch.ones(2, 3)})
    actual = evaluate(expression)
    assert actual.shape == tuple(expected.shape)
    assert actual.floating == expected.dtype.is_floating_point


@pytest.mark.parametrize("expression", [
    "x.sqrt(1)", "x.sqrt(out=x)", "x.long().sqrt()",
    "x.to(torch.float8_e4m3fn).sqrt()", "x.sum(-1, wrong=True).sqrt()",
    "x.sum(True).sqrt()", "x.mean(-1, keepdim=1).sqrt()", "(x & x).sqrt()",
    "x.sum(-1, dtype=torch.int64).sqrt()", "torch.log_softmax(x)",
    "torch.log_softmax(x, 1, dim=1)", "torch.log_softmax(x, dim=True)",
    "torch.log_softmax(x.long(), -1)", "x.log_softmax(-1, dtype=torch.int64)",
    "torch.log_softmax(x, 1, out=x)",
    "torch.nn.functional.layer_norm(x, (3,), wrong=True)",
    "torch.nn.functional.layer_norm(x, (3,), normalized_shape=(3,))",
    "torch.nn.functional.layer_norm(x, (), eps=0.001)",
    "torch.nn.functional.layer_norm(x, (True,))",
    "torch.nn.functional.layer_norm(x, (3,), eps='0.001')",
    "torch.nn.functional.layer_norm(x.long(), (3,))",
    "torch.nn.functional.layer_norm(x, (3,), weight=torch.ones(3))",
])
def test_reference_operation_unproven_arguments_remain_unknown(expression):
    with pytest.raises(Unsupported):
        evaluate(expression)


@pytest.mark.parametrize("expression, code", [
    ("torch.log_softmax(x, 2)", "SHP001"),
    ("torch.log_softmax(x, -3)", "SHP001"),
    ("torch.nn.functional.layer_norm(x, (2,))", "SHP003"),
    ("torch.nn.functional.layer_norm(x, (1, 2, 3))", "SHP003"),
])
def test_reference_operation_shape_errors_match_cpu(expression, code):
    with pytest.raises(ShapeError) as caught:
        evaluate(expression)
    assert caught.value.code == code
    with pytest.raises((IndexError, RuntimeError)):
        eval(expression, {"torch": torch, "x": torch.ones(2, 3)})


@pytest.mark.parametrize("expression", [
    "torch.empty(40).as_strided((3, 4), (8, 2), 1)",
    "torch.empty(40).as_strided((3, 4), (0, 1), 1)",
    "torch.empty(40).as_strided((3, 4), (1, 3), 1)",
    "torch.empty(40).as_strided((3, 4), (4, 1), 3)",
    "torch.as_strided(torch.empty(40), (3, 4), (4, 1), 3)",
    "torch.empty(40).as_strided((3, 4), (4, 1), 3).as_strided((2, 2), (4, 1))",
    "torch.empty(40).as_strided((3, 4), (4, 1), 3).t().as_strided((2,), (1,))",
    "torch.empty(0).as_strided((0,), (1,), 100)",
    "torch.empty(1).as_strided((), ())",
    "torch.arange(40).as_strided((3, 4), (4, 1), 3)",
    "torch.tensor([1., 2., 3.]).as_strided((2,), (1,), 1)",
    "torch.empty(8).to(torch.float32).as_strided((2,), (1,), 0)",
])
def test_as_strided_uses_known_storage_extent(expression):
    expected = eval(expression, {"torch": torch})
    actual = evaluate(expression)
    assert actual.shape == tuple(expected.shape)
    assert actual.storage_offset == expected.storage_offset()
    assert actual.storage_size == expected.untyped_storage().nbytes() // expected.element_size()


@pytest.mark.parametrize("expression", [
    "torch.empty(8).as_strided((3, 4), (4, 1))",
    "torch.empty(8).as_strided((2,), (1,), 7)",
    "torch.empty(0).as_strided((), ())",
])
def test_as_strided_proven_out_of_bounds_matches_cpu(expression):
    with pytest.raises(ShapeError) as caught:
        evaluate(expression)
    assert caught.value.code == "SHP004"
    with pytest.raises(RuntimeError):
        eval(expression, {"torch": torch})


@pytest.mark.parametrize("expression", [
    "x.as_strided((2, 3), (3, 1))", "x.as_strided((2, 3), (3, 1), 0)",
    "torch.empty(8).as_strided((2,), (-1,))",
    "torch.empty(8).as_strided((2,), (1,), -1)",
    "torch.empty(8).as_strided((True,), (1,))",
    "torch.empty(8).as_strided((2,), (1, 2))",
    "torch.empty(8).as_strided((2,), (1,), 0, storage_offset=0)",
    "torch.empty(8).as_strided((2,), (1,), wrong=True)",
    "torch.empty(8).reshape(2, 4).as_strided((2,), (1,), 0)",
    "torch.empty(8)[1:].as_strided((2,), (1,))",
    "torch.empty().as_strided((), ())",
    "torch.empty(8, requires_grad=1).as_strided((2,), (1,))",
    "torch.empty(8, dtype=3).as_strided((2,), (1,))",
    "torch.randn(8, dtype=torch.int64).as_strided((2,), (1,))",
    "torch.empty(8).transpose(0, 0, 1).as_strided((2,), (1,))",
    "torch.empty(8).permute(0, wrong=True).as_strided((2,), (1,))",
    "torch.arange(8, dtype=torch.bool).as_strided((2,), (1,))",
    "torch.tensor([1., 2.], requires_grad=1).as_strided((2,), (1,))",
])
def test_as_strided_unproven_or_invalid_layout_remains_unknown(expression):
    with pytest.raises(Unsupported):
        evaluate(expression)


@pytest.mark.parametrize("statement", [
    "x += 1", "x[:] = torch.ones(2, 3)", "x.copy_(torch.ones(2, 3))",
    "torch.nn.functional.relu(x, inplace=True)", "torch.nn.ReLU(True)(x)",
    "torch.nn.Dropout(inplace=True)(x)", "torch.nn.init.constant_(x, 1)",
    "x.reshape(2, 3).copy_(torch.ones(2, 3))",
])
def test_writes_after_strided_views_require_alias_analysis(statement):
    interpreter = Interpreter(ast.parse("import torch"))
    source = "x = torch.empty(3).as_strided((2, 3), (0, 1))\n" + statement
    with pytest.raises(Unsupported, match="alias analysis"):
        interpreter.block(ast.parse(source).body, interpreter.env)


@pytest.mark.parametrize("expression", [
    "x.to(torch.float32)", "x.sqrt()", "torch.log_softmax(x, -1)",
    "torch.nn.functional.layer_norm(x, (3,))",
    "torch.empty(40).as_strided((2, 3), (3, 1), 1)",
])
def test_new_rules_preserve_downstream_shape_rejections(expression):
    source = f"""import torch
class CandidateAdapter:
    def build_model(self, context): return torch.nn.Identity()
    def build_train_batch(self, scenario, device):
        return torch.ones(2, 3, dtype=torch.float32)
    def training_step(self, model, batch, context):
        x = batch
        return model(({expression}).reshape(99))
"""
    result = analyze_shapes(ast.parse(source), "CandidateAdapter", {}, {"task": {}})
    assert result["status"] == "FAIL", result
    assert result["code"] == "SHP004", result


@pytest.mark.parametrize("stride, offset", [(0, 0), (1, 0), (2, 1), (5, 3)])
@pytest.mark.parametrize("scalar", ["0.9", "torch.tensor(0.9)",
                                  "torch.nn.Parameter(torch.tensor(0.9))"])
@pytest.mark.parametrize("conversion", ["", ".to(torch.float32)", ".to(torch.int32)"])
def test_declared_strided_vector_multiply_has_fresh_bounded_storage(stride, offset, scalar,
                                                                 conversion):
    expression = f"(x[0] * {scalar}){conversion}.as_strided((2, 3), (3, 1), 1)"
    actual = evaluate(expression, Tensor((1, 8), floating=True, strided=True))
    raw = torch.ones(44).as_strided((1, 8), (0, stride), offset)
    expected = eval(expression, {"torch": torch, "x": raw})
    assert actual.shape == tuple(expected.shape)
    assert actual.storage_offset == expected.storage_offset() == 1
    assert actual.storage_size == 8
    assert expected.untyped_storage().nbytes() // expected.element_size() == 8


@pytest.mark.parametrize("expression", [
    "x[0].as_strided((2, 3), (3, 1), 0)",
    "x[0].to(torch.float32).as_strided((2, 3), (3, 1), 0)",
    "(x + 0.9).as_strided((2, 3), (3, 1), 0)",
    "(x * x).as_strided((2, 3), (3, 1), 0)",
])
def test_strided_declaration_alone_does_not_invent_storage_bounds(expression):
    with pytest.raises(Unsupported):
        evaluate(expression, Tensor((1, 8), floating=True, strided=True))


def test_undeclared_vector_multiply_does_not_invent_a_dense_layout():
    expression = "(x[0] * torch.tensor(0.9)).to(torch.float32).as_strided((2, 3), (3, 1), 1)"
    with pytest.raises(Unsupported, match="storage bounds"):
        evaluate(expression, Tensor((1, 8), floating=True))


def test_fresh_vector_allocation_still_rejects_out_of_bounds_view():
    expression = "(x[0] * torch.tensor(0.9)).to(torch.float32).as_strided((2, 3), (3, 1), 3)"
    with pytest.raises(ShapeError) as caught:
        evaluate(expression, Tensor((1, 8), floating=True, strided=True))
    assert caught.value.code == "SHP004"


@pytest.mark.parametrize("expression", [
    "torch.tensor([1., 2.]).requires_grad_()",
    "torch.tensor([1., 2.]).requires_grad_(True)",
    "torch.tensor([1., 2.]).requires_grad_(requires_grad=False)",
    "torch.nn.Parameter(torch.tensor(1.)).requires_grad_(False)",
    "torch.nn.Parameter(torch.tensor(1), False).requires_grad_(False)",
    "(torch.arange(6, dtype=torch.float32) * 0.1).reshape(2, 3).requires_grad_(True)",
    "torch.arange(6).reshape(2, 3).requires_grad_(False)",
])
def test_proven_leaf_gradient_setters_match_pytorch(expression):
    expected = eval(expression, {"torch": torch})
    actual = evaluate(expression)
    assert actual.shape == tuple(expected.shape)
    assert actual.requires_grad is expected.requires_grad
    assert actual.leaf is expected.is_leaf is True


@pytest.mark.parametrize("flag", [False, True])
def test_unresolved_tensor_gradient_flag_is_safe_on_a_proven_floating_leaf(flag):
    expression = ("(torch.arange(6, dtype=torch.float32) * 0.1).reshape(2, 3)"
                  ".requires_grad_(x.requires_grad)")
    expected = eval(expression, {"torch": torch, "x": torch.ones(2, 3, requires_grad=flag)})
    actual = evaluate(expression, Tensor((2, 3), floating=True, strided=True))
    assert actual.shape == tuple(expected.shape)
    assert actual.requires_grad is None
    assert actual.leaf is True


@pytest.mark.parametrize("expression", [
    "x.requires_grad_(True)",
    "torch.tensor([1., 2.]).requires_grad_(1)",
    "torch.tensor([1., 2.]).requires_grad_('yes')",
    "torch.tensor([1., 2.]).requires_grad_(True, requires_grad=True)",
    "torch.tensor([1., 2.]).requires_grad_(flag=True)",
    "torch.tensor([1., 2.]).requires_grad_(x.unknown_flag)",
    "torch.tensor([1, 2]).requires_grad_(True)",
    "torch.tensor([1, 2]).requires_grad_(x.requires_grad)",
    "torch.tensor([1., 2.]).requires_grad_(x.requires_grad)",
    "(torch.nn.Parameter(torch.tensor(1.)) * 2).requires_grad_(False)",
    "torch.arange(3, requires_grad=True).requires_grad_(False)",
    "torch.arange(3, dtype=torch.float32, device=3).requires_grad_(True)",
    "torch.tensor([1.], device='unknown').requires_grad_(True)",
    "torch.tensor([1.], dtype=3).requires_grad_(False)",
    "torch.tensor([1.]).to(torch.bad_dtype).to(torch.int32).requires_grad_(False)",
    "torch.empty(3, invalid=True).to(torch.int32).requires_grad_(False)",
    "torch.nn.Parameter(torch.ones(3, dtype=torch.float32, invalid=True)).requires_grad_(False)",
])
def test_unproven_leaf_or_invalid_gradient_setters_remain_unknown(expression):
    with pytest.raises(Unsupported):
        evaluate(expression)


def test_unknown_tensor_gradient_flag_cannot_choose_a_static_branch():
    interpreter = Interpreter(ast.parse("import torch"))
    source = "if x.requires_grad:\n    y = torch.ones(1)\n"
    with pytest.raises(Unsupported, match="data-dependent condition"):
        interpreter.block(ast.parse(source).body,
                          interpreter.env | {"x": Tensor((2, 3), floating=True, strided=True)})


def test_inference_tensor_gradient_setter_remains_unknown():
    interpreter = Interpreter(ast.parse("import torch"))
    source = ("with torch.inference_mode():\n    x = torch.tensor([1.])\n"
              "x.requires_grad_(True)\n")
    with pytest.raises(Unsupported, match="requires_grad_"):
        interpreter.block(ast.parse(source).body, interpreter.env)


@pytest.mark.parametrize("alias", ["x.reshape(1)", "x.to(torch.float32)"])
@pytest.mark.parametrize("use", ["if y.requires_grad:\n    z = torch.ones(1)\n",
                                 "(y * 2).requires_grad_(False)\n"])
def test_gradient_mutation_does_not_leave_usable_stale_alias_metadata(alias, use):
    interpreter = Interpreter(ast.parse("import torch"))
    source = (f"x = torch.tensor([1.])\ny = {alias}\nx.requires_grad_(True)\n" + use)
    with pytest.raises(Unsupported):
        interpreter.block(ast.parse(source).body, interpreter.env)


@pytest.mark.parametrize("mutation", ["x.copy_(y)", "x += y", "x[:] = y", "x[x > 0] = y"])
@pytest.mark.parametrize("use", ["x.requires_grad_(False)",
                                 "if alias.requires_grad:\n    z = torch.ones(1)"])
def test_data_mutation_invalidates_gradient_facts_for_all_aliases(mutation, use):
    prefix = ("x = torch.tensor([1.])\nalias = x.reshape(1)\n"
              "y = torch.tensor(2., requires_grad=True)\n" + mutation + "\n")
    actual = {"torch": torch}
    exec(prefix, actual)
    assert actual["x"].requires_grad and actual["alias"].requires_grad
    assert not actual["x"].is_leaf
    if use.startswith("x.requires_grad_"):
        with pytest.raises(RuntimeError, match="leaf variables"):
            exec(use, actual)
    interpreter = Interpreter(ast.parse("import torch"))
    with pytest.raises(Unsupported):
        interpreter.block(ast.parse(prefix + use).body, interpreter.env)


@pytest.mark.parametrize("mutation", ["x.copy_(y)", "x += y", "x[:] = y", "x[x > 0] = y"])
def test_data_mutation_without_gradient_metadata_queries_keeps_shape_support(mutation):
    source = f'''import torch
class CandidateAdapter:
    def build_model(self, context): return torch.nn.Identity()
    def build_train_batch(self, scenario, device): return torch.ones(1)
    def training_step(self, model, batch, context):
        x = torch.tensor([1.])
        y = torch.tensor(2., requires_grad=True)
        {mutation}
        return model(x)
'''
    result = analyze_shapes(ast.parse(source), "CandidateAdapter", {}, {"task": {}})
    assert result["status"] == "PASS", result
    assert result["output_shape"] == [1]
