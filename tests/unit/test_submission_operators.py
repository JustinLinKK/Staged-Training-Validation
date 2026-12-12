import copy

import pytest
import torch

from model_preflight.execution.submission_operators import (
    OperatorCoverageIncomplete,
    build_operators,
    finish_operator_checks,
    operator_metadata,
)


@pytest.fixture(autouse=True)
def no_cuda_initialization(monkeypatch):
    assert not torch.cuda.is_initialized()
    monkeypatch.setattr(torch.cuda, "_lazy_init",
                        lambda: pytest.fail("CUDA must remain unexecuted"))
    monkeypatch.setattr(torch._C, "_cuda_init", lambda: pytest.fail("CUDA must remain unexecuted"))
    yield
    assert not torch.cuda.is_initialized()


@pytest.fixture
def declaration():
    return {"implementation": "cuda_operator:operation", "cpu_reference": "reference:operation",
            "inputs": [{"shape": [None, 3], "dtype": "float32"}], "gradient_inputs": [0],
            "metadata": {"output_like": 0}}


def bind(declaration, function):
    evidence = {}
    operators = build_operators({"custom": declaration}, {"operator:custom": function}, evidence,
                                mode="cpu_reference")
    return operators["custom"], evidence


def test_reference_runs_real_surrounding_backward_and_records_its_scope(declaration):
    reference, evidence = bind(declaration, lambda x: x.square())
    value = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_()
    output = reference(value)
    output.mean().backward()
    torch.testing.assert_close(value.grad, value.detach() * (2 / value.numel()))
    finish_operator_checks({"custom": declaration}, evidence)
    receipt = evidence["operators"][0]
    assert receipt["numerical_execution"] is True
    assert receipt["observed_input_gradients"] == [0]
    assert receipt["implementation_execution"] == receipt["cuda_execution"] == "NOT_RUN"
    assert receipt["cuda_equivalence"] == "NOT_ESTABLISHED"
    assert receipt["cpu_reference"] == declaration["cpu_reference"]


def test_detached_reference_records_missing_input_gradient_without_quality_gate(declaration):
    reference, evidence = bind(declaration, lambda x: x.detach().requires_grad_())
    value = torch.ones(2, 3, requires_grad=True)
    output = reference(value)
    (output.sum() + value.sum()).backward()
    assert value.grad is not None
    finish_operator_checks({"custom": declaration}, evidence)
    assert evidence["operators"][-1]["observed_input_gradients"] == []


def test_missing_operator_call_blocks_but_backward_coverage_is_recorded_only(declaration):
    reference, evidence = bind(declaration, lambda x: x.square())
    with pytest.raises(OperatorCoverageIncomplete, match="was not exercised"):
        finish_operator_checks({"custom": declaration}, evidence)
    reference(torch.ones(2, 3, requires_grad=True))
    finish_operator_checks({"custom": declaration}, evidence)
    assert evidence["operators"][-1]["observed_input_gradients"] == []


def test_no_grad_input_keeps_the_executed_reference_interface(declaration):
    reference, evidence = bind(declaration, lambda x: x.square())
    output = reference(torch.ones(2, 3))
    assert output.shape == (2, 3)
    finish_operator_checks({"custom": declaration}, evidence)
    assert evidence["operators"][0]["observed_input_gradients"] == []


@pytest.mark.parametrize("requires_grad", [False, True])
def test_no_grad_validation_after_training_preserves_backward_evidence(declaration, requires_grad):
    reference, evidence = bind(declaration, lambda x: x.square())
    reference(torch.ones(2, 3, requires_grad=True)).sum().backward()
    with torch.no_grad():
        output = reference(torch.ones(2, 3, requires_grad=requires_grad))
    assert not output.requires_grad
    finish_operator_checks({"custom": declaration}, evidence)
    training, validation = evidence["operators"]
    assert training["grad_enabled"] is True
    assert training["observed_input_gradients"] == [0]
    assert validation["grad_enabled"] is False
    assert validation["observed_input_gradients"] == []
    assert validation["numerical_execution"] is True
    assert validation["required_input_gradients"] == [0]


def test_no_grad_calls_record_absent_backward_without_quality_gate(declaration):
    reference, evidence = bind(declaration, lambda x: x.square())
    with torch.no_grad():
        reference(torch.ones(2, 3))
    finish_operator_checks({"custom": declaration}, evidence)
    assert evidence["operators"][-1]["observed_input_gradients"] == []


def test_validation_keeps_per_call_backward_evidence(declaration):
    reference, evidence = bind(declaration, lambda x: x.square())
    reference(torch.ones(2, 3, requires_grad=True)).sum().backward()
    reference(torch.ones(2, 3, requires_grad=True))
    with torch.no_grad():
        reference(torch.ones(2, 3))
    finish_operator_checks({"custom": declaration}, evidence)
    assert evidence["operators"][-1]["observed_input_gradients"] == []


def test_each_declared_operator_requires_its_own_executed_reference(declaration):
    declarations = {"trained": declaration, "validation_only": declaration}
    evidence = {}
    operators = build_operators(declarations, {
        "operator:trained": lambda x: x.square(),
        "operator:validation_only": lambda x: x.square(),
    }, evidence, mode="cpu_reference")
    operators["trained"](torch.ones(2, 3, requires_grad=True)).sum().backward()
    with pytest.raises(OperatorCoverageIncomplete, match="validation_only.*was not exercised"):
        finish_operator_checks(declarations, evidence)
    with torch.no_grad():
        operators["validation_only"](torch.ones(2, 3))
    finish_operator_checks(declarations, evidence)
    assert evidence["operators"][-1]["observed_input_gradients"] == []


@pytest.mark.parametrize("function", [lambda x: x[:, :2], lambda x: x.add_(1)])
def test_no_grad_validation_retains_metadata_and_mutation_checks(declaration, function):
    reference, _ = bind(declaration, function)
    with torch.no_grad(), pytest.raises(ValueError):
        reference(torch.ones(2, 3))


def test_no_grad_is_sufficient_when_no_backward_is_declared(declaration):
    declaration["gradient_inputs"] = []
    reference, evidence = bind(declaration, lambda x: x.square())
    with torch.no_grad():
        reference(torch.ones(2, 3))
    finish_operator_checks({"custom": declaration}, evidence)


@pytest.mark.parametrize("value", [
    torch.ones(2, 3, dtype=torch.float64), torch.ones(2, 4), torch.ones(3),
    torch.ones(2, 3, device="meta"), [1, 2, 3],
])
def test_input_constraints_reject_before_reference_execution(declaration, value):
    reference, _ = bind(declaration, lambda x: pytest.fail("must not execute reference"))
    with pytest.raises(ValueError):
        reference(value)


def test_only_declared_positional_signature_is_supported(declaration):
    reference, _ = bind(declaration, lambda x: pytest.fail("must not execute reference"))
    with pytest.raises(ValueError, match="exactly the declared"):
        reference()
    with pytest.raises(TypeError):
        reference(x=torch.ones(2, 3))


@pytest.mark.parametrize("function", [
    lambda x: {"output": x}, lambda x: x.to("meta"),
    lambda x: x[:, :2], lambda x: x.double(),
])
def test_output_must_be_real_and_agree_with_declared_metadata(declaration, function):
    reference, _ = bind(declaration, function)
    with pytest.raises(ValueError):
        reference(torch.ones(2, 3, requires_grad=True))


def test_reference_input_mutation_is_not_permitted(declaration):
    def mutate(value):
        with torch.no_grad():
            value.add_(1)
        return value

    reference, _ = bind(declaration, mutate)
    with pytest.raises(ValueError, match="must not mutate"):
        reference(torch.ones(2, 3, requires_grad=True))


def test_reference_backward_runtime_error_is_not_suppressed(declaration):
    reference, _ = bind(declaration, lambda x: x.detach())
    output = reference(torch.ones(2, 3, requires_grad=True))
    with pytest.raises(RuntimeError, match="does not require grad"):
        output.sum().backward()


def test_nonfinite_reference_gradients_are_not_a_quality_gate(declaration):
    reference, evidence = bind(declaration, lambda x: x.sqrt())
    value = torch.zeros(2, 3, requires_grad=True)
    reference(value).sum().backward()
    assert torch.isinf(value.grad).all()
    finish_operator_checks({"custom": declaration}, evidence)
    assert evidence["operators"][0]["observed_input_gradients"] == [0]


@pytest.mark.parametrize("rows", [2, 7])
def test_metadata_is_input_derived_and_never_numerical_execution(declaration, rows):
    output = operator_metadata(declaration, torch.empty(rows, 3, device="meta"))
    assert output.shape == (rows, 3) and output.dtype is torch.float32
    assert output.device.type == "meta"
    with pytest.raises(OperatorCoverageIncomplete, match="was not exercised"):
        finish_operator_checks({"custom": declaration}, {})
    with pytest.raises(ValueError):
        operator_metadata(declaration, torch.empty(rows, 3))


def test_training_binds_exact_implementation_without_reference_wrapping(declaration):
    function = object()
    evidence = {}
    operators = build_operators({"custom": declaration}, {"operator:custom": function}, evidence,
                                mode="implementation")
    assert operators == {"custom": function}
    assert evidence == {}


def test_each_input_edge_records_observed_backward_without_quality_gate(declaration):
    declaration = copy.deepcopy(declaration)
    declaration["inputs"] *= 2
    declaration["gradient_inputs"] = [0, 1]
    reference, evidence = bind(declaration, lambda x, y: x * y.detach())
    value = torch.ones(2, 3, requires_grad=True)
    reference(value, value).sum().backward()
    assert evidence["operators"][0]["observed_input_gradients"] == [0]
    finish_operator_checks({"custom": declaration}, evidence)
