"""Packed-sequence utilities are unsupported metadata operations, not layers."""

import ast

import pytest

from model_preflight.checks.source.shapes import Interpreter, Symbol, Tensor, Unsupported


@pytest.mark.parametrize("operation", ["pack_padded_sequence", "pad_packed_sequence"])
def test_packed_utilities_do_not_construct_fake_layer_metadata(operation):
    interpreter = Interpreter(ast.parse(""))
    with pytest.raises(Unsupported, match="packed-sequence metadata is not modeled"):
        interpreter.call(Symbol(f"torch.nn.utils.rnn.{operation}"),
                         [Tensor((2, 4, 3))], {"batch_first": True}, 1)
    assert interpreter.operations == 0
