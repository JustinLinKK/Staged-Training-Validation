import ast

import pytest
import torch

from model_preflight.checks.source.shapes import (
    Interpreter,
    Symbol,
    Tensor,
    Unsupported,
    analyze_shapes,
)


@pytest.mark.parametrize(('shape', 'args', 'kwargs'), [
    ((2, 3, 7, 9), [2], {}),
    ((3, 7, 9), [2], {}),
    ((0, 3, 7, 9), [2], {}),
    ((2, 3, 7, 9), [(2, 3)], {'stride': (2, 1), 'padding': (1, 1), 'dilation': (2, 1)}),
    ((2, 3, 7, 9), [3, 2, 1, 1, True, False], {}),
    ((1, 2, 4, 4), [2], {'stride': 3, 'padding': 1, 'ceil_mode': True, 'return_indices': False}),
    ((2, 3, 7, 9), [], {'kernel_size': 2, 'stride': None}),
])
def test_functional_max_pool2d_matches_cpu_shape(shape, args, kwargs):
    interpreter = Interpreter(ast.parse(''))
    result = interpreter.call(Symbol('torch.nn.functional.max_pool2d'),
                              [Tensor(shape), *args], kwargs, 1)
    reference = torch.nn.functional.max_pool2d(torch.zeros(shape), *args, **kwargs)
    assert result.shape == tuple(reference.shape)


def test_functional_max_pool2d_accepts_all_keyword_arguments():
    shape = (2, 3, 7, 9)
    kwargs = {'kernel_size': 3, 'stride': 2, 'padding': 1, 'dilation': 1,
              'ceil_mode': True, 'return_indices': False}
    interpreter = Interpreter(ast.parse(''))
    result = interpreter.call(Symbol('torch.nn.functional.max_pool2d'), [],
                              {'input': Tensor(shape), **kwargs}, 1)
    reference = torch.nn.functional.max_pool2d(input=torch.zeros(shape), **kwargs)
    assert result.shape == tuple(reference.shape)


@pytest.mark.parametrize(('args', 'kwargs'), [
    ([2], {'stride': 0}),
    ([True], {}),
    ([2], {'ceil_mode': 1}),
    ([2], {'return_indices': True}),
    ([2], {'kernel_size': 2}),
    ([2], {'bogus': 1}),
    ([2, None, 0, 1, False, False, 1], {}),
    ([], {}),
])
def test_functional_max_pool2d_unsupported_arguments_remain_unknown(args, kwargs):
    interpreter = Interpreter(ast.parse(''))
    with pytest.raises(Unsupported):
        interpreter.call(Symbol('torch.nn.functional.max_pool2d'),
                         [Tensor((2, 3, 7, 9)), *args], kwargs, 1)


@pytest.mark.parametrize(('width', 'expected'), [(36, 'PASS'), (35, 'FAIL')])
def test_functional_max_pool2d_preserves_downstream_shape_checks(width, expected):
    source = f'''
import torch
import torch.nn.functional as F
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear({width}, 1)
    def forward(self, x):
        return self.head(F.max_pool2d(x, 2).flatten(1))
class CandidateAdapter:
    def build_model(self, context):
        return Model()
    def build_train_batch(self, scenario, device):
        return torch.zeros(scenario['batch_size'], 3, 7, 9)
    def training_step(self, model, batch, context):
        return model(batch)
'''
    result = analyze_shapes(ast.parse(source), 'CandidateAdapter', {'batch_size': 2}, {'task': {}})
    assert result['status'] == expected
    if expected == 'FAIL':
        assert result['code'] == 'SHP002'
        with pytest.raises(RuntimeError, match='shapes cannot be multiplied'):
            pooled = torch.nn.functional.max_pool2d(torch.zeros(2, 3, 7, 9), 2).flatten(1)
            torch.nn.Linear(width, 1)(pooled)
