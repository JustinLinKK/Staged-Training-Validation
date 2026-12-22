import ast

import pytest
import torch

from model_preflight.checks.source.shapes import analyze_shapes

SOURCE = '''
import nonexistent_cuda_package
from torch import nn
import torch

class Model(nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.conv = nn.Conv2d(1, width, 3, padding=1)
        self.head = nn.Linear(width * 2, 1)

    def forward(self, x):
        x = self.conv(x)
        x = torch.cat([x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))], dim=1)
        return self.head(x)

class CandidateAdapter:
    def build_model(self, context):
        return Model()
    def build_train_batch(self, scenario, device):
        return torch.zeros(scenario['batch_size'], *scenario['input_shape'])
    def training_step(self, model, batch, context):
        return model(batch)
'''


def analyze(source=SOURCE, batch=2):
    return analyze_shapes(ast.parse(source), 'CandidateAdapter',
                          {'batch_size': batch, 'input_shape': [1, 8, 8]}, {'task': {}})


@pytest.mark.parametrize('batch', [1, 2, 16])
def test_shape_analysis_never_imports_candidate_and_uses_actual_layer_width(batch):
    assert analyze(batch=batch)['output_shape'] == [batch, 1]
    broken = analyze(SOURCE.replace('width * 2, 1', 'width, 1'), batch)
    assert broken['status'] == 'FAIL'
    assert broken['code'] == 'SHP002'
    assert '8' in broken['message']


@pytest.mark.parametrize('expression', ['external_transform(x)', 'x.nonzero()',
                                       'torch.arange(5, 0)',
                                       'x if x.sum() > 0 else x[:, :1]'])
def test_unknown_values_and_branches_do_not_produce_shape_passes(expression):
    result = analyze(SOURCE.replace('x = self.conv(x)', f'x = {expression}'))
    assert result['status'] == 'UNKNOWN'


def test_unreachable_faulty_class_does_not_reject_candidate():
    unused = SOURCE.replace('class Model(', 'class Unused(').split('class CandidateAdapter:')[0]
    assert analyze(unused.replace('width * 2, 1', 'width, 1') + SOURCE)['status'] == 'PASS'


def test_cuda_target_branch_is_analyzed_without_cuda_execution():
    source = SOURCE.replace('return self.head(x)',
                            'if torch.cuda.is_available():\n'
                            '            x = x[:, :1]\n'
                            '        return self.head(x)')
    assert analyze(source)['code'] == 'SHP002'


@pytest.mark.parametrize(('expression', 'code'), [
    ('x.reshape(2, 3)', 'SHP004'), ('x + torch.zeros(3, 7)', 'SHP003'),
    ('x @ torch.zeros(3, 1)', 'SHP002'),
])
def test_shape_constraints_detect_real_operator_mismatches(expression, code):
    assert analyze(SOURCE.replace('return self.head(x)', f'return {expression}'))['code'] == code


UNARY_SOURCE = SOURCE.replace("*scenario['input_shape'])",
                              "*scenario['input_shape'], dtype=torch.float32)")


@pytest.mark.parametrize('expression,operation', [
    ('x.tanh()', torch.tanh), ('torch.sin(x)', torch.sin), ('torch.cos(x)', torch.cos),
    ('torch.log1p(x)', torch.log1p), ('x.expm1()', torch.expm1), ('torch.erf(x)', torch.erf),
    ('torch.rsqrt(x)', torch.rsqrt), ('x.exp()', torch.exp), ('torch.exp2(x)', torch.exp2),
    ('torch.sinh(x)', torch.sinh), ('x.asinh()', torch.asinh), ('torch.atan(x)', torch.atan),
    ('x.log2()', torch.log2), ('x.neg()', torch.neg), ('torch.cosh(x)', torch.cosh),
    ('torch.nn.functional.leaky_relu(x)', torch.nn.functional.leaky_relu),
    ('torch.nn.functional.leaky_relu(input=x, negative_slope=0.2, inplace=False)',
     lambda x: torch.nn.functional.leaky_relu(x, negative_slope=0.2)),
    ('torch.nn.functional.leaky_relu(x, 0.2, False)',
     lambda x: torch.nn.functional.leaky_relu(x, negative_slope=0.2)),
    ('torch.nn.functional.elu(x)', torch.nn.functional.elu),
    ('torch.nn.functional.elu(input=x, alpha=0.8, inplace=False)',
     lambda x: torch.nn.functional.elu(x, alpha=0.8)),
    ('torch.nn.functional.elu(x, 0.8, False)',
     lambda x: torch.nn.functional.elu(x, alpha=0.8)),
    ('torch.nn.functional.hardswish(input=x, inplace=False)', torch.nn.functional.hardswish),
    ('torch.nn.functional.mish(x, False)', torch.nn.functional.mish),
    ('torch.nn.functional.relu6(x, inplace=False)', torch.nn.functional.relu6),
    ('torch.nn.functional.softsign(input=x)', torch.nn.functional.softsign),
])
@pytest.mark.parametrize(('shape', 'dtype'), [
    ((), torch.float16), ((0,), torch.bfloat16),
    ((2, 3, 4), torch.float32), ((2, 3), torch.float64),
])
def test_floating_unary_shapes_match_pytorch_without_reusing_storage(
    expression, operation, dtype, shape,
):
    from model_preflight.checks.source.shapes import Interpreter, Tensor

    interpreter = Interpreter(ast.parse('import torch'))
    tensor = Tensor(shape, floating=True, strided=True, requires_grad=False, leaf=True,
                    storage_size=48, storage_offset=1)
    result = interpreter.expr(ast.parse(expression, mode='eval').body,
                              {**interpreter.env, 'x': tensor})
    expected = operation(torch.zeros(shape, dtype=dtype))
    assert result.shape == tuple(expected.shape)
    assert result.floating == expected.dtype.is_floating_point is True
    assert result is not tensor
    assert result.storage_size is None and result.storage_offset is None


@pytest.mark.parametrize('expression', [
    'x.tanh()', 'torch.sin(x)', 'torch.cos(x)', 'torch.sin(input=x)', 'torch.cos(input=x)',
    'torch.flip(x, dims=(-1,))', 'x.flip([0])', 'torch.roll(x, shifts=1, dims=-1)',
    'x.roll(-2, 0)', 'torch.roll(x, 3)', 'x.roll(shifts=(1,), dims=(-1,))',
])
def test_floating_unary_propagation_retains_downstream_shape_errors(expression):
    source = UNARY_SOURCE.replace('x = self.conv(x)', f'x = {expression}\n        x = self.conv(x)')
    assert analyze(source)['output_shape'] == [2, 1]
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('name', ['leaky_relu', 'elu', 'hardswish', 'mish', 'relu6', 'softsign'])
def test_functional_activation_aliases_retain_downstream_shape_errors(name):
    source = f'from torch.nn.functional import {name} as activation\n' + UNARY_SOURCE
    source = source.replace('x = self.conv(x)',
                            'x = activation(input=x)\n        x = self.conv(x)')
    assert analyze(source)['output_shape'] == [2, 1]
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'
    shadowed = source.replace(f'from torch.nn.functional import {name} as activation',
                              f'from unrelated import {name} as activation')
    assert analyze(shadowed)['status'] == 'UNKNOWN'


@pytest.mark.parametrize(('expression', 'shape'), [
    ('torch.flip(x, dims=(-1,))', (2, 3)), ('x.flip([0])', (2, 3)),
    ('torch.flip(input=x, dims=(0, 1))', (0, 3)), ('x.flip(0, -1)', (2, 3)),
    ('x.flip(dims=[])', (2, 3)), ('torch.flip(x, (0,))', ()), ('x.flip(-1)', ()),
    ('torch.roll(x, shifts=1, dims=-1)', (2, 3)), ('x.roll(-2, 0)', (2, 3)),
    ('torch.roll(input=x, shifts=3)', (2, 3)),
    ('x.roll(shifts=(1,), dims=(-1,))', (0, 3)),
    ('torch.roll(x, (1, 2), (0, 0))', (2, 3)), ('x.roll([1, 2], [0, -2])', (2, 3)),
    ('torch.roll(x, 1)', ()), ('x.roll((1,), ())', ()), ('x.roll(1, None)', ()),
])
@pytest.mark.parametrize('dtype', [torch.float32, torch.int64])
def test_flip_and_roll_shapes_match_pytorch_with_fresh_metadata(expression, shape, dtype):
    from model_preflight.checks.source.shapes import Interpreter, Tensor

    interpreter = Interpreter(ast.parse('import torch'))
    tensor = Tensor(shape, floating=dtype.is_floating_point, strided=True, requires_grad=False,
                    leaf=True, storage_size=48, storage_offset=1)
    result = interpreter.expr(ast.parse(expression, mode='eval').body,
                              {**interpreter.env, 'x': tensor})
    expected = eval(expression, {'torch': torch, 'x': torch.zeros(shape, dtype=dtype)})
    assert result.shape == tuple(expected.shape)
    assert result.floating == expected.dtype.is_floating_point
    assert result is not tensor
    assert result.storage_size is None and result.storage_offset is None


@pytest.mark.parametrize('expression', [
    'torch.flip()', 'torch.flip(x)', 'torch.flip(0.5, (0,))', 'torch.flip(x, 0)',
    'torch.flip(x, (0,), dims=(0,))', 'torch.flip(x, (0,), input=x)',
    'torch.flip(x, (0,), out=x)', 'torch.flip(x, (0, 0))', 'x.flip(0, -2)',
    'x.flip()', 'x.flip(dims=0)', 'x.flip((True,))', 'x.flip((2,))', 'x.flip((-3,))',
    'x.flip((0,), dims=(0,))', 'x.flip((0,), (1,))', 'x.flip_((0,))',
    'torch.roll(x)', 'torch.roll(x, 1, 0, 1)', 'torch.roll(x, 1, shifts=1)',
    'torch.roll(x, 1, 0, dims=0)', 'torch.roll(x, 1, input=x)',
    'torch.roll(x, 1, out=x)', 'torch.roll(x, (), ())', 'torch.roll(x, (1, 2))',
    'x.roll(1, (0, 1))', 'x.roll(True, 0)', 'x.roll(1.5)', 'x.roll(2**63)',
    'x.roll(1, True)', 'x.roll(1, 2)', 'x.roll(1, -3)', 'x.roll(external_shift)',
    'torch.roll(x.sum(), 1, 0)', 'x.roll_(1)',
])
def test_flip_and_roll_unsupported_forms_remain_unknown(expression):
    from model_preflight.checks.source.shapes import Interpreter, Tensor, Unsupported

    interpreter = Interpreter(ast.parse('import torch'))
    with pytest.raises(Unsupported):
        interpreter.expr(ast.parse(expression, mode='eval').body,
                         {**interpreter.env, 'x': Tensor((2, 3), floating=True)})


@pytest.mark.parametrize('expression', [
    'x.tanh()', 'torch.sin(x)', 'torch.cos(x)',
    'torch.log1p(x)', 'x.expm1()', 'torch.erf(x)', 'torch.rsqrt(x)', 'x.exp()', 'torch.exp2(x)',
    'torch.sinh(x)', 'x.asinh()', 'torch.atan(x)', 'x.log2()', 'x.neg()', 'torch.cosh(x)',
    'torch.nn.functional.leaky_relu(x)', 'torch.nn.functional.elu(x)',
    'torch.nn.functional.hardswish(x)', 'torch.nn.functional.mish(x)',
    'torch.nn.functional.relu6(x)', 'torch.nn.functional.softsign(x)',
])
@pytest.mark.parametrize('floating', [False, None])
def test_unary_unmodeled_dtype_promotion_remains_unknown(expression, floating):
    from model_preflight.checks.source.shapes import Interpreter, Tensor, Unsupported

    interpreter = Interpreter(ast.parse('import torch'))
    with pytest.raises(Unsupported, match='known floating dtype'):
        interpreter.expr(ast.parse(expression, mode='eval').body,
                         {**interpreter.env, 'x': Tensor((2, 3), floating=floating)})


@pytest.mark.parametrize('expression', [
    'x.tanh(1)', 'x.tanh(input=x)', 'x.tanh(out=x)', 'x.tanh_()',
    'torch.sin()', 'torch.cos(0.5)', 'torch.sin(x, x)', 'torch.cos(x, input=x)',
    'torch.sin(input=x, input=x)',
    'torch.sin(x, out=x)', 'torch.cos(x, out=None)',
    'torch.sin(x, dtype=torch.float32)', 'torch.cos(x, inplace=True)',
    'torch.log1p(x, out=x)', 'torch.erf(0.5)', 'torch.rsqrt(x, x)', 'torch.exp2(x, input=x)',
    'x.exp(1)', 'x.expm1(out=x)', 'x.exp_()', 'x.expm1_()',
    'torch.sinh(x, out=x)', 'torch.atan(0.5)', 'torch.cosh(x, x)', 'x.asinh(1)',
    'x.log2(out=x)', 'x.neg(input=x)', 'x.neg_()', 'x.log2_()',
    'torch.nn.functional.leaky_relu()', 'torch.nn.functional.leaky_relu(0.5)',
    'torch.nn.functional.leaky_relu(x, 0.2, False, 0)',
    'torch.nn.functional.leaky_relu(x, input=x)',
    'torch.nn.functional.leaky_relu(x, 0.2, negative_slope=0.1)',
    'torch.nn.functional.leaky_relu(x, negative_slope=None)',
    'torch.nn.functional.leaky_relu(x, negative_slope=True)',
    'torch.nn.functional.leaky_relu(x, negative_slope=x)',
    'torch.nn.functional.leaky_relu(x, negative_slope=1e309)',
    'torch.nn.functional.leaky_relu(x, inplace=True)',
    'torch.nn.functional.leaky_relu(x, 0.2, True)',
    'torch.nn.functional.elu(x, alpha="0.8")',
    'torch.nn.functional.elu(x, 0.8, alpha=0.8)',
    'torch.nn.functional.elu(x, 0.8, False, inplace=False)',
    'torch.nn.functional.elu(x, alpha=external_alpha)',
    'torch.nn.functional.elu(x, alpha=1e309)',
    'torch.nn.functional.elu(x, inplace=True)', 'torch.nn.functional.elu(x, 0.8, True)',
    'torch.nn.functional.hardswish(x, True)',
    'torch.nn.functional.hardswish(x, inplace=external_flag)',
    'torch.nn.functional.hardswish(x, inplace=0)',
    'torch.nn.functional.mish(x, inplace=True)',
    'torch.nn.functional.mish(x, False, inplace=False)',
    'torch.nn.functional.relu6(x, inplace=True)', 'torch.nn.functional.relu6(x, out=x)',
    'torch.nn.functional.softsign(x, inplace=False)', 'torch.nn.functional.softsign(x, x)',
    'torch.nn.functional.softsign(input=x, input=x)',
    'torch.nn.functional.softsign(x, dtype=torch.float32)',
    'torch.nn.functional.leaky_relu_(x)', 'torch.nn.functional.elu_(x)',
])
def test_unary_invalid_overloads_and_mutating_forms_remain_unknown(expression):
    source = UNARY_SOURCE.replace('x = self.conv(x)', f'x = {expression}\n        x = self.conv(x)')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('name', ['sin', 'cos', 'expm1', 'asinh', 'log2', 'neg'])
def test_unary_function_alias_is_resolved_without_accepting_shadowed_exports(name):
    source = f'from torch import {name} as wave\n' + UNARY_SOURCE
    source = source.replace('x = self.conv(x)', 'x = wave(input=x)\n        x = self.conv(x)')
    assert analyze(source)['output_shape'] == [2, 1]
    shadowed = source.replace(f'from torch import {name} as wave',
                              f'from unrelated import {name} as wave')
    assert analyze(shadowed)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', [
    'x.tanh()', 'torch.sin(x * 2 + 1)', 'torch.cos(x * 2 + 1)',
    'torch.log1p(x)', 'x.expm1()', 'torch.erf(x)', 'torch.rsqrt(x)', 'x.exp()', 'torch.exp2(x)',
    'torch.sinh(x)', 'x.asinh()', 'torch.atan(x)', 'x.log2()', 'x.neg()', 'torch.cosh(x)',
    'torch.nn.functional.leaky_relu(x, negative_slope=0.2)',
    'torch.nn.functional.elu(x, alpha=0.8)',
    'torch.nn.functional.hardswish(x)', 'torch.nn.functional.mish(x)',
    'torch.nn.functional.relu6(x)', 'torch.nn.functional.softsign(x)',
    'torch.flip(x, dims=(-1,))', 'x.flip([0])', 'torch.roll(x, shifts=1, dims=-1)',
    'x.roll(-2, 0)', 'torch.roll(x, 3)', 'x.roll(shifts=(1,), dims=(-1,))',
])
def test_mixed_reference_unary_shapes_keep_existing_arithmetic_and_cast_inference(expression):
    from pathlib import Path

    from model_preflight.checks.source.shapes import analyze_submission_shapes

    source = '''
import torch
DTYPE = torch.float32

def reference(x):
    return EXPRESSION

class Model(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.weight = torch.nn.Parameter(torch.ones((1,), dtype=DTYPE))
    def forward(self, x):
        return self.operation((x[0] * self.weight).to(DTYPE)).tanh()

def model(context):
    return Model(context['operators']['wave'])

def forward(model, batch, context):
    return model((batch['features']['x'],))
'''.replace('EXPRESSION', expression)
    path = Path('/candidate/pipeline.py')
    submission = {
        'code_root': str(path.parent), 'resources': [], 'paths': {}, 'dependencies': [],
        'pipeline': {'model': 'pipeline:model', 'forward': 'pipeline:forward'},
        'settings': {'cpu_batch_size': 2, 'parameters': {}, 'seed': 42},
        'inputs': {'features': {'x': {'shape': ['batch', 5], 'dtype': 'float32'}},
                   'target': {'shape': ['batch', 5], 'dtype': 'float32'}},
        'operators': {'wave': {'backend': 'triton', 'cpu_reference': 'pipeline:reference'}},
    }
    result = analyze_submission_shapes({path: ast.parse(source)}, submission)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == [2, 5]
    assert result['candidate_imported'] is False
    assert result['device_execution'] == 'NOT_RUN'


def test_recursive_candidate_is_bounded():
    source = SOURCE.replace('return Model()', 'return self.build_model(context)')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('constructor', ['pathlib.Path', 'pathlib.PosixPath'])
@pytest.mark.parametrize('expression', [
    'os.getenv("INPUT_ROOT", "./input")',
    'os.environ.get("INPUT_ROOT", "./input"), "train.csv"',
    'pathlib.Path("./prefix"), os.getenv("INPUT_ROOT", "./input")',
    'pathlib.Path(os.getenv("INPUT_ROOT", "./input"))',
])
def test_unused_pure_path_construction_preserves_unknown_metadata(constructor, expression):
    prefix = f'import os\nimport pathlib\nUNUSED = {constructor}({expression})\n'
    assert analyze(prefix + SOURCE)['status'] == 'PASS'
    assert analyze(prefix + SOURCE.replace('width * 2, 1', '7, 1'))['code'] == 'SHP002'


def test_unused_pure_path_import_alias_is_resolved_without_importing():
    prefix = ('from os import getenv as env\nfrom pathlib import Path as P\n'
              'UNUSED = P(env("INPUT_ROOT", "./input"))\n')
    assert analyze(prefix + SOURCE)['status'] == 'PASS'


@pytest.mark.parametrize('expression', [
    'pathlib.Path(os.getenv("INPUT_ROOT"))',
    'pathlib.Path(os.getenv("INPUT_ROOT", None))',
    'pathlib.Path(os.getenv("INPUT_ROOT", 3))',
    'pathlib.Path(time.time())',
    'pathlib.Path(os.environ.pop("INPUT_ROOT", "./input"))',
    'pathlib.Path(os.getenv("INPUT_ROOT", "./input"), 3)',
    'pathlib.Path(os.getenv("INPUT_ROOT", "./input"), unsupported=True)',
    'external.Path(os.getenv("INPUT_ROOT", "./input"))',
])
def test_only_recognized_pure_path_parts_may_remain_unused(expression):
    prefix = 'import os\nimport pathlib\nimport time\nimport external\n'
    assert analyze(prefix + f'UNUSED = {expression}\n' + SOURCE)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', [
    'PATH.exists()', 'PATH.parent', 'PATH.name', 'PATH / "train.csv"',
    'os.path.exists(PATH)', 'pd.read_csv(PATH)', 'str(PATH)', 'len(PATH)',
    'torch.zeros(PATH)', '4 if PATH else 3', '4 if PATH.parent else 3',
    '4 if PATH is None else 3', '4 if PATH is not None else 3',
])
@pytest.mark.parametrize('bound', [False, True])
def test_unknown_path_observations_cannot_select_shapes_or_filesystem_branches(expression, bound):
    prefix = 'import os\nimport pathlib\nimport pandas as pd\n'
    path = 'pathlib.Path(os.getenv("INPUT_ROOT", "./input"))'
    if bound:
        prefix += f'path = {path}\n'
    expression = expression.replace('PATH', 'path' if bound else path)
    source = SOURCE.replace('return Model()',
                            f'observed = {expression}\n        return Model()')
    assert analyze(prefix + source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', [
    "str(4)", "f'{4}'", "f'{4!r}'", "f'{4!s}'", "'4' + ''",
    "len([0] * 4)", "len(4 * (0,))",
])
def test_primitive_formatting_and_repetition_preserve_shape_constraints(expression):
    source = SOURCE.replace('return Model()', f'return Model(int({expression}))')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('width * 2, 1', '7, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('expression', [
    "f'{torch.ones(2)}'", "str(torch.ones(2))", "f'{4:1000000000}'",
    "'4' * 1000000000", "[0] * 1000000000",
])
def test_unsupported_or_unbounded_string_operations_remain_unknown(expression):
    source = SOURCE.replace('return Model()', f'width = {expression}\n        return Model()')
    assert analyze(source)['status'] == 'UNKNOWN'


def test_augmented_assignment_preserves_scalar_and_tensor_shapes():
    source = SOURCE.replace('return Model()',
                            'width = 2\n        width += 2\n        return Model(width)')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('width * 2, 1', '7, 1'))['code'] == 'SHP002'
    mutated = SOURCE.replace('x = self.conv(x)', 'x += torch.ones(1)\n        x = self.conv(x)')
    assert analyze(mutated)['status'] == 'PASS'
    expanded = mutated.replace('x += torch.ones(1)', 'x += torch.ones(3, 8, 8)')
    assert analyze(expanded)['code'] == 'SHP003'


@pytest.mark.parametrize('expression', ['self.head.in_features ** -0.5',
                                       'x.shape[-1] ** 0.5',
                                       'nn.Embedding(10, 8).embedding_dim ** -0.5'])
def test_bounded_dimension_power_uses_actual_layer_attributes(expression):
    source = SOURCE.replace('return self.head(x)', f'return self.head(x * ({expression}))')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('width * 2, 1', '7, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('expression', ['2 ** 1000000000', '(-1) ** 0.5',
                                       'nn.Embedding(10, 8).unmodeled_size ** -0.5'])
def test_unbounded_power_or_unknown_layer_attributes_remain_unknown(expression):
    source = SOURCE.replace('return Model()', f'width = {expression}\n        return Model()')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('operation', ['cummin', 'cummax'])
def test_cumulative_extrema_check_dimension_and_preserve_shapes(operation):
    source = SOURCE.replace('x = self.conv(x)',
                            f'x = torch.{operation}(x, dim=1).values\n'
                            '        x = self.conv(x)')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('dim=1).values', 'dim=8).values'))['status'] == 'UNKNOWN'
    assert analyze(source.replace('dim=1).values', '1, dim=1).values'))['status'] == 'UNKNOWN'
    assert analyze(source.replace('width * 2, 1', '7, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('condition,status', [
    ('"a" in columns', 'PASS'), ('"missing" not in columns', 'PASS'),
    ('"a" not in columns', 'FAIL'), ('"missing" in columns', 'FAIL'),
])
def test_declared_csv_column_membership_preserves_shape_branch(tmp_path, condition, status):
    (tmp_path / 'sample.csv').write_text('a,b\n1,2\n')
    source = 'import pandas as pd\nimport os\n' + SOURCE
    source = source.replace('return Model()',
                            'columns = pd.read_csv(os.path.join(context["fixture_root"], '
                            '"sample.csv")).columns\n'
                            f'        return Model(4 if {condition} else 3)')
    source = source.replace('width * 2, 1', '8, 1')
    result = analyze_shapes(ast.parse(source), 'CandidateAdapter',
                            {'batch_size': 2, 'input_shape': [1, 8, 8]},
                            {'task': {'fixture_root': str(tmp_path)}})
    assert result['status'] == status
    if status == 'FAIL':
        assert result['code'] == 'SHP002'


def test_unused_transform_metadata_does_not_import_candidate_libraries():
    source = 'from torchvision import transforms\n' + SOURCE
    source = source.replace('class Model(',
                            'pipeline = transforms.Compose([transforms.Resize(256), '
                            'transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])\n'
                            'class Model(')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('width * 2, 1', '7, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('expression', [
    'transforms.Compose([])', 'transforms.Resize((8, 12))',
    'transforms.Resize(4, max_size=7, interpolation=transforms.InterpolationMode.BILINEAR)',
    'transforms.CenterCrop(8)', 'transforms.RandomCrop(8, padding=2, padding_mode="reflect")',
    'transforms.RandomResizedCrop(8, scale=(0.5, 1.), ratio=(0.75, 1.3))',
    'transforms.ToTensor()', 'transforms.PILToTensor()',
    'transforms.ConvertImageDtype(torch.float32)', 'transforms.Normalize([0.5], [0.5])',
    'transforms.RandomHorizontalFlip()', 'transforms.RandomVerticalFlip(0.7)',
    'transforms.ColorJitter(brightness=0.2, contrast=(0.8, 1.2), hue=(-0.1, 0.1))',
    'transforms.RandomRotation(20, center=(4, 4), fill=(0, 0, 0))',
    'transforms.RandomAutocontrast()', 'transforms.GaussianBlur((3, 5), sigma=(0.1, 2.))',
    'transforms.RandomErasing(value="random")', 'transforms.FiveCrop(8)',
    'transforms.TenCrop((8, 12), vertical_flip=True)',
])
def test_transform_constructor_metadata_accepts_checked_cpu_options(expression):
    transforms = pytest.importorskip('torchvision.transforms')
    eval(expression, {'transforms': transforms, 'torch': torch})
    source = 'from torchvision import transforms\n' + SOURCE
    source = source.replace('class Model(', f'pipeline = {expression}\nclass Model(')
    assert analyze(source)['status'] == 'PASS'


@pytest.mark.parametrize('expression', [
    'transforms.Compose()', 'transforms.Normalize([0.5], [0.5], bogus=True)',
    'transforms.Resize(8, size=10)', 'transforms.ToTensor(1)',
    'transforms.ConvertImageDtype()', 'transforms.Resize(None)',
    'transforms.Resize((1, 2, 3))', 'transforms.Resize(8, interpolation=None)',
    'transforms.Resize(8, interpolation=99)', 'transforms.Resize(8, antialias="yes")',
    'transforms.Resize(8, max_size=4)', 'transforms.Resize((8, 8), max_size=12)',
    'transforms.CenterCrop("8")', 'transforms.RandomResizedCrop(8, scale=0.5)',
    'transforms.RandomResizedCrop(8, ratio=(1,))',
    'transforms.Normalize([0.5], [0.])', 'transforms.RandomHorizontalFlip(2.)',
    'transforms.ColorJitter(brightness=-1)', 'transforms.ColorJitter(hue=0.8)',
    'transforms.ColorJitter(contrast=(1., 0.))', 'transforms.RandomRotation(-1)',
    'transforms.RandomRotation(20, center=(1,))', 'transforms.RandomCrop(8, padding=(1, 2, 3))',
    'transforms.RandomCrop(8, padding_mode="unknown")', 'transforms.GaussianBlur(2)',
    'transforms.GaussianBlur(3, sigma=(2., 1.))', 'transforms.RandomErasing(value="bad")',
    'transforms.RandomErasing(scale=(0.2, 2.))', 'transforms.TenCrop(8, vertical_flip="yes")',
])
def test_invalid_or_unmodeled_transform_constructors_cannot_be_hidden_when_unused(expression):
    source = 'from torchvision import transforms\n' + SOURCE
    source = source.replace('class Model(', f'pipeline = {expression}\nclass Model(')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', [
    'transforms.Resize(4)(x)',
    'transforms.Resize((4, 7))(x)',
    'transforms.Resize(5, max_size=7)(x[:, :, :, :4])',
    'transforms.CenterCrop((9, 3))(x)',
    'transforms.RandomHorizontalFlip()(x)',
    'transforms.RandomVerticalFlip(1.)(x)',
    'transforms.Normalize([0.5], [0.5])(x)',
    'transforms.Normalize([0.1] * 4, [0.2] * 4)(x)',
    'transforms.Compose([transforms.Resize(5), transforms.CenterCrop(3)])(x)',
])
def test_supported_transform_shapes_match_real_cpu_torchvision(expression):
    transforms = pytest.importorskip('torchvision.transforms')

    source = 'from torchvision import transforms\n' + SOURCE
    source = source.replace(
        'x = torch.cat([x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))], dim=1)\n'
        '        return self.head(x)', f'return {expression}'
    )
    result = analyze(source)
    expected = eval(expression, {'transforms': transforms, 'x': torch.ones(2, 4, 8, 8)})
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)


@pytest.mark.parametrize('expression', [
    'transforms.Resize((4, 7), max_size=6)(x)',
    'transforms.Resize(8, max_size=6)(x)',
    'transforms.Resize(8, interpolation=external_mode)(x)',
    'transforms.Normalize([0.5], [0.])(x)',
    'transforms.Compose([external_transform])(x)',
    'transforms.ToTensor()(x)',
    'transforms.ColorJitter()(x)',
    'transforms.RandomRotation(20, expand=True)(x)',
])
def test_unmodeled_transform_inputs_and_shapes_remain_unknown(expression):
    source = 'from torchvision import transforms\n' + SOURCE
    source = source.replace('x = self.conv(x)', f'x = {expression}')
    assert analyze(source)['status'] == 'UNKNOWN'


def test_transform_channel_errors_and_later_layer_errors_are_not_hidden():
    source = 'from torchvision import transforms\n' + SOURCE
    source = source.replace('x = self.conv(x)',
                            'x = transforms.Normalize([0.5] * 3, [0.5] * 3)(x)\n'
                            '        x = self.conv(x)')
    assert analyze(source)['code'] == 'SHP003'
    source = source.replace('[0.5] * 3', '[0.5]')
    assert analyze(source.replace('width * 2, 1', '7, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('batch_first', [False, True])
@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('need_weights,average_weights,extra', [
    (True, True, False), (True, False, True), (False, True, False),
])
def test_attention_metadata_matches_real_cpu_shapes(
    batch_first, batched, need_weights, average_weights, extra,
):
    query = (2, 3, 8) if batch_first else (3, 2, 8)
    key = (2, 5, 6) if batch_first else (5, 2, 6)
    value = key[:-1] + (4,)
    if not batched:
        query, key, value = (3, 8), (5, 6), (5, 4)
    constructor = (f'nn.MultiheadAttention(8, 2, batch_first={batch_first}, '
                   f'kdim=6, vdim=4, add_bias_kv={extra}, add_zero_attn={extra})')
    source = SOURCE.replace('return Model()', f'return {constructor}')
    source = source.replace("return torch.zeros(scenario['batch_size'], *scenario['input_shape'])",
                            f'return (torch.zeros({query}), torch.zeros({key}), '
                            f'torch.zeros({value}))')
    source = source.replace('return model(batch)',
                            f'return model(*batch, need_weights={need_weights}, '
                            f'average_attn_weights={average_weights})')
    result = analyze(source)
    model = eval(constructor, {'nn': torch.nn})
    expected = model(torch.zeros(query), torch.zeros(key), torch.zeros(value),
                     need_weights=need_weights, average_attn_weights=average_weights)
    assert result['status'] == 'PASS', result
    assert result['output_shapes'] == [
        {'path': [i], 'shape': list(tensor.shape)}
        for i, tensor in enumerate(expected) if tensor is not None
    ]


@pytest.mark.parametrize('replacement,code', [
    ('model(batch, batch[:, :2], batch)', 'SHP003'),
    ('model(batch, batch[:, :, :7], batch)', 'SHP002'),
    ('model(batch, batch[:1], batch[:1])', 'SHP003'),
    ('model(batch, batch, batch, key_padding_mask=torch.zeros(2, 4))', 'SHP003'),
    ('model(batch, batch, batch, attn_mask=torch.zeros(3, 4))', 'SHP003'),
])
def test_attention_constraints_reject_mismatched_inputs_and_masks(replacement, code):
    source = SOURCE.replace('return Model()',
                            'return nn.MultiheadAttention(8, 2, batch_first=True)')
    source = source.replace("*scenario['input_shape']", '3, 8')
    source = source.replace('model(batch)', replacement)
    assert analyze(source)['code'] == code


def test_attention_causal_hint_and_custom_keywords_remain_unknown():
    source = SOURCE.replace('return Model()',
                            'return nn.MultiheadAttention(8, 2, batch_first=True)')
    source = source.replace("*scenario['input_shape']", '3, 8')
    source = source.replace('model(batch)', 'model(batch, batch, batch, is_causal=True)')
    assert analyze(source)['status'] == 'UNKNOWN'
    assert analyze(source.replace('is_causal=True', 'custom_option=True'))['status'] == 'UNKNOWN'


def test_conditional_configuration_is_not_assumed_constant():
    source = SOURCE.replace('class Model(',
                            'WIDTH = 4\nif unknown():\n    WIDTH = 8\n\nclass Model(')
    source = source.replace('return Model()', 'return Model(WIDTH)')
    assert analyze(source)['status'] == 'UNKNOWN'


def test_module_cuda_configuration_uses_target_branch_without_importing():
    source = SOURCE.replace('class Model(',
                            'if torch.cuda.is_available():\n'
                            '    torch.cuda.manual_seed_all(42)\n'
                            '    torch.backends.cudnn.benchmark = True\n\nclass Model(')
    assert analyze(source)['status'] == 'PASS'
    changed = source.replace('torch.cuda.manual_seed_all(42)', 'WIDTH = 8')
    changed = changed.replace('return Model()', 'return Model(WIDTH)')
    assert analyze(changed)['output_shape'] == [2, 1]
    assert analyze(changed.replace('width * 2, 1', '8, 1'))['code'] == 'SHP002'


def test_builtin_root_module_stops_at_actual_forward_before_loss():
    source = SOURCE.replace('return Model()', 'return torch.nn.Flatten(1)')
    source = source.replace('return model(batch)',
                            'return torch.nn.functional.mse_loss(model(batch), torch.ones(2, 64))')
    assert analyze(source)['output_shape'] == [2, 64]
    broken = source.replace('return torch.nn.Flatten(1)', 'return torch.nn.Linear(7, 1)')
    assert analyze(broken)['code'] == 'SHP002'


def test_local_imports_resolve_symbols_without_importing_or_leaking():
    source = SOURCE.replace('return Model()',
                            'from torch import nn as local_nn\n'
                            '        import missing_cuda_package\n'
                            '        return local_nn.Flatten(1)')
    assert analyze(source)['output_shape'] == [2, 64]
    assert analyze(source.replace('return model(batch)', 'return local_nn.Flatten(1)(batch)'))[
        'status'] == 'UNKNOWN'


def test_optional_import_availability_flags_remain_unknown_when_used():
    prefix = ('try:\n    import absent_extension\n    AVAILABLE = True\n'
              'except ImportError:\n    AVAILABLE = False\n')
    assert analyze(prefix + SOURCE)['status'] == 'PASS'
    dependent = SOURCE.replace('return Model()', 'return Model(4 if AVAILABLE else 8)')
    assert analyze(prefix + dependent)['status'] == 'UNKNOWN'


def test_module_list_iteration_checks_every_branch():
    source = SOURCE.replace('self.head = nn.Linear(width * 2, 1)',
                            'self.branches = nn.ModuleList([nn.Linear(width * 2, 1), '
                            'nn.Linear(width * 2, 1)])')
    source = source.replace('return self.head(x)',
                            'return torch.cat([branch(x) for branch in self.branches], dim=1)')
    assert analyze(source)['output_shape'] == [2, 2]
    assert analyze(source.replace('nn.Linear(width * 2, 1)])', 'nn.Linear(7, 1)])'))[
        'code'] == 'SHP002'


def test_parameter_freezing_does_not_hide_parameter_method_overrides_or_shape_bugs():
    source = SOURCE.replace('return Model()',
                            'model = Model()\n'
                            '        for p in model.parameters():\n'
                            '            p.requires_grad = False\n'
                            '        return model')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'
    override = source.replace('def forward(self, x):',
                              'def parameters(self):\n'
                              '        return unknown_parameters()\n\n'
                              '    def forward(self, x):')
    assert analyze(override)['status'] == 'UNKNOWN'


def test_partial_batch_is_not_assumed_to_have_training_batch_size():
    source = SOURCE.replace('return self.head(x)', 'return x.reshape(2, 8)')
    assert analyze(source, 2)['status'] == 'PASS'
    assert analyze(source, 1)['code'] == 'SHP004'


@pytest.mark.parametrize('expression', [
    'x.std(1, True)', 'x.std(1, False, True)',
    'torch.reshape(x, shape=(x.shape[0], -1))',
    'x[:, None, :, 0].transpose(1, 2)',
    'torch.nn.AdaptiveAvgPool2d((None, 2))(x)',
    '(torch.arange(x.shape[0]) % 2).float()',
    'torch.zeros_like(x)',
    'torch.arange(5, 0, -2)',
])
def test_supported_shapes_match_real_pytorch(expression):
    source = SOURCE.replace(
        'x = torch.cat([x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))], dim=1)\n'
        '        return self.head(x)', f'return {expression}'
    )
    result = analyze(source)
    expected = eval(expression, {'torch': torch, 'x': torch.ones(2, 4, 8, 8)})
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)


@pytest.mark.parametrize('index', [
    '(0, 0, 3 + torch.arange(-1, 2), 3 - torch.arange(-1, 2))',
    '(slice(None), [0, 1], [2, 3])',
    '(slice(None), [0], [2, 3])',
    '(slice(None), -torch.arange(1, 3), 0)',
])
def test_constant_integer_advanced_indices_match_pytorch(index):
    expression = index.replace('slice(None)', ':')[1:-1]
    source = SOURCE.replace('return self.head(x)', f'return x[{expression}]').replace(
        'x = torch.cat([x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))], dim=1)', '')
    result = analyze(source)
    expected = torch.ones(2, 4, 8, 8)[eval(index, {'torch': torch})]
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)


@pytest.mark.parametrize('dtype', ['x.dtype', 'torch.float32', 'torch.bfloat16'])
def test_finfo_mask_fill_keeps_shapes_without_inventing_numeric_limits(dtype):
    source = SOURCE.replace('x = self.conv(x)',
                            'x = self.conv(x)\n'
                            f'        x = x.masked_fill(x.lt(0), torch.finfo({dtype}).min)')
    result = analyze(source)
    assert result['status'] == 'PASS', result
    x = torch.ones(2, 4, 8, 8)
    limit = torch.finfo(eval(dtype, {'torch': torch, 'x': x})).min
    assert x.masked_fill(x.lt(0), limit).shape == x.shape
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'
    branch = source.replace('return self.head(x)', f'''if torch.finfo({dtype}).eps < 1e-5:
            return self.head(x)
        return x''')
    assert analyze(branch)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', [
    'torch.finfo(torch.int64).min', 'torch.finfo().min',
    'torch.finfo(torch.float32, invalid=True).min', 'torch.finfo(torch.float32).invalid',
])
def test_unsupported_finfo_metadata_remains_unknown(expression):
    source = SOURCE.replace('x = self.conv(x)',
                            f'x = self.conv(x)\n        x = x.masked_fill(x.lt(0), {expression})')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize(('dtype', 'conversion', 'width'), [
    ('torch.float32', '', 4), ('torch.int64', '', 3),
    ('torch.float32', '.long()', 3), ('torch.int64', '.float()', 4),
])
def test_declared_tensor_dtype_branches_match_pytorch(dtype, conversion, width):
    source = f'''import torch
class CandidateAdapter:
    def build_model(self, context): return torch.nn.Identity()
    def build_train_batch(self, scenario, device): return torch.zeros(2, 4, dtype={dtype})
    def training_step(self, model, batch, context):
        x = batch.reshape(2, 4){conversion}
        if x.dtype.is_floating_point:
            return model(x)
        return model(x[:, :3])
'''
    result = analyze(source)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == [2, width]
    namespace = {}
    exec(source, namespace)
    adapter = namespace['CandidateAdapter']()
    actual = adapter.training_step(adapter.build_model({}),
                                   adapter.build_train_batch({}, 'cpu'), {})
    assert list(actual.shape) == [2, width]
    unknown = source.replace(f'dtype={dtype}', 'dtype=external_dtype')
    assert analyze(unknown)['status'] == 'UNKNOWN'


def test_unresolved_dtype_branch_is_not_a_truthy_method_tuple():
    source = SOURCE.replace('return self.head(x)', '''if x.dtype.is_floating_point:
            return self.head(x)
        return x''')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('mask', ['x < 0', 'x.ge(0)', '(x >= 0) & (x < 2)',
                                 '(x < 0) | (x > 2)', '~(x < 0)',
                                 'torch.arange(x.shape[0]) < 1'])
def test_scalar_boolean_assignment_matches_pytorch_and_preserves_downstream_checks(mask):
    source = SOURCE.replace('x = self.conv(x)', f'x = self.conv(x)\n        x[{mask}] = 3')
    assert analyze(source)['status'] == 'PASS'
    x = torch.ones(2, 4, 8, 8)
    x[eval(mask, {'torch': torch, 'x': x})] = 3
    assert x.shape == (2, 4, 8, 8)
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'


def test_boolean_assignment_rejects_mismatched_mask_shape():
    source = SOURCE.replace('x = self.conv(x)',
                            'x = self.conv(x)\n        x[torch.arange(3) < 1] = 3')
    assert analyze(source)['code'] == 'SHP003'
    with pytest.raises(IndexError):
        torch.ones(2, 4, 8, 8)[torch.arange(3) < 1] = 3


@pytest.mark.parametrize('statement', [
    'return x[x < 0]', 'x[x < 0] = torch.ones(2)', 'x[-(x < 0)] = 3',
])
def test_unresolved_boolean_selection_lengths_and_invalid_arithmetic_stay_unknown(statement):
    source = SOURCE.replace('x = self.conv(x)', 'x = self.conv(x)\n        ' + statement)
    assert analyze(source)['status'] == 'UNKNOWN'


def test_boolean_assignment_invalidates_integer_index_values_through_alias():
    source = SOURCE.replace('return self.head(x)', '''index = torch.arange(2)
        alias = index
        alias[index < 1] = 99
        return x[index]''')
    assert analyze(source)['status'] == 'UNKNOWN'


def test_assignment_evaluates_index_helper_once():
    source = SOURCE.replace('return self.head(x)', '''items = []
        def index():
            items.append(0)
            return len(items) - 1
        x[index()] = 0
        if len(items) == 1:
            return self.head(x)
        return self.head(x[:, :1])''')
    assert analyze(source)['status'] == 'PASS'


@pytest.mark.parametrize('constructor', ['nn.Embedding(3, 8)',
                                       'nn.Embedding(num_embeddings=3, embedding_dim=8)'])
def test_embedding_weight_einsum_matches_pytorch_and_checks_dimensions(constructor):
    source = SOURCE.replace('return self.head(x)',
                            f'return torch.einsum("be,te->bt", x, {constructor}.weight)')
    result = analyze(source)
    expected = torch.einsum('be,te->bt', torch.ones(2, 8), torch.nn.Embedding(3, 8).weight)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)
    assert analyze(source.replace(constructor, 'nn.Embedding(3, 7)'))['code'] == 'SHP003'
    unknown = source.replace(constructor, 'nn.Embedding(3, 8, _weight=torch.ones(3, 8))')
    assert analyze(unknown)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('method', ['view_as', 'reshape_as'])
def test_view_as_matches_reference_shape_and_rejects_element_count_mismatch(method):
    source = SOURCE.replace('return self.head(x)', f'return x.{method}(torch.zeros(4, 4))')
    expected = getattr(torch.ones(2, 8), method)(torch.zeros(4, 4))
    result = analyze(source)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)
    with pytest.raises(RuntimeError):
        getattr(torch.ones(2, 8), method)(torch.zeros(4, 3))
    assert analyze(source.replace('zeros(4, 4)', 'zeros(4, 3)'))['code'] == 'SHP004'
    assert analyze(source.replace('zeros(4, 4)', 'zeros(4, 4), bogus=True'))['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', [
    "torch.meshgrid(torch.zeros(2), torch.zeros(3), indexing='ij')",
    "torch.meshgrid(torch.zeros(2), torch.zeros(3), indexing='xy')",
    "torch.meshgrid([torch.zeros(2), torch.zeros(3), torch.zeros(4)], indexing='xy')",
    "torch.meshgrid(torch.zeros(()), torch.zeros(3), indexing='ij')",
    "torch.meshgrid(torch.zeros(0), torch.zeros(3), indexing='ij')",
])
def test_meshgrid_shapes_match_pytorch(expression):
    source = SOURCE.replace('return self.head(x)', f'return {expression}[0]')
    result = analyze(source)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(eval(expression, {'torch': torch})[0].shape)


def test_meshgrid_checks_input_rank_and_does_not_guess_invalid_options():
    source = SOURCE.replace('return self.head(x)',
                            "return torch.meshgrid(torch.zeros(2, 3), indexing='ij')[0]")
    with pytest.raises(RuntimeError):
        torch.meshgrid(torch.zeros(2, 3), indexing='ij')
    assert analyze(source)['code'] == 'SHP003'
    for call in ["torch.meshgrid(torch.zeros(2), indexing='bad')", 'torch.meshgrid()',
                 'torch.meshgrid(torch.zeros(2), bogus=True)']:
        result = analyze(SOURCE.replace('return self.head(x)', f'return {call}[0]'))
        assert result['status'] == 'UNKNOWN'


@pytest.mark.parametrize(('input_expr', 'grid_shape', 'options'), [
    ('x', (2, 3, 4, 2), "mode='bilinear', padding_mode='zeros', align_corners=True"),
    ('x', (2, 3, 4, 2), "mode='nearest', padding_mode='border', align_corners=False"),
    ('x', (2, 3, 4, 2), "mode='bicubic', padding_mode='reflection', align_corners=False"),
    ('x.unsqueeze(2)', (2, 3, 4, 5, 3), "mode='bilinear', align_corners=False"),
    ('x', (2, 0, 4, 2), 'align_corners=False'),
])
def test_grid_sample_shapes_match_pytorch(input_expr, grid_shape, options):
    expression = (f'torch.nn.functional.grid_sample(input={input_expr}, '
                  f'grid=torch.zeros({grid_shape}), {options})')
    source = SOURCE.replace('x = self.conv(x)', f'return {expression}')
    result = analyze(source)
    assert result['status'] == 'PASS', result
    expected = eval(expression, {'torch': torch, 'x': torch.ones(2, 1, 8, 8)})
    assert result['output_shape'] == list(expected.shape)


@pytest.mark.parametrize(('input_expr', 'grid_shape', 'code'), [
    ('x', (3, 4, 4, 2), 'SHP003'),
    ('x', (2, 4, 4, 3), 'SHP003'),
    ('x', (2, 4, 4, 4, 3), 'SHP003'),
    ('x[:, :, :0]', (2, 4, 4, 2), 'SHP004'),
])
def test_grid_sample_invalid_dimensions_remain_rejections(input_expr, grid_shape, code):
    expression = (f'torch.nn.functional.grid_sample({input_expr}, '
                  f'torch.zeros({grid_shape}), align_corners=False)')
    with pytest.raises(RuntimeError):
        eval(expression, {'torch': torch, 'x': torch.ones(2, 1, 8, 8)})
    result = analyze(SOURCE.replace('x = self.conv(x)', f'return {expression}'))
    assert result['code'] == code, result


@pytest.mark.parametrize('options', ["mode='bad'", "padding_mode='bad'",
                                    'align_corners=1', 'bogus=True', 'input=x'])
def test_grid_sample_unknown_options_are_not_silently_ignored(options):
    source = SOURCE.replace('x = self.conv(x)',
                            'return torch.nn.functional.grid_sample('
                            f'x, torch.zeros(2, 4, 4, 2), {options})')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('setup', [
    'index = torch.arange(2, dtype=torch.float32)',
    'index = torch.arange(2).float()',
    'index = torch.arange(2)\n        index[0] = 99',
    'index = torch.arange(2)\n        alias = index\n        alias += 99',
    'index = torch.arange(2)\n        alias = index\n        alias.fill_(99)',
    'index = torch.arange(10001)',
    'index = torch.arange(99, 101)',
])
def test_unresolved_or_mutated_tensor_indices_remain_unknown(setup):
    source = SOURCE.replace('return self.head(x)', setup + '\n        return x[index]')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('keepdim', [False, True])
def test_trajectory_kernel_initialization_retains_shape_and_normalization(keepdim):
    setup = '''kernels = torch.zeros(9, 1, 7, 7)
        index = 0
        for length in (3, 5, 7):
            offsets = torch.arange(-(length // 2), length // 2 + 1)
            for slope in (-1, 0, 1):
                kernels[index, 0, 3 + offsets, 3 + slope * offsets] = 1.0
                index += 1
        kernels -= kernels.mean(dim=(1, 2, 3), keepdim=True)
        kernels /= kernels.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        self.register_buffer("kernels", kernels)
        self.conv = nn.Conv2d(1, width, 3, padding=1)'''
    source = SOURCE.replace('self.conv = nn.Conv2d(1, width, 3, padding=1)', setup)
    source = source.replace('return self.head(x)',
                            f'return self.head(x).norm(dim=1, keepdim={keepdim})')
    result = analyze(source)
    namespace = {}
    exec(source.replace('import nonexistent_cuda_package', ''), namespace)
    expected = namespace['Model']()(torch.ones(2, 1, 8, 8))
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)
    assert analyze(source.replace('width * 2, 1', '3, 1'))['code'] == 'SHP002'


def test_nested_directional_filter_construction_matches_pytorch():
    setup = '''self.filters = nn.ModuleList(
            nn.Conv2d(1, 1, kernel, padding=kernel // 2, groups=1, bias=False)
            for dilation in (1, 2) for kernel in (3, 5) if dilation > 0)
        with torch.no_grad():
            for layer in self.filters:
                layer.weight.copy_(torch.ones(1, 1, 1, 1).expand_as(layer.weight))
        self.conv = nn.Conv2d(1, width, 3, padding=1)'''
    source = SOURCE.replace('self.conv = nn.Conv2d(1, width, 3, padding=1)', setup)
    source = source.replace('x = self.conv(x)',
                            'x = torch.stack([layer(x) for layer in self.filters]).sum(0)\n'
                            '        x = x / np.sqrt(16.0)\n'
                            '        x = self.conv(x)')
    source = 'import numpy as np\n' + source
    namespace = {}
    exec(source.replace('import nonexistent_cuda_package', ''), namespace)
    expected = namespace['Model']()(torch.ones(2, 1, 8, 8))
    result = analyze(source)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)
    invalid_copy = source.replace('torch.ones(1, 1, 1, 1)', 'torch.ones(1, 1, 2, 2)')
    assert analyze(invalid_copy)['code'] == 'SHP003'
    assert analyze(source.replace('width * 2, 1', '3, 1'))['code'] == 'SHP002'
    excessive = source.replace('for dilation in (1, 2) for kernel in (3, 5)',
                               'for dilation in range(256) for kernel in (3, 5)')
    assert analyze(excessive)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', ['x.norm(dim=x.sum())', 'x.norm(dim=1, keepdim=2)',
                                       'x.norm(p="nuc", dim=1)', 'np.sqrt(x)'])
def test_unsupported_norm_and_nonconstant_sqrt_remain_unknown(expression):
    source = 'import numpy as np\n' + SOURCE.replace('return self.head(x)', f'return {expression}')
    assert analyze(source)['status'] == 'UNKNOWN'


def test_training_preprocessing_is_applied_before_forward_shapes():
    source = SOURCE.replace('return model(batch)', 'return model(batch[:, :1])')
    source = source.replace("*scenario['input_shape']", '3, 8, 8')
    assert analyze(source)['status'] == 'PASS'


@pytest.mark.parametrize('change', ['decorator', 'mutation', 'custom_call'])
def test_unmodeled_python_semantics_cannot_confirm_shape_errors(change):
    source = SOURCE.replace('width * 2, 1', 'width, 1')
    if change == 'decorator':
        source = source.replace('    def build_model',
                                '    @external_decorator\n    def build_model')
    elif change == 'mutation':
        source += '\nif external_condition():\n    Model.forward = replacement\n'
    else:
        source = source.replace('    def forward', '    def __call__(self, x):\n'
                                '        return x\n\n    def forward')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('expression', [
    'torch.nn.functional.avg_pool2d(x, 3, 2, 1, ceil_mode=True)',
    'torch.nn.functional.avg_pool2d(x, (2, 3), (2, 1), (1, 1))',
    'torch.nn.functional.adaptive_max_pool2d(x, (2, 3))',
    'torch.nn.functional.pad(x, (1, -1, 2, 0))',
    'torch.tensor([[1., 2.], [3., 4.]])',
    '(x > 0) & (x < 1)',
    'x[..., (0, 2)]',
    'x[:, :1].expand(-1, 4, -1, -1)',
    'torch.stack([scan for scan in x.unbind(1)], dim=1)',
    'torch.stack([scan for scan in x], dim=0)',
    'x.gather(1, torch.zeros(2, 3, 8, 8, dtype=torch.int64))',
    'x.reshape(x.size(0), -1)',
    'torch.nn.functional.conv2d(x, torch.ones(6, 2, 3, 3), groups=2)',
    'x.long().bool().double().bfloat16().float()',
    'torch.abs(x).square()',
    'torch.clamp(torch.sqrt(torch.exp(x)), min=0)',
    'x.new_zeros((x.shape[0], 7))',
    'x.new_full(size=(2, 3), fill_value=4)',
    'torch.full(size=(2, 3), fill_value=1)',
    'torch.ones(size=(3, 4))',
    'torch.nn.Embedding(5, 7)(x.long())',
    'torch.remainder(x.long(), 3)',
    'torch.maximum(x, torch.zeros(4, 8, 8))',
    'x.ne(0).float()',
    'x.new_zeros(x.shape[0], 7)',
    "torch.einsum('bchw,oc->bohw', x, torch.ones(3, 4))",
    "torch.einsum('bcdd->bc', x)",
    "torch.einsum('bchw,c->bchw', x, torch.ones(1))",
    "torch.einsum('i,i->i', torch.ones(0), torch.ones(1))",
    "torch.stack([scan for _, scan in enumerate(x.unbind(1))], dim=1)",
    'x.ne(0).any(dim=1, keepdim=True)',
    'x.ne(0).all(dim=1)',
    '~x.ne(0)',
    '-x',
    'x ** 2',
    'x.ne(0).logical_not()',
    'x.reshape(2, -1).t()',
    'x.index_copy(1, torch.tensor([0, 2]), torch.ones(2, 2, 8, 8))',
    'x.masked_fill(torch.ones(4, 8, 8, dtype=torch.bool), 2)',
    'torch.where(x > 0, x, torch.zeros(4, 8, 8))',
    'torch.cumsum(x, dim=2)',
    'torch.nn.MaxPool2d(3, 2, 1)(x)',
    'torch.nn.MaxPool2d((2, 3), (2, 1), (1, 1), dilation=(2, 1), ceil_mode=True)(x)',
    'torch.nn.MaxPool2d(3, 2, 1, 2, False, True)(x)',
    'torch.nn.MaxPool2d(2)(x[0])',
    'torch.ones(x.dim())',
    'torch.nn.functional.unfold(x, 3)',
    'torch.nn.functional.unfold(x, (2, 3), dilation=(2, 1), padding=(1, 0), stride=(2, 3))',
    'torch.nn.functional.unfold(x[:0], 3)',
    'x.diagonal()',
    'x.diagonal(-3, -2, -1)',
    'x[:, :, :5].diagonal(3, 2, 3)',
    'x.diagonal(20, 2, 3)',
])
def test_extended_metadata_matches_pytorch(expression):
    source = SOURCE.replace(
        'x = torch.cat([x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))], dim=1)\n'
        '        return self.head(x)', f'return {expression}'
    )
    result = analyze(source)
    expected = eval(expression, {'torch': torch, 'x': torch.ones(2, 4, 8, 8)})
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(expected.shape)


def test_optional_import_only_blocks_a_path_that_uses_its_binding():
    prefix = 'try:\n    import missing_gpu as optional\nexcept ImportError:\n    optional = None\n'
    assert analyze(prefix + SOURCE)['status'] == 'PASS'
    used = (prefix + SOURCE).replace('return Model()', 'return optional.make_model()')
    assert analyze(used)['status'] == 'UNKNOWN'
    unsafe = prefix.replace('optional = None', 'Model.forward = replacement')
    assert analyze(unsafe + SOURCE)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('body', [
    'class optional:\n        value = mutate_model()',
    'def optional(arg=mutate_model()):\n        pass',
])
def test_optional_fallback_definition_effects_cannot_be_skipped(body):
    prefix = 'try:\n    import missing_gpu as optional\nexcept ImportError:\n    ' + body + '\n'
    assert analyze(prefix + SOURCE)['status'] == 'UNKNOWN'


def test_environment_configuration_is_not_guessed_from_analysis_host(monkeypatch):
    monkeypatch.setenv('WIDTH', '4')
    prefix = 'import os\nWIDTH = os.environ.get("WIDTH", "4")\n'
    assert analyze(prefix + SOURCE)['status'] == 'PASS'
    assert analyze((prefix + SOURCE).replace('return Model()', 'return Model(int(WIDTH))'))[
        'status'] == 'UNKNOWN'


def test_indexed_assignment_checks_broadcast_and_keeps_owner_shape():
    source = SOURCE.replace('x = self.conv(x)',
                            'x[:, 0] = torch.ones(2, 8, 8)\n        x = self.conv(x)')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('ones(2, 8, 8)', 'ones(1, 2, 8, 8)'))['status'] == 'PASS'
    assert analyze(source.replace('ones(2, 8, 8)', 'ones(2, 7, 8)'))['code'] == 'SHP003'


def test_local_function_keeps_captured_model_dependency():
    source = SOURCE.replace('return self.head(x)',
                            'def classify(value):\n            return self.head(value)\n'
                            '        return classify(x)')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('expression', [
    'torch.tensor([[1, 2], [3]])', 'x.expand(2, 3, 8, 8)',
    'torch.nn.functional.avg_pool2d(x, 3, 2, 4)',
    'torch.nn.functional.conv2d(x, torch.ones(5, 2, 3, 3), groups=2)',
    'torch.nn.functional.conv2d(x, torch.ones(6, 4, 3, 3), torch.ones(5))',
    'torch.stack(x.unbind(4))',
    "torch.einsum('bccd->bd', x)",
    "torch.einsum('bchw,oc->bohw', x, torch.ones(3, 5))",
    'x.index_copy(1, torch.tensor([0, 2]), torch.ones(2, 3, 8, 8))',
    'x.t()',
    'torch.nn.MaxPool2d(3, padding=4)(x)',
    'torch.nn.MaxPool2d(20)(x)',
])
def test_invalid_extended_metadata_does_not_pass(expression):
    assert analyze(SOURCE.replace('x = self.conv(x)', f'x = {expression}'))['status'] != 'PASS'


def test_fixture_builtins_are_bounded_and_keep_actual_dimensions():
    source = SOURCE.replace("return torch.zeros(scenario['batch_size'], *scenario['input_shape'])",
                            "spec = scenario['input_shape']\n"
                            "        if isinstance(spec, (tuple, list)) and bool(spec):\n"
                            "            values = [v for v in range(1)]\n"
                            "        batch = {}\n"
                            "        tensor = torch.zeros(scenario['batch_size'], *spec)\n"
                            "        batch.setdefault('x', tensor)\n"
                            "        names = set(batch.keys())\n"
                            "        names.update(['x'])\n"
                            "        return batch[sorted(names)[0]]")
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('range(1)', 'range(1000000000)'))['status'] == 'UNKNOWN'


def test_dictionary_expansion_keeps_override_order_and_shape_errors():
    source = SOURCE.replace('return Model()',
                            "config = {'width': 7, **{'width': 4}}\n"
                            "        return Model(**config)")
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'
    assert analyze(source.replace("**{'width': 4}", '**external_config()'))[
        'status'] == 'UNKNOWN'


@pytest.mark.parametrize('condition', ['any([False, True])', 'all([True, True])'])
def test_boolean_reductions_select_the_actual_shape_branch(condition):
    source = SOURCE.replace('return self.head(x)',
                            f'if {condition}:\n            x = x[:, :1]\n'
                            '        return self.head(x)')
    assert analyze(source)['code'] == 'SHP002'
    assert analyze(source.replace(condition, 'any([x.sum() > 0])'))['status'] == 'UNKNOWN'


def test_embedding_output_preserves_downstream_constraints():
    source = SOURCE.replace('return self.head(x)',
                            'x = torch.nn.Embedding(10, 3)(x.long())\n'
                            '        return self.head(x)')
    assert analyze(source)['code'] == 'SHP002'


def test_lazy_initialization_checks_later_input_width():
    source = SOURCE.replace('nn.Linear(width * 2, 1)', 'nn.LazyLinear(1)')
    source = source.replace('return Model()',
                            'model = Model()\n'
                            '        with torch.no_grad():\n'
                            '            model(torch.zeros(2, 1, 8, 8))\n'
                            '        return model')
    assert analyze(source)['status'] == 'PASS'
    source = source.replace('return self.head(x)',
                            'if x.shape[0] == 1:\n            x = x[:, :1]\n'
                            '        return self.head(x)')
    assert analyze(source, batch=1)['code'] == 'SHP002'
    assert analyze(source.replace('torch.no_grad()', 'external_context()'))[
        'status'] == 'UNKNOWN'


def test_device_metadata_selects_cuda_path_without_running_cuda():
    source = SOURCE.replace('return Model()',
                            "device = torch.device(context['device'])\n"
                            "        width = sum([2, 2]) if device.type == 'cuda' else 1\n"
                            '        return Model(width)')
    assert analyze(source)['status'] == 'PASS'


def test_unordered_fixture_keys_check_every_iteration_order():
    source = SOURCE.replace("return torch.zeros(scenario['batch_size'], *scenario['input_shape'])",
                            "batch = {}\n"
                            "        for name in {'input', 'unused'}:\n"
                            "            batch[name] = "
                            "torch.zeros(scenario['batch_size'], 1, 8, 8)\n"
                            "        return batch['input']")
    result = analyze(source)
    assert result['status'] == 'PASS'
    assert result['set_orders_checked'] == 2
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize('factory', [
    'width = 0\n        for width in {1, 4}:\n            pass\n        return Model(width)',
    'return Model(list({1, 4})[0])',
])
def test_set_order_cannot_select_a_convenient_shape(factory):
    source = SOURCE.replace('return Model()', factory).replace('width * 2, 1', '8, 1')
    result = analyze(source)
    assert result['status'] == 'UNKNOWN'
    assert result['reason'] == 'set order changes forward constraints'


def test_large_unordered_iteration_remains_bounded():
    source = SOURCE.replace('return Model()',
                            'for key in {1, 2, 3, 4, 5, 6}:\n            pass\n'
                            '        return Model()')
    assert analyze(source)['reason'] == 'set iteration budget'


def test_set_membership_and_duplicate_literals_match_python():
    source = SOURCE.replace('return Model()',
                            "width = 4 if 'image' in {'image', 'target'} else 1\n"
                            '        return Model(width * len({1, 1}))')
    assert analyze(source)['status'] == 'PASS'


def test_structured_forward_outputs_preserve_all_tensor_constraints():
    source = SOURCE.replace('return self.head(x)',
                            "return {'logits': self.head(x), 'features': (x, None)}")
    result = analyze(source)
    assert result['status'] == 'PASS'
    assert result['output_shapes'] == [
        {'path': ['logits'], 'shape': [2, 1]}, {'path': ['features', 0], 'shape': [2, 8]},
    ]
    assert analyze(source.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'
    assert analyze(source.replace('(x, None)', 'external_value()'))['status'] == 'UNKNOWN'


def test_train_eval_modes_do_not_skip_state_dependent_shape_errors():
    source = SOURCE.replace('return self.head(x)',
                            'if not self.training:\n            x = x[:, :1]\n'
                            '        return self.head(x)')
    assert analyze(source)['status'] == 'PASS'
    assert analyze(source.replace('return Model()', 'return Model().eval()'))['code'] == 'SHP002'
    assert (analyze(source.replace('return Model()', 'return Model().eval().train()'))['status']
            == 'PASS')


def test_known_configuration_effects_do_not_execute_or_hide_shape_errors(tmp_path):
    directory = tmp_path / 'must_not_be_created'
    prefix = ('import os, warnings, random\nimport torch\n'
              'warnings.filterwarnings("ignore")\nrandom.seed(42)\n'
              'torch.manual_seed(42)\ntorch.backends.cuda.matmul.allow_tf32 = False\n'
              'os.environ["WIDTH"] = "4"\n'
              f'os.makedirs({str(directory)!r}, exist_ok=True)\nH, W = 8, 8\n')
    assert analyze(prefix + SOURCE)['status'] == 'PASS'
    assert not directory.exists()
    assert analyze((prefix + SOURCE).replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'
    assert analyze((prefix + SOURCE).replace('random.seed(42)', 'unknown_setup()'))[
        'status'] == 'UNKNOWN'
    assert analyze((prefix + SOURCE).replace('return Model()',
                    'return Model(int(os.environ.get("WIDTH")))'))['status'] == 'UNKNOWN'


def test_class_configuration_and_static_methods_preserve_shared_values():
    source = SOURCE.replace('class CandidateAdapter:', '''class CandidateAdapter:
    DEFAULTS = {'width': 4}
    @staticmethod
    def config():
        return CandidateAdapter.DEFAULTS
''').replace('return Model()', 'return Model(**self.config())')
    assert analyze(source)['status'] == 'PASS'
    source = source.replace('return Model(**self.config())',
                            "CandidateAdapter.DEFAULTS['width'] = 1\n"
                            '        return Model(**self.config())').replace('width * 2, 1', '8, 1')
    assert analyze(source)['code'] == 'SHP002'
    assert analyze(source.replace("{'width': 4}", 'unknown_configuration()'))[
        'status'] == 'UNKNOWN'


def test_class_method_alias_keeps_the_instance_binding():
    source = SOURCE.replace('    def training_step',
                            '    build_validation_batch = build_train_batch\n'
                            '    def training_step')
    source = source.replace('return Model()',
                            "self.build_validation_batch("
                            "{'batch_size': 2, 'input_shape': [1, 8, 8]}, 'cpu')\n"
                            '        return Model()')
    assert analyze(source)['status'] == 'PASS'


@pytest.mark.parametrize('batch_first', [False, True])
@pytest.mark.parametrize('unbatched', [False, True])
def test_transformer_encoder_checks_mask_and_embedding_shapes(batch_first, unbatched):
    shape = (5, 8) if unbatched else ((2, 5, 8) if batch_first else (5, 2, 8))
    padding = (5,) if unbatched else (2, 5)
    source = f'''
import torch
from torch import nn
class CandidateAdapter:
    def build_model(self, context):
        return nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2, 16, dropout=0.,
            batch_first={batch_first}), 2, norm=nn.LayerNorm(8))
    def build_train_batch(self, scenario, device):
        return torch.ones({shape!r})
    def training_step(self, model, batch, context):
        return model(batch, mask=torch.zeros(5, 5),
                     src_key_padding_mask=torch.zeros({padding!r}))
'''
    result = analyze(source)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == list(shape)
    model = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(
        8, 2, 16, dropout=0., batch_first=batch_first), 2, norm=torch.nn.LayerNorm(8))
    assert list(model(torch.ones(shape), mask=torch.zeros(5, 5),
                      src_key_padding_mask=torch.zeros(padding)).shape) == list(shape)
    for before, after, code in [
        ('mask=torch.zeros(5, 5)', 'mask=torch.zeros(4, 5)', 'SHP003'),
        ('TransformerEncoderLayer(8, 2', 'TransformerEncoderLayer(8, 3', 'SHP002'),
        ('nn.LayerNorm(8)', 'nn.LayerNorm(7)', 'SHP002'),
        (f'torch.ones({shape!r})', f'torch.ones({(*shape[:-1], 7)!r})', 'SHP002'),
    ]:
        assert analyze(source.replace(before, after))['code'] == code
    assert analyze(source.replace('dropout=0.', 'dropout=0., activation=external_activation'))[
        'status'] == 'UNKNOWN'


def test_sequential_index_and_slice_preserve_child_shape_constraints():
    source = SOURCE.replace('self.head = nn.Linear(width * 2, 1)',
                            'self.head = nn.Sequential(nn.Linear(width * 2, 1), nn.Identity())')
    for selected in ['self.head[0]', 'self.head[:1]']:
        variant = source.replace('return self.head(x)', f'return {selected}(x)')
        assert analyze(variant)['output_shape'] == [2, 1]
        assert analyze(variant.replace('width * 2, 1', 'width, 1'))['code'] == 'SHP002'


@pytest.mark.parametrize(('helper', 'call'), [
    ('def width(*values): return values[1]', 'width(2, 3)'),
    ('def width(*values): return 4 + len(values)', 'width()'),
    ('def width(first=2, *values): return first + len(values)', 'width(3, 5, 8)'),
    ('def width(*values, scale=2): return len(values) * scale', 'width(3, 4, scale=3)'),
    ('def width(first, /, *values, **options): return first + options["first"]',
     'width(2, first=3)'),
])
def test_variadic_helper_binding_matches_python(helper, call):
    namespace = {}
    exec(helper, namespace)
    expected_width = eval(call, namespace)
    source = f'''import torch
{helper}
class CandidateAdapter:
    def build_model(self, context):
        return torch.nn.Linear(4, {call})
    def build_train_batch(self, scenario, device):
        return torch.zeros(scenario['batch_size'], 4)
    def training_step(self, model, batch, context):
        return model(batch)
'''
    assert analyze(source)['output_shape'] == [2, expected_width]


@pytest.mark.parametrize(('helper', 'call'), [
    ('def width(first, *values, **options): return first', 'width(2, first=3)'),
    ('def width(first, /, *values): return first', 'width(first=2)'),
    ('def width(first): return first', 'width(2, 3)'),
])
def test_invalid_helper_binding_stays_unresolved(helper, call):
    namespace = {}
    exec(helper, namespace)
    with pytest.raises(TypeError):
        eval(call, namespace)
    source = SOURCE.replace('class Model(nn.Module):', helper + '\nclass Model(nn.Module):')
    source = source.replace('return Model()', f'return Model(width={call})')
    assert analyze(source)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('signature', ['*args, cache=[]', 'cache=[], *args'])
def test_variadic_mutable_defaults_do_not_hide_cross_call_shape_errors(signature):
    source = f'''import torch
def width({signature}):
    cache.append(1)
    return len(cache)
class CandidateAdapter:
    def build_model(self, context):
        return torch.nn.Linear(width(), 1)
    def build_train_batch(self, scenario, device):
        return torch.ones(scenario['batch_size'], width())
    def training_step(self, model, batch, context):
        return model(batch)
'''
    namespace = {}
    exec(source, namespace)
    adapter = namespace['CandidateAdapter']()
    model = adapter.build_model({})
    batch = adapter.build_train_batch({'batch_size': 2}, 'cpu')
    with pytest.raises(RuntimeError, match='mat1 and mat2 shapes'):
        model(batch)
    result = analyze(source)
    assert result['status'] == 'UNKNOWN'
    assert result['reason'] == 'variadic function defaults require immutable constants'


@pytest.mark.parametrize('expression', [
    'x.dim(0)', 'x.dim(axis=0)',
    'torch.nn.functional.unfold(x, 3, extra=True)',
    'torch.nn.functional.unfold(x, 3, stride=True)',
    'torch.nn.functional.unfold(x, 3, kernel_size=3)',
    'torch.nn.functional.unfold(x[0], 3)',
    'torch.nn.functional.unfold(x, (3,))',
])
def test_dim_and_unfold_unsupported_arguments_remain_unknown(expression):
    result = analyze(SOURCE.replace('x = self.conv(x)', f'x = {expression}'))
    assert result['status'] == 'UNKNOWN', result


def test_unfold_keeps_downstream_linear_mismatch_visible():
    source = SOURCE.replace(
        'x = torch.cat([x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))], dim=1)',
        'x = torch.nn.functional.unfold(x, 3, padding=1).mean(dim=2)',
    )
    with pytest.raises(RuntimeError, match='mat1 and mat2 shapes'):
        torch.nn.Linear(8, 1)(torch.nn.functional.unfold(
            torch.ones(2, 4, 8, 8), 3, padding=1).mean(dim=2))
    assert analyze(source)['code'] == 'SHP002'


@pytest.mark.parametrize('expression', [
    'x.diagonal(bogus=1)', 'x.diagonal(0, offset=1)', 'x.diagonal(dim1=True)',
])
def test_diagonal_unsupported_arguments_remain_unknown(expression):
    result = analyze(SOURCE.replace('x = self.conv(x)', f'x = {expression}'))
    assert result['status'] == 'UNKNOWN', result


@pytest.mark.parametrize(('expression', 'code'), [
    ('x.diagonal(dim1=1, dim2=-3)', 'SHP003'),
    ('x.diagonal(dim2=4)', 'SHP001'),
])
def test_diagonal_invalid_axes_are_confirmed_shape_errors(expression, code):
    with pytest.raises((RuntimeError, IndexError)):
        eval(expression, {'x': torch.ones(2, 1, 8, 8)})
    result = analyze(SOURCE.replace('x = self.conv(x)', f'x = {expression}'))
    assert result['code'] == code, result


def test_diagonal_keeps_downstream_linear_mismatch_visible():
    source = SOURCE.replace(
        'x = torch.cat([x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))], dim=1)',
        'x = x.diagonal(dim1=1, dim2=2).mean(dim=1)',
    )
    with pytest.raises(RuntimeError, match='mat1 and mat2 shapes'):
        torch.nn.Linear(8, 1)(torch.ones(2, 4, 8, 8).diagonal(dim1=1, dim2=2).mean(dim=1))
    assert analyze(source)['code'] == 'SHP002'


@pytest.mark.parametrize(('signature', 'call', 'size'), [
    ('cin, cout, pool=True', 'block(1, 4)', 4),
    ('cin, cout, pool=True', 'block(1, 4, False)', 8),
    ('cin, cout, pool=True', 'block(1, 4, pool=False)', 8),
    ('cin, cout, *, pool=True', 'block(1, 4)', 4),
    ('cin, cout, *, pool=True', 'block(1, 4, pool=False)', 8),
])
def test_nested_pool_helper_constant_defaults_and_overrides(signature, call, size):
    source = SOURCE.replace('return Model()', f'''def block({signature}):
            layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU()]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)
        return nn.Sequential({call}, nn.Flatten(), nn.Linear(4 * {size} * {size}, 1))''')
    result = analyze(source)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == [2, 1]
    assert analyze(source.replace(f'4 * {size} * {size}', '3'))['code'] == 'SHP002'


@pytest.mark.parametrize('default', ['[]', '{}', 'set()', 'torch.zeros(1)', 'effect()'])
@pytest.mark.parametrize('keyword_only', [False, True])
def test_nested_mutable_and_effectful_defaults_remain_unknown(default, keyword_only):
    separator = '*, ' if keyword_only else ''
    source = SOURCE.replace('return Model()', f'''def unused({separator}value={default}):
            return value
        return Model()''')
    result = analyze(source)
    assert result['status'] == 'UNKNOWN', result
    assert result['reason'] == 'local function defaults require immutable constants'


@pytest.mark.parametrize('extra_dims', [0, 2])
@pytest.mark.parametrize('broken', [False, True])
def test_bounded_shape_while_loops_keep_shape_errors(extra_dims, broken):
    setup = '        x = x.unsqueeze(1)\n' * extra_dims
    setup += '        while x.dim() > 4 and x.shape[1] == 1:\n            x = x.squeeze(1)\n'
    source = SOURCE.replace('        x = self.conv(x)', setup + '        x = self.conv(x)')
    if broken:
        source = source.replace('width * 2, 1', 'width, 1')
    result = analyze(source)
    assert result['status'] == ('FAIL' if broken else 'PASS'), result


@pytest.mark.parametrize('loop', [
    'while True:\n            pass',
    'while x.sum() > 0:\n            x = x.relu()',
    'while True:\n            break',
])
def test_unbounded_or_data_dependent_while_stays_unknown(loop):
    source = SOURCE.replace('        x = self.conv(x)',
                            '        ' + loop + '\n        x = self.conv(x)')
    assert analyze(source)['status'] == 'UNKNOWN'


def test_invalid_convolution_rank_is_a_failure_not_unbatched_unknown():
    source = SOURCE.replace("torch.zeros(scenario['batch_size'], *scenario['input_shape'])",
                            'torch.zeros(2, 1, 1, 8, 8)')
    result = analyze(source)
    assert result['status'] == 'FAIL', result
    assert result['code'] == 'SHP003'
    with pytest.raises(RuntimeError, match='3D.*4D'):
        torch.nn.Conv2d(1, 4, 3, padding=1)(torch.zeros(2, 1, 1, 8, 8))


def test_valid_unbatched_convolution_remains_unsupported():
    source = SOURCE.replace("torch.zeros(scenario['batch_size'], *scenario['input_shape'])",
                            'torch.zeros(1, 8, 8)')
    result = analyze(source)
    assert result['status'] == 'UNKNOWN', result
    assert torch.nn.Conv2d(1, 4, 3, padding=1)(torch.zeros(1, 8, 8)).shape == (4, 8, 8)


@pytest.mark.parametrize('expression', ['x.amin(dim=(-2, -1))', 'torch.amin(x, dim=(-2, -1))'])
def test_minimum_reduction_shape(expression):
    result = analyze(SOURCE.replace('x.amax(dim=(-2, -1))', expression))
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == [2, 1]


@pytest.mark.parametrize('dims', ['(2, 2)', '(2, 4)'])
def test_minimum_reduction_rejects_invalid_dimensions(dims):
    result = analyze(SOURCE.replace('x.amax(dim=(-2, -1))', f'x.amin(dim={dims})'))
    assert result['status'] == 'FAIL', result
    assert result['code'] == 'SHP001'


@pytest.mark.parametrize('broken', [False, True])
def test_literal_logging_does_not_hide_shape_errors_or_print(capsys, broken):
    source = SOURCE.replace('        x = self.conv(x)',
                            '        print("model setup", 1, sep=":", flush=True)\n'
                            '        x = self.conv(x)')
    if broken:
        source = source.replace('width * 2, 1', 'width, 1')
    result = analyze(source)
    assert result['status'] == ('FAIL' if broken else 'PASS'), result
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('expression', ['print(self)', 'print("value", file=1)',
                                       'print("value", sep=1)', 'print("value", invalid=True)'])
def test_print_with_custom_objects_or_invalid_arguments_stays_unknown(expression):
    result = analyze(SOURCE.replace('        x = self.conv(x)',
                                    '        ' + expression + '\n        x = self.conv(x)'))
    assert result['status'] == 'UNKNOWN', result


@pytest.mark.parametrize('method', ['max', 'min', 'median'])
@pytest.mark.parametrize('index', [0, -2])
def test_reduction_values_index_matches_attribute(method, index):
    expression = f'x.flatten(2).{method}(dim=-1)[{index}]'
    source = SOURCE.replace('x.amax(dim=(-2, -1))', expression)
    result = analyze(source)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == [2, 1]


@pytest.mark.parametrize('index', [0, -2])
def test_reduction_values_index_retains_downstream_shape_error(index):
    source = SOURCE.replace('x.amax(dim=(-2, -1))', f'x.flatten(2).max(dim=-1)[{index}]')
    result = analyze(source.replace('width * 2, 1', 'width, 1'))
    assert result['status'] == 'FAIL', result
    assert result['code'] == 'SHP002'


@pytest.mark.parametrize(('index', 'status'), [('2', 'FAIL'), ('-3', 'FAIL'),
                                             ('0.0', 'UNKNOWN'), ("'values'", 'UNKNOWN')])
def test_reduction_result_invalid_index_is_not_accepted(index, status):
    source = SOURCE.replace('x.amax(dim=(-2, -1))', f'x.flatten(2).max(dim=-1)[{index}]')
    result = analyze(source)
    assert result['status'] == status, result
    if status == 'FAIL':
        assert result['code'] == 'SHP001'


@pytest.mark.parametrize('index', [1, -1])
def test_reduction_indices_have_integer_metadata(index):
    from model_preflight.checks.source.shapes import Interpreter, Tensor

    interpreter = Interpreter(ast.parse('import torch'))
    expression = f'x.max(dim=1)[{index}]'
    result = interpreter.expr(ast.parse(expression, mode='eval').body,
                              {'x': Tensor((2, 3, 4), floating=True)})
    expected = torch.zeros(2, 3, 4).max(dim=1)[index]
    assert result.shape == tuple(expected.shape)
    assert result.floating == expected.dtype.is_floating_point is False
