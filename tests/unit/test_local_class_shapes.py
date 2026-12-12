"""Synthetic scope cases; these are checker tests, not archived candidate changes."""
import ast
import builtins
from textwrap import dedent, indent

import pytest
import torch

from model_preflight.checks.source.shapes import Interpreter, Unsupported, analyze_shapes

TEMPLATE = '''
import torch
from torch import nn
WIDTH = 4
PREFIX
class CandidateAdapter:
    def build_model(self, context):
BODY
    def build_train_batch(self, scenario, device):
        return torch.ones(scenario["batch_size"], 4)
    def training_step(self, model, batch, context):
        return model(batch)
'''

HEAD = '''
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(width, 1)
    def forward(self, x):
        return self.fc(x)
'''

def source(body, prefix=''):
    return TEMPLATE.replace('PREFIX', prefix).replace(
        'BODY', indent(dedent(body).strip(), '        '))

CASES = []
def add(name, body, expected, cpu, prefix=''):
    CASES.append({'name': name, 'source': source(body, prefix), 'expected': expected, 'cpu': cpu})

add('captured_constructor_width', 'width = 4\n' + HEAD + '\nreturn Head()', 'PASS', 'PASS')
add('late_constructor_binding', 'width = 4\n' + HEAD + '\nwidth = 5\nreturn Head()',
    'FAIL', 'RuntimeError')
add('unbound_cell_does_not_use_global', HEAD.replace('width, 1', 'WIDTH, 1') +
    '\nmodel = Head()\nWIDTH = 5\nreturn model', 'UNKNOWN', 'NameError')
add('ordinary_unbound_local_does_not_use_global',
    'value = WIDTH\nWIDTH = 5\nreturn nn.Linear(value, 1)', 'UNKNOWN', 'UnboundLocalError')
add('helper_method_uses_enclosing_scope', ('width = 4\n' + HEAD).replace(
    'nn.Linear(width, 1)', 'nn.Linear(self.features(), 1)').replace(
    '    def forward(self, x):',
    '    def features(self):\n        return width\n    def forward(self, x):')
    + '\nreturn Head()', 'UNKNOWN', 'PASS')
add('late_forward_binding', ('width = 4\n' + HEAD).replace(
    'nn.Linear(width, 1)', 'nn.Linear(4, 1)').replace(
    'self.fc(x)', 'self.fc(x[:, :width])') + '\nmodel = Head()\nwidth = 2\nreturn model',
    'FAIL', 'RuntimeError')

prefix = 'def make(width):\n' + indent(dedent(HEAD).strip() + '\nreturn Head()', '    ')
add('distinct_factory_calls_keep_distinct_closures',
    'first = make(3)\nsecond = make(4)\nreturn second', 'PASS', 'PASS', prefix)
add('earlier_factory_closure_is_not_overwritten',
    'first = make(3)\nsecond = make(4)\nreturn first', 'FAIL', 'RuntimeError', prefix)

add('nested_returned_closure_remains_unknown', '''
width = 4
class Head(nn.Module):
    def captured(self):
        def read():
            return width
        return read
read = Head().captured()
width = 5
return nn.Linear(read(), 1)
''', 'UNKNOWN', 'RuntimeError')
add('class_inside_local_function_remains_unknown', '''
width = 4
def make():
    class Head(nn.Module):
        def forward(self, x):
            return x[:, :width]
    return Head()
return make()
''', 'UNKNOWN', 'PASS')
add('class_local_names_are_not_method_closure_cells', '''
width = 5
class Head(nn.Module):
    width = 4
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(width, 1)
    def forward(self, x):
        return self.fc(x)
return Head()
''', 'UNKNOWN', 'RuntimeError')
add('duplicate_method_is_not_first_definition', '''
class Head(nn.Module):
    def forward(self, x):
        return nn.Linear(4, 1)(x)
    def forward(self, x):
        return nn.Linear(5, 1)(x)
return Head()
''', 'UNKNOWN', 'RuntimeError')
add('duplicate_class_name_uses_latest_definition', '''
class Head(nn.Module):
    def forward(self, x):
        return nn.Linear(4, 1)(x)
class Head(nn.Module):
    def forward(self, x):
        return nn.Linear(5, 1)(x)
return Head()
''', 'FAIL', 'RuntimeError')
add('conditional_class_rebinding_uses_selected_definition', '''
class Head(nn.Module):
    def forward(self, x):
        return nn.Linear(4, 1)(x)
if True:
    class Head(nn.Module):
        def forward(self, x):
            return nn.Linear(5, 1)(x)
return Head()
''', 'FAIL', 'RuntimeError')
add('rebound_base_alias_remains_unknown', '''
alias = nn
class Head(alias.Module):
    def forward(self, x):
        return nn.Linear(4, 1)(x)
alias = torch
return Head()
''', 'UNKNOWN', 'PASS')
add('rebound_method_module_alias_remains_unknown', '''
alias = nn
class Head(nn.Module):
    def forward(self, x):
        return alias.Linear(4, 1)(x)
model = Head()
alias = torch
return model
''', 'UNKNOWN', 'AttributeError')
add('mutable_method_default_remains_unknown', '''
class Head(nn.Module):
    def forward(self, x, cache=[]):
        cache.append(1)
        return x
return Head()
''', 'UNKNOWN', 'PASS')
add('method_annotation_effects_remain_unknown', '''
class Head(nn.Module):
    def forward(self, x: int):
        return x
return Head()
''', 'UNKNOWN', 'PASS')
add('method_decorator_remains_unknown', '''
class Head(nn.Module):
    @staticmethod
    def forward(x):
        return x
return Head()
''', 'UNKNOWN', 'PASS')
add('class_body_assignment_remains_unknown', '''
class Head(nn.Module):
    width = 4
    def forward(self, x):
        return x
return Head()
''', 'UNKNOWN', 'PASS')
add('custom_call_remains_unknown', '''
class Head(nn.Module):
    def __call__(self, x):
        return x
return Head()
''', 'UNKNOWN', 'PASS')

add('dead_global_in_method_uses_module_scope', '''
WIDTH = 4
class Head(nn.Module):
    def __init__(self):
        if False:
            global WIDTH
        super().__init__()
        self.fc = nn.Linear(WIDTH, 1)
    def forward(self, x):
        return self.fc(x)
return Head()
''', 'UNKNOWN', 'RuntimeError', 'WIDTH = 5')

add('dead_nonlocal_in_method_remains_unknown', '''
width = 4
class Head(nn.Module):
    def __init__(self):
        if False:
            nonlocal width
        width = 5
        super().__init__()
        self.fc = nn.Linear(width, 1)
    def forward(self, x):
        return self.fc(x)
return Head()
''', 'UNKNOWN', 'RuntimeError')

add('dead_global_in_factory_changes_all_forward_reads', '''
first = make(4)
second = make(5)
return first
''', 'UNKNOWN', 'RuntimeError', '''
def make(width):
    if False:
        global WIDTH
    WIDTH = width
    class Head(nn.Module):
        def forward(self, x):
            return nn.Linear(WIDTH, 1)(x)
    return Head()
''')

add('module_setup_class_does_not_capture_stale_globals', 'return MODEL',
    'UNKNOWN', 'RuntimeError', '''
def make():
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 1)
        def forward(self, x):
            return self.fc(x[:, :WIDTH])
    return Head()
MODEL = make()
WIDTH = 2
''')

add('initializer_non_none_return_remains_unknown',
    ('width = 4\n' + HEAD).replace('self.fc = nn.Linear(width, 1)',
                                 'self.fc = nn.Linear(width, 1)\n        return 1')
    + '\nreturn Head()', 'UNKNOWN', 'TypeError')

add('forward_rebinding_remains_unknown', 'width = 4\n' + HEAD + '''
def replaced(x):
    return nn.Linear(5, 1)(x)
model = Head()
model.forward = replaced
return model
''', 'UNKNOWN', 'RuntimeError')

add('internal_call_override_remains_unknown', ('width = 4\n' + HEAD).replace(
    '    def forward(self, x):',
    '    def _call_impl(self, x):\n        return nn.Linear(5, 1)(x)\n    def forward(self, x):')
    + '\nreturn Head()', 'UNKNOWN', 'RuntimeError')

add('missing_super_init_remains_unknown', ('width = 4\n' + HEAD).replace(
    '        super().__init__()\n', '') + '\nreturn Head()', 'UNKNOWN', 'AttributeError')

add('duplicate_super_init_remains_unknown', ('width = 4\n' + HEAD).replace(
    'self.fc = nn.Linear(width, 1)', 'self.fc = nn.Linear(width, 1)\n        super().__init__()')
    + '\nreturn Head()', 'UNKNOWN', 'AttributeError')

add('shadowed_super_remains_unknown', 'width = 4\nsuper = 1\n' + HEAD
    + '\nreturn Head()', 'UNKNOWN', 'TypeError')

add('private_name_is_mangled_not_captured', ('width = 4\n__width = 4\n' + HEAD).replace(
    'self.fc(x)', 'self.fc(x[:, :__width])') + '\nreturn Head()', 'UNKNOWN', 'NameError')

add('constructor_local_super_does_not_use_builtin', ('width = 4\n' + HEAD).replace(
    'self.fc = nn.Linear(width, 1)', 'self.fc = nn.Linear(width, 1)\n        super = 1')
    + '\nreturn Head()', 'UNKNOWN', 'UnboundLocalError')

add('instance_class_mutation_remains_unknown', 'width = 4\n' + HEAD
    + '\nmodel = Head()\nmodel.__class__ = int\nreturn model', 'UNKNOWN', 'TypeError')

add('implicit_class_cell_does_not_capture_factory_class_name', '''
__class__ = nn.Linear
class Head(nn.Module):
    def forward(self, x):
        return __class__(4, 1)(x)
return Head()
''', 'UNKNOWN', 'TypeError')

add('super_call_in_forward_remains_unknown', ('width = 4\n' + HEAD).replace(
    'return self.fc(x)', 'super().__init__()\n        return self.fc(x)')
    + '\nreturn Head()', 'UNKNOWN', 'AttributeError')

add('inherited_method_field_collision_remains_unknown', ('width = 4\n' + HEAD).replace(
    'self.fc', 'self.train') + '\nreturn Head()', 'UNKNOWN', 'ValueError')

add('dead_yield_changes_initializer_function_kind', ('width = 4\n' + HEAD).replace(
    'self.fc = nn.Linear(width, 1)',
    'if False:\n            yield 1\n        self.fc = nn.Linear(width, 1)')
    + '\nreturn Head()', 'UNKNOWN', 'TypeError')

add('dead_yield_changes_forward_function_kind', ('width = 4\n' + HEAD).replace(
    'return self.fc(x)', 'if False:\n            yield 1\n        return self.fc(x)')
    + '\nreturn Head()', 'UNKNOWN', 'AttributeError')

add('async_forward_remains_unknown', ('width = 4\n' + HEAD).replace(
    'def forward(self, x)', 'async def forward(self, x)')
    + '\nreturn Head()', 'UNKNOWN', 'AttributeError')

add('unbound_local_does_not_fall_back_to_builtin', ('width = 4\n' + HEAD).replace(
    'self.fc = nn.Linear(width, 1)', 'self.fc = nn.Linear(int(width), 1)\n        int = 3')
    + '\nreturn Head()', 'UNKNOWN', 'UnboundLocalError')

add('buffer_registration_collision_remains_unknown', ('width = 4\n' + HEAD).replace(
    'self.fc = nn.Linear(width, 1)',
    'self.register_buffer("train", torch.ones(4))\n        self.fc = nn.Linear(width, 1)')
    + '\nreturn Head()', 'UNKNOWN', 'KeyError')

add('registered_module_reassignment_remains_unknown', ('width = 4\n' + HEAD).replace(
    'self.fc = nn.Linear(width, 1)',
    'self.fc = nn.Linear(width, 1)\n        self.fc = torch.ones(4, 1)').replace(
    'self.fc(x)', 'x @ self.fc') + '\nreturn Head()', 'UNKNOWN', 'TypeError')


@pytest.mark.parametrize('case', CASES, ids=[case['name'] for case in CASES])
def test_local_class_scope_matches_cpu(case, monkeypatch):
    def reject_cuda(*args, **kwargs):
        raise AssertionError('CUDA must not initialize')

    monkeypatch.setattr(torch._C, '_cuda_init', reject_cuda)
    result = analyze_shapes(ast.parse(case['source']), 'CandidateAdapter',
                            {'batch_size': 2}, {'task': {}})
    assert result['status'] == case['expected']
    namespace = {}
    exec(compile(case['source'], '<synthetic class control>', 'exec'), namespace)
    adapter = namespace['CandidateAdapter']()
    output = None

    def forward():
        nonlocal output
        model = adapter.build_model({})
        batch = adapter.build_train_batch({'batch_size': 2}, 'cpu')
        output = adapter.training_step(model, batch, {})
        assert output.device.type == 'cpu'

    try:
        if case['cpu'] == 'PASS':
            forward()
        else:
            with pytest.raises(getattr(builtins, case['cpu'])):
                forward()
    finally:
        if output is not None and hasattr(output, 'close'):
            output.close()
    assert not torch.cuda.is_initialized()


def test_local_class_block_without_enclosing_function_stays_unknown():
    interpreter = Interpreter(ast.parse('import torch\nfrom torch import nn'))
    node = ast.parse('class Head(nn.Module):\n    def forward(self, x):\n        return x').body[0]
    with pytest.raises(Unsupported):
        interpreter.block([node], dict(interpreter.env))
