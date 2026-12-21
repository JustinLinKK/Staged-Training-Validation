import hashlib
from pathlib import Path

import pytest
import yaml

from model_preflight.checks.source import run_static_checks
from model_preflight.manifest import load_manifest
from model_preflight.manifest.submission import current_worker_identity, validate_submission

SOURCE = '''
import torch

def dataset(context):
    return context['resources']['train']

def transform(sample, context):
    return sample

def collate(samples, context):
    return samples

def model(context):
    return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])

def optimizer(model, context):
    return torch.optim.SGD(model.parameters(), lr=0.01)

def forward(model, batch, context):
    return model(batch['features']['x'])

def loss(prediction, batch, context):
    return torch.nn.functional.mse_loss(prediction, batch['target'])

def train(state, context):
    return state
'''

LEGACY = '''
import torch

class CandidateAdapter:
    def build_model(self, context):
        return torch.nn.Linear(2, 1)
    def build_train_batch(self, scenario, device):
        return scenario['ids']
    def training_step(self, model, batch, context):
        return model(batch)
'''


def contract(tmp_path: Path, source=SOURCE, legacy=LEGACY, *, declare_legacy=True, operators=None):
    root = tmp_path / 'candidate'
    root.mkdir()
    code = root / 'pipeline.py'
    code.write_text(source)
    old = root / 'legacy.py'
    old.write_text(legacy)
    data = root / 'train.csv'
    data.write_text('x,z,y\n1,2,3\n')
    for name in ('output', 'scratch'):
        (root / name).mkdir()
    submission = {
        'version': 1, 'kind': 'pytorch', 'entrypoint': 'pipeline:train',
        'code_files': [{'path': str(path),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                       for path in ([code, old] if declare_legacy else [code])],
        'worker': current_worker_identity(), 'dependencies': [],
        'resources': [{'name': 'train', 'kind': 'dataset', 'path': str(data)}],
        'paths': {'workdir': str(root), 'output_dir': str(root / 'output'),
                  'scratch_dir': str(root / 'scratch')},
        'inputs': {'source': 'files',
                   'features': {'x': {'shape': ['batch', 2], 'dtype': 'float32'}},
                   'target': {'shape': ['batch', 1], 'dtype': 'float32',
                              'convention': 'regression'}},
        'settings': {'device': 'cpu', 'seed': 17, 'train_batch_size': 3, 'cpu_batch_size': 2,
                     'precision': 'fp32', 'parameters': {'width': 2}},
        'pipeline': {role: 'pipeline:' + role for role in
                     ('dataset', 'transform', 'collate', 'model', 'optimizer', 'forward', 'loss')},
    }
    if operators is not None:
        submission['operators'] = operators
    path = tmp_path / 'preflight.yaml'
    path.write_text(yaml.safe_dump({
        'schema_version': 1,
        'candidate': {'id': 'static', 'root': str(root), 'adapter': 'legacy:CandidateAdapter'},
        'task': {'name': 'test'}, 'scenarios': {'train_batch_sizes': [8]},
        'target': {'profile': 'nvidia/a10_24gb'}, 'submission': submission,
    }))
    manifest = load_manifest(path)
    validated = validate_submission(manifest)
    assert validated.status == 'PASS', validated.issues
    return manifest, validated.resolved


def test_contract_uses_declared_model_forward_and_batch_without_legacy_ids(tmp_path):
    manifest, resolved = contract(tmp_path)
    result = run_static_checks(manifest, resolved_submission=resolved)
    assert result.status.value == 'PASS', result.to_dict()
    shapes = result.evidence['source_shapes']
    assert len(shapes) == 1
    assert shapes[0]['status'] == 'PASS', shapes
    assert shapes[0]['output_shape'] == [2, 1]
    assert shapes[0]['callables'] == {'model': 'pipeline:model', 'forward': 'pipeline:forward'}
    assert shapes[0]['candidate_imported'] is False
    assert shapes[0]['preparation_executed'] is False
    assert shapes[0]['device_execution'] == 'NOT_RUN'
    assert 'actual shared pipeline' in shapes[0]['scope']
    component = run_static_checks(manifest)
    assert component.evidence['source_shapes'][0]['status'] == 'UNKNOWN'
    assert component.evidence['source_shapes'][0]['reason'] == "'ids'"


@pytest.mark.parametrize(('dtype', 'status'), [('float32', 'PASS'), ('int64', 'FAIL')])
def test_contract_dtype_controls_shape_branch(tmp_path, dtype, status):
    source = SOURCE.replace("return model(batch['features']['x'])", '''
    x = batch['features']['x'].reshape(-1, 2)
    if x.dtype.is_floating_point:
        return model(x)
    return model(x[:, :1])''')
    manifest, resolved = contract(tmp_path, source)
    resolved['inputs']['features']['x']['dtype'] = dtype
    result = run_static_checks(manifest, resolved_submission=resolved)
    shape = result.evidence['source_shapes'][0]
    assert shape['status'] == status, shape
    if status == 'FAIL':
        assert shape['code'] == 'SHP002'


def test_contract_skips_unused_legacy_model_signature_and_environment(tmp_path):
    legacy = LEGACY.replace('build_model(self, context)', 'build_model(self)')
    legacy = legacy.replace("return scenario['ids']", "import os\n        return os.environ['IDS']")
    manifest, resolved = contract(tmp_path, legacy=legacy)
    assert run_static_checks(manifest).status.value == 'FAIL'
    result = run_static_checks(manifest, resolved_submission=resolved)
    assert result.status.value == 'PASS', result.to_dict()
    assert result.evidence['source_shapes'][0]['status'] == 'PASS'


def test_contract_scans_only_declared_files_without_requiring_adapter(tmp_path):
    manifest, resolved = contract(tmp_path, legacy='this is invalid Python!', declare_legacy=False)
    (manifest.candidate.root / 'legacy.py').unlink()
    (manifest.candidate.root / 'unrelated.py').write_text('this is invalid Python!')
    result = run_static_checks(manifest, resolved_submission=resolved)
    assert result.status.value == 'PASS', result.to_dict()
    assert result.evidence['python_files_scanned'] == 1
    assert result.evidence['source_shapes'][0]['status'] == 'PASS'


@pytest.mark.parametrize('source', [
    SOURCE.replace("context['parameters']['width']", '4'),
    SOURCE.replace("return model(batch['features']['x'])",
                   "return model(batch['features']['x']).reshape(7, 3)"),
])
def test_contract_recognizes_actual_model_and_forward_shape_errors(tmp_path, source):
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved)
    assert result.status.value == 'FAIL', result.to_dict()
    shape = result.evidence['source_shapes'][0]
    assert shape['status'] == 'FAIL'
    assert shape['code'] in {'SHP002', 'SHP004'}
    assert shape['file'] == str(manifest.candidate.root / 'pipeline.py')
    assert any(d.code == shape['code'] for d in result.diagnostics)


@pytest.mark.parametrize(('source', 'reason'), [
    (SOURCE.replace("return model(batch['features']['x'])", "return batch['features']['x']"),
     'shared forward did not call the declared model'),
    (SOURCE.replace("context['parameters']['width']", "context['unprovided_width']"),
     'unprovided_width'),
    (SOURCE.replace("return model(batch['features']['x'])",
                    "return model(batch['features']['x']) if torch.cuda.is_available() "
                    "else batch['features']['x']"),
     'shared forward did not call the declared model'),
    (SOURCE.replace("return torch.nn.Linear(context['parameters']['width'], 1)",
                    "import original\n    return original.Model()"), 'original.Model'),
])
def test_unsupported_actual_pipeline_remains_unknown(tmp_path, source, reason):
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert reason in shape['reason']
    assert shape['device_execution'] == 'NOT_RUN'


def test_contract_analysis_does_not_mutate_resolved_context(tmp_path):
    source = SOURCE.replace('def model(context):',
                            "def model(context):\n    context['parameters']['width'] = 4")
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved)
    assert result.evidence['source_shapes'][0]['status'] == 'FAIL'
    assert resolved['settings']['parameters']['width'] == 2


@pytest.mark.parametrize(('imports', 'factory'), [
    ('import legacy as original', 'original.Net()'),
    ('from legacy import Net as ActualNet', 'ActualNet()'),
])
@pytest.mark.parametrize('width', [2, 4])
def test_declared_imported_model_keeps_its_own_globals_and_shape_evidence(
    tmp_path, imports, factory, width,
):
    legacy = f'''import torch
WIDTH = {width}
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(WIDTH, 1)
    def forward(self, x):
        return self.linear(x)
'''
    source = imports + '\nWIDTH = 99\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)", factory)
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('PASS' if width == 2 else 'FAIL'), shape
    assert shape['paths'] == [str(manifest.candidate.root / name)
                              for name in ('pipeline.py', 'legacy.py')]
    if width == 4:
        assert shape['code'] == 'SHP002'
        assert shape['file'] == str(manifest.candidate.root / 'legacy.py')


def test_imported_factory_setup_effect_is_not_executed_or_assumed_safe(tmp_path):
    marker = tmp_path / 'executed'
    legacy = f"open({str(marker)!r}, 'w').write('executed')\n" + LEGACY
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model({})')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'declared module legacy' in shape['reason']
    assert not marker.exists()


@pytest.mark.parametrize('width', [2, 4])
def test_cpu_analysis_selects_cpu_branch_and_context_in_declared_import(tmp_path, width):
    legacy = f'''import torch
WIDTH = 99 if torch.cuda.is_available() else {width}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
''' + LEGACY.replace('torch.nn.Linear(2, 1)', 'torch.nn.Linear(WIDTH, 1).to(DEVICE)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    source = source.replace('def model(context):', '''def model(context):
    if (context['device'] != 'cpu' or context['precision'] != 'fp32'
            or context['batch_size'] != 2):
        return torch.nn.Linear(99, 1)
    if torch.cuda.is_available():
        import gpu_only_extension
        return gpu_only_extension.Model()''')
    manifest, resolved = contract(tmp_path, source, legacy)
    resolved['settings'].update(device='cuda', precision='bf16')
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('PASS' if width == 2 else 'FAIL'), shape
    assert shape['operations'] > 0
    assert shape['scenario'] == {'device': 'cpu', 'precision': 'fp32',
                                 'mode': 'train', 'batch_size': 2}
    assert shape['cuda_available'] is False
    assert shape['cuda_branch_checked'] is False
    assert resolved['settings']['device'] == 'cuda'


def test_declared_dynamic_import_tracks_configuration_without_host_effects(tmp_path, monkeypatch):
    import importlib
    import os

    monkeypatch.setenv('MLEVOLVE_INPUT_DIR', 'host-value-must-not-be-used')
    source = '''import os
import importlib
def original(context):
    os.environ['MLEVOLVE_INPUT_DIR'] = os.path.dirname(context['resources']['train'])
    return importlib.import_module('legacy')
''' + SOURCE.replace("torch.nn.Linear(context['parameters']['width'], 1)",
                     'original(context).CandidateAdapter().build_model(context)')
    legacy = '''import os
ROOT = os.environ.get('MLEVOLVE_INPUT_DIR', './input')
DATA = os.path.join(ROOT, 'train.csv')
''' + LEGACY.replace('torch.nn.Linear(2, 1)',
                     "torch.nn.Linear(2 if DATA == context['resources']['train'] else 4, 1)")
    manifest, resolved = contract(tmp_path, source, legacy)

    def forbidden_import(*args, **kwargs):
        pytest.fail('source analysis imported a module')

    monkeypatch.setattr(importlib, 'import_module', forbidden_import)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'PASS', shape
    assert shape['candidate_imported'] is False
    assert os.environ['MLEVOLVE_INPUT_DIR'] == 'host-value-must-not-be-used'


@pytest.mark.parametrize('module', ["'undeclared'", "context['missing_module']"])
def test_dynamic_import_without_declared_source_stays_unknown(tmp_path, module):
    source = 'import importlib\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        f'importlib.import_module({module}).Net()')
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize('used_by_model', [False, True])
def test_unknown_configuration_propagates_through_paths_without_guessing(
    tmp_path, monkeypatch, used_by_model,
):
    monkeypatch.setenv('UNDECLARED_ROOT', 'host-path')
    legacy = '''import os
ROOT = os.environ.get('UNDECLARED_ROOT', './input')
DATA = os.path.join(ROOT, 'train.csv')
''' + LEGACY.replace('torch.nn.Linear(2, 1)',
                     'torch.nn.Linear(len(DATA), 1)' if used_by_model else 'torch.nn.Linear(2, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('UNKNOWN' if used_by_model else 'PASS'), shape
    if used_by_model:
        assert 'environment value requires declared configuration' in shape['reason']


@pytest.mark.parametrize('used_by_model', [False, True])
@pytest.mark.parametrize('declared_resource', [False, True])
def test_csv_metadata_setup_keeps_row_values_unknown_and_requires_declared_resource(
    tmp_path, used_by_model, declared_resource,
):
    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'''import os
import pandas as pd
import numpy as np
EXISTS = os.path.isfile({str(data)!r})
FRAME = pd.read_csv({str(data)!r})
IDS = FRAME['x'].values
TARGET = FRAME['y'].values.astype(np.float32)
''' + LEGACY.replace('torch.nn.Linear(2, 1)', 'torch.nn.Linear(len(TARGET), 1)'
                     if used_by_model else 'torch.nn.Linear(2, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    if not declared_resource:
        resolved['resources'] = []
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    expected = 'PASS' if declared_resource and not used_by_model else 'UNKNOWN'
    assert shape['status'] == expected, shape
    if declared_resource and used_by_model:
        assert 'CSV row values require runtime data' in shape['reason']
    elif not declared_resource:
        assert 'not a declared resource' in shape['reason']


@pytest.mark.parametrize('reference', ['return x.relu()', 'return x.reshape(7, 3)'])
def test_contract_analyzes_declared_cpu_operator_reference(tmp_path, reference):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            "return context['operators']['custom'](model(batch['features']['x']))")
    legacy = f'def reference(x):\n    {reference}\n'
    source += "\ndef opaque(x):\n    raise RuntimeError('GPU only')\n"
    manifest, resolved = contract(tmp_path, source, legacy, operators={
        'custom': {'implementation': 'pipeline:opaque', 'cpu_reference': 'legacy:reference',
                   'inputs': [{'shape': [None, 1], 'dtype': 'float32'}], 'gradient_inputs': [0]},
    })
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('FAIL' if 'reshape' in reference else 'PASS'), shape
    assert shape['operator_mode'] == 'cpu_reference'
    assert shape['cuda_branch_checked'] is False
    if shape['status'] == 'FAIL':
        assert shape['file'].endswith('/legacy.py')


@pytest.mark.parametrize('expression', [
    'ROOT == "./input"', 'bool(ROOT)', 'len(ROOT)', 'int(ROOT)',
])
def test_unresolved_environment_cannot_select_a_model_branch(tmp_path, expression):
    source = 'import os\nROOT = os.environ.get("UNKNOWN_ROOT", "./input")\n' + SOURCE.replace(
        "context['parameters']['width']", f'2 if {expression} else 4')
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


def test_resource_observation_after_parent_module_mutation_stays_unknown(tmp_path):
    source = 'import os\nos.makedirs("new-data", exist_ok=True)\nimport legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'import os\nEXISTS = os.path.exists({str(data)!r})\n' + LEGACY
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'filesystem observation after candidate mutation' in shape['reason']


@pytest.mark.parametrize('directory', ['output', 'scratch'])
@pytest.mark.parametrize('width', [2, 4])
def test_existing_declared_directory_creation_preserves_resource_observations(
    tmp_path, directory, width,
):
    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'''import os
os.makedirs('./{directory}', exist_ok=True)
EXISTS = os.path.exists({str(data)!r})
''' + LEGACY.replace('torch.nn.Linear(2, 1)', f'torch.nn.Linear({width} if EXISTS else 9, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('PASS' if width == 2 else 'FAIL'), shape


@pytest.mark.parametrize('case', [
    'missing', 'symlink', 'parent', 'exist_ok_false', 'extra_argument',
])
def test_directory_creation_is_only_ignored_for_a_proven_no_op(tmp_path, case):
    root = tmp_path / 'candidate'
    directory = './output/../output' if case == 'parent' else './output'
    arguments = 'exist_ok=False' if case == 'exist_ok_false' else 'exist_ok=True'
    if case == 'extra_argument':
        arguments += ', invalid=True'
    setup = f'import os\nos.makedirs({directory!r}, {arguments})\nimport legacy\n'
    source = setup + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    legacy = f'import os\nEXISTS = os.path.exists({str(root / "train.csv")!r})\n' + LEGACY
    manifest, resolved = contract(tmp_path, source, legacy)
    if case in {'missing', 'symlink'}:
        (root / 'output').rmdir()
        if case == 'symlink':
            (root / 'output').symlink_to(root / 'scratch', target_is_directory=True)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'filesystem observation after candidate mutation' in shape['reason']
    if case == 'missing':
        assert not (root / 'output').exists()


def test_configuration_pop_does_not_reuse_previous_binding(tmp_path):
    source = '''import os
os.environ['MODEL_WIDTH'] = '2'
REMOVED = os.environ.pop('MODEL_WIDTH', '4')
WIDTH = os.getenv('MODEL_WIDTH', '4')
''' + SOURCE.replace("context['parameters']['width']", 'int(WIDTH)')
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize('load', ['import legacy',
                                  "legacy = importlib.import_module('legacy')"])
def test_declared_import_configuration_is_captured_at_import_time(tmp_path, load):
    source = f'''import os
import importlib
os.environ['MODEL_WIDTH'] = '2'
{load}
os.environ['MODEL_WIDTH'] = '4'
''' + SOURCE.replace("torch.nn.Linear(context['parameters']['width'], 1)",
                     'legacy.CandidateAdapter().build_model(context)')
    legacy = 'import os\nWIDTH = int(os.environ["MODEL_WIDTH"])\n' + LEGACY.replace(
        'torch.nn.Linear(2, 1)', 'torch.nn.Linear(WIDTH, 1)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'PASS', shape


@pytest.mark.parametrize('load', ['import legacy', "importlib.import_module('legacy')"])
def test_unused_declared_import_does_not_hide_setup_effects(tmp_path, load):
    marker = tmp_path / 'executed'
    legacy = f'open({str(marker)!r}, "w").write("executed")\n' + LEGACY
    source = f'import importlib\n{load}\n' + SOURCE
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'declared module legacy' in shape['reason']
    assert not marker.exists()


def test_invalid_cuda_probe_call_remains_unknown(tmp_path):
    source = SOURCE.replace("context['parameters']['width']",
                            '2 if torch.cuda.is_available(1) else 4')
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'CUDA availability expects no arguments' in shape['reason']


@pytest.mark.parametrize('width', [2, 4])
def test_declared_torch_hub_cache_is_resolved_across_imports(tmp_path, width):
    cache = tmp_path / 'model_cache'
    cache.mkdir()
    (cache / 'weights.bin').write_bytes(b'local metadata fixture')
    source = f'import torch\ntorch.hub.set_dir({str(cache)!r})\nimport legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    legacy = '''import torch
import os
FOUND = os.path.isfile(os.path.join(torch.hub.get_dir(), 'weights.bin'))
''' + LEGACY.replace('torch.nn.Linear(2, 1)',
                     f'torch.nn.Linear({width} if FOUND else 9, 1)')
    manifest, resolved = contract(tmp_path, source, legacy)
    resolved['resources'].append({'name': 'model_cache', 'path': str(cache), 'kind': 'metadata'})
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('PASS' if width == 2 else 'FAIL'), shape
    assert shape['candidate_imported'] is False


@pytest.mark.parametrize('setup, expression', [
    ('', 'len(torch.hub.get_dir())'),
    ('', 'len(torch.hub.get_dir(1))'),
    ("torch.hub.set_dir('./undeclared')", '2'),
    ("torch.hub.set_dir('/tmp', invalid=True)", '2'),
])
def test_torch_hub_cache_defaults_and_invalid_calls_remain_unknown(tmp_path, setup, expression):
    source = 'import torch\n' + setup + '\n' + SOURCE.replace(
        "context['parameters']['width']", expression)
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'Torch Hub' in shape['reason']


@pytest.mark.parametrize('width', [2, 4])
@pytest.mark.parametrize('probe', ['torch.cuda.is_available', 'available'])
def test_cpu_probe_in_module_try_does_not_hide_cpu_shape_errors(
    tmp_path, monkeypatch, width, probe,
):
    import torch

    def forbidden():
        raise AssertionError('source analysis must not query CUDA')

    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)
    legacy = f'''import torch
from torch.cuda import is_available as available
try:
    if {probe}():
        import unavailable_cuda_extension
        unavailable_cuda_extension.initialize()
except Exception:
    raise RuntimeError('unreachable CPU handler')
''' + LEGACY.replace('torch.nn.Linear(2, 1)', f'torch.nn.Linear({width}, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('PASS' if width == 2 else 'FAIL'), shape
    assert shape['cuda_branch_checked'] is False
    if width == 4:
        assert shape['code'] == 'SHP002'


@pytest.mark.parametrize('block', [
    'try:\n    if torch.cuda.is_available(1):\n        pass\nexcept Exception:\n    pass\n',
    'try:\n    if torch.cuda.is_available(device=0):\n        pass\nexcept Exception:\n    pass\n',
    (
        'try:\n'
        '    if torch.cuda.is_available():\n'
        '        pass\n'
        '    else:\n'
        '        WIDTH = external()\n'
        'except Exception:\n'
        '    pass\n'
    ),
    (
        'try:\n'
        '    if torch.cuda.is_available():\n'
        '        pass\n'
        '    WIDTH = external()\n'
        'except Exception:\n'
        '    pass\n'
    ),
    'try:\n    if torch.cuda.is_available():\n        pass\nfinally:\n    WIDTH = external()\n',
    (
        'try:\n'
        '    if torch.cuda.is_available():\n'
        '        pass\n'
        'except Exception:\n'
        '    pass\n'
        'else:\n'
        '    WIDTH = external()\n'
    ),
    'try:\n    if external.is_available():\n        pass\nexcept Exception:\n    pass\n',
])
def test_cpu_probe_try_does_not_skip_invalid_probes_or_reachable_effects(tmp_path, block):
    manifest, resolved = contract(tmp_path, 'import torch\nimport external\n' + block + SOURCE)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize('scope', ['module', 'function'])
def test_cpu_probe_assignment_in_try_preserves_false_binding(tmp_path, scope):
    block = '''try:
    available = torch.cuda.is_available()
except Exception:
    available = True
'''
    if scope == 'module':
        source = 'import torch\n' + block + SOURCE.replace(
            "context['parameters']['width']", '99 if available else 2')
    else:
        source = SOURCE.replace('def model(context):', 'def model(context):\n' + ''.join(
            '    ' + line + '\n' for line in block.splitlines())).replace(
                "context['parameters']['width']", '99 if available else 2')
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'PASS', shape


def test_cpu_device_selector_try_skips_only_the_unreachable_gpu_branch(tmp_path):
    selector = '''import torch
def select_device():
    try:
        if torch.cuda.is_available():
            return 'cuda'
    except Exception:
        return 'cuda'
    return 'cpu'
'''
    source = selector + SOURCE.replace("context['parameters']['width']",
                                       "2 if select_device() == 'cpu' else 99")
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'PASS', shape


@pytest.mark.parametrize(('factory', 'method', 'size', 'shape'), [
    ("'tf_efficientnet_b0.ns_jft_in1k', pretrained=False", '', 256, [2, 1000]),
    ("'tf_efficientnet_b0.ns_jft_in1k', pretrained=False",
     '.forward_features', 257, [2, 1280, 9, 9]),
    ("'vit_small_patch16_224.dino', pretrained=False, num_classes=0, global_pool='avg'",
     '', 224, [2, 384]),
    ("'vit_small_patch16_224.dino', pretrained=False, num_classes=0, global_pool=''",
     '', 224, [2, 197, 384]),
    ("'vit_small_patch16_224.dino', pretrained=False, num_classes=0",
     '.forward_features', 224, [2, 197, 384]),
])
def test_declared_timm_factory_shapes_without_library_import(
    tmp_path, monkeypatch, factory, method, size, shape,
):
    import builtins
    original_import = builtins.__import__
    def no_timm(name, *args, **kwargs):
        if name == 'timm' or name.startswith('timm.'):
            raise AssertionError('source analysis must not import timm')
        return original_import(name, *args, **kwargs)
    source = 'import timm\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)", f'timm.create_model({factory})'
    ).replace(
        "return model(batch['features']['x'])", f"return model{method}(batch['features']['x'])")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26', 'required': True}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, size, size]
    monkeypatch.setattr(builtins, '__import__', no_timm)
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == shape
    assert result['candidate_imported'] is False


@pytest.mark.parametrize(('factory', 'version', 'shape', 'status'), [
    ("'unknown_model', pretrained=False", '1.0.26', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'tf_efficientnet_b0.ns_jft_in1k', pretrained=True",
     '1.0.26', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'tf_efficientnet_b0.ns_jft_in1k', pretrained=False",
     '1.0.25', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'tf_efficientnet_b0.ns_jft_in1k', pretrained=False", '', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'tf_efficientnet_b0.ns_jft_in1k', features_only=True",
     '1.0.26', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'vit_small_patch16_224.dino', num_classes=1", '1.0.26', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'vit_small_patch16_224.dino', num_classes=0, dynamic_img_size=True",
     '1.0.26', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'vit_small_patch16_224.dino', num_classes=0, global_pool='map'",
     '1.0.26', ['batch', 3, 224, 224], 'UNKNOWN'),
    ("'vit_small_patch16_224.dino', num_classes=0", '1.0.26', ['batch', 3, 256, 256], 'FAIL'),
    ("'tf_efficientnet_b0.ns_jft_in1k'", '1.0.26', ['batch', 4, 224, 224], 'FAIL'),
    ("'tf_efficientnet_b0.ns_jft_in1k'", '1.0.26', ['batch', 224, 224], 'FAIL'),
    ("'tf_efficientnet_b0.ns_jft_in1k'", '1.0.26', [1, 3, 32, 32], 'FAIL'),
])
def test_timm_factory_does_not_guess_versions_options_or_input_shapes(
    tmp_path, factory, version, shape, status,
):
    source = 'import timm\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)", f'timm.create_model({factory})')
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': version}]
    resolved['inputs']['features']['x']['shape'] = shape
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result


@pytest.mark.parametrize(('bias', 'index', 'value', 'status'), [
    (True, 0, '35.0', 'PASS'), (True, 1, '6.0', 'PASS'),
    (True, 2, '35.0', 'FAIL'), (False, 0, '35.0', 'UNKNOWN'),
    (True, 0, "'invalid'", 'UNKNOWN'),
])
def test_constant_linear_bias_initialization_preserves_shape_checks(
    tmp_path, bias, index, value, status,
):
    source = SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        f'''layer = torch.nn.Linear(2, 2, bias={bias})
    torch.nn.init.constant_(layer.bias[{index}], {value})
    return layer''')
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result


@pytest.mark.parametrize(('outputs', 'status'), [
    ('(output[:, 0], output[:, 0])', 'PASS'), ('[output, output]', 'PASS'),
    ('(output, None)', 'UNKNOWN'), ('(output, external())', 'UNKNOWN'),
    ('()', 'UNKNOWN'), ('(output, output.reshape(99))', 'FAIL'),
])
def test_shared_forward_preserves_all_tensor_outputs_and_failures(tmp_path, outputs, status):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            f"output = model(batch['features']['x'])\n    return {outputs}")
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result
    if status == 'PASS':
        assert [item['path'] for item in result['output_shapes']] == [[0], [1]]
        assert all(item['shape'] in ([2], [2, 1]) for item in result['output_shapes'])


@pytest.mark.parametrize(('names', 'status'), [
    ([], 'PASS'), (['other.bin'], 'PASS'), (['weights.bin'], 'FAIL'),
    ([f'other_{index}' for index in range(256)], 'PASS'),
    ([f'other_{index}' for index in range(257)], 'UNKNOWN'),
])
def test_declared_directory_metadata_controls_model_shapes(tmp_path, names, status):
    cache = tmp_path / 'cache'
    cache.mkdir()
    for name in names:
        (cache / name).touch()
    source = 'import os\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "found = any(name.startswith('weights') for name in "
        "os.listdir(context['resources']['cache']))\n"
        "    return torch.nn.Linear(3 if found else 2, 1)")
    manifest, resolved = contract(tmp_path, source)
    resolved['resources'].append({'name': 'cache', 'path': str(cache), 'kind': 'metadata'})
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result
    assert sorted(path.name for path in cache.iterdir()) == sorted(names)


@pytest.mark.parametrize('mode', ['undeclared', 'symlink', 'not_directory', 'invalid_keyword'])
def test_directory_metadata_stays_within_declared_read_boundary(tmp_path, mode):
    cache = tmp_path / 'cache'
    if mode == 'symlink':
        outside = tmp_path / 'outside'
        outside.mkdir()
        cache.symlink_to(outside, target_is_directory=True)
    elif mode == 'not_directory':
        cache.touch()
    else:
        cache.mkdir()
    option = ', invalid=True' if mode == 'invalid_keyword' else ''
    source = 'import os\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        f'names = os.listdir({str(cache)!r}{option})\n    return torch.nn.Linear(2, 1)')
    manifest, resolved = contract(tmp_path, source)
    if mode != 'undeclared':
        resolved['resources'].append({'name': 'cache', 'path': str(cache), 'kind': 'metadata'})
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == 'UNKNOWN', result


@pytest.mark.parametrize(('width', 'handler', 'status'), [
    (2, 'FileNotFoundError', 'PASS'), (3, 'FileNotFoundError', 'FAIL'),
    (2, '(FileNotFoundError, RuntimeError)', 'PASS'), (2, 'OSError', 'PASS'),
    (2, 'Exception', 'PASS'), (2, 'RuntimeError', 'UNKNOWN'),
    (2, 'FileNotFoundError as error', 'UNKNOWN'),
])
def test_proven_missing_file_fallback_keeps_shape_failures(tmp_path, width, handler, status):
    missing = tmp_path / 'missing.bin'
    body = f'''try:
        if not os.path.isfile(context['resources']['weights']):
            raise FileNotFoundError('missing local weights')
        return external_factory()
    except {handler}:
        return torch.nn.Linear({width}, 1)'''
    source = 'import os\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])", body)
    manifest, resolved = contract(tmp_path, source)
    resolved['resources'].append({'name': 'weights', 'path': str(missing),
                                  'kind': 'checkpoint', 'required': False})
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result


@pytest.mark.parametrize('change', ['present', 'shadowed', 'message_call', 'finally', 'preceding'])
def test_missing_file_fallback_never_assumes_unknown_execution(tmp_path, change):
    missing = tmp_path / 'missing.bin'
    if change == 'present':
        missing.touch()
    body = '''try:
        if not os.path.isfile(context['resources']['weights']):
            raise FileNotFoundError('missing')
        return external_factory()
    except FileNotFoundError:
        return torch.nn.Linear(2, 1)'''
    if change == 'message_call':
        body = body.replace("FileNotFoundError('missing')", 'FileNotFoundError(external())')
    elif change == 'finally':
        body += '\n    finally:\n        external()'
    elif change == 'preceding':
        body = body.replace('try:\n', 'try:\n        external()\n')
    source = 'import os\n' + ('FileNotFoundError = 7\n' if change == 'shadowed' else '')
    source += SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])", body)
    manifest, resolved = contract(tmp_path, source)
    resolved['resources'].append({'name': 'weights', 'path': str(missing),
                                  'kind': 'checkpoint', 'required': False})
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == 'UNKNOWN', result


@pytest.mark.parametrize(('definition', 'attribute', 'status'), [
    ('pass', 'output_dim', 'PASS'), ('output_dim = 3', 'output_dim', 'FAIL'),
    ('pass', 'parameters', 'UNKNOWN'),
    ('@property\n    def output_dim(self):\n        return 3', 'output_dim', 'UNKNOWN'),
])
def test_getattr_dimension_metadata_does_not_guess_descriptors(
    tmp_path, definition, attribute, status,
):
    source = 'import torch\nclass Backbone(torch.nn.Module):\n    ' + definition + '\n' + SOURCE
    source = source.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        f"width = getattr(Backbone(), '{attribute}', 2)\n    return torch.nn.Linear(width, 1)")
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result


@pytest.mark.parametrize(('body', 'status'), [
    ('items = zip([2], [1])\n    width = 0\n    for left, right in items:\n'
     '        width = left\n    for left, right in items:\n'
     '        width = 3\n    return torch.nn.Linear(width, 1)', 'PASS'),
    ('items = zip([3], [1])\n    layers = [torch.nn.Linear(a, b) for a, b in items]\n'
     '    return layers[0]', 'FAIL'),
    ('items = zip([2], [1], strict=True)\n'
     '    return torch.nn.Linear(2, 1)', 'UNKNOWN'),
])
def test_zip_of_known_sequences_retains_iterator_consumption(tmp_path, body, status):
    source = SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])", body)
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result


@pytest.mark.parametrize(('literal', 'reshape', 'status'), [
    ('[1.0]', '1, 1', 'PASS'), ('[[1.0, 2.0]]', '1, 2', 'PASS'),
    ('[1.0]', '2, 2', 'FAIL'), ('[[1.0], [1.0, 2.0]]', '1, 1', 'UNKNOWN'),
])
def test_new_tensor_constants_preserve_shapes_and_invalid_reshapes(
    tmp_path, literal, reshape, status,
):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            "output = model(batch['features']['x'])\n"
                            f'    return output + output.new_tensor({literal}).reshape({reshape})')
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result


@pytest.mark.parametrize('scope', ['module', 'function'])
@pytest.mark.parametrize('width', [2, 4])
def test_cuda_probe_try_checks_literal_cpu_else_branch(tmp_path, monkeypatch, scope, width):
    import torch

    def forbidden():
        raise AssertionError('source analysis must not query CUDA')

    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)
    block = '''try:
    if torch.cuda.is_available():
        import unavailable_cuda_extension
        unavailable_cuda_extension.initialize()
    else:
        device = 'cpu'
except Exception:
    device = 'cuda'
'''
    if scope == 'module':
        prefix = 'import torch\n' + block
        expression = 'device'
    else:
        block = block.replace("device = 'cpu'", "return 'cpu'").replace(
            "device = 'cuda'", "return 'cuda'")
        prefix = 'import torch\ndef select_device():\n' + ''.join(
            '    ' + line + '\n' for line in block.splitlines()) + "    return 'cuda'\n"
        expression = 'select_device()'
    source = prefix + SOURCE.replace(
        "context['parameters']['width']", f"{width} if {expression} == 'cpu' else 99")
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == ('PASS' if width == 2 else 'FAIL'), shape
    assert shape['cuda_branch_checked'] is False


@pytest.mark.parametrize('width', [2, 4])
def test_contract_cuda_availability_warning_matches_cpu_scope(tmp_path, width):
    source = SOURCE.replace("context['parameters']['width']",
                            f'{width} if not torch.cuda.is_available() else 99')
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved)
    assert result.status.value == ('PASS' if width == 2 else 'FAIL'), result.to_dict()
    diagnostics = [item for item in result.diagnostics
                   if item.operation == 'torch.cuda.is_available']
    assert len(diagnostics) == 1
    assert diagnostics[0].classification.value == 'informational'
    assert diagnostics[0].evidence['resolution'] == 'contract_cpu_branch'
    assert diagnostics[0].evidence['cuda_branch_checked'] is False


@pytest.mark.parametrize('mutation', [
    'torch.cuda.is_available = custom', 'torch = custom',
    'from custom import torch', 'alias = torch.cuda.is_available',
])
def test_contract_cuda_availability_does_not_assume_shadowed_probe_results(tmp_path, mutation):
    source = SOURCE + '\n' + mutation + '\n'
    source = source.replace("context['parameters']['width']",
                            '2 if torch.cuda.is_available() else 4')
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved)
    diagnostic = next(item for item in result.diagnostics
                      if item.operation == 'torch.cuda.is_available')
    assert diagnostic.classification.value == 'informational'
    assert diagnostic.evidence['resolution'] == 'contract_cpu_execution'
    assert diagnostic.evidence['availability_binding'] == 'UNRESOLVED'
    assert 'cuda_available' not in diagnostic.evidence
    shape = result.evidence['source_shapes'][0]
    assert shape['status'] == ('FAIL' if mutation.startswith('alias =') else 'UNKNOWN'), shape


@pytest.mark.parametrize('arguments', ['1', 'device=0'])
def test_contract_invalid_cuda_probe_is_not_informational(tmp_path, arguments):
    source = SOURCE.replace("context['parameters']['width']",
                            f'2 if torch.cuda.is_available({arguments}) else 4')
    manifest, resolved = contract(tmp_path, source)
    result = run_static_checks(manifest, resolved_submission=resolved)
    assert result.evidence['source_shapes'][0]['status'] == 'UNKNOWN'
    diagnostic = next(item for item in result.diagnostics
                      if item.operation == 'torch.cuda.is_available')
    assert diagnostic.classification.value == 'inconclusive'


_VIT_MODEL = (
    'AutoModel.from_config(ViTConfig(image_size=32, patch_size=8, hidden_size=12, '
    'num_hidden_layers=1, num_attention_heads=3, intermediate_size=24))'
)


def _inspect_declared_vit(
    tmp_path,
    *,
    model=_VIT_MODEL,
    forward="model(pixel_values=batch['features']['x']).pooler_output",
    shape=None,
    version='5.16.1',
    dtype='float32',
):
    source = SOURCE.replace(
        'import torch', 'import torch\nfrom transformers import AutoModel, ViTConfig, ViTModel'
    )
    source = source.replace(
        "torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])", model
    )
    source = source.replace("model(batch['features']['x'])", forward)
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'transformers', 'version': version, 'required': True}]
    resolved['inputs']['features']['x'] = {'shape': shape or ['batch', 3, 32, 32], 'dtype': dtype}
    result = run_static_checks(manifest, resolved_submission=resolved)
    return result.evidence['source_shapes'][0]


@pytest.mark.parametrize(
    ('forward', 'shape'),
    [
        ("model(pixel_values=batch['features']['x']).pooler_output", [2, 12]),
        ("model(batch['features']['x']).last_hidden_state", [2, 17, 12]),
    ],
)
def test_declared_vit_shapes_without_imports(tmp_path, forward, shape):
    import sys

    before = set(sys.modules)
    result = _inspect_declared_vit(tmp_path, forward=forward)
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == shape
    assert not any(
        name == 'transformers' or name.startswith('transformers.')
        for name in set(sys.modules) - before
    )
    assert result['candidate_imported'] is False


@pytest.mark.parametrize(
    ('kwargs', 'status'),
    [
        ({'shape': ['batch', 3, 31, 32]}, 'FAIL'),
        ({'shape': ['batch', 1, 32, 32]}, 'FAIL'),
        ({'shape': ['batch', 3, 32]}, 'FAIL'),
        ({'dtype': 'int64'}, 'PASS'),
        ({'model': _VIT_MODEL.replace('hidden_size=12', 'hidden_size=13')}, 'PASS'),
        ({'model': _VIT_MODEL.replace('hidden_size=12', 'hidden_size=2')}, 'FAIL'),
        ({'model': _VIT_MODEL.replace('patch_size=8', 'patch_size=64')}, 'FAIL'),
        ({'version': '5.15.0'}, 'UNKNOWN'),
        ({'model': _VIT_MODEL.replace('image_size=32', 'image_size=[32, 32]')}, 'UNKNOWN'),
        (
            {'model': _VIT_MODEL.replace('image_size=32', 'image_size=32, pooler_output_size=6')},
            'UNKNOWN',
        ),
        (
            {
                'forward': ("model(batch['features']['x'], "
                            "interpolate_pos_encoding=True).pooler_output")
            },
            'UNKNOWN',
        ),
    ],
)
def test_vit_invalid_inputs_and_unmodeled_options_do_not_pass(tmp_path, kwargs, status):
    result = _inspect_declared_vit(tmp_path, **kwargs)
    assert result['status'] == status, result


def test_vit_direct_factory_and_configuration_attributes(tmp_path):
    model = _VIT_MODEL.replace('AutoModel.from_config', 'ViTModel')
    result = _inspect_declared_vit(
        tmp_path,
        model=model,
        forward="model(batch['features']['x']).pooler_output.reshape(-1, model.config.hidden_size)",
    )
    assert result['status'] == 'PASS', result
    assert result['output_shape'] == [2, 12]


def _inspect_declared_siglip(
    tmp_path,
    *,
    forward="model(pixel_values=batch['features']['x']).pooler_output",
    shape=None,
    config='',
    version='5.16.1',
    setup='',
):
    source = SOURCE.replace(
        'import torch',
        'import torch\nfrom transformers import Siglip2VisionConfig, Siglip2VisionModel',
    )
    source = source.replace(
        "torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        f'Siglip2VisionModel(Siglip2VisionConfig({config}))',
    )
    source = source.replace("return model(batch['features']['x'])", setup + 'return ' + forward)
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'transformers', 'version': version, 'required': True}]
    resolved['inputs']['features']['x'] = {
        'shape': shape or ['batch', 3, 32, 32],
        'dtype': 'float32',
    }
    return run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]


@pytest.mark.parametrize(
    'forward',
    [
        "model(pixel_values=batch['features']['x']).pooler_output",
        "model(batch['features']['x']).pooler_output",
        "model(batch['features']['x'], torch.ones(2, 4)).pooler_output",
        "model(batch['features']['x'], torch.ones(2, 4), torch.ones(2, 2)).pooler_output",
    ],
)
def test_siglip_proven_signature_and_patch_defects(tmp_path, forward):
    import sys

    before = set(sys.modules)
    result = _inspect_declared_siglip(tmp_path, forward=forward)
    assert result['status'] == 'FAIL', result
    assert result['code'] in {'SHP002', 'SHP003'}
    assert not any(
        name == 'transformers' or name.startswith('transformers.')
        for name in set(sys.modules) - before
    )


@pytest.mark.parametrize(
    ('kwargs', 'status'),
    [
        ({'version': '5.15.0'}, 'UNKNOWN'),
        ({'config': 'hidden_size=13, num_attention_heads=3'}, 'FAIL'),
        ({'config': 'num_hidden_layers=1000'}, 'UNKNOWN'),
        ({'config': 'patch_size=[8, 8]'}, 'UNKNOWN'),
        ({'config': 'vision_use_head=False'}, 'UNKNOWN'),
        (
            {
                'shape': ['batch', 4, 768],
                'forward': ("model(batch['features']['x'], torch.ones(2, 4), "
                            "torch.ones(2, 2)).pooler_output"),
            },
            'UNKNOWN',
        ),
    ],
)
def test_siglip_unsupported_semantics_remain_unknown(tmp_path, kwargs, status):
    result = _inspect_declared_siglip(tmp_path, **kwargs)
    assert result['status'] == status, result


def test_siglip_freezing_parameters_does_not_hide_forward_error(tmp_path):
    setup = """model.requires_grad_(False)
    for block in model.encoder.layers[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for parameter in model.post_layernorm.parameters():
        parameter.requires_grad = True
    """
    result = _inspect_declared_siglip(tmp_path, setup=setup)
    assert result['status'] == 'FAIL', result
    assert 'requires' in result['message']


@pytest.mark.parametrize(('setup', 'width', 'status'), [
    ('''for block in self.backbone.blocks[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for name in ('conv_head', 'bn2'):
            module = getattr(self.backbone, name, None)
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad = True''', 1280, 'PASS'),
    ('''for block in self.backbone.blocks:
            for parameter in block.parameters():
                parameter.requires_grad = False
        for parameter in self.backbone.conv_head.parameters():
            parameter.requires_grad = True''', 1280, 'PASS'),
    ('''for parameter in getattr(self.backbone, 'bn2').parameters():
            parameter.requires_grad = True''', 1279, 'FAIL'),
    ('''for parameter in self.backbone.blocks[7].parameters():
            parameter.requires_grad = True''', 1280, 'FAIL'),
    ("self.backbone.eval(); self.head_mode = self.backbone.bn2.training", 1280, 'UNKNOWN'),
    ("self.backbone.eval(); self.head_mode = self.backbone.blocks.training", 1280, 'UNKNOWN'),
    ("self.backbone.bn2.eval()", 1280, 'UNKNOWN'),
    ("self.backbone.blocks.eval()", 1280, 'UNKNOWN'),
    ("self.backbone.conv_head = torch.nn.Identity()", 1280, 'UNKNOWN'),
    ("getattr(self.backbone, 'missing', None)", 1280, 'UNKNOWN'),
    ("getattr(self.backbone, 'bn2', None, 'extra')", 1280, 'UNKNOWN'),
    ("getattr(self.backbone, 'bn2', default=None)", 1280, 'UNKNOWN'),
])
def test_timm_efficientnet_child_freezing_preserves_shape_checks(
    tmp_path, monkeypatch, setup, width, status,
):
    import builtins

    original_import = builtins.__import__

    def no_timm(name, *args, **kwargs):
        assert name != 'timm' and not name.startswith('timm.')
        return original_import(name, *args, **kwargs)

    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        'return Net()') + f'''
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('tf_efficientnet_b0.ns_jft_in1k', pretrained=False)
        {setup}
        self.head = torch.nn.Linear({width}, 1)
    def forward(self, x):
        return self.head(self.backbone.forward_features(x).mean(dim=(2, 3)))
'''
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26', 'required': True}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 256, 256]
    monkeypatch.setattr(builtins, '__import__', no_timm)
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result
    assert result['candidate_imported'] is False
    if status == 'PASS':
        assert result['output_shape'] == [2, 1]


@pytest.mark.parametrize('child', ['conv_head', 'bn2', 'blocks[0]', 'blocks[:2]'])
def test_timm_efficientnet_child_forward_remains_unmodeled(tmp_path, child):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "return timm.create_model('tf_efficientnet_b0.ns_jft_in1k', pretrained=False)"
    ).replace("return model(batch['features']['x'])",
              f"return model.{child}(batch['features']['x'])")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26', 'required': True}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 256, 256]
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == 'UNKNOWN', result


@pytest.mark.parametrize(('width', 'status'), [(2, 'PASS'), (3, 'FAIL')])
def test_seeded_dataset_setup_does_not_hide_model_shapes(tmp_path, monkeypatch, width, status):
    import builtins

    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'''import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
FRAME = pd.read_csv({str(data)!r})
IDS = FRAME['x'].values
TARGET = FRAME['y'].values.astype(np.float32)
INDICES = np.arange(len(IDS))
TRAIN, VALID = train_test_split(INDICES, test_size=0.2, random_state=42, shuffle=True)
''' + LEGACY.replace('class CandidateAdapter:', '''class CandidateAdapter:
    def __init__(self):
        self.train_ids = IDS[TRAIN]
        self.valid_ids = IDS[VALID]
        self.train_targets = TARGET[TRAIN]
        self.valid_targets = TARGET[VALID]
''').replace('torch.nn.Linear(2, 1)', f'torch.nn.Linear({width}, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    original_import = builtins.__import__

    def no_data_imports(name, *args, **kwargs):
        assert name.split('.')[0] not in {'legacy', 'pandas', 'sklearn'}
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_data_imports)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape
    assert shape['candidate_imported'] is False and shape['preparation_executed'] is False
    assert data.read_text() == 'x,z,y\n1,2,3\n'


@pytest.mark.parametrize('use', [
    'len(TARGET)', 'len(TARGET[TRAIN])', 'TARGET[TRAIN][0]',
    '3 if TARGET[TRAIN] else 2', '3 if TARGET[TRAIN] == TARGET[VALID] else 2',
])
def test_seeded_dataset_values_never_prove_model_dimensions(tmp_path, use):
    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'''import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
FRAME = pd.read_csv({str(data)!r})
TARGET = FRAME['y'].values.astype(np.float32)
TRAIN, VALID = train_test_split(
    np.arange(len(TARGET)), test_size=0.2, random_state=42, shuffle=True)
''' + LEGACY.replace('torch.nn.Linear(2, 1)', f'torch.nn.Linear({use}, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize('options', [
    'test_size=0.2, random_state=None, shuffle=True',
    'test_size=1.0, random_state=42, shuffle=True',
    'test_size=0.2, random_state=-1, shuffle=True',
    'test_size=0.2, random_state=42, shuffle=False',
    'test_size=0.2, random_state=42, shuffle=True, stratify=TARGET',
])
def test_seeded_dataset_split_requires_supported_pure_arguments(tmp_path, options):
    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'''import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
TARGET = pd.read_csv({str(data)!r})['y'].values
TRAIN, VALID = train_test_split(np.arange(len(TARGET)), {options})
''' + LEGACY
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize(('width', 'status'), [(2, 'PASS'), (3, 'FAIL')])
def test_large_declared_directory_allows_bounded_early_return(tmp_path, width, status):
    cache = tmp_path / 'cache'
    cache.mkdir()
    for index in range(300):
        (cache / f'{index}.npy').touch()
    source = 'import os\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        f"for name in os.listdir(context['resources']['cache']):\n"
        f"        if name.endswith('.npy'):\n            return torch.nn.Linear({width}, 1)\n"
        "    return torch.nn.Linear(3, 1)")
    manifest, resolved = contract(tmp_path, source)
    resolved['resources'].append({'name': 'cache', 'path': str(cache), 'kind': 'metadata'})
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape


def test_large_declared_directory_keeps_iteration_bound(tmp_path):
    cache = tmp_path / 'cache'
    cache.mkdir()
    for index in range(300):
        (cache / f'{index}.txt').touch()
    source = 'import os\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "for name in os.listdir(context['resources']['cache']):\n"
        "        if name.endswith('.npy'):\n            return torch.nn.Linear(2, 1)\n"
        "    return torch.nn.Linear(2, 1)")
    manifest, resolved = contract(tmp_path, source)
    resolved['resources'].append({'name': 'cache', 'path': str(cache), 'kind': 'metadata'})
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'loop iteration budget' in shape['reason']


@pytest.mark.parametrize('mode', ['entry_count', 'name_bytes'])
def test_large_declared_directory_read_budgets(tmp_path, monkeypatch, mode):
    import os
    from contextlib import contextmanager
    from types import SimpleNamespace

    cache = tmp_path / 'cache'
    cache.mkdir()
    source = 'import os\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "names = os.listdir(context['resources']['cache'])\n    return torch.nn.Linear(2, 1)")
    manifest, resolved = contract(tmp_path, source)
    resolved['resources'].append({'name': 'cache', 'path': str(cache), 'kind': 'metadata'})
    original_scandir = os.scandir

    @contextmanager
    def large_listing(path):
        if Path(path) == cache:
            name = 'x' if mode == 'entry_count' else 'x' * 250
            yield (SimpleNamespace(name=name) for _ in range(100001))
        else:
            with original_scandir(path) as entries:
                yield entries

    monkeypatch.setattr(os, 'scandir', large_listing)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'directory metadata entry budget' in shape['reason']


@pytest.mark.parametrize(('width', 'status'), [(2, 'PASS'), (3, 'FAIL')])
def test_csv_string_cast_retains_unresolved_data_without_hiding_model_shapes(
    tmp_path, width, status,
):
    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'''import pandas as pd
IDS = pd.read_csv({str(data)!r})['x'].values.astype(str)
''' + LEGACY.replace('torch.nn.Linear(2, 1)', f'torch.nn.Linear({width}, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape
    assert shape['candidate_imported'] is False


@pytest.mark.parametrize('setup', [
    'IDS = FRAME["x"].values.astype(str)\nWIDTH = len(IDS)',
    'str = custom\nIDS = FRAME["x"].values.astype(str)\nWIDTH = 2',
    'IDS = FRAME["x"].values.astype(str, copy=False)\nWIDTH = 2',
])
def test_csv_string_cast_does_not_prove_values_or_unknown_converters(tmp_path, setup):
    data = tmp_path / 'candidate' / 'train.csv'
    legacy = f'import pandas as pd\nFRAME = pd.read_csv({str(data)!r})\n{setup}\n' + LEGACY.replace(
        'torch.nn.Linear(2, 1)', 'torch.nn.Linear(WIDTH, 1)')
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        'legacy.CandidateAdapter().build_model(context)')
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize(('method', 'size', 'status', 'output'), [
    ('', 224, 'PASS', [2, 768]),
    ('.forward_features', 224, 'PASS', [2, 201, 768]),
    ('.forward_features', 256, 'PASS', [2, 261, 768]),
    ('.forward_features', 225, 'FAIL', None),
])
def test_declared_dinov3_factory_shapes_without_candidate_import(
    tmp_path, method, size, status, output,
):
    source = 'import timm\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        "timm.create_model('vit_base_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0)"
    ).replace("return model(batch['features']['x'])",
              f"return model{method}(batch['features']['x'])")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, size, size]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape
    if output is not None:
        assert shape['output_shape'] == output
        assert shape['candidate_imported'] is False


@pytest.mark.parametrize(('width', 'status'), [(768, 'PASS'), (769, 'FAIL')])
def test_dinov3_identical_pretrained_fallback_keeps_feature_dimension_checks(
    tmp_path, monkeypatch, width, status,
):
    import builtins

    legacy = '''import torch
import timm
class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.encoder = timm.create_model(
                'vit_base_patch16_dinov3.lvd1689m', pretrained=True, num_classes=0)
        except OSError:
            self.encoder = timm.create_model(
                'vit_base_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0)
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        for block in self.encoder.blocks[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        self.head = torch.nn.Linear(WIDTH, 1)
    def forward(self, image):
        tokens = self.encoder.forward_features(image)
        return self.head(tokens[:, self.encoder.num_prefix_tokens:].mean(dim=1))
'''.replace('WIDTH', str(width))
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)", 'legacy.Backbone()')
    manifest, resolved = contract(tmp_path, source, legacy)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 256, 256]
    original_import = builtins.__import__

    def no_candidate(name, *args, **kwargs):
        assert name not in {'legacy', 'timm'}
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_candidate)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape


@pytest.mark.parametrize('replacement', [
    "model = timm.create_model('vit_small_patch16_224.dino', pretrained=False, num_classes=0)",
    ("model = timm.create_model('vit_base_patch16_dinov3.lvd1689m', "
     "pretrained=False, num_classes=1)"),
    ("model = timm.create_model('vit_base_patch16_dinov3.lvd1689m', "
     "pretrained=False, num_classes=external())"),
    "model = torch.nn.Linear(2, 1)",
])
def test_dinov3_fallback_requires_identical_pure_architecture_arguments(tmp_path, replacement):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "try:\n        model = timm.create_model('vit_base_patch16_dinov3.lvd1689m', "
        "pretrained=True, num_classes=0)\n"
        f"    except OSError:\n        {replacement}\n    return model")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 224, 224]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize(('options', 'version', 'body', 'status'), [
    ('pretrained=True, num_classes=0', '1.0.26', 'return model', 'UNKNOWN'),
    ('pretrained=False, num_classes=0', '1.0.25', 'return model', 'UNKNOWN'),
    ('pretrained=False, num_classes=1', '1.0.26', 'return model', 'UNKNOWN'),
    ("pretrained=False, num_classes=0, global_pool='map'", '1.0.26', 'return model', 'UNKNOWN'),
    ('pretrained=False, num_classes=0, dynamic_img_pad=True', '1.0.26', 'return model', 'UNKNOWN'),
    ('pretrained=False, num_classes=0', '1.0.26', 'return model.blocks[0]', 'UNKNOWN'),
    ('pretrained=False, num_classes=0', '1.0.26', 'return model.blocks[12]', 'FAIL'),
])
def test_dinov3_factory_keeps_version_options_and_child_boundaries(
    tmp_path, options, version, body, status,
):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        f"model = timm.create_model('vit_base_patch16_dinov3.lvd1689m', {options})\n    {body}")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': version}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 224, 224]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape


def test_dinov3_fallback_never_skips_constructor_argument_effects(tmp_path):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "try:\n        model = timm.create_model('vit_base_patch16_dinov3.lvd1689m', "
        "pretrained=True, num_classes=external())\n"
        "    except OSError:\n        model = timm.create_model("
        "'vit_base_patch16_dinov3.lvd1689m', pretrained=False, num_classes=external())\n"
        "    return model")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 224, 224]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize(('reset', 'method', 'output'), [
    ('network.reset_classifier(0)', '', [2, 1280]),
    ('network.reset_classifier(num_classes=0)', '', [2, 1280]),
    ('network.reset_classifier(0)', '.forward_features', [2, 1280, 8, 8]),
    ('alias = network\n    alias.reset_classifier(0)', '', [2, 1280]),
])
def test_efficientnet_classifier_reset_retains_backbone_shapes(tmp_path, reset, method, output):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "network = timm.create_model('tf_efficientnet_b0.ns_jft_in1k', pretrained=False)\n"
        f"    {reset}\n    return network"
    ).replace("return model(batch['features']['x'])",
              f"return model{method}(batch['features']['x'])")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 256, 256]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'PASS', shape
    assert shape['output_shape'] == output
    assert shape['candidate_imported'] is False


@pytest.mark.parametrize(('width', 'status'), [(1280, 'PASS'), (1000, 'FAIL')])
def test_efficientnet_classifier_reset_detects_incompatible_head(tmp_path, width, status):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "network = timm.create_model('tf_efficientnet_b0.ns_jft_in1k', pretrained=False)\n"
        "    network.reset_classifier(0)\n"
        f"    return torch.nn.Sequential(network, torch.nn.Linear({width}, 1))")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 256, 256]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape


@pytest.mark.parametrize('arguments', [
    'True', '1', '0, global_pool=""', '0, num_classes=0', 'num_classes=0, extra=True',
])
def test_efficientnet_classifier_reset_keeps_unmodeled_options_unknown(tmp_path, arguments):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "network = timm.create_model('tf_efficientnet_b0.ns_jft_in1k', pretrained=False)\n"
        f"    network.reset_classifier({arguments})\n    return network")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 256, 256]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize(('values', 'status'), [
    ('[1.0, 2.0]', 'PASS'), ('[[1.0, 2.0]]', 'PASS'), ('[1.0, 2.0, 3.0]', 'FAIL'),
])
def test_as_tensor_literal_buffers_keep_broadcast_checks(tmp_path, values, status):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            f"return model(batch['features']['x'] + torch.as_tensor({values}, "
                            "dtype=torch.float32))")
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape


@pytest.mark.parametrize('arguments', [
    '[[1], [1, 2]]', '[1, 2], device="cuda"', '[1, 2], torch.float32',
    '[1, 2], requires_grad=True', "batch['features']['x']",
])
def test_as_tensor_keeps_unmodeled_conversion_unknown(tmp_path, arguments):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            f"return model(torch.as_tensor({arguments}))")
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize(('flag', 'width', 'status'), [
    ('pretrained', 384, 'PASS'), ('True', 384, 'PASS'),
    ('pretrained', 385, 'FAIL'), ('True', 385, 'FAIL'),
])
def test_vit_small_same_architecture_fallback_and_partial_freezing(
    tmp_path, monkeypatch, flag, width, status,
):
    import builtins

    legacy = '''import torch
import timm
class Backbone(torch.nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        try:
            self.encoder = timm.create_model(
                'vit_small_patch16_224.dino', pretrained=FLAG, num_classes=0)
        except Exception:
            self.encoder = timm.create_model(
                'vit_small_patch16_224.dino', pretrained=False, num_classes=0)
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        if hasattr(self.encoder, 'blocks'):
            for block in self.encoder.blocks[-2:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
        self.head = torch.nn.Linear(WIDTH, 1)
    def forward(self, image):
        image = torch.nn.functional.interpolate(
            image, size=(224, 224), mode='bilinear', align_corners=False)
        tokens = self.encoder.forward_features(image)
        return self.head(tokens[:, 1:].mean(dim=1))
'''.replace('FLAG', flag).replace('WIDTH', str(width))
    source = 'import legacy\n' + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)", 'legacy.Backbone()')
    manifest, resolved = contract(tmp_path, source, legacy)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 256, 256]
    original_import = builtins.__import__

    def no_candidate(name, *args, **kwargs):
        assert name not in {'legacy', 'timm'}
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_candidate)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape
    assert shape['candidate_imported'] is False


@pytest.mark.parametrize('setup', [
    "hasattr = unknown\n    if hasattr(model, 'blocks'):\n        model = model.blocks[0]",
    "if hasattr(model, 'unmodeled_attribute'):\n        model = model.blocks[0]",
    "if hasattr(model, 'blocks', True):\n        model = model.blocks[0]",
    "if hasattr(model, 'blocks'):\n        model = model.blocks[0]",
])
def test_vit_small_attribute_checks_do_not_prove_unknown_modules(tmp_path, setup):
    source = 'import timm\n' + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        "model = timm.create_model('vit_small_patch16_224.dino', pretrained=False, num_classes=0)\n"
        f"    {setup}\n    return model")
    manifest, resolved = contract(tmp_path, source)
    resolved['dependencies'] = [{'name': 'timm', 'version': '1.0.26'}]
    resolved['inputs']['features']['x']['shape'] = ['batch', 3, 224, 224]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape


@pytest.mark.parametrize(('options', 'shape', 'status', 'output'), [
    ("size=(16, 24), mode='bilinear', align_corners=False", [2, 3, 32, 32], 'PASS', [2, 3, 16, 24]),
    ("size=[8, 12], mode='bilinear', align_corners=True", [2, 3, 32, 32], 'PASS', [2, 3, 8, 12]),
    ("size=(0, 24), mode='bilinear', align_corners=False", [2, 3, 32, 32], 'FAIL', None),
    ("size=(16, 24), mode='bilinear', align_corners=False", [2, 3, 32], 'FAIL', None),
    ("size=(16, 24), mode='nearest', align_corners=False", [2, 3, 32, 32], 'UNKNOWN', None),
    ("scale_factor=0.5, mode='bilinear', align_corners=False", [2, 3, 32, 32], 'UNKNOWN', None),
    ("size=(16, 24), mode='bilinear', align_corners=0", [2, 3, 32, 32], 'UNKNOWN', None),
    ("size=(True, 24), mode='bilinear', align_corners=False", [2, 3, 32, 32], 'UNKNOWN', None),
    ("size=(16, 24), mode='bilinear', align_corners=False, antialias=True",
     [2, 3, 32, 32], 'UNKNOWN', None),
])
def test_declared_bilinear_interpolation_keeps_shape_and_option_boundaries(
    tmp_path, options, shape, status, output,
):
    source = SOURCE.replace("torch.nn.Linear(context['parameters']['width'], 1)",
                            'torch.nn.Identity()').replace(
        "return model(batch['features']['x'])",
        f"return torch.nn.functional.interpolate(model(batch['features']['x']), {options})")
    manifest, resolved = contract(tmp_path, source)
    resolved['inputs']['features']['x']['shape'] = ['batch', *shape[1:]]
    result = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert result['status'] == status, result
    if output is not None:
        assert result['output_shape'] == output


@pytest.mark.parametrize(('expression', 'status', 'reason'), [
    ('output.float().sin()', 'PASS', None),
    ('output.half().sin()', 'PASS', None),
    ('output.double().sin()', 'PASS', None),
    ('output.bfloat16().sin()', 'PASS', None),
    ('output.float().sin().reshape(99)', 'FAIL', 'SHP004'),
    ('output.float().sin(1).reshape(99)', 'UNKNOWN', 'sin arguments'),
    ('output.float().sin(out=output).reshape(99)', 'UNKNOWN', 'sin arguments'),
    ('output.long().sin().reshape(99)', 'UNKNOWN', 'known floating dtype'),
    ('output.to(torch.float32).sin().reshape(99)', 'FAIL', 'SHP004'),
    ('torch.empty((2, 1), dtype=torch.float8_e4m3fn).sin().reshape(99)',
     'UNKNOWN', 'known floating dtype'),
    ('output.float().sin_().reshape(99)', 'UNKNOWN', 'tensor.sin_'),
    ('output.float().sin().cos().reshape(99)', 'UNKNOWN', 'tensor.cos'),
    ('torch.sin(output.float()).reshape(99)', 'UNKNOWN', 'call torch.sin'),
])
def test_tensor_sin_preserves_only_supported_shape_information(
    tmp_path, expression, status, reason,
):
    source = SOURCE.replace("return model(batch['features']['x'])",
                            "output = model(batch['features']['x'])\n    return " + expression)
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == status, shape
    if status == 'PASS':
        assert shape['output_shape'] == [2, 1]
    elif status == 'FAIL':
        assert shape['code'] == reason
    else:
        assert reason in shape['reason']
    assert shape['candidate_imported'] is False
    assert shape['device_execution'] == 'NOT_RUN'


@pytest.mark.parametrize('scalar', [
    'output.float().sin().sum().item()',
    'torch.tensor(1).float().sin().item()',
])
def test_tensor_sin_does_not_invent_values_for_numeric_control_flow(tmp_path, scalar):
    source = SOURCE.replace("return model(batch['features']['x'])", f'''
    output = model(batch['features']['x'])
    if {scalar} > 0:
        return output.reshape(99)
    return output''')
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence['source_shapes'][0]
    assert shape['status'] == 'UNKNOWN', shape
    assert 'tensor.item' in shape['reason']
