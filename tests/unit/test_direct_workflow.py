import hashlib
import importlib.metadata

import pytest
from test_workflow_execution import cpu_contract, obligation, run_full_workflow

from model_preflight.core.enums import StageStatus
from model_preflight.manifest.submission import validate_submission

SOURCE = '''
import csv
from pathlib import Path
import numpy as np

class Rows:
    def __init__(self, matrix, target):
        self.matrix, self.target = matrix, target
    def __len__(self):
        return self.matrix.shape[0]
    def __getitem__(self, index):
        return self.matrix[index], self.target[index]

def read_rows(path):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    return Rows(np.asarray([[float(r['x']), float(r['z'])] for r in rows], dtype=np.float32),
                np.asarray([[float(r['y'])] for r in rows], dtype=np.float32))

def dataset(context):
    return read_rows(context['resources']['train'])

def validation_dataset(context):
    return read_rows(context['resources']['validation'])

def transform(sample, context):
    return sample

def collate(samples, context):
    return {'features': {'x': np.stack([s[0] for s in samples])},
            'target': np.stack([s[1] for s in samples])}

class Estimator:
    def __init__(self):
        self.predictions = 0
        self.fits = 0
    def fit(self, x, y):
        self.mean = float(y.mean())
        self.fits += 1
    def predict(self, x):
        self.predictions += 1
        return np.full((x.shape[0], 1), self.mean, dtype=np.float32)

def model(context):
    return Estimator()

def fit(model, batch, context):
    model.fit(batch['features']['x'], batch['target'])

def predict(model, batch, context):
    return model.predict(batch['features']['x'])

def validation_predict(model, batch, context):
    return np.clip(predict(model, batch, context), 0, 20)

def validation_metric(prediction, batch, context):
    return float(np.mean((prediction - batch['target']) ** 2))

def entrypoint(state, context):
    batch = {'features': {'x': state.batch['features']['x'].copy()},
             'target': state.batch['target'].copy()}
    fit(state.model, batch, context)
    valid_context = {**context, 'mode': 'validation'}
    rows = validation_dataset(valid_context)
    heldout = collate([transform(rows[i], valid_context) for i in range(len(rows))], valid_context)
    prediction = validation_predict(state.model, heldout, valid_context)
    validation_metric(prediction, heldout, valid_context)
    assert state.model.predictions == 1, 'no redundant training prediction'
    if not context.get('skip_refit', False):
        state.model.fit(batch['features']['x'], batch['target'])
    if not context.get('skip_output', False):
        Path(context['paths']['output_dir'], 'complete.txt').write_text(str(state.model.fits))
'''


def direct_contract(tmp_path, source=SOURCE, sparse=False):
    if sparse:
        source = source.replace('import numpy as np',
                                'import numpy as np\nfrom scipy import sparse')
        source = source.replace(
            "    return Rows(np.asarray([[float(r['x']), float(r['z'])] "
            "for r in rows], dtype=np.float32),",
            "    return Rows(sparse.csr_matrix(np.asarray([[float(r['x']), float(r['z'])] "
            "for r in rows], dtype=np.float32)),")
        source = source.replace('np.stack([s[0] for s in samples])',
                                "sparse.vstack([s[0] for s in samples], format='csr')")
    manifest = cpu_contract(tmp_path, source)
    for name in ['numpy', 'scipy']:
        manifest['submission']['dependencies'].append({
            'name': name, 'version': importlib.metadata.version(name)})
    manifest['submission']['settings'].update(cpu_batch_size=2, cpu_validation_batch_size=1)
    code = tmp_path / 'candidate.py'
    assert hashlib.sha256(code.read_bytes()).hexdigest() == \
        manifest['submission']['code_files'][0]['sha256']
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


@pytest.mark.parametrize('sparse', [False, True])
def test_equivalent_native_fit_and_one_heldout_prediction(tmp_path, sparse):
    result = run_full_workflow(direct_contract(tmp_path, sparse=sparse))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    full = obligation(result, 'full_workflow')['evidence']
    assert full['population_bindings']['heldout']['source_binding']['rows'] == 3
    assert full['completed_roles'].count('predict') == 1
    assert obligation(result, 'native_fit')['status'] == 'PASS'
    assert obligation(result, 'output')['status'] == 'PASS'


@pytest.mark.parametrize('change', ['truncate', 'reorder', 'model', 'outside'])
def test_changed_native_heldout_binding_never_completes(tmp_path, change):
    replacements = {
        'truncate': "heldout['features']['x'] = heldout['features']['x'][:1]\n"
                    "    heldout['target'] = heldout['target'][:1]",
        'reorder': "heldout['features']['x'] = heldout['features']['x'][::-1].copy()\n"
                   "    heldout['target'] = heldout['target'][::-1].copy()",
        'model': "state.model = Estimator()\n    state.model.mean = 4.0",
        'outside': 'predict(state.model, heldout, valid_context)',
    }
    source = SOURCE.replace('    prediction = validation_predict',
                            '    ' + replacements[change] + '\n    prediction = validation_predict')
    # The explicit count assertion is not the evidence boundary under test here.
    source = source.replace(
        "    assert state.model.predictions == 1, 'no redundant training prediction'\n", '')
    result = run_full_workflow(direct_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('suffix', ['refit', 'output'])
def test_unexecuted_native_suffix_obligation_is_not_credited(tmp_path, suffix):
    source = SOURCE.replace('    batch = {',
                            "    context['skip_" + suffix + "'] = True\n    batch = {")
    result = run_full_workflow(direct_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'
    name = 'native_fit' if suffix == 'refit' else 'output'
    assert obligation(result, name)['status'] == 'INCONCLUSIVE'


def test_native_nan_metric_is_still_a_failure(tmp_path):
    source = SOURCE.replace("return float(np.mean((prediction - batch['target']) ** 2))",
                            "return float('nan')")
    result = run_full_workflow(direct_contract(tmp_path, source))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'VAL001'


def test_rebound_dataset_accessor_is_not_a_valid_source_proof(tmp_path):
    source = SOURCE.replace('    rows = validation_dataset(valid_context)',
                            '    Rows.__getitem__ = lambda self, index: '
                            '(self.matrix[index], self.target[index])\n'
                            '    rows = validation_dataset(valid_context)')
    result = run_full_workflow(direct_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'


def test_descriptor_with_copied_code_is_not_a_pinned_function(tmp_path):
    descriptor = """class ReboundGetter:
    __code__ = Rows.__getitem__.__code__
    def __get__(self, instance, owner):
        return lambda index: (instance.matrix[index], instance.target[index])

Rows.__getitem__ = ReboundGetter()

"""
    source = SOURCE.replace('def dataset(context):', descriptor + 'def dataset(context):')
    result = run_full_workflow(direct_contract(tmp_path, source))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'
    assert any('ordinary pinned functions' in reason
               for reason in obligation(result, 'full_workflow')['evidence']['unresolved'])
