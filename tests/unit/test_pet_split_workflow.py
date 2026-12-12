import ast
import hashlib

import pytest
from test_direct_workflow import SOURCE, direct_contract
from test_workflow_execution import obligation, run_full_workflow

from model_preflight.core.enums import StageStatus
from model_preflight.manifest.submission import validate_submission


def split_contract(tmp_path, change=None, fortran=False):
    source = SOURCE.replace('self.matrix, self.target = matrix, target',
                            'self.matrix = matrix\n        self.target = target')
    source = source.replace('return self.matrix[index], self.target[index]',
                            'return self.matrix[index], self.target[index], '
                            'bool(self.target.flags.f_contiguous), '
                            'bool(self.matrix.flags.f_contiguous)')
    source = source.replace("np.stack([s[0] for s in samples])",
                            "(np.asfortranarray if samples[0][3] else np.ascontiguousarray)"
                            "(np.stack([s[0] for s in samples]))")
    source = source.replace("np.stack([s[1] for s in samples])",
                            "(np.asfortranarray if samples[0][2] else np.ascontiguousarray)"
                            "(np.stack([s[1] for s in samples]))")
    tree = ast.parse(source)
    entry = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == 'entrypoint')
    remaining = '\n'.join(ast.unparse(node) for node in entry.body) + '\n'
    metric = "native_score = float(np.mean((prediction - heldout['target']) ** 2))"
    if change == 'nan':
        metric = "native_score = float('nan')"
    remaining = remaining.replace('validation_metric(prediction, heldout, valid_context)',
        metric + "\nvalid_context['_workflow_metric_value'] = native_score\n"
        "validation_metric(prediction, heldout, valid_context)")
    if change in {'refit', 'output'}:
        remaining = "context['skip_" + change + "'] = True\n" + remaining
    if change in {'truncate', 'reorder', 'model'}:
        inject = {
            'truncate': "heldout['features']['x'] = heldout['features']['x'][:1]\n"
                        "heldout['target'] = heldout['target'][:1]\n",
            'reorder': "heldout['features']['x'] = heldout['features']['x'][::-1].copy()\n"
                       "heldout['target'] = heldout['target'][::-1].copy()\n",
            'model': 'state.model = Estimator()\nstate.model.mean = 4.0\n',
        }[change]
        remaining = remaining.replace('prediction = validation_predict',
                                       inject + 'prediction = validation_predict')
        remaining = remaining.replace(
            "assert state.model.predictions == 1, 'no redundant training prediction'\n", '')
    source = source[:source.index('def entrypoint(')]
    source = source.replace("return read_rows(context['resources']['train'])",
                            "return _prepare(context)['train_rows']")
    source = source.replace("return read_rows(context['resources']['validation'])",
                            "return _prepare(context)['valid_rows']")
    source = source.replace("    return float(np.mean((prediction - batch['target']) ** 2))",
        "    if '_workflow_metric_value' in context:\n"
        "        return float(context.pop('_workflow_metric_value'))\n"
        "    values = {'np': np, 'prediction': prediction, 'batch': batch}\n"
        "    _stage('metric.py', values)\n"
        "    return float(values['score'])")
    source += """
def _stage(name, values):
    source = Path(__file__).with_name(name)
    exec(compile(source.read_text(), str(source), 'exec'), values)

def _prepare(context):
    key = '_prepared_' + context.get('mode', 'train')
    if key not in context:
        values = {'_contract': context, 'read_rows': read_rows, 'np': np}
        _stage('preparation.py', values)
        context[key] = values
    return context[key]

def entrypoint(state, context):
    values = _prepare(context)
    values.update({'state': state, 'context': context, 'fit': fit, 'predict': predict,
                   'validation_dataset': validation_dataset, 'collate': collate,
                   'transform': transform, 'validation_predict': validation_predict,
                   'validation_metric': validation_metric, 'Estimator': Estimator,
                   'Path': Path})
    _stage('remaining.py', values)
"""
    preparation = "train_rows = read_rows(_contract['resources']['train'])\n"
    preparation += "valid_rows = read_rows(_contract['resources']['validation'])\n"
    if fortran:
        preparation += 'train_rows.matrix = np.asfortranarray(train_rows.matrix)\n'
        preparation += 'valid_rows.matrix = np.asfortranarray(valid_rows.matrix)\n'
        # Preserve the already bound native layout in the synthetic entrypoint copy.
        remaining = remaining.replace("state.batch['features']['x'].copy()",
                                      "state.batch['features']['x'].copy(order='K')")
    manifest = direct_contract(tmp_path, source)
    metric_source = "score = float(np.mean((prediction - batch['target']) ** 2))\n"
    for name, text in [('preparation.py', preparation), ('remaining.py', remaining),
                       ('metric.py', metric_source)]:
        path = tmp_path / name
        path.write_text(text)
        manifest['submission']['code_files'].append(
            {'path': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    checked = validate_submission(manifest)
    assert checked.status == 'PASS', checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


@pytest.mark.parametrize('fortran', [False, True])
def test_exact_split_keeps_native_metric_refit_output_and_layout(tmp_path, fortran):
    result = run_full_workflow(split_contract(tmp_path, fortran=fortran))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence['workflow']['status'] == 'PASS', result.to_dict()
    full = obligation(result, 'full_workflow')['evidence']
    assert full['pinned_split_programs']['status'] == 'PASS'
    assert full['population_bindings']['heldout']['source_binding']['rows'] == 3
    assert full['completed_roles'].count('validation_metric') == 1


@pytest.mark.parametrize('change', ['truncate', 'reorder', 'model', 'refit', 'output'])
def test_incomplete_or_changed_split_workflow_stays_unresolved(tmp_path, change):
    result = run_full_workflow(split_contract(tmp_path, change))
    assert result.status is StageStatus.PASS, result.to_dict()
    assert obligation(result, 'full_workflow')['status'] == 'INCONCLUSIVE'


def test_actual_native_nonfinite_metric_still_fails(tmp_path):
    result = run_full_workflow(split_contract(tmp_path, 'nan'))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == 'VAL001'
