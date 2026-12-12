"""Distinguish checker filesystem restrictions from candidate defects."""

import pytest
from test_startup_pipeline import SOURCE, contract, run

from model_preflight.core.enums import Classification, StageStatus


@pytest.mark.parametrize(("write", "status", "code", "classification"), [
    ("os.makedirs(context['paths']['workdir'] + '/model', exist_ok=True)",
     StageStatus.INTERNAL_ERROR, "INFRA003", Classification.CHECKER_ERROR),
    ("open(context['paths']['output_dir'] + '/absent/model.joblib', 'w').close()",
     StageStatus.FAIL, "RUN001", Classification.CONFIRMED),
    ("raise ValueError('candidate dimension mismatch')",
     StageStatus.FAIL, "RUN001", Classification.CONFIRMED),
])
def test_output_environment_and_candidate_failures(tmp_path, write, status, code, classification):
    source = SOURCE.replace('import torch', 'import torch\nimport os')
    source = source.replace('def model(context):', 'def model(context):\n    ' + write)
    result = run(contract(tmp_path, source))
    assert result.status is status, result.to_dict()
    assert result.diagnostics[0].code == code
    assert result.diagnostics[0].classification is classification
