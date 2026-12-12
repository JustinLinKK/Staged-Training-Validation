import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_preflight.core.enums import OverallStatus


@pytest.mark.parametrize(("statuses", "exit_code"), [
    (["PASS", "PASS_WITH_RISK", "PASS_INCONCLUSIVE"], 0),
    (["BLOCK_INCONCLUSIVE"], 20),
    (["INCONCLUSIVE"], 20),
    (["BLOCK_INCONCLUSIVE", "FAIL"], 10),
])
def test_compatibility_matrix_uses_public_admission_exit_policy(
    monkeypatch, statuses, exit_code,
):
    path = Path(__file__).parents[2] / "scripts/run_compatibility_matrix.py"
    spec = importlib.util.spec_from_file_location("compatibility_matrix", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reports = iter(SimpleNamespace(candidate_id="test", overall_status=OverallStatus(status),
                                   diagnostics=[]) for status in statuses)
    monkeypatch.setattr(module, "check", lambda *args, **kwargs: next(reports))
    monkeypatch.setattr(module.importlib.metadata, "version", lambda package: "test")
    monkeypatch.setattr("sys.argv", [str(path), *[
        argument for status in statuses for argument in ("--manifest", status + ".yaml")]])
    assert module.main() == exit_code
