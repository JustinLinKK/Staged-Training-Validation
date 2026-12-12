from pathlib import Path

import jsonschema
import pytest

from model_preflight.api import check
from model_preflight.reporting.json_report import render_json, report_schema, validate_report

FIXTURES = Path(__file__).parents[1] / "fixtures"


def test_json_report_is_schema_valid_and_deterministic() -> None:
    report = check(FIXTURES / "valid.yaml", only={"static_source", "hardware"})
    validate_report(report)
    assert render_json(report) == render_json(report)
    assert '"overall_status": "BLOCK_INCONCLUSIVE"' in render_json(report)


@pytest.mark.parametrize(("source", "code"), [
    ("class CandidateAdapter:\n    def build_model(self): pass\n",
     "SRC_ADAPTER_SIGNATURE001"),
    ("import torch\nif torch.backends.cuda.is_available(): pass\n"
     "class CandidateAdapter: pass\n", "SRC_TORCH_API001"),
    ("import torch\nfrom torch.utils.data import DataLoader\n"
     "def collate(samples, device):\n    return torch.stack(samples).to(device)\n"
     "def loader(dataset, device):\n"
     "    return DataLoader(dataset, num_workers=4, "
     "collate_fn=lambda samples: collate(samples, device))\n"
     "class CandidateAdapter: pass\n", "SRC_DATALOADER_CUDA001"),
])
def test_named_source_diagnostics_produce_valid_failure_reports(tmp_path, source, code):
    (tmp_path / "candidate.py").write_text(source, encoding="utf-8")
    manifest = tmp_path / "preflight.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        "candidate: {id: reporting, root: ., adapter: 'candidate:CandidateAdapter'}\n"
        "task: {name: test}\nscenarios: {train_batch_sizes: [1]}\n"
        "target: {profile: nvidia/a10_24gb}\n", encoding="utf-8",
    )
    report = check(manifest, only={"static_source"})
    assert report.overall_status.value == "FAIL"
    assert any(item.code == code for item in report.diagnostics)
    assert f'"code": "{code}"' in render_json(report)


@pytest.mark.parametrize("code", ["SRC__API001", "SRC_api001", "SRC_API01", "SRC_API001x"])
def test_diagnostic_code_schema_rejects_malformed_names(code):
    schema = report_schema()["$defs"]["diagnostic"]["properties"]["code"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(code)


def test_infrastructure_failure_report_preserves_original_diagnostic():
    from model_preflight.core.diagnostics import Diagnostic
    from model_preflight.core.enums import Classification, OverallStatus, Severity

    report = check(FIXTURES / "valid.yaml", only={"static_source"})
    report.overall_status = OverallStatus.INCONCLUSIVE
    report.diagnostics.append(Diagnostic(
        "INFRA003", Severity.ERROR, "startup", Classification.CHECKER_ERROR,
        "startup worker failed",
    ))
    validate_report(report)
    assert '"code": "INFRA003"' in render_json(report)

