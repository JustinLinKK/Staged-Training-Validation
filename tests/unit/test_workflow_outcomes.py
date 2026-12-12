from copy import deepcopy
from xml.etree import ElementTree

import pytest

from model_preflight.cli import main
from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, OverallStatus, Severity, StageStatus
from model_preflight.core.policies import workflow_decision
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.engine.cache import ResultCache
from model_preflight.reporting.json_report import validate_report
from model_preflight.reporting.junit_report import write_junit
from model_preflight.reporting.text_report import render_text

HASH = "sha256:" + "a" * 64
REQUIRED = ["data_provenance", "validation_metric", "full_workflow"]


def complete_workflow():
    return {
        "status": "PASS", "contract_sha256": HASH, "scope": "full declared CPU workflow",
        "required_obligations": REQUIRED.copy(),
        "obligations": [{"name": name, "status": "PASS", "evidence": {"executed": True}}
                        for name in REQUIRED],
        "gpu_only_risks": [],
    }


def gpu_risk():
    return {
        "id": "target_precision", "kind": "target_precision",
        "behavior": "target GPU numerical execution",
        "reason": "CPU reference cannot establish CUDA rounding behavior",
        "requires_gpu_execution": True,
        "evidence": {"metadata_compatibility": "PASS", "target_execution": "NOT_RUN"},
    }


def decide(workflow, *, stages=None, diagnostics=None, source=None, gpu_target=True):
    return workflow_decision(
        stages if stages is not None else [StageResult("startup", StageStatus.PASS)],
        diagnostics or [], workflow, HASH, REQUIRED, source or [], gpu_target=gpu_target,
    )


def test_public_job_outcomes_and_legacy_workflow_gpu_risk_boundary():
    assert {status.value for status in OverallStatus} == {
        "PASS", "PASS_WITH_RISK", "FAIL", "PASS_INCONCLUSIVE", "BLOCK_INCONCLUSIVE",
        "INCONCLUSIVE",
    }
    workflow = complete_workflow()
    assert decide(workflow) == (OverallStatus.PASS, [])
    workflow["gpu_only_risks"] = [gpu_risk()]
    assert decide(workflow) == (OverallStatus.PASS_WITH_RISK, [])
    assert decide(workflow, gpu_target=False)[0] is OverallStatus.INCONCLUSIVE


@pytest.mark.parametrize("gap", [
    "missing_receipt", "wrong_contract", "missing_scope", "missing_required",
    "arbitrary_required", "duplicate_required", "missing_obligation", "duplicate_obligation",
    "not_applicable", "unsupported_cpu", "missing_evidence", "incomplete_paths",
])
def test_cpu_evidence_gaps_cannot_become_pass_with_risk(gap):
    workflow = complete_workflow()
    workflow["gpu_only_risks"] = [gpu_risk()]
    if gap == "missing_receipt":
        workflow = None
    elif gap == "wrong_contract":
        workflow["contract_sha256"] = "sha256:" + "b" * 64
    elif gap == "missing_scope":
        workflow["scope"] = ""
    elif gap == "missing_required":
        del workflow["required_obligations"]
    elif gap == "arbitrary_required":
        workflow["required_obligations"] = ["toy"]
        workflow["obligations"] = [{"name": "toy", "status": "PASS", "evidence": {"ran": True}}]
    elif gap == "duplicate_required":
        workflow["required_obligations"].append(REQUIRED[0])
    elif gap == "missing_obligation":
        workflow["obligations"].pop()
    elif gap == "duplicate_obligation":
        workflow["obligations"].append(deepcopy(workflow["obligations"][0]))
    elif gap == "not_applicable":
        workflow["obligations"][0]["status"] = "NOT_APPLICABLE"
    elif gap == "unsupported_cpu":
        workflow["obligations"][0]["status"] = "INCONCLUSIVE"
    elif gap == "missing_evidence":
        workflow["obligations"][0]["evidence"] = {}
    elif gap == "incomplete_paths":
        workflow["status"] = "INCONCLUSIVE"
    status, reasons = decide(workflow)
    assert status is OverallStatus.INCONCLUSIVE
    assert reasons


@pytest.mark.parametrize(("field", "value"), [
    ("kind", "missing_dataset"), ("kind", "unsupported_cpu"),
    ("kind", []),
    ("requires_gpu_execution", False), ("requires_gpu_execution", "true"),
    ("evidence", {}), ("reason", ""), ("behavior", ""), ("id", ""),
])
def test_risk_must_identify_evidenced_gpu_only_behavior(field, value):
    workflow = complete_workflow()
    risk = gpu_risk()
    risk[field] = value
    workflow["gpu_only_risks"] = [risk]
    assert decide(workflow)[0] is OverallStatus.INCONCLUSIVE


def test_static_unknown_cannot_be_hidden_by_full_workflow_or_gpu_risk():
    workflow = complete_workflow()
    workflow["gpu_only_risks"] = [gpu_risk()]
    assert decide(workflow, source=["unmodeled data-dependent branch"])[0] \
        is OverallStatus.INCONCLUSIVE


def test_proven_failure_survives_independent_infrastructure_gap():
    failure = Diagnostic("SHP001", Severity.ERROR, "static_source", Classification.CONFIRMED,
                         "matrix inner dimensions differ", evidence={"left": 4, "right": 3})
    infra = Diagnostic("INFRA003", Severity.ERROR, "startup", Classification.CHECKER_ERROR,
                       "worker unavailable")
    stages = [StageResult("startup", StageStatus.INTERNAL_ERROR, diagnostics=[infra])]
    assert decide(None, stages=stages)[0] is OverallStatus.INCONCLUSIVE
    status, unresolved = decide(None, stages=stages, diagnostics=[failure])
    assert status is OverallStatus.FAIL
    assert unresolved


def report(status, *, stages=None):
    workflow = complete_workflow()
    if status is OverallStatus.PASS_WITH_RISK:
        workflow["gpu_only_risks"] = [gpu_risk()]
    return PreflightReport(
        candidate_id="synthetic", candidate_hash=HASH, checker_version="0.1.0",
        overall_status=status,
        gpu_submission_recommended=status in {OverallStatus.PASS, OverallStatus.PASS_WITH_RISK,
                                             OverallStatus.PASS_INCONCLUSIVE},
        normalized_manifest={}, stages=stages or [StageResult("startup", StageStatus.PASS)],
        diagnostics=[], coverage={
            "scope": "declared_workflow", "workflow": workflow,
            "startup": {"outcome_category": status.value},
            "source_shapes": {"status": "PASS"}, "target_metadata": {"status": "PASS"},
            "cuda_execution": {"status": "NOT_RUN"},
            "remaining_risks": workflow["gpu_only_risks"],
            "unresolved": [{"stage": "workflow", "code": "WFL001", "message": "missing suffix"}]
            if status is OverallStatus.INCONCLUSIVE else [],
        },
    )


@pytest.mark.parametrize("status", list(OverallStatus))
def test_outcomes_serialize_and_cli_exit_without_candidate_execution(
    monkeypatch, capsys, status,
):
    value = report(status)
    validate_report(value)
    monkeypatch.setattr("model_preflight.cli.check", lambda *args, **kwargs: value)
    assert main(["check", "not-imported.yaml"]) == {
        OverallStatus.PASS: 0, OverallStatus.PASS_WITH_RISK: 0,
        OverallStatus.FAIL: 10, OverallStatus.INCONCLUSIVE: 20,
        OverallStatus.PASS_INCONCLUSIVE: 0, OverallStatus.BLOCK_INCONCLUSIVE: 20,
    }[status]
    assert status.value in capsys.readouterr().out


def test_junit_unresolved_job_is_not_all_green_when_bounded_stages_pass(tmp_path):
    value = report(OverallStatus.INCONCLUSIVE)
    output = tmp_path / "report.xml"
    write_junit(value, output)
    suite = ElementTree.parse(output).getroot()
    assert suite.attrib["skipped"] == "1"
    assert suite.find("testcase[@name='job_decision']/skipped") is not None
    assert "missing suffix" in output.read_text()


def test_gpu_risk_is_visible_in_text_and_junit(tmp_path):
    value = report(OverallStatus.PASS_WITH_RISK)
    assert "target GPU numerical execution" in render_text(value)
    output = tmp_path / "report.xml"
    write_junit(value, output)
    assert "PASS_WITH_RISK" in output.read_text()
    assert "target GPU numerical execution" in output.read_text()


def test_infrastructure_stage_remains_error_and_is_not_cached(tmp_path):
    stage = StageResult("startup", StageStatus.INTERNAL_ERROR)
    value = report(OverallStatus.INCONCLUSIVE, stages=[stage])
    output = tmp_path / "report.xml"
    write_junit(value, output)
    suite = ElementTree.parse(output).getroot()
    assert suite.attrib["errors"] == "1"
    assert suite.attrib["skipped"] == "1"
    cache = ResultCache(tmp_path / "cache")
    cache.store("infrastructure", value)
    assert cache.load("infrastructure") is None
