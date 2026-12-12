"""Final status and scheduler recommendation policy."""

from typing import Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import (
    Classification,
    OverallStatus,
    PolicyMode,
    Severity,
    StageStatus,
)
from model_preflight.core.results import StageResult


def status_from_diagnostics(diagnostics: list[Diagnostic]) -> OverallStatus:
    if any(
        item.classification is Classification.CONFIRMED and item.severity is Severity.ERROR
        for item in diagnostics
    ):
        return OverallStatus.FAIL
    if any(item.classification in {
        Classification.INCONCLUSIVE, Classification.CHECKER_ERROR, Classification.RISK,
    } for item in diagnostics):
        return OverallStatus.INCONCLUSIVE
    return OverallStatus.PASS


def startup_status(
    required_stages: list[StageResult | None], supporting_failures: list[Diagnostic],
) -> OverallStatus:
    """Only completed required startup checks can establish startup success."""
    diagnostics = supporting_failures + [
        item for stage in required_stages if stage is not None for item in stage.diagnostics
    ]
    statuses = {stage.status for stage in required_stages if stage is not None}
    diagnostic_status = status_from_diagnostics(diagnostics)
    if diagnostic_status is OverallStatus.FAIL:
        return OverallStatus.FAIL
    if (not required_stages or any(stage is None for stage in required_stages)
            or statuses != {StageStatus.PASS}
            or diagnostic_status is OverallStatus.INCONCLUSIVE):
        return OverallStatus.INCONCLUSIVE
    return OverallStatus.PASS


def workflow_decision(
    required_stages: list[StageResult | None],
    supporting_diagnostics: list[Diagnostic],
    workflow: Any,
    contract_sha256: str | None,
    required_obligations: list[str],
    unresolved_source: list[str],
    *,
    gpu_target: bool,
) -> tuple[OverallStatus, list[str]]:
    """A bounded startup pass is necessary, but cannot certify a whole workflow."""
    startup = startup_status(required_stages, supporting_diagnostics)
    unresolved = list(unresolved_source)
    if startup is not OverallStatus.PASS:
        unresolved.extend(
            f"required stage {stage.name} is {stage.status.value}"
            if stage is not None else "required stage has no evidence"
            for stage in required_stages if stage is None or stage.status is not StageStatus.PASS
        )
        if startup is OverallStatus.INCONCLUSIVE and not unresolved:
            unresolved.append("required checks contain unresolved diagnostics")
    if not isinstance(workflow, dict):
        unresolved.append("complete workflow evidence is missing")
        workflow = {}
    if not contract_sha256 or workflow.get("contract_sha256") != contract_sha256:
        unresolved.append("workflow evidence is not bound to the validated contract")
    if workflow.get("status") != "PASS":
        unresolved.append("required CPU workflow obligations have not all passed")
    if not isinstance(workflow.get("scope"), str) or not workflow["scope"].strip():
        unresolved.append("workflow evidence has no explicit scope")
    required = workflow.get("required_obligations")
    if (not isinstance(required, list) or not required
            or not all(isinstance(name, str) and name for name in required)
            or len(required) != len(set(required))
            or not required_obligations or not set(required_obligations).issubset(required)):
        unresolved.append("workflow does not identify all required obligations")
        required = required_obligations
    obligations = workflow.get("obligations")
    if not isinstance(obligations, list):
        obligations = []
    for name in required:
        matching = [item for item in obligations
                    if isinstance(item, dict) and item.get("name") == name]
        if (len(matching) != 1 or matching[0].get("status") != "PASS"
                or not isinstance(matching[0].get("evidence"), dict)
                or not matching[0]["evidence"]):
            unresolved.append(f"required workflow obligation {name} lacks passing evidence")
    risks = workflow.get("gpu_only_risks")
    if not isinstance(risks, list):
        unresolved.append("workflow has no explicit remaining GPU risk assessment")
        risks = []
    for risk in risks:
        if (not gpu_target or not isinstance(risk, dict)
                or not isinstance(risk.get("kind"), str)
                or risk.get("kind") not in {
                    "custom_cuda_kernel", "target_precision", "target_gpu_execution",
                }
                or risk.get("requires_gpu_execution") is not True
                or not all(isinstance(risk.get(key), str) and risk[key].strip()
                           for key in ("id", "behavior", "reason"))
                or not isinstance(risk.get("evidence"), dict) or not risk["evidence"]):
            unresolved.append("remaining uncertainty is not evidenced as GPU execution only")
    # An independently proven candidate defect remains a failure even if other checks lack evidence.
    if startup is OverallStatus.FAIL:
        return OverallStatus.FAIL, unresolved
    if unresolved:
        return OverallStatus.INCONCLUSIVE, unresolved
    return (OverallStatus.PASS_WITH_RISK if risks else OverallStatus.PASS), []


def submission_recommendation(status: OverallStatus, mode: PolicyMode) -> bool:
    return status in {OverallStatus.PASS, OverallStatus.PASS_WITH_RISK,
                      OverallStatus.PASS_INCONCLUSIVE}
