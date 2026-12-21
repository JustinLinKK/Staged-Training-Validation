"""Decisions for the observed bounded startup, retaining source findings."""

from pathlib import Path
from typing import Any

import jsonschema

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, OverallStatus, Severity, StageStatus
from model_preflight.core.policies import startup_status
from model_preflight.core.results import StageResult
from model_preflight.manifest.loader import _schema
from model_preflight.manifest.submission import submission_hash


def inconclusive_admission(
    stages: list[StageResult], *, supported_path: bool = True, receipt_valid: bool = True,
) -> dict[str, Any]:
    """Decide provisional admission from completed, contract-bound prerequisites."""
    reasons: list[str] = []
    prerequisites = {name: "MISSING" for name in (
        "submission_contract", "static_source", "hardware")}
    by_name = {name: [stage for stage in stages if stage.name == name]
               for name in prerequisites}
    contract = by_name["submission_contract"]
    resolved = contract[0].evidence.get("resolved_submission") if len(contract) == 1 else None
    digest = contract[0].evidence.get("contract_sha256") if len(contract) == 1 else None
    valid_contract = False
    if len(contract) == 1 and contract[0].status is StageStatus.PASS and isinstance(resolved, dict):
        schema = _schema()
        validator = jsonschema.Draft202012Validator(
            {"$defs": schema["$defs"], "$ref": "#/$defs/submission"})
        try:
            valid_contract = (
                validator.is_valid(resolved) and submission_hash(resolved) == digest
                and isinstance(resolved.get("code_root"), str)
                and Path(resolved["code_root"]).is_absolute()
                and isinstance(resolved.get("callable_files"), dict)
                and resolved["entrypoint"] in resolved["callable_files"]
                and not contract[0].diagnostics)
        except (TypeError, ValueError):
            valid_contract = False
    prerequisites["submission_contract"] = "PASS" if valid_contract else "UNVERIFIED"
    if not valid_contract:
        reasons.append("a validated, hash-bound resolved launch contract is required")
    if not supported_path:
        reasons.append("component or analysis-only execution cannot authorize submission")
    if not receipt_valid or any(stage.evidence.get("admission_receipt_valid") is False
                                or stage.evidence.get("termination_cause") == "protocol_error"
                                for stage in stages if stage.name == "startup"):
        reasons.append("startup receipt is malformed or does not match its prerequisites")
    source = by_name["static_source"]
    hardware = by_name["hardware"]
    if valid_contract:
        assert isinstance(resolved, dict)
        declared = {item["path"] for item in resolved["code_files"]
                    if Path(item["path"]).suffix == ".py"}
        if (len(source) == 1 and source[0].status not in {
                StageStatus.INTERNAL_ERROR, StageStatus.SKIPPED}
                and source[0].evidence.get("contract_sha256") == digest
                and source[0].evidence.get("startup_blocking") is False
                and source[0].evidence.get("source_scope")
                == "declared code files and actual shared pipeline"
                and isinstance(source[0].evidence.get("python_files"), list)
                and all(isinstance(path, str) for path in source[0].evidence["python_files"])
                and declared and declared == set(source[0].evidence["python_files"])
                and not any(item.classification is Classification.CHECKER_ERROR
                            for item in source[0].diagnostics)):
            prerequisites["static_source"] = "PASS"
        if resolved["settings"]["device"] == "cpu":
            prerequisites["hardware"] = "NOT_APPLICABLE"
        elif (len(hardware) == 1 and hardware[0].status is StageStatus.PASS
              and hardware[0].evidence.get("contract_sha256") == digest
              and hardware[0].evidence.get("declared_target_environment")
              == resolved.get("target_environment")
              and isinstance(resolved.get("target_environment"), dict)
              and hardware[0].evidence.get("target_fingerprint") == submission_hash({
                  key: resolved["target_environment"].get(key)
                  for key in ("device", "worker", "gpu", "software", "platform")})
              and not hardware[0].diagnostics):
            prerequisites["hardware"] = "PASS"
        for stage in stages:
            if stage.name == "startup" and (
                    stage.status is StageStatus.FAIL
                    or "contract_sha256" in stage.evidence
                    and stage.evidence["contract_sha256"] != digest):
                reasons.append("startup did not provide consistent nonfailing evidence")
            if stage.name == "startup":
                if ("scope" in stage.evidence
                        and stage.evidence["scope"] != "bounded_startup"):
                    reasons.append("startup receipt has an unsupported scope")
                from model_preflight.execution.isolation import is_valid_isolation_evidence

                isolation = stage.evidence.get("isolation")
                if ("isolation" in stage.evidence and not is_valid_isolation_evidence(isolation)
                        or stage.evidence.get("cuda_initialized", False) is not False
                        or stage.evidence.get("cuda_execution", "NOT_RUN") != "NOT_RUN"):
                    reasons.append("startup CPU isolation evidence is invalid")
    for name in ("static_source", "hardware"):
        if prerequisites[name] not in {"PASS", "NOT_APPLICABLE"}:
            reasons.append(f"completed nonfailing {name} prerequisites are required")
    confirmed = any(
        item.classification is Classification.CONFIRMED and item.severity is Severity.ERROR
        and (stage.name in {"startup", "hardware"}
             or stage.name == "static_source" and (
                 item.evidence.get("pipeline_scope") == "shared_pipeline"
                 or item.code == "SRC001" and stage.evidence.get("startup_blocking") is True))
        for stage in stages for item in stage.diagnostics)
    eligible = not reasons and not confirmed
    status = (OverallStatus.FAIL if confirmed else OverallStatus.PASS_INCONCLUSIVE
              if eligible else OverallStatus.BLOCK_INCONCLUSIVE)
    return {"status": status.value, "eligible": eligible, "provisional": eligible,
            "certificate": False, "contract_sha256": digest if valid_contract else None,
            "prerequisites": prerequisites, "reasons": reasons}


def resolve_startup_findings(
    findings: list[Diagnostic], receipt: dict[str, Any], submission: dict[str, Any],
    contract_sha256: str | None,
) -> tuple[list[Diagnostic], list[dict[str, Any]]]:
    unresolved: list[Diagnostic] = []
    resolutions: list[dict[str, Any]] = []
    if (not contract_sha256 or receipt.get("contract_sha256") != contract_sha256
            or receipt.get("pipeline_complete") is not True):
        return findings, []
    files = {str(Path(item["path"]).resolve()): item["sha256"].removeprefix("sha256:")
             for item in submission.get("code_files", [])}
    operations = receipt.get("observed_operations", [])
    execution = receipt.get("source_execution", {})
    for finding in findings:
        path = str(Path(finding.file).resolve()) if finding.file else None
        if finding.file and path not in files:
            candidates = [file for file in files if file.endswith("/" + finding.file)]
            if len(candidates) == 1:
                path = candidates[0]
        interpreted = []
        if finding.classification in {Classification.INCONCLUSIVE, Classification.RISK}:
            for operator in receipt.get("operators", []):
                if (operator.get("execution") != "TRITON_CPU_INTERPRETER"
                        or operator.get("output_comparison") != "MATCH"):
                    continue
                references = {operator["implementation"], *(
                    invocation["kernel"] for invocation in (
                        *operator.get("kernel_launches", []),
                        *operator.get("device_function_calls", []))
                    if invocation.get("completed"))}
                if (finding.code == "TRITON101"
                        and finding.evidence.get("kernel") in references) or (
                    finding.code == "GPU003" and finding.operation == "import"
                    and finding.evidence.get("import", "").split(".")[0] == "triton"
                    and path in files and path in {
                        submission.get("callable_files", {}).get(ref) for ref in references}
                ):
                    interpreted.append(operator["name"])
        if interpreted:
            resolutions.append({"original_diagnostic": finding.to_dict(),
                                "contract_sha256": contract_sha256,
                                "resolution": "bounded_triton_interpreter_comparison",
                                "operators": interpreted,
                                "interpretation": "native CUDA behavior remains unverified"})
            continue
        matches = []
        if (finding.classification in {Classification.INCONCLUSIVE, Classification.RISK}
                and path is not None and path in files and type(finding.line) is int):
            for operation in operations if isinstance(operations, list) else []:
                if not isinstance(operation, dict) or operation.get("status") != "PASS":
                    continue
                call = operation.get("callable", {})
                lines = operation.get("executed_lines", {})
                if (isinstance(call, dict) and call.get("file") == path
                        and isinstance(call.get("sha256"), str)
                        and call["sha256"].removeprefix("sha256:") == files[path]
                        and isinstance(lines, dict) and isinstance(lines.get(path), list)
                        and finding.line in lines[path]
                        and operation.get("role") in receipt.get("completed_checks", [])):
                    matches.append(operation)
        if matches:
            resolutions.append({"original_diagnostic": finding.to_dict(),
                                "contract_sha256": contract_sha256,
                                "resolution": "same_observed_startup_operation",
                                "operations": matches})
        elif (finding.classification in {Classification.INCONCLUSIVE, Classification.RISK}
              and path is not None and path in files and type(finding.line) is int
              and receipt.get("source_trace_complete") is True
              and isinstance(execution, dict) and isinstance(execution.get(path), list)
              and finding.line not in execution[path]):
            resolutions.append({"original_diagnostic": finding.to_dict(),
                                "contract_sha256": contract_sha256,
                                "resolution": "outside_observed_startup_path",
                                "interpretation": "unvisited source remains unverified"})
        else:
            unresolved.append(finding)
    return unresolved, resolutions


def bounded_startup_decision(
    stages: list[StageResult], findings: list[Diagnostic], receipt: dict[str, Any],
    *, gpu_target: bool,
) -> tuple[OverallStatus, list[str]]:
    status = startup_status([*stages], findings)
    if status is not OverallStatus.PASS:
        return status, []
    risks = receipt.get("gpu_only_risks", [])
    if not isinstance(risks, list):
        return OverallStatus.INCONCLUSIVE, ["GPU-only risk evidence is malformed"]
    for risk in risks:
        if (not gpu_target or not isinstance(risk, dict)
                or not isinstance(risk.get("kind"), str)
                or risk.get("kind") not in {
                    "custom_cuda_kernel", "target_precision", "target_gpu_execution"}
                or risk.get("requires_gpu_execution") is not True
                or not all(isinstance(risk.get(key), str) and risk[key].strip()
                           for key in ("id", "behavior", "reason"))
                or not isinstance(risk.get("evidence"), dict) or not risk["evidence"]):
            return OverallStatus.INCONCLUSIVE, ["remaining risk is not GPU-execution-only"]
    return (OverallStatus.PASS_WITH_RISK if risks else OverallStatus.PASS), []
