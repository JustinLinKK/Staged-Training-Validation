"""Minimal JUnit XML serializer for CI."""

from __future__ import annotations

from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement

from model_preflight.core.enums import OverallStatus, StageStatus
from model_preflight.core.results import PreflightReport


def write_junit(report: PreflightReport, path: str | Path) -> None:
    unresolved = report.overall_status in {
        OverallStatus.INCONCLUSIVE, OverallStatus.PASS_INCONCLUSIVE,
        OverallStatus.BLOCK_INCONCLUSIVE}
    supporting = (report.coverage.get("startup", {}).get("supporting_stages", [])
                  if report.coverage.get("scope") == "bounded_startup" else [])
    statuses = [
        StageStatus.SKIPPED
        if (stage.name in supporting and not stage.evidence.get("startup_blocking")
            and stage.status not in {StageStatus.PASS, StageStatus.INTERNAL_ERROR})
        else stage.status
        for stage in report.stages
    ]
    suite = Element(
        "testsuite",
        {
            "name": "model-preflight",
            "tests": str(len(report.stages) + 1),
            "failures": str(sum(status is StageStatus.FAIL for status in statuses)
                            + (report.overall_status is OverallStatus.FAIL)),
            "errors": str(
                sum(status is StageStatus.INTERNAL_ERROR for status in statuses)
            ),
            "skipped": str(
                sum(
                    status in {StageStatus.INCONCLUSIVE, StageStatus.SKIPPED}
                    for status in statuses
                ) + unresolved
            ),
        },
    )
    decision = SubElement(suite, "testcase", {"name": "job_decision", "time": "0"})
    if report.overall_status is OverallStatus.FAIL:
        SubElement(decision, "failure", {"message": "proven candidate failure"})
    elif unresolved:
        SubElement(decision, "skipped", {"message": report.overall_status.value
                   + ": bounded startup is unresolved; no certificate"})
    SubElement(decision, "system-out").text = (
        f"Outcome: {report.overall_status.value}\n"
        f"Scope: {report.coverage.get('scope', 'unspecified')}\n"
        f"Remaining risks: {report.coverage.get('remaining_risks', [])}\n"
        f"Unresolved: {report.coverage.get('unresolved', [])}"
    )
    for stage, status in zip(report.stages, statuses, strict=True):
        case = SubElement(
            suite,
            "testcase",
            {"name": stage.name, "time": f"{stage.duration_seconds:.6f}"},
        )
        message = "\n".join(f"{item.code}: {item.message}" for item in stage.diagnostics)
        if status is not stage.status:
            message = (f"Supporting coverage only; original stage status: {stage.status.value}\n"
                       f"{message}")
        if status is StageStatus.FAIL:
            SubElement(case, "failure", {"message": message or "candidate failure"}).text = message
        elif status is StageStatus.INTERNAL_ERROR:
            SubElement(case, "error", {"message": message or "checker error"}).text = message
        elif status in {StageStatus.INCONCLUSIVE, StageStatus.SKIPPED}:
            SubElement(case, "skipped", {"message": message or status.value})
    ElementTree(suite).write(Path(path), encoding="utf-8", xml_declaration=True)
