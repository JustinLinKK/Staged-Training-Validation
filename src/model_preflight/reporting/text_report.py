"""Human-readable terminal report."""

from model_preflight.core.results import PreflightReport


def render_text(report: PreflightReport) -> str:
    startup = report.coverage.get("startup", {})
    bounded_startup = report.coverage.get("scope") == "bounded_startup"
    marker = (" (CUDA_NOT_RUN)" if bounded_startup else " (GPU_CHECK_REQUIRED)") \
        if report.gpu_check_required else ""
    lines = [
        f"Model Preflight: {report.overall_status.value}{marker}",
        f"Candidate: {report.candidate_id}",
        f"GPU submission recommended: {'yes' if report.gpu_submission_recommended else 'no'}",
        "",
        "Stages:",
    ]
    if bounded_startup:
        lines[3:3] = [f"Outcome category: {startup.get('outcome_category', 'inconclusive')}",
                      "Scope: bounded startup on the recorded configuration and sample"]
        if report.overall_status.value == "PASS_INCONCLUSIVE":
            lines[3:3] = ["Admission: provisional; no startup certificate"]
        elif report.overall_status.value == "BLOCK_INCONCLUSIVE":
            lines[3:3] = ["Admission: blocked; prerequisite evidence is incomplete"]
    elif report.coverage.get("scope") == "component_diagnostics":
        lines[3:3] = ["Scope: component diagnostics; no bounded startup certificate"]
    for stage in report.stages:
        lines.append(f"  {stage.status.value:14} {stage.name} ({stage.duration_seconds:.3f}s)")
    if report.coverage:
        lines.extend(["", "Coverage:",
                      "  Source shapes: " + str(report.coverage.get(
                          'source_shapes', {}).get('status', 'NOT_RUN')),
                      "  Target metadata: " + str(report.coverage.get(
                          'target_metadata', {}).get('status', 'NOT_RUN')),
                      "  CUDA execution: " + str(report.coverage.get(
                          'cuda_execution', {}).get('status', 'NOT_RUN')),
                      "  Stage passes remain valid within their recorded scenarios and scope."])
        for operator in startup.get("operator_substitutions", []):
            execution = ("Triton CPU interpreter + reference comparison"
                         if operator.get("execution") == "TRITON_CPU_INTERPRETER"
                         else "CPU reference")
            lines.append(f"  Operator {operator['name']}: {operator['implementation']} -> "
                         f"{operator['cpu_reference']} ({execution}; "
                         "CUDA equivalence NOT_ESTABLISHED)")
        for risk in report.coverage.get("remaining_risks", []):
            if isinstance(risk, dict):
                lines.append(f"  GPU-only risk {risk.get('id')}: {risk.get('behavior')} "
                             f"({risk.get('reason')}); evidence: {risk.get('evidence')}")
        for unresolved in report.coverage.get("unresolved_startup", []):
            lines.append(f"  Unresolved: {unresolved}")
    if report.diagnostics:
        lines.extend(["", "Diagnostics:"])
        for item in report.diagnostics:
            location = ""
            if item.file:
                location = f" [{item.file}{':' + str(item.line) if item.line else ''}]"
            lines.append(f"  {item.severity.value.upper():7} {item.code}: {item.message}{location}")
    else:
        lines.extend(["", "No diagnostics."])
    lines.extend(["", (
        "Admission covers bounded startup; later training and full-size behavior remain unverified."
        if bounded_startup else "Selected components cannot establish whole-job success."
    ), "Preflight does not establish model quality or target-device performance."])
    return "\n".join(lines) + "\n"

