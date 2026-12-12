"""Public Python API."""

from __future__ import annotations

from pathlib import Path

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, OverallStatus, Severity, StageStatus
from model_preflight.core.exceptions import ManifestError, ProfileError
from model_preflight.core.results import PreflightReport, StageResult
from model_preflight.engine.deadline import Deadline, PreflightTimeout
from model_preflight.engine.runner import PreflightRunner
from model_preflight.engine.startup_policy import inconclusive_admission
from model_preflight.manifest.loader import load_manifest
from model_preflight.version import __version__


def check(
    manifest_path: str | Path,
    *,
    only: set[str] | None = None,
    use_cache: bool | None = None,
) -> PreflightReport:
    """Run configured checks and return a schema-valid report."""
    deadline = Deadline()
    runner = None
    try:
        with deadline.guard():
            manifest = load_manifest(manifest_path)
            deadline.shorten(manifest.execution.total_timeout_seconds)
            runner = PreflightRunner(manifest, only=only, use_cache=use_cache, deadline=deadline)
            report = runner.run()
            if report.coverage.get("startup", {}).get("outcome_category") == "timeout":
                return report
            deadline.stage = "reporting"
            report.to_dict()
            deadline.remaining()
            report.coverage["budget"] = deadline.evidence()
            return report
    except PreflightTimeout:
        if runner is not None:
            return runner.timeout_report()
        diagnostic = Diagnostic(
            "CHK002", Severity.WARNING, deadline.stage, Classification.INCONCLUSIVE,
            f"total preflight budget exhausted during {deadline.stage}",
        )
        return PreflightReport(
            candidate_id=Path(manifest_path).stem, candidate_hash="sha256:" + "0" * 64,
            checker_version=__version__, overall_status=OverallStatus.BLOCK_INCONCLUSIVE,
            gpu_submission_recommended=False, normalized_manifest={},
            stages=[StageResult(deadline.stage, StageStatus.INCONCLUSIVE,
                                diagnostics=[diagnostic])], diagnostics=[diagnostic],
            coverage={"scope": "bounded_startup", "budget": deadline.evidence(),
                      "identity_status": "not_resolved_before_timeout",
                      "inconclusive_admission": inconclusive_admission([]),
                      "startup": {"certificate": False, "status": "BLOCK_INCONCLUSIVE"}},
        )
    except ProfileError as exc:
        raise ManifestError(str(exc)) from exc
