import pytest

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import (
    Classification,
    OverallStatus,
    PolicyMode,
    Severity,
    StageStatus,
)
from model_preflight.core.policies import (
    startup_status,
    status_from_diagnostics,
    submission_recommendation,
)
from model_preflight.core.results import StageResult


def diagnostic(classification: Classification) -> Diagnostic:
    return Diagnostic(
        code="CHK001",
        severity=Severity.ERROR,
        stage="test",
        classification=classification,
        message="test",
    )


def test_status_precedence() -> None:
    assert status_from_diagnostics([]) is OverallStatus.PASS
    assert (
        status_from_diagnostics([diagnostic(Classification.INCONCLUSIVE)])
        is OverallStatus.INCONCLUSIVE
    )
    assert (
        status_from_diagnostics([diagnostic(Classification.CONFIRMED)])
        is OverallStatus.FAIL
    )
    assert (
        status_from_diagnostics(
            [
                diagnostic(Classification.CONFIRMED),
                diagnostic(Classification.CHECKER_ERROR),
            ]
        )
        is OverallStatus.FAIL
    )
    assert status_from_diagnostics(
        [diagnostic(Classification.CHECKER_ERROR)]) is OverallStatus.INCONCLUSIVE


def test_policy_recommendations() -> None:
    assert not submission_recommendation(OverallStatus.FAIL, PolicyMode.AUDIT)
    assert not submission_recommendation(OverallStatus.INCONCLUSIVE, PolicyMode.BALANCED)
    assert not submission_recommendation(OverallStatus.FAIL, PolicyMode.BALANCED)
    assert not submission_recommendation(OverallStatus.INCONCLUSIVE, PolicyMode.STRICT)
    for mode in PolicyMode:
        assert submission_recommendation(OverallStatus.PASS, mode)
        assert submission_recommendation(OverallStatus.PASS_WITH_RISK, mode)
        assert submission_recommendation(OverallStatus.PASS_INCONCLUSIVE, mode)
        assert not submission_recommendation(OverallStatus.BLOCK_INCONCLUSIVE, mode)


@pytest.mark.parametrize(("stages", "expected"), [
    ([], OverallStatus.INCONCLUSIVE),
    ([None], OverallStatus.INCONCLUSIVE),
    ([StageStatus.PASS, None], OverallStatus.INCONCLUSIVE),
    ([StageStatus.PASS, StageStatus.SKIPPED], OverallStatus.INCONCLUSIVE),
    ([StageStatus.PASS, StageStatus.INCONCLUSIVE], OverallStatus.INCONCLUSIVE),
    ([StageStatus.PASS, StageStatus.FAIL], OverallStatus.INCONCLUSIVE),
    ([StageStatus.FAIL, StageStatus.INTERNAL_ERROR], OverallStatus.INCONCLUSIVE),
    ([StageStatus.PASS, StageStatus.PASS], OverallStatus.PASS),
])
def test_required_stage_status_cannot_be_lost_without_diagnostics(stages, expected):
    results = [StageResult("required", status) if status else None for status in stages]
    assert startup_status(results, []) is expected

