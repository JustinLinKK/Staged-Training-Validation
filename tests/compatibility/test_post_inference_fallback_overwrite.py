"""A late fallback must not erase a successful test-inference submission."""

from pathlib import Path

from Preflight_checker.preflight import check_source


PROJECT = Path(__file__).resolve().parents[3]
EXACT_SOURCE = PROJECT / ".cache/bug_replays/cassava_a2_step36/runfile.py"


def _warnings(source: str) -> list[dict]:
    report = check_source(source, execution_timeout_seconds=600)
    return [warning for warning in report.get("warnings", [])
            if warning["code"] == "possible_post_inference_fallback_overwrite"]


def test_exact_cassava_candidate_warns_at_final_overwrite():
    warnings = _warnings(EXACT_SOURCE.read_text(encoding="utf-8"))
    assert [warning["line"] for warning in warnings] == [795]


def test_initial_fallback_before_inference_is_not_flagged():
    source = """
def write_submission(labels):
    pass
write_submission({})
predictions = {"a.jpg": 2}
write_submission(predictions)
"""
    assert _warnings(source) == []


def test_failure_branch_fallback_is_not_unconditional_overwrite():
    source = """
def write_submission(labels):
    pass
predictions = {"a.jpg": 2}
write_submission(predictions)
if inference_failed:
    write_submission({})
"""
    assert _warnings(source) == []


def test_final_real_predictions_are_not_flagged():
    source = """
def write_submission(labels):
    pass
write_submission({})
predictions = {"a.jpg": 2}
write_submission(predictions)
write_submission(predictions)
"""
    assert _warnings(source) == []
