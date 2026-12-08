"""Warn when a late training cutoff leaves repeated inference before submission."""

from Preflight_checker.preflight import check_source


SOURCE = """
import time
TRAIN_END = 520.0
T0 = time.time()
if __name__ == '__main__':
    while epoch < 30 and (time.time() - T0) < TRAIN_END:
        train_step()
    for state in states:
        predict_probs(state)
    predict_probs(ema_state)
    predict_probs(last_state)
    for state in chosen_states:
        predict_probs(state)
    write_submission(predictions)
"""


def _warnings(source: str, timeout: int = 600) -> list[dict]:
    report = check_source(source, shared_memory_bytes=1024**3,
                          candidate_memory_limit_bytes=3 * 1024**3,
                          execution_timeout_seconds=timeout)
    assert report["admitted"] is True
    return [warning for warning in report.get("warnings", [])
            if warning["code"] == "possible_post_training_timeout"]


def test_warns_when_final_selection_is_left_only_eighty_seconds():
    assert len(_warnings(SOURCE)) == 1


def test_adequate_reserve_or_no_heavy_final_work_is_not_flagged():
    assert not _warnings(SOURCE.replace("TRAIN_END = 520.0", "TRAIN_END = 420.0"))
    assert not _warnings(SOURCE, timeout=900)
    short = SOURCE.replace("    predict_probs(ema_state)\n", "").replace(
        "    predict_probs(last_state)\n", "").replace(
        "    for state in chosen_states:\n        predict_probs(state)\n", "")
    assert not _warnings(short)
    assert not _warnings(SOURCE.replace("    write_submission(predictions)\n", ""))
