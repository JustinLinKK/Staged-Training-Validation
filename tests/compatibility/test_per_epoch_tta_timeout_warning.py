"""Regression for a Cassava candidate that timed out during repeated TTA."""

from pathlib import Path

from Preflight_checker.preflight import check_source

SOURCE = (Path(__file__).resolve().parents[3] / "records"
          / "2026-10-28_a2_cassava_gpt6_node9_journal_code.py").read_text()
RUNFILE_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                  / "2026-10-28_a2_cassava_gpt6_node9_runfile.py").read_text()
INLINE_TTA_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                     / "2026-10-28_a2_cassava_gpt6_node32"
                     / "runfile.py").read_text()


def _warnings(source: str, timeout: int) -> list[dict]:
    report = check_source(source, execution_timeout_seconds=timeout,
                          shared_memory_bytes=1024**3)
    assert report["admitted"] is True
    return [warning for warning in report.get("warnings", [])
            if warning["code"] == "possible_per_epoch_tta_timeout"]


def test_executed_three_epoch_candidate_warns_on_per_epoch_tta():
    warnings = _warnings(SOURCE, 600)
    assert len(warnings) == 1
    assert warnings[0]["line"] == 200
    assert len(_warnings(RUNFILE_SOURCE, 600)) == 1


def test_shorter_plan_single_forward_and_longer_budget_do_not_warn():
    assert not _warnings(SOURCE.replace("EPOCHS = 3", "EPOCHS = 2"), 600)
    assert not _warnings(SOURCE.replace(
        "logits = (model(images) + model(images.flip(-1))) * 0.5",
        "logits = model(images)"), 600)
    assert not _warnings(SOURCE, 1800)


def test_executed_inline_tta_candidate_warns_after_two_epoch_timeout():
    warnings = _warnings(INLINE_TTA_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_per_epoch_tta_timeout", 156)
    ]
    assert not _warnings(INLINE_TTA_SOURCE, 1800)
    assert not _warnings(INLINE_TTA_SOURCE.replace("EPOCHS = 3", "EPOCHS = 2"), 600)
    assert not _warnings(INLINE_TTA_SOURCE.replace(
        "(model(images) + model(images.flip(-1))) / 2", "model(images)"), 600)
