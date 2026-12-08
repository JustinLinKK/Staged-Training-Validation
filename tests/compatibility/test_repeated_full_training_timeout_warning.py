"""Bounded runtime advice for a holdout training phase followed by full refit."""

from pathlib import Path

from Preflight_checker.plugin import check_request
from Preflight_checker.preflight import check_source

SOURCE = (Path(__file__).resolve().parents[3] / "records"
          / "2026-10-28_a2_cassava_gpt6_node1_runfile.py").read_text()
UNEQUAL_EPOCH_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                        / "2026-10-28_a2_cassava_gpt6_node12_journal_code.py").read_text()
UNEQUAL_EPOCH_RUNFILE = (Path(__file__).resolve().parents[3] / "records"
                         / "2026-10-28_a2_cassava_gpt6_node12_runfile.py").read_text()
FOUR_IMAGE_EPOCH_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                           / "2026-10-28_a2_cassava_gpt6_node14"
                           / "journal_code.py").read_text()
SLICED_SUBMISSION_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                            / "2026-10-28_a2_cassava_gpt6_node15"
                            / "journal_code.py").read_text()
EXECUTED_NODE18_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                          / "2026-10-28_a2_cassava_gpt6_node18"
                          / "runfile.py").read_text()
EXECUTED_NODE22_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                          / "2026-10-28_a2_cassava_gpt6_node22"
                          / "runfile.py").read_text()
EXECUTED_NODE25_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                          / "2026-10-28_a2_cassava_gpt6_node25"
                          / "runfile.py").read_text()


def _warnings(source: str, timeout: int) -> list[dict]:
    report = check_source(source, execution_timeout_seconds=timeout,
                          shared_memory_bytes=1024**3)
    return [warning for warning in report.get("warnings", [])
            if warning["code"] == "possible_repeated_full_training_timeout"]


def test_archived_600_second_cassava_timeout_warns():
    warnings = _warnings(SOURCE, 600)
    assert len(warnings) == 1
    assert warnings[0]["line"] > 150


def test_longer_budget_or_distinct_refit_epoch_count_does_not_warn():
    assert not _warnings(SOURCE, 1800)
    assert not _warnings(SOURCE.replace("for _ in range(EPOCHS):",
                                        "for _ in range(1):"), 600)


def test_archived_unequal_five_plus_two_epoch_timeout_warns():
    for source in (UNEQUAL_EPOCH_SOURCE, UNEQUAL_EPOCH_RUNFILE):
        warnings = _warnings(source, 600)
        assert len(warnings) == 1
        assert warnings[0]["line"] == 284


def test_unequal_epoch_advisory_requires_short_budget_and_substantial_training():
    assert not _warnings(UNEQUAL_EPOCH_SOURCE, 1800)
    short_source = UNEQUAL_EPOCH_SOURCE.replace("for epoch in range(5):",
                                                "for epoch in range(1):")
    assert not _warnings(short_source, 600)


def test_archived_two_plus_two_image_epoch_timeout_warns():
    warnings = _warnings(FOUR_IMAGE_EPOCH_SOURCE, 600)
    assert len(warnings) == 1
    assert warnings[0]["line"] == 205


def test_four_epoch_image_advisory_is_specific_to_heavy_short_budget():
    assert not _warnings(FOUR_IMAGE_EPOCH_SOURCE, 1800)
    assert not _warnings(FOUR_IMAGE_EPOCH_SOURCE.replace("IMG_SIZE = 224", "IMG_SIZE = 32"), 600)
    assert not _warnings(FOUR_IMAGE_EPOCH_SOURCE.replace("EPOCHS = 2", "EPOCHS = 1"), 600)


def test_four_epoch_warning_reaches_candidate_static_report():
    report = check_request({
        "version": 1,
        "source": FOUR_IMAGE_EPOCH_SOURCE,
        "execution_timeout_seconds": 600,
        "shared_memory_bytes": 1024**3,
    })
    assert report["admitted"] is True
    assert [(warning["code"], warning["line"]) for warning in report["warnings"]
            if warning["code"] == "possible_repeated_full_training_timeout"] == [
                ("possible_repeated_full_training_timeout", 205)
            ]


def test_sliced_submission_after_full_refit_warns():
    warnings = _warnings(SLICED_SUBMISSION_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_repeated_full_training_timeout", 203)
    ]


def test_executed_node18_repeated_training_timeout_warns():
    warnings = _warnings(EXECUTED_NODE18_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_repeated_full_training_timeout", 203)
    ]
    assert not _warnings(EXECUTED_NODE18_SOURCE, 1800)


def test_executed_node22_full_refit_timeout_reaches_candidate_report():
    report = check_request({
        "version": 1,
        "source": EXECUTED_NODE22_SOURCE,
        "execution_timeout_seconds": 600,
        "shared_memory_bytes": 512 * 1024**2,
    })
    assert report["admitted"] is True
    assert [(warning["code"], warning["line"]) for warning in report["warnings"]
            if warning["code"] == "possible_repeated_full_training_timeout"] == [
                ("possible_repeated_full_training_timeout", 195)
            ]


def test_executed_node25_full_refit_timeout_reaches_candidate_report():
    report = check_request({
        "version": 1,
        "source": EXECUTED_NODE25_SOURCE,
        "execution_timeout_seconds": 600,
        "shared_memory_bytes": 512 * 1024**2,
    })
    assert report["admitted"] is True
    assert [(warning["code"], warning["line"]) for warning in report["warnings"]
            if warning["code"] == "possible_repeated_full_training_timeout"] == [
                ("possible_repeated_full_training_timeout", 231)
            ]
    assert not _warnings(EXECUTED_NODE25_SOURCE, 1800)
