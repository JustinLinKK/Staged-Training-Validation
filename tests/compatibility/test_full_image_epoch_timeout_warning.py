"""Regression for an executed six-epoch Cassava candidate that timed out."""

from pathlib import Path

from Preflight_checker.preflight import check_source

SOURCE = (Path(__file__).resolve().parents[3] / "records"
          / "2026-10-28_a1_cassava_gpt6_node1_runfile.py").read_text()
EARLY_STOP_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                     / "2026-10-28_a1_cassava_gpt6_node2_runfile.py").read_text()
FIXTURE_BRANCH_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                         / "2026-10-28_a1_cassava_gpt6_node3_runfile.py").read_text()
EIGHT_EPOCH_224_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                          / "2026-10-28_a1_cassava_gpt6_node6_journal_code.py").read_text()
EIGHT_EPOCH_224_RUNFILE = (Path(__file__).resolve().parents[3] / "records"
                           / "2026-10-28_a1_cassava_gpt6_node6_runfile.py").read_text()
EIGHT_EPOCH_NODE11_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                             / "2026-10-28_a1_cassava_gpt6_node11"
                             / "journal_code.py").read_text()
SIX_EPOCH_NODE12_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                           / "2026-10-28_a1_cassava_gpt6_node12"
                           / "runfile.py").read_text()
TWELVE_EPOCH_NODE13_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                              / "2026-10-28_a1_cassava_gpt6_node13"
                              / "runfile.py").read_text()
EIGHT_EPOCH_NODE17_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                             / "2026-10-28_a1_cassava_gpt6_node17"
                             / "runfile.py").read_text()
TWELVE_EPOCH_NODE18_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                              / "2026-10-28_a1_cassava_gpt6_node18"
                              / "runfile.py").read_text()
EIGHT_EPOCH_NODE19_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                             / "2026-10-28_a1_cassava_gpt6_node19"
                             / "runfile.py").read_text()
A2_EIGHT_EPOCH_NODE28_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                                / "2026-10-28_a2_cassava_gpt6_node28"
                                / "runfile.py").read_text()
A1_EIGHT_EPOCH_NODE22_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                                / "2026-10-28_a1_cassava_gpt6_node22"
                                / "runfile.py").read_text()
A1_EIGHT_EPOCH_NODE24_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                                / "2026-10-28_a1_cassava_gpt6_node24"
                                / "runfile.py").read_text()
A1_TEN_EPOCH_NODE26_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                              / "2026-10-28_a1_cassava_gpt6_node26"
                              / "runfile.py").read_text()
A1_HIGH_RES_NODE27_SOURCE = (Path(__file__).resolve().parents[3] / "records"
                             / "2026-10-28_a1_cassava_gpt6_node27"
                             / "runfile.py").read_text()


def _warnings(source: str, timeout: int) -> list[dict]:
    report = check_source(source, execution_timeout_seconds=timeout,
                          shared_memory_bytes=1024**3)
    assert report["admitted"] is True
    return [warning for warning in report.get("warnings", [])
            if warning["code"] == "possible_full_image_epoch_timeout"]


def test_executed_600_second_six_epoch_candidate_warns():
    warnings = _warnings(SOURCE, 600)
    assert len(warnings) == 1
    assert warnings[0]["line"] == 286


def test_longer_budget_or_smaller_training_plan_does_not_warn():
    assert not _warnings(SOURCE, 1800)
    assert not _warnings(SOURCE.replace("epochs = 6", "epochs = 3"), 600)
    assert not _warnings(SOURCE.replace("IMG_SIZE = 384", "IMG_SIZE = 224"), 600)


def test_executed_early_stopping_candidate_still_warns_on_twelve_epoch_limit():
    warnings = _warnings(EARLY_STOP_SOURCE, 600)
    assert len(warnings) == 1
    assert warnings[0]["line"] == 261
    assert not _warnings(EARLY_STOP_SOURCE.replace("MAX_EPOCHS = 12", "MAX_EPOCHS = 3"), 600)


def test_executed_fixture_branch_candidate_warns_on_full_data_eight_epochs():
    warnings = _warnings(FIXTURE_BRANCH_SOURCE, 600)
    assert len(warnings) == 1
    assert warnings[0]["line"] == 282
    assert "up to 8" in warnings[0]["message"]
    assert len(_warnings(EIGHT_EPOCH_224_RUNFILE, 600)) == 1
    assert not _warnings(FIXTURE_BRANCH_SOURCE.replace(
        "epochs = 2 if fixture_mode else 8", "epochs = 2 if fixture_mode else 3"), 600)
    assert not _warnings(FIXTURE_BRANCH_SOURCE, 1800)


def test_executed_224_pixel_eight_epoch_candidate_warns():
    warnings = _warnings(EIGHT_EPOCH_224_SOURCE, 600)
    assert len(warnings) == 1
    assert warnings[0]["line"] == 282
    assert "up to 8" in warnings[0]["message"]
    assert not _warnings(EIGHT_EPOCH_224_SOURCE.replace(
        "epochs = 2 if fixture_mode else 8", "epochs = 2 if fixture_mode else 6"), 600)
    assert not _warnings(EIGHT_EPOCH_224_SOURCE, 1800)


def test_latest_executed_eight_epoch_timeout_warns():
    warnings = _warnings(EIGHT_EPOCH_NODE11_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 272)
    ]


def test_executed_384_pixel_six_epoch_node12_timeout_warns():
    warnings = _warnings(SIX_EPOCH_NODE12_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 290)
    ]


def test_executed_twelve_epoch_node13_timeout_warns():
    warnings = _warnings(TWELVE_EPOCH_NODE13_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 289)
    ]
    assert not _warnings(TWELVE_EPOCH_NODE13_SOURCE, 1800)


def test_executed_eight_epoch_node17_timeout_warns():
    warnings = _warnings(EIGHT_EPOCH_NODE17_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 290)
    ]
    assert not _warnings(EIGHT_EPOCH_NODE17_SOURCE, 1800)


def test_executed_twelve_epoch_node18_timeout_warns():
    warnings = _warnings(TWELVE_EPOCH_NODE18_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 289)
    ]
    assert not _warnings(TWELVE_EPOCH_NODE18_SOURCE, 1800)


def test_executed_eight_epoch_node19_timeout_warns():
    warnings = _warnings(EIGHT_EPOCH_NODE19_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 272)
    ]
    assert not _warnings(EIGHT_EPOCH_NODE19_SOURCE, 1800)


def test_executed_a2_node28_valid_loader_timeout_warns():
    warnings = _warnings(A2_EIGHT_EPOCH_NODE28_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 193)
    ]
    assert not _warnings(A2_EIGHT_EPOCH_NODE28_SOURCE, 1800)
    assert not _warnings(A2_EIGHT_EPOCH_NODE28_SOURCE.replace(
        "EPOCHS = 8", "EPOCHS = 3"), 600)


def test_executed_a1_node22_384_pixel_timeout_warns():
    warnings = _warnings(A1_EIGHT_EPOCH_NODE22_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 290)
    ]
    assert not _warnings(A1_EIGHT_EPOCH_NODE22_SOURCE, 1800)


def test_executed_a1_node24_fixture_branch_timeout_warns():
    warnings = _warnings(A1_EIGHT_EPOCH_NODE24_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 289)
    ]
    assert not _warnings(A1_EIGHT_EPOCH_NODE24_SOURCE, 1800)


def test_executed_a1_node26_ten_epoch_timeout_warns():
    warnings = _warnings(A1_TEN_EPOCH_NODE26_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 272)
    ]
    assert not _warnings(A1_TEN_EPOCH_NODE26_SOURCE, 1800)


def test_executed_a1_node27_high_resolution_inference_timeout_warns():
    warnings = _warnings(A1_HIGH_RES_NODE27_SOURCE, 600)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_full_image_epoch_timeout", 291)
    ]
    assert not _warnings(A1_HIGH_RES_NODE27_SOURCE, 1800)
    assert not _warnings(A1_HIGH_RES_NODE27_SOURCE.replace(
        "IMG_SIZE = 448", "IMG_SIZE = 224"), 600)
    assert not _warnings(A1_HIGH_RES_NODE27_SOURCE.replace(
        "epochs = 3", "epochs = 2"), 600)
