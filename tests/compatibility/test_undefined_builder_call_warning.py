"""Warn when an executed entrypoint calls an absent build helper."""

from pathlib import Path

from Preflight_checker.preflight import check_source


PROJECT = Path(__file__).resolve().parents[3]
EXACT_SOURCE = PROJECT / ".cache/bug_replays/cassava_a1_step32/runfile.py"


def _warnings(source: str) -> list[dict]:
    report = check_source(source)
    return [item for item in report.get("warnings", [])
            if item["code"] == "possible_undefined_builder_call"]


def test_exact_cassava_name_error_warns_at_call():
    assert [(item["line"], item["name"]) for item in
            _warnings(EXACT_SOURCE.read_text(encoding="utf-8"))] == [
        (674, "build_jpeg_cache")
    ]


def test_defined_or_imported_build_helper_does_not_warn():
    for prefix in (
        "def build_jpeg_cache():\n    return 1\n",
        "from helpers import build_jpeg_cache\n",
        "build_jpeg_cache = lambda: 1\n",
    ):
        source = prefix + "def main():\n    build_jpeg_cache()\n"
        assert _warnings(source) == []


def test_unexecuted_helper_body_does_not_warn():
    assert _warnings("def unused():\n    build_jpeg_cache()\n") == []


def test_main_guard_missing_helper_warns():
    source = 'if __name__ == "__main__":\n    build_jpeg_cache()\n'
    assert [(item["line"], item["name"]) for item in _warnings(source)] == [
        (2, "build_jpeg_cache")
    ]
