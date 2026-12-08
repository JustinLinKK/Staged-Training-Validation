"""The GPU main entrypoint must not unconditionally run a CPU-only fixture."""

from pathlib import Path

from Preflight_checker.preflight import check_source


def _fixture_warnings(source: str) -> list[dict]:
    report = check_source(source, shared_memory_bytes=1024**3)
    return [warning for warning in report.get("warnings", [])
            if warning["code"] == "possible_cpu_fixture_in_gpu_main"]


def test_archived_cassava_candidate_warns_before_gpu_execution():
    source = (Path(__file__).resolve().parents[3] / "records"
              / "2026-10-28_a2_cassava_gpt6_node2_runfile.py").read_text()
    warnings = _fixture_warnings(source)
    assert len(warnings) == 1
    assert warnings[0]["line"] > 100


def test_preflight_only_or_non_main_calls_do_not_warn():
    source = '''
class CandidateAdapter:
    def run_cpu_fixture(self):
        pass

if __name__ == "__main__":
    if cpu_preflight_enabled():
        CandidateAdapter().run_cpu_fixture()
    main()
'''
    assert not _fixture_warnings(source)
    assert len(_fixture_warnings(source.replace(
        "    if cpu_preflight_enabled():\n        CandidateAdapter().run_cpu_fixture()\n",
        "    CandidateAdapter().run_cpu_fixture()\n",
    ))) == 1


def test_latest_executed_fixture_in_gpu_main_warns():
    source = (Path(__file__).resolve().parents[3] / "records"
              / "2026-10-28_a2_cassava_gpt6_node16"
              / "journal_code.py").read_text()
    warnings = _fixture_warnings(source)
    assert [(warning["code"], warning["line"]) for warning in warnings] == [
        ("possible_cpu_fixture_in_gpu_main", 267)
    ]
