"""Detect the Cassava checkpoint lookup that failed for a non-root candidate."""

from Preflight_checker.plugin import check_request


def check(source: str) -> dict:
    return check_request({"version": 1, "source": source, "shared_memory_bytes": 0})


def test_literal_root_cache_path_warns_without_rejecting():
    report = check(
        "from pathlib import Path\n"
        "candidates = [Path('/root/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')]\n"
        "for p in candidates:\n"
        "    if p.exists():\n"
        "        break\n"
    )
    assert report["admitted"] is True
    assert any(
        warning["code"] == "possible_protected_home_path" and warning["line"] == 2
        for warning in report.get("warnings", [])
    )


def test_configured_cache_path_does_not_warn():
    report = check(
        "from pathlib import Path\n"
        "candidates = [Path('/mnt/candidate-model-cache/torch/hub/checkpoints/resnet18.pth')]\n"
        "for p in candidates:\n"
        "    if p.exists():\n"
        "        break\n"
    )
    assert not any(
        warning["code"] == "possible_protected_home_path"
        for warning in report.get("warnings", [])
    )
