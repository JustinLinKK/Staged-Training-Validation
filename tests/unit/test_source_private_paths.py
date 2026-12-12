"""Private directory effects cannot supply or invalidate immutable input metadata."""

import pytest
from test_source_submission import LEGACY, SOURCE, contract

from model_preflight.checks.source import run_static_checks


@pytest.mark.parametrize("private", ["scratch", "output"])
@pytest.mark.parametrize("width", [2, 3])
def test_private_child_mkdir_keeps_disjoint_input_shape_checks(tmp_path, private, width):
    root = tmp_path / "candidate"
    legacy = f'''import os
os.makedirs('./{private}/cache/nested', exist_ok=True)
EXISTS = os.path.exists({str(root / 'train.csv')!r})
''' + LEGACY.replace("torch.nn.Linear(2, 1)",
                     f"torch.nn.Linear({width} if EXISTS else 9, 1)")
    source = "import legacy\n" + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        "legacy.CandidateAdapter().build_model(context)")
    manifest, resolved = contract(tmp_path, source, legacy)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence["source_shapes"][0]
    assert shape["status"] == ("PASS" if width == 2 else "FAIL"), shape
    if width == 3:
        assert shape["code"] == "SHP002"
    assert not (root / private / "cache").exists()
    assert shape["candidate_imported"] is False
    assert shape["preparation_executed"] is False


@pytest.mark.parametrize("case", [
    "overlap_resource", "symlink_resource", "symlink_path", "parent_traversal",
    "not_private", "missing_private_root", "invalid_argument", "exist_ok_false",
    "earlier_unknown_mutation", "private_read",
])
def test_private_mkdir_never_hides_dependent_or_ambiguous_observations(tmp_path, case):
    root = tmp_path / "candidate"
    path = "./scratch/cache"
    arguments = "exist_ok=True"
    prefix = ""
    observation = str(root / "train.csv")
    if case == "parent_traversal":
        path = "./scratch/../outside"
    elif case == "not_private":
        path = "./outside"
    elif case == "invalid_argument":
        arguments += ", invalid=True"
    elif case == "exist_ok_false":
        arguments = "exist_ok=False"
    elif case == "earlier_unknown_mutation":
        prefix = "os.makedirs('./outside', exist_ok=True)\n"
    elif case == "private_read":
        observation = str(root / "scratch" / "cache")
    legacy = f'''import os
{prefix}os.makedirs({path!r}, {arguments})
EXISTS = os.path.exists({observation!r})
''' + LEGACY
    source = "import legacy\n" + SOURCE.replace(
        "torch.nn.Linear(context['parameters']['width'], 1)",
        "legacy.CandidateAdapter().build_model(context)")
    manifest, resolved = contract(tmp_path, source, legacy)
    if case == "overlap_resource":
        resolved["resources"].append({"path": str(root / "scratch")})
    elif case == "symlink_resource":
        alias = tmp_path / "read-alias"
        alias.symlink_to(root / "scratch", target_is_directory=True)
        resolved["resources"].append({"path": str(alias)})
    elif case == "symlink_path":
        (root / "scratch" / "cache").symlink_to(root / "output", target_is_directory=True)
    elif case == "missing_private_root":
        (root / "scratch").rmdir()
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence["source_shapes"][0]
    assert shape["status"] == "UNKNOWN", shape
    assert not (root / "outside").exists()


def test_private_mkdir_does_not_resolve_data_dependent_dimensions(tmp_path):
    source = "import os\nos.makedirs('./scratch/cache', exist_ok=True)\n" + SOURCE
    manifest, resolved = contract(tmp_path, source)
    resolved["inputs"]["features"]["x"]["shape"] = ["batch", None]
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence["source_shapes"][0]
    assert shape["status"] == "UNKNOWN", shape
    assert shape["reason"] == "declared_batch: declared batch contains unresolved dimensions"


def test_private_mkdir_does_not_select_an_unproven_exception_fallback(tmp_path):
    source = "import os\nos.makedirs('./scratch/cache', exist_ok=True)\n" + SOURCE.replace(
        "return torch.nn.Linear(context['parameters']['width'], 1).to(context['device'])",
        """try:
        return external_loader()
    except Exception:
        return torch.nn.Linear(2, 1)""")
    manifest, resolved = contract(tmp_path, source)
    shape = run_static_checks(manifest, resolved_submission=resolved).evidence["source_shapes"][0]
    assert shape["status"] == "UNKNOWN", shape
    assert "statement Try" in shape["reason"]
