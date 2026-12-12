"""Saved-baseline regressions for read scope, private paths and checker errors."""

import pytest
from test_startup_pipeline import SOURCE, contract, run

from model_preflight.core.enums import StageStatus
from model_preflight.execution import startup_pipeline
from model_preflight.execution.startup_pipeline import StartupFailure
from model_preflight.manifest.submission import validate_submission


@pytest.mark.parametrize(("error", "status", "code", "classification"), [
    (StartupFailure("RUN002", "more sample records required", "contract", "INCONCLUSIVE"),
     "INCONCLUSIVE", "RUN002", "inconclusive"),
    (StartupFailure("DAT001", "incompatible shape"),
     "FAIL", "DAT001", "confirmed_candidate_failure"),
    (ValueError("native shape mismatch"), "FAIL", "RUN001", "confirmed_candidate_failure"),
])
def test_wrapped_checker_failure_keeps_its_original_status(
    tmp_path, monkeypatch, error, status, code, classification,
):
    import torch

    manifest = contract(tmp_path)
    monkeypatch.setattr(startup_pipeline, "_isolation", lambda: {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU discovery"))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def fail():
        raise error

    def prepare(*args, **kwargs):
        return startup_pipeline._invoke("dataset", fail)

    monkeypatch.setattr(startup_pipeline, "prepare_pipeline", prepare)
    result = startup_pipeline.run_startup(manifest, {})
    assert result.status == status
    assert result.diagnostics[0]["code"] == code
    assert result.diagnostics[0]["classification"] == classification
    assert result.evidence["pipeline_complete"] is False


@pytest.mark.parametrize("historical_read_required", [False, True])
def test_sample_directory_read_does_not_imply_unused_historical_file_read(
    tmp_path, historical_read_required,
):
    manifest = contract(tmp_path)
    data_root = tmp_path / "data"
    data_root.mkdir()
    (tmp_path / "data.csv").rename(data_root / "data.csv")
    manifest["submission"]["resources"][0]["path"] = str(data_root / "data.csv")
    historical = data_root / "historical.csv"
    historical.write_text("x,z,y\n7,8,9\n")
    manifest["submission"]["resources"] += [
        {"name": "train_directory", "kind": "dataset", "path": str(data_root),
         "required": True, "startup_read": True},
        {"name": "startup_0", "kind": "dataset", "path": str(historical),
         "required": True, "startup_read": historical_read_required},
    ]
    validated = validate_submission(manifest)
    assert validated.status == "PASS", validated.issues
    manifest.update(resolved_submission=validated.resolved,
                    submission_contract_sha256=validated.contract_sha256)
    result = run(manifest)
    assert result.status is (StageStatus.INCONCLUSIVE if historical_read_required
                             else StageStatus.PASS), result.to_dict()
    assert {"resource": str(data_root), "path": str(data_root / "data.csv")} in (
        result.evidence["data_reads"])
    assert str(historical) not in {read["path"] for read in result.evidence["data_reads"]}
    if historical_read_required:
        assert result.diagnostics[0].code == "DAT003"


@pytest.mark.parametrize('overlay_source_root', [False, True])
def test_private_scratch_cwd_supports_relative_cache_without_writable_inputs(
        tmp_path, overlay_source_root):
    source = '''
import errno
import os
os.makedirs('./working', exist_ok=True)
os.makedirs('./submission', exist_ok=True)
with open('./working/cache.txt', 'w') as handle:
    handle.write('private')
''' + SOURCE.replace(
        "    with open(context['resources']['train']) as handle:",
        """    try:
        with open(context['resources']['train'], 'a') as protected:
            protected.write('forbidden')
    except OSError as exc:
        assert exc.errno == errno.EROFS
    else:
        raise AssertionError('dataset became writable')
    with open(context['resources']['train']) as handle:""")
    manifest = contract(tmp_path, source)
    original = (tmp_path / "data.csv").read_bytes()
    paths = manifest["submission"]["paths"]
    if overlay_source_root:
        paths['scratch_dir'] = paths['workdir']
    else:
        paths['workdir'] = paths['scratch_dir']
    validated = validate_submission(manifest)
    assert validated.status == "PASS", validated.issues
    manifest.update(resolved_submission=validated.resolved,
                    submission_contract_sha256=validated.contract_sha256)
    result = run(manifest)
    assert result.status is StageStatus.PASS, result.to_dict()
    assert result.evidence["isolation"]["inputs"] == "read_only"
    assert result.evidence["isolation"]["writes"] == "private"
    assert (tmp_path / "data.csv").read_bytes() == original
    assert not (tmp_path / "working").exists()
    assert not (tmp_path / "scratch" / "working").exists()
