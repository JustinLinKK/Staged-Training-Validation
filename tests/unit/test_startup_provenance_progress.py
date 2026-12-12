"""Regressions for cached/forked read lineage and bounded worker checkpoints."""

import errno
import json
import os
from pathlib import Path

import pytest
from test_startup_pipeline import SOURCE, contract, run

from model_preflight.core.enums import StageStatus
from model_preflight.execution import startup_pipeline
from model_preflight.execution.startup_pipeline import PipelineRaised, StartupFailure
from model_preflight.manifest.submission import validate_submission

CACHED_SOURCE = SOURCE.replace("import csv", "import csv\nimport pandas as pd").replace(
    "with open(context['resources']['train']) as handle:\n"
    "        return list(csv.DictReader(handle))",
    "return pd.read_csv(context['resources']['train']).to_dict('records')[:1]") + '''

def validation_dataset(context):
    return pd.read_csv(context['resources']['train']).to_dict('records')[-1:]

def validation_predict(model, batch, context):
    return model(batch['features']['x'])

def validation_metric(prediction, batch, context):
    return 0.0
'''


def cached_contract(tmp_path, source, kind="cpu"):
    if kind == "cpu":
        source = source.replace("return torch.nn.Linear(2, 1).to(context['device'])", "return {}")
        source = source.replace("return model(batch['features']['x'])",
                                "return [model['mean']] * len(batch['target'])")
        source += '''
def fit(model, batch, context):
    model['mean'] = float(batch['target'].mean())

def predict(model, batch, context):
    return [model['mean']] * len(batch['target'])
'''
    manifest = contract(tmp_path, source, kind=kind)
    submission = manifest["submission"]
    submission["settings"]["parameters"]["bounded_startup"] = {
        "training_records": 1, "validation_records": 1, "training_files": ["data.csv"]}
    for role in ("validation_dataset", "validation_predict", "validation_metric"):
        submission["pipeline"][role] = "candidate:" + role
    checked = validate_submission(manifest)
    assert checked.status == "PASS", checked.issues
    manifest.update(resolved_submission=checked.resolved,
                    submission_contract_sha256=checked.contract_sha256)
    return manifest


@pytest.mark.parametrize("mode", ["cache", "synthetic", "forged_sample", "replaced_reader"])
def test_validation_cache_requires_actual_reuse_of_an_observed_read(tmp_path, mode):
    source = CACHED_SOURCE
    if mode != "cache":
        replacement = "return [{'x': 1, 'z': 2, 'y': 3}]"
        if mode == "forged_sample":
            replacement = (
                "context['sample_evidence']['reads'].append({"
                "'path': context['resources']['train'], 'reused_preparation': True})\n    "
                + replacement)
        elif mode == "replaced_reader":
            replacement = (
                "context['_bounded_cached_csv_reads'] = lambda: "
                "(context['resources']['train'],)\n    " + replacement)
        source = source.replace(
            "return pd.read_csv(context['resources']['train']).to_dict('records')[-1:]",
            replacement)
    result = run(cached_contract(tmp_path, source))
    if mode == "cache":
        assert result.status is StageStatus.PASS, result.to_dict()
        validation = result.evidence["validation"]
        assert validation["data_provenance_source"] == "observed_csv_cache"
        assert validation["cached_csv_read_lineage"] == result.evidence["data_reads"]
        assert validation["status"] == "PASS"
    else:
        assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
        assert result.diagnostics[0].code == "DAT003"
        assert result.evidence["pipeline_complete"] is False


def test_cached_validation_preserves_actual_prediction_failure(tmp_path):
    source = CACHED_SOURCE.replace(
        "def validation_predict(model, batch, context):\n    return model(batch['features']['x'])",
        "def validation_predict(model, batch, context):\n"
        "    return model(torch.zeros((1, 3)))")
    result = run(cached_contract(tmp_path, source, kind="pytorch"))
    assert result.status is StageStatus.FAIL, result.to_dict()
    assert result.diagnostics[0].code == "RUN001"
    assert "validation_data_provenance" in result.evidence["completed_checks"]


@pytest.mark.parametrize("read_file", [True, False])
def test_process_pool_read_is_observed_without_accepting_synthetic_children(tmp_path, read_file):
    source = SOURCE.replace("import csv", """import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

def read_rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))
""").replace(
        "with open(context['resources']['train']) as handle:\n"
        "        return list(csv.DictReader(handle))",
        "with ProcessPoolExecutor(max_workers=2, mp_context=get_context('fork')) as pool:\n"
        "        return list(pool.map(read_rows, [context['resources']['train']]))[0]")
    if not read_file:
        source = source.replace(
            "with open(path) as handle:\n        return list(csv.DictReader(handle))",
            "return [{'x': 1, 'z': 2, 'y': 3}]")
    result = run(contract(tmp_path, source))
    if read_file:
        assert result.status is StageStatus.PASS, result.to_dict()
        observation = result.evidence["child_read_observation"]
        assert observation["complete"] is True
        assert observation["reads"][0]["path"] == str(tmp_path / "data.csv")
        assert result.evidence["data_reads"] == [
            {"resource": str(tmp_path / "data.csv"), "path": str(tmp_path / "data.csv")}]
        assert result.evidence["source_trace_complete"] is False
    else:
        assert result.status is StageStatus.INCONCLUSIVE, result.to_dict()
        assert result.diagnostics[0].code == "DAT003"


@pytest.mark.parametrize("mode", ["write_only", "outside_resource", "unobserved_process"])
def test_child_audit_does_not_infer_unobserved_dataset_reads(tmp_path, mode):
    import subprocess
    import sys

    path = tmp_path / "data.csv"
    path.write_text("real data")
    other = tmp_path / "other.csv"
    other.write_text("other data")
    state = startup_pipeline.PipelineState(
        {"paths": {"scratch_dir": str(tmp_path)}}, {}, evidence={"active_check": "dataset"})
    reads = set()
    with startup_pipeline._observe_dataset_reads(state, [path], {"dataset"}, reads):
        if mode == "unobserved_process":
            subprocess.run([sys.executable, "-c", "open(__import__('sys').argv[1]).read()",
                            str(path)], check=True)
        else:
            pid = os.fork()
            if pid == 0:
                try:
                    if mode == "write_only":
                        path.write_text("new contents")
                    else:
                        other.read_text()
                finally:
                    os._exit(0)
            assert os.waitpid(pid, 0)[1] == 0
    assert reads == set()


@pytest.mark.parametrize("mode", ["overflow", "malformed", "short"])
def test_incomplete_child_journal_remains_inconclusive_even_with_parent_read(
    tmp_path, monkeypatch, mode,
):
    import torch

    manifest = contract(tmp_path)
    submission = manifest["resolved_submission"]
    path = tmp_path / "data.csv"

    def dataset(context):
        path.read_text()
        if mode == "overflow":
            pid = os.fork()
            if pid == 0:
                try:
                    path.read_text()
                finally:
                    os._exit(0)
            assert os.waitpid(pid, 0)[1] == 0
        return [None]

    functions = {"dataset": dataset, "transform": lambda item, context: item,
                 "collate": lambda items, context: {
                     "features": {"x": torch.ones(1, 2)}, "target": torch.ones(1, 1)},
                 "model": lambda context: pytest.fail("incomplete provenance reached model")}
    monkeypatch.setattr(startup_pipeline, "_functions", lambda *args: (functions, {}))
    if mode == "overflow":
        monkeypatch.setattr(startup_pipeline.posix_resource, "getrlimit", lambda _: (64, 64))
    else:
        monkeypatch.setattr(startup_pipeline.os, "read",
                            lambda *args: b"z\n" if mode == "malformed" else b"0")
    evidence = {}
    context = startup_pipeline.pipeline_context(submission, cpu_startup=True)
    with pytest.raises(StartupFailure) as raised:
        startup_pipeline.prepare_pipeline(submission, context, evidence)
    assert raised.value.code == "DAT003"
    assert raised.value.status == "INCONCLUSIVE"
    assert evidence["child_read_observation"]["complete"] is False
    assert evidence["data_reads"]


@pytest.mark.parametrize("limit", [1024, 4096, 65536])
def test_large_progress_is_bounded_and_retains_failure(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(startup_pipeline.posix_resource, "getrlimit", lambda _: (limit, limit))
    path = tmp_path / "progress.json"
    evidence = {
        "_progress_path": str(path), "scope": "bounded_startup", "contract_sha256": "a" * 64,
        "pipeline_complete": False, "active_check": "model",
        "required_checks": startup_pipeline.required_checks("pytorch"),
        "completed_checks": ["dataset", "transform", "collate"],
        "failure": {"code": "RUN001", "classification": "confirmed_candidate_failure",
                    "message": "actual model error: " + "x" * 5000},
        "data_reads": [{"resource": "/real", "path": "/real/" + str(index) * 50}
                       for index in range(5000)],
        "source_trace_complete": True,
    }
    startup_pipeline._save_progress(evidence)
    payload = json.loads(path.read_text())
    assert path.stat().st_size <= limit
    assert payload["progress_snapshot"]["truncated"] is True
    assert payload["failure"]["code"] == "RUN001"
    assert payload["failure"]["message"].startswith("actual model error:")
    assert payload["contract_sha256"] == evidence["contract_sha256"]
    assert payload["pipeline_complete"] is False
    assert len(evidence["data_reads"]) == 5000
    assert evidence["source_trace_complete"] is True


def test_progress_write_error_does_not_replace_original_candidate_error(tmp_path, monkeypatch):
    import torch

    manifest = contract(tmp_path)
    monkeypatch.setattr(startup_pipeline, "_isolation", lambda: {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def prepare(*args, **kwargs):
        raise PipelineRaised("forward", ValueError("actual shape mismatch"))

    def fail_write(*args, **kwargs):
        raise OSError(errno.ENOSPC, "checkpoint storage unavailable")

    monkeypatch.setattr(startup_pipeline, "prepare_pipeline", prepare)
    monkeypatch.setattr(Path, "write_bytes", fail_write)
    result = startup_pipeline.run_startup(manifest, {"_progress_path": str(tmp_path / "progress")})
    assert result.status == "FAIL"
    assert result.diagnostics[0]["code"] == "RUN001"
    assert "actual shape mismatch" in result.diagnostics[0]["message"]
    assert result.evidence["failure"] == result.diagnostics[0]
    assert result.evidence["progress_error"]["errno"] == errno.ENOSPC
