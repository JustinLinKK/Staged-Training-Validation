import copy
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from model_preflight.manifest import load_manifest
from model_preflight.manifest.submission import (
    current_worker_identity,
    submission_hash,
    validate_submission,
)


@pytest.fixture
def submitted(tmp_path):
    source = tmp_path / "candidate.py"
    source.write_text("raise RuntimeError('contract validation must not import me')\n")
    (tmp_path / "output").mkdir()
    (tmp_path / "scratch").mkdir()
    contract = {
        "version": 1,
        "kind": "pytorch",
        "entrypoint": "candidate:train",
        "code_files": [{"path": "candidate.py",
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}],
        "worker": current_worker_identity(),
        "dependencies": [],
        "resources": [],
        "paths": {"workdir": ".", "output_dir": "output", "scratch_dir": "scratch"},
        "inputs": {"source": "procedural", "features": {
            "x": {"shape": ["batch", 3], "dtype": "float32"}},
            "target": {"shape": ["batch"], "dtype": "int64", "convention": "class_index",
                       "num_classes": 2}},
        "settings": {"seed": 7, "train_batch_size": 16, "cpu_batch_size": 2,
                     "precision": "fp32", "device": "cuda", "parameters": {}},
        "target_environment": {"device": "cuda", "gpu": {"name": "NVIDIA A10"}},
        "pipeline": {name: "candidate:" + name for name in (
            "dataset", "transform", "collate", "model", "optimizer", "forward", "loss")},
    }
    return {"candidate": {"root": str(tmp_path), "kind": "pytorch"}, "submission": contract}


@pytest.mark.parametrize("contract", [None, {}, {"version": 1}])
def test_missing_contract_is_actionable_failure(contract):
    result = validate_submission({"submission": contract})
    assert (result.status, result.category) == ("FAIL", "contract")
    assert all(issue.code == "SUB001" for issue in result.issues)


def test_resolved_contract_is_stable_and_does_not_import_candidate(submitted):
    original = copy.deepcopy(submitted)
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert submitted == original
    resolved = result.resolved
    assert resolved["paths"]["workdir"] == submitted["candidate"]["root"]
    assert Path(resolved["code_files"][0]["path"]).is_absolute()
    assert resolved["callable_files"]["candidate:train"] == resolved["code_files"][0]["path"]
    repeated = validate_submission({**submitted, "submission": resolved})
    assert repeated.resolved == resolved
    assert repeated.contract_sha256 == result.contract_sha256 == submission_hash(resolved)


def test_cuda_contract_requires_intended_model_without_gpu_discovery(submitted, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("GPU discovery"))
    del submitted["submission"]["target_environment"]
    result = validate_submission(submitted)
    assert (result.status, result.category) == ("FAIL", "contract")
    assert any(issue.path == "submission.target_environment.gpu.name" for issue in result.issues)


@pytest.mark.parametrize("hook", ["validation_dataset", "validation_transform",
                                  "validation_collate", "validation_predict",
                                  "validation_metric"])
def test_partial_validation_contract_requires_dataset_prediction_and_metric(submitted, hook):
    submitted["submission"]["pipeline"][hook] = "candidate:" + hook
    result = validate_submission(submitted)
    assert (result.status, result.category) == ("FAIL", "contract")
    assert {issue.path.rsplit(".", 1)[-1] for issue in result.issues} == (
        {"validation_dataset", "validation_predict", "validation_metric"} - {hook})


def test_validation_hooks_are_pinned_and_batch_override_is_optional(submitted):
    for role in ("validation_dataset", "validation_predict", "validation_metric"):
        submitted["submission"]["pipeline"][role] = "candidate:" + role
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert "cpu_validation_batch_size" not in result.resolved["settings"]
    assert all(result.resolved["callable_files"]["candidate:" + role].endswith("candidate.py")
               for role in ("validation_dataset", "validation_predict", "validation_metric"))
    submitted["submission"]["settings"]["cpu_validation_batch_size"] = 1
    assert validate_submission(submitted).status == "PASS"
    submitted["submission"]["settings"]["cpu_validation_batch_size"] = 0
    assert validate_submission(submitted).category == "contract"


def test_validation_callable_must_be_declared_and_hash_pinned(submitted, tmp_path):
    helper = tmp_path / "validation.py"
    helper.write_text("raise RuntimeError('never import during contract validation')\n")
    for role in ("validation_dataset", "validation_predict", "validation_metric"):
        submitted["submission"]["pipeline"][role] = "validation:" + role
    assert validate_submission(submitted).category == "contract"
    submitted["submission"]["code_files"].append({
        "path": str(helper), "sha256": hashlib.sha256(helper.read_bytes()).hexdigest()})
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    helper.write_text("raise RuntimeError('modified helper')\n")
    assert validate_submission(submitted).category == "setup"


def test_worker_identity_preserves_virtualenv_entrypoint(tmp_path, monkeypatch):
    executable = tmp_path / "venv" / "bin" / "python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(Path(sys.executable).resolve())
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    identity = current_worker_identity()
    assert identity["python_executable"] == str(executable)
    assert identity["python_executable"] != str(executable.resolve())
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "another-venv"))
    assert current_worker_identity()["environment_id"] != identity["environment_id"]


def test_declared_interpreter_retains_prefix_and_dependencies():
    identity = current_worker_identity()
    process = subprocess.run([
        identity["python_executable"], "-c",
        "import importlib.metadata, json, sys; "
        "print(json.dumps([sys.prefix, importlib.metadata.version('jsonschema')]))",
    ], capture_output=True, text=True, check=True)
    assert json.loads(process.stdout) == [sys.prefix, importlib.metadata.version("jsonschema")]


def test_worker_mismatch_precedes_resource_and_dependency_checks(submitted, monkeypatch):
    contract = submitted["submission"]
    contract["worker"]["environment_id"] = "different-environment"
    contract["resources"] = [{"name": "missing", "kind": "dataset", "path": "absent.csv"}]
    contract["dependencies"] = [{"name": "absent", "version": "1"}]
    monkeypatch.setattr("model_preflight.manifest.submission._identity",
                        lambda path: pytest.fail("must not read files on wrong worker"))
    monkeypatch.setattr("importlib.metadata.version",
                        lambda name: pytest.fail("must not probe wrong environment"))
    result = validate_submission(submitted)
    assert (result.status, result.category) == ("INFRA_ERROR", "infra")
    assert all(issue.code == "INF001" for issue in result.issues)


def test_missing_declared_worker_resources_and_dependencies_are_setup_failures(submitted):
    contract = submitted["submission"]
    contract["resources"] = [{"name": "missing", "kind": "dataset", "path": "absent.csv"}]
    contract["dependencies"] = [{"name": "no-such-preflight-package-001", "version": "1"}]
    result = validate_submission(submitted)
    assert (result.status, result.category) == ("FAIL", "setup")
    assert {issue.path for issue in result.issues} == {
        "submission.resources.0", "submission.dependencies.0"}


def test_dataset_metadata_is_checked_without_mandatory_full_content_hash(submitted, tmp_path):
    data = tmp_path / "train.csv"
    data.write_text("value,label\n1,0\n")
    submitted["submission"]["inputs"]["source"] = "files"
    submitted["submission"]["resources"] = [
        {"name": "train", "kind": "dataset", "path": "train.csv"}]
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    resource = result.resolved["resources"][0]
    assert resource["required"] and resource["startup_read"]
    assert "sha256" not in resource
    assert validate_submission({**submitted, "submission": result.resolved}).contract_sha256 == (
        result.contract_sha256)
    data.write_text("value,label\n2,1\n")
    repeated = validate_submission({**submitted, "submission": result.resolved})
    assert repeated.status == "PASS"


def test_declared_dataset_hash_is_provenance_not_a_mandatory_full_read(
    submitted, tmp_path, monkeypatch,
):
    from model_preflight.manifest import submission

    data = tmp_path / "train.csv"
    data.write_text("value,label\n1,0\n")
    submitted["submission"]["resources"] = [{
        "name": "train", "kind": "dataset", "path": "train.csv", "sha256": "0" * 64}]
    original = submission._identity

    def identity(path):
        assert path != data, "dataset hashing is outside the bounded startup contract gate"
        return original(path)

    monkeypatch.setattr(submission, "_identity", identity)
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert result.resolved["resources"][0]["sha256"] == "0" * 64


def test_files_require_training_resource_but_heldout_is_not_a_startup_read(submitted, tmp_path):
    (tmp_path / "test.csv").write_text("value\n1\n")
    contract = submitted["submission"]
    contract["inputs"]["source"] = "files"
    contract["resources"] = [{"name": "test", "kind": "dataset", "path": "test.csv",
                              "startup_read": False}]
    assert validate_submission(submitted).category == "contract"
    (tmp_path / "train.csv").write_text("value,label\n1,0\n")
    contract["resources"].append({"name": "train", "kind": "dataset", "path": "train.csv"})
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert result.resolved["resources"][0]["startup_read"] is False
    assert result.resolved["resources"][1]["startup_read"] is True


def test_optional_missing_resources_and_dependencies_do_not_fail(submitted):
    contract = submitted["submission"]
    contract["resources"] = [{"name": "cache", "kind": "cache", "path": "absent",
                              "required": False}]
    contract["dependencies"] = [{"name": "no-such-preflight-package-001", "version": "1",
                                 "required": False}]
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues


def test_required_asset_needs_hash_or_verified_version_marker(submitted, tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"weights")
    resource = {"name": "weights", "kind": "checkpoint", "path": "weights.bin"}
    submitted["submission"]["resources"] = [resource]
    assert validate_submission(submitted).category == "contract"
    resource.update(version="v1", version_file="weights.version")
    (tmp_path / "weights.version").write_text("v2\n")
    assert validate_submission(submitted).category == "setup"
    (tmp_path / "weights.version").write_text("v1\n")
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert result.resolved["resources"][0]["sha256"]


def test_callable_helpers_must_be_declared_and_hashes_must_match(submitted, tmp_path):
    source = tmp_path / "helpers.py"
    source.write_text("def transform(sample, context): return sample\n")
    submitted["submission"]["pipeline"]["transform"] = "helpers:transform"
    assert validate_submission(submitted).category == "contract"
    submitted["submission"]["code_files"].append({
        "path": "helpers.py", "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    assert validate_submission(submitted).status == "PASS"
    source.write_text("def transform(sample, context): return None\n")
    assert validate_submission(submitted).category == "setup"


def test_operator_references_are_hash_pinned_without_importing_them(submitted, tmp_path):
    source = tmp_path / "opaque.py"
    source.write_text("raise RuntimeError('never import CUDA during validation')\n")
    operator = {"implementation": "opaque:operation", "cpu_reference": "candidate:reference",
                "inputs": [{"shape": [None, 3], "dtype": "float32"}],
                "gradient_inputs": [0], "metadata": {"output_like": 0}}
    submitted["submission"]["operators"] = {"custom": operator}
    assert validate_submission(submitted).category == "contract"
    submitted["submission"]["code_files"].append({
        "path": "opaque.py", "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert result.resolved["callable_files"]["opaque:operation"] == str(source)
    repeated = validate_submission({**submitted, "submission": result.resolved})
    assert repeated.contract_sha256 == result.contract_sha256


@pytest.mark.parametrize("mutation", [
    lambda op: op.pop("cpu_reference"),
    lambda op: op.update(gradient_inputs=[1]),
    lambda op: op.update(gradient_inputs=[0, 0]),
    lambda op: op["inputs"][0].update(dtype="int64"),
    lambda op: op.update(metadata={"output_like": 1}),
    lambda op: op.update(metadata={"shape": [2, 3], "dtype": "float32"}),
])
def test_operator_contract_rejects_incomplete_or_unbound_semantics(submitted, mutation):
    operator = {"implementation": "candidate:opaque", "cpu_reference": "candidate:reference",
                "inputs": [{"shape": [None, 3], "dtype": "float32"}], "gradient_inputs": [0]}
    mutation(operator)
    submitted["submission"]["operators"] = {"custom": operator}
    result = validate_submission(submitted)
    assert (result.status, result.category) == ("FAIL", "contract")


def test_cpu_targetless_contract_requires_cpu_fit_predict(submitted):
    contract = submitted["submission"]
    submitted["candidate"]["kind"] = contract["kind"] = "cpu"
    contract["inputs"]["target"] = None
    contract["settings"]["device"] = "cpu"
    contract["pipeline"] = {name: "candidate:" + name for name in (
        "dataset", "transform", "collate", "model", "fit", "predict")}
    assert validate_submission(submitted).status == "PASS"
    contract["settings"]["device"] = "cuda"
    assert validate_submission(submitted).category == "contract"
    contract["settings"]["device"] = "cpu"
    del contract["pipeline"]["fit"]
    assert validate_submission(submitted).category == "contract"


@pytest.mark.parametrize("precision", ["tf32", "fp8", "nvfp4"])
def test_existing_target_precision_declarations_remain_supported(submitted, precision):
    submitted["submission"]["settings"]["precision"] = precision
    result = validate_submission(submitted)
    assert result.status == "PASS", result.issues
    assert result.resolved["settings"]["precision"] == precision


@pytest.mark.parametrize("mutation", [
    lambda s: s["inputs"].pop("target"),
    lambda s: s["inputs"]["target"].pop("num_classes"),
    lambda s: s["pipeline"].pop("forward"),
    lambda s: s.pop("dependencies"),
    lambda s: s.pop("code_files"),
    lambda s: s["settings"].pop("device"),
    lambda s: s["settings"]["parameters"].update(invalid=float("nan")),
    lambda s: s.update(callable_files={"candidate:train": "/unrelated.py"}),
])
def test_required_declarations_and_resolver_fields_are_validated(submitted, mutation):
    mutation(submitted["submission"])
    result = validate_submission(submitted)
    assert (result.status, result.category) == ("FAIL", "contract")


def test_loader_preserves_contract_and_defers_worker_path_failures(tmp_path):
    fixture = Path(__file__).parents[1] / "fixtures" / "valid.yaml"
    raw = yaml.safe_load(fixture.read_text())
    raw["candidate"]["root"] = str(tmp_path / "not-on-this-worker")
    raw["submission"] = {"settings": {"seed": 1}}
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(raw))
    manifest = load_manifest(path)
    assert manifest.submission == raw["submission"]
    exported = manifest.to_dict()
    exported["submission"]["settings"]["seed"] = 100
    assert manifest.submission["settings"]["seed"] == 1
    assert validate_submission(manifest).category == "contract"


def test_shared_startup_manifest_does_not_require_legacy_adapter(submitted, tmp_path):
    fixture = Path(__file__).parents[1] / "fixtures" / "valid.yaml"
    raw = yaml.safe_load(fixture.read_text())
    raw["candidate"] = {"id": "shared-pipeline", **submitted["candidate"]}
    raw["submission"] = submitted["submission"]
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(raw))
    manifest = load_manifest(path)
    assert manifest.candidate.adapter == ""
    assert "adapter" not in manifest.to_dict()["candidate"]
    assert validate_submission(manifest).status == "PASS"


@pytest.mark.parametrize(('kind', 'shape', 'accepted'), [
    ('cpu', ['batch', None], True),
    ('cpu', ['batch', None, 2], True),
    ('cpu', [None, 2], False),
    ('cpu', [2, None], False),
    ('pytorch', ['batch', None], True),
    ('pytorch', ['batch', None, 2], True),
    ('pytorch', [None, 2], False),
    ('pytorch', [2, None], False),
])
def test_data_dependent_feature_dimensions_require_explicit_batch(
    submitted, kind, shape, accepted,
):
    submitted['candidate']['kind'] = kind
    submission = submitted['submission']
    submission['kind'] = kind
    submission['settings']['device'] = 'cpu'
    submission['inputs']['features']['x']['shape'] = shape
    if kind == 'cpu':
        submission['pipeline'] = {name: 'candidate:' + name for name in (
            'dataset', 'transform', 'collate', 'model', 'fit', 'predict')}
    result = validate_submission(submitted)
    assert (result.status == 'PASS') is accepted, result.issues
    if not accepted:
        assert any(issue.path == 'submission.inputs.features.x.shape'
                   for issue in result.issues)


def test_data_dependent_target_dimensions_are_not_accepted(submitted):
    submitted['submission']['inputs']['target']['shape'] = ['batch', None]
    result = validate_submission(submitted)
    assert (result.status, result.category) == ('FAIL', 'contract')


@pytest.mark.parametrize(('kind', 'name', 'steps', 'accepted'), [
    ('pytorch', 'cpu_accumulation_steps', 2, True),
    ('pytorch', 'train_accumulation_steps', 8, True),
    ('cpu', 'cpu_accumulation_steps', 1, True),
    ('cpu', 'cpu_accumulation_steps', 2, False),
    ('cpu', 'train_accumulation_steps', 2, False),
    ('pytorch', 'cpu_accumulation_steps', 0, False),
    ('pytorch', 'cpu_accumulation_steps', True, False),
    ('pytorch', 'cpu_accumulation_steps', 65, False),
    ('pytorch', 'train_accumulation_steps', -1, False),
])
def test_gradient_accumulation_contract_requires_valid_pytorch_steps(
        submitted, kind, name, steps, accepted):
    submitted['candidate']['kind'] = kind
    submission = submitted['submission']
    submission['kind'] = kind
    submission['settings']['device'] = 'cpu'
    submission['settings'][name] = steps
    if kind == 'cpu':
        submission['pipeline'] = {role: 'candidate:' + role for role in (
            'dataset', 'transform', 'collate', 'model', 'fit', 'predict')}
    checked = validate_submission(submitted)
    assert (checked.status == 'PASS') is accepted, checked.issues
