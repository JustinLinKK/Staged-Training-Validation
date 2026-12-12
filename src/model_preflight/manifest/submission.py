"""Validate worker-resolved startup contracts without importing candidate code."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import socket
import sys
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import jsonschema

from model_preflight.manifest.models import Manifest


@dataclass(frozen=True)
class SubmissionIssue:
    code: str
    message: str
    path: str


@dataclass(frozen=True)
class SubmissionValidation:
    status: Literal["PASS", "FAIL", "INFRA_ERROR"]
    category: Literal["contract", "setup", "infra"] | None
    issues: tuple[SubmissionIssue, ...] = ()
    resolved: dict[str, Any] | None = None
    contract_sha256: str | None = None


def submission_hash(resolved: dict[str, Any]) -> str:
    encoded = json.dumps(resolved, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def current_worker_identity() -> dict[str, str]:
    executable = str(Path(sys.executable).absolute())
    version = platform.python_version()
    environment = {"python_executable": str(Path(executable).resolve()), "python_version": version,
                   "prefix": str(Path(sys.prefix).resolve()), "platform": sys.platform}
    return {"id": socket.gethostname(), "environment_id": submission_hash(environment),
            "python_executable": executable, "python_version": version}


def _identity(path: Path) -> str:
    if path.is_dir():
        contents = {str(p.relative_to(path)): _identity(p)
                    for p in sorted(path.rglob("*")) if p.is_file()}
        encoded = json.dumps(contents, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _failure(category: Literal["contract", "setup", "infra"],
             issues: list[SubmissionIssue]) -> SubmissionValidation:
    return SubmissionValidation("INFRA_ERROR" if category == "infra" else "FAIL",
                                category, tuple(issues))


def validate_submission(
    manifest: Manifest | dict[str, Any], *, observed_worker: dict[str, str] | None = None,
) -> SubmissionValidation:
    """Resolve on the observed worker, checking identity before resource availability.

    ``observed_worker`` must come from the worker probe, never the submission. Relative
    code paths use candidate.root; resource/output paths use the declared workdir.
    Resolver-owned fields are reproducible, so a persisted result can be revalidated.
    """
    raw = manifest.to_dict() if isinstance(manifest, Manifest) else manifest
    declared = raw.get("submission")
    if not isinstance(declared, dict):
        return _failure("contract", [SubmissionIssue(
            "SUB001", "incomplete contract: submission mapping is required", "submission")])
    schema = json.loads(files("model_preflight.manifest").joinpath(
        "schema_v1.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(
        {"$defs": schema["$defs"], "$ref": "#/$defs/submission"})
    issues = [SubmissionIssue("SUB001", "incomplete or invalid contract: " + error.message,
                              "submission." + ".".join(map(str, error.absolute_path)))
              for error in sorted(validator.iter_errors(declared),
                                  key=lambda error: str(list(error.absolute_path)))]
    try:
        submission_hash(declared)
    except (ValueError, TypeError) as exc:
        issues.append(SubmissionIssue("SUB001", f"contract must be finite JSON: {exc}",
                                      "submission"))
    if issues:
        return _failure("contract", issues)
    candidate = raw.get("candidate", {})
    if declared["kind"] != candidate.get("kind", "pytorch"):
        issues.append(SubmissionIssue("SUB001", "submission.kind differs from candidate.kind",
                                      "submission.kind"))
    if not candidate.get("root"):
        issues.append(SubmissionIssue("SUB001", "candidate.root is required", "candidate.root"))
    if declared["kind"] == "cpu" and declared["settings"]["device"] != "cpu":
        issues.append(SubmissionIssue("SUB001", "CPU submissions must declare device=cpu",
                                      "submission.settings.device"))
    if declared["kind"] == "cpu":
        for name in ("train_accumulation_steps", "cpu_accumulation_steps"):
            if declared["settings"].get(name, 1) != 1:
                issues.append(SubmissionIssue(
                    "SUB001", "gradient accumulation requires kind=pytorch",
                    "submission.settings." + name))
    for name, feature in declared["inputs"]["features"].items():
        if feature["dtype"] == "dataframe" and declared["kind"] != "cpu":
            issues.append(SubmissionIssue(
                "SUB001", "native DataFrame features require kind=cpu",
                f"submission.inputs.features.{name}.dtype"))
        if None in feature["shape"] and feature["shape"][0] != "batch":
            issues.append(SubmissionIssue(
                "SUB001", "data-dependent feature dimensions require a leading batch dimension",
                f"submission.inputs.features.{name}.shape"))
    if declared["settings"]["device"].startswith("cuda") and not declared.get(
        "target_environment", {}).get("gpu", {}).get("name", "").strip():
        issues.append(SubmissionIssue(
            "SUB001", "CUDA submissions must name the intended GPU model; "
            "local GPU discovery is disabled",
            "submission.target_environment.gpu.name"))
    if any(name.startswith("validation_") for name in declared["pipeline"]):
        for name in ("validation_dataset", "validation_predict", "validation_metric"):
            if name not in declared["pipeline"]:
                issues.append(SubmissionIssue(
                    "SUB001", f"declared validation requires {name}",
                    "submission.pipeline." + name))
    if declared["inputs"]["source"] == "files" and not any(
        r["kind"] == "dataset" and r.get("required", True) and r.get("startup_read", True)
        for r in declared["resources"]
    ):
        issues.append(SubmissionIssue(
            "SUB001", "file inputs require a required startup_read dataset resource",
            "submission.resources"))
    target = declared["inputs"]["target"]
    if (target and target["convention"] in {"class_index", "one_hot"}
            and "num_classes" not in target):
        issues.append(SubmissionIssue("SUB001", "classification labels require num_classes",
                                      "submission.inputs.target.num_classes"))
    operators = declared.get("operators", {})
    if operators and declared["kind"] != "pytorch":
        issues.append(SubmissionIssue("SUB001", "operator references require kind=pytorch",
                                      "submission.operators"))
    for name, operator in operators.items():
        count = len(operator["inputs"])
        if any(index >= count for index in operator["gradient_inputs"]):
            issues.append(SubmissionIssue("SUB001", "operator gradient index is out of range",
                                          f"submission.operators.{name}.gradient_inputs"))
        elif any(operator["inputs"][index]["dtype"] not in {
            "float16", "float32", "float64", "bfloat16",
        } for index in operator["gradient_inputs"]):
            issues.append(SubmissionIssue("SUB001", "operator gradients need floating inputs",
                                          f"submission.operators.{name}.gradient_inputs"))
        if operator.get("metadata", {}).get("output_like", 0) >= count:
            issues.append(SubmissionIssue("SUB001", "operator metadata index is out of range",
                                          f"submission.operators.{name}.metadata"))
    for index, resource in enumerate(declared["resources"]):
        if (resource.get("required", True)
                and resource["kind"] in {"checkpoint", "tokenizer", "cache"}
                and not resource.get("sha256")
                and not (resource.get("version") and resource.get("version_file"))):
            issues.append(SubmissionIssue(
                "SUB001", "required assets need sha256 or a version marker",
                f"submission.resources.{index}"))
    if issues:
        return _failure("contract", issues)

    observed = current_worker_identity() if observed_worker is None else observed_worker
    for key, expected in declared["worker"].items():
        if observed.get(key) != expected:
            issues.append(SubmissionIssue(
                "INF001", f"checker worker {key} does not match declared execution worker",
                "submission.worker." + key))
    if issues:
        return _failure("infra", issues)

    resolved = copy.deepcopy(declared)
    code_root = Path(candidate["root"]).resolve()
    if "code_root" in declared and declared["code_root"] != str(code_root):
        return _failure("contract", [SubmissionIssue(
            "SUB001", "resolved code_root differs from candidate.root", "submission.code_root")])
    resolved["code_root"] = str(code_root)
    workdir = _path(declared["paths"]["workdir"], code_root)
    for name, value in declared["paths"].items():
        resolved["paths"][name] = str(_path(value, workdir)) if name != "workdir" else str(workdir)
    for item in resolved["code_files"]:
        item["path"] = str(_path(item["path"], code_root))
    declared_files = {item["path"] for item in resolved["code_files"]}
    if len(declared_files) != len(resolved["code_files"]):
        return _failure("contract", [SubmissionIssue(
            "SUB001", "code_files paths must be unique", "submission.code_files")])
    native = resolved.get("workflow", {}).get("native_program")
    if native:
        neural = native["kind"] == "neural_training"
        if resolved["kind"] != ("pytorch" if neural else "cpu"):
            issues.append(SubmissionIssue(
                "SUB001", "native binding kind differs from submission.kind",
                "submission.workflow"))
        roles = ("loader", "preparation_program", "program") if neural else ("loader", "program")
        for role in roles:
            native[role]["path"] = str(_path(native[role]["path"], code_root))
            if (native[role]["path"] not in declared_files
                    or neural and not Path(native[role]["path"]).is_relative_to(code_root)):
                issues.append(SubmissionIssue(
                    "SUB001", "native program paths must be pinned in code_files",
                    "submission.workflow.native_program." + role))
        if neural and len({native[role]["path"] for role in roles}) != 3:
            issues.append(SubmissionIssue(
                "SUB001", "neural loader and programs must be distinct", "submission.workflow"))
        if neural and not all(name in resolved["pipeline"] for name in (
                "validation_dataset", "validation_predict", "validation_metric")):
            issues.append(SubmissionIssue(
                "SUB001", "neural workflow requires all validation hooks", "submission.pipeline"))
        csv_names: tuple[str, ...] = () if neural else ("train_csv", "sample_csv", "output_csv")
        if native["kind"] == "cpu_refit":
            csv_names += ("secondary_output_csv",)
        for name in csv_names:
            path = Path(native[name])
            if path.is_absolute() or ".." in path.parts or path == Path("."):
                issues.append(SubmissionIssue(
                    "SUB001", "native CSV paths must be nonescaping relative paths",
                    "submission.workflow.native_program." + name))
        if not neural and not any(item["name"] == native["resource"] and item.get("required", True)
                                  for item in resolved["resources"]):
            issues.append(SubmissionIssue(
                "SUB001", "native program needs a declared required resource root",
                "submission.workflow.native_program.resource"))
    callable_files = {}
    operator_references = [operator[key] for operator in operators.values()
                           for key in ("implementation", "cpu_reference")]
    for reference in [declared["entrypoint"], *declared["pipeline"].values(), *operator_references]:
        module = reference.split(":", 1)[0].replace(".", "/")
        choices = [code_root / (module + ".py"), code_root / module / "__init__.py"]
        matches = [str(path.resolve()) for path in choices if str(path.resolve()) in declared_files]
        if len(matches) != 1:
            issues.append(SubmissionIssue(
                "SUB001", f"callable {reference} needs exactly one declared module in code_files",
                "submission.pipeline"))
        else:
            callable_files[reference] = matches[0]
    if "callable_files" in declared and declared["callable_files"] != callable_files:
        issues.append(SubmissionIssue(
            "SUB001", "resolved callable_files differs from declared code modules",
            "submission.callable_files"))
    names = [r["name"] for r in declared["resources"]]
    if len(set(names)) != len(names):
        issues.append(SubmissionIssue(
            "SUB001", "resource names must be unique", "submission.resources"))
    if issues:
        return _failure("contract", issues)
    resolved["callable_files"] = callable_files

    for name, value in resolved["paths"].items():
        path = Path(value)
        if not path.is_dir():
            issues.append(SubmissionIssue("SET001", f"required {name} directory is missing: {path}",
                                          "submission.paths." + name))
        elif not os.access(path, os.R_OK | os.X_OK | (os.W_OK if name != "workdir" else 0)):
            issues.append(SubmissionIssue(
                "SET001", f"required {name} directory is not accessible: {path}",
                "submission.paths." + name))
    for index, item in enumerate(resolved["code_files"]):
        path = Path(item["path"])
        try:
            valid = path.is_file() and _identity(path) == item["sha256"]
        except OSError:
            valid = False
        if not valid:
            issues.append(SubmissionIssue(
                "SET001", f"required code file missing, unreadable or hash mismatch: {path}",
                f"submission.code_files.{index}"))
    for index, resource in enumerate(resolved["resources"]):
        resource.setdefault("required", True)
        resource.setdefault("startup_read", resource["kind"] == "dataset")
        resource["path"] = str(_path(resource["path"], workdir))
        if "version_file" in resource:
            resource["version_file"] = str(_path(resource["version_file"], workdir))
        if not resource["required"]:
            continue
        path = Path(resource["path"])
        try:
            if not (path.is_file() or path.is_dir()) or not os.access(
                path, os.R_OK | (os.X_OK if path.is_dir() else 0)
            ):
                raise ValueError(f"required resource missing or unreadable: {path}")
            if (resource["kind"] != "dataset" and resource.get("sha256")
                    and _identity(path) != resource["sha256"]):
                raise ValueError(f"required resource hash mismatch: {path}")
            if (resource["kind"] != "dataset" and path.is_file()
                    and not resource.get("sha256")):
                resource["sha256"] = _identity(path)
            if resource.get("version_file"):
                marker = Path(resource["version_file"])
                if marker.read_text().strip() != resource.get("version"):
                    raise ValueError(f"required resource version mismatch: {path}")
        except (OSError, ValueError) as exc:
            issues.append(SubmissionIssue("SET001", str(exc), f"submission.resources.{index}"))
    for index, dependency in enumerate(resolved["dependencies"]):
        dependency.setdefault("required", True)
        if not dependency["required"]:
            continue
        try:
            version = importlib.metadata.version(dependency["name"])
            if version != dependency["version"]:
                raise ValueError(
                    f"dependency {dependency['name']} requires {dependency['version']}, "
                    f"found {version}")
            if dependency.get("import_name"):
                module = dependency["import_name"].split(".", 1)[0]
                if importlib.util.find_spec(module) is None:
                    raise ValueError(f"dependency module unavailable: {module}")
        except (importlib.metadata.PackageNotFoundError, ValueError) as exc:
            issues.append(SubmissionIssue("SET001", str(exc), f"submission.dependencies.{index}"))
        except Exception as exc:
            return _failure("infra", [SubmissionIssue(
                "INF001", f"dependency probe failed: {type(exc).__name__}: {exc}",
                f"submission.dependencies.{index}")])
    if issues:
        return _failure("setup", issues)
    return SubmissionValidation("PASS", None, resolved=resolved,
                                contract_sha256=submission_hash(resolved))
