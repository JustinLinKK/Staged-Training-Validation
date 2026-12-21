"""Read-only deployment metadata; never import torch or initialize CUDA."""

from __future__ import annotations

import ast
import csv
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from model_preflight.manifest.submission import current_worker_identity, submission_hash


def _version(*names: str) -> str | None:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _torch_build() -> str | None:
    try:
        path = importlib.metadata.distribution("torch").locate_file("torch/version.py")
    except importlib.metadata.PackageNotFoundError:
        return None
    tree = ast.parse(Path(str(path)).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == "cuda" for target in targets):
            if node.value is None:
                raise ValueError("torch CUDA build version has no value")
            value = ast.literal_eval(node.value)
            if value is None or isinstance(value, str):
                return value
    raise ValueError("torch build CUDA version is not a literal in torch/version.py")


def _system_runtime_versions() -> dict[str, str]:
    executable = shutil.which("dpkg-query")
    if executable is None:
        return {}
    try:
        output = subprocess.run(
            [executable, "-W", "-f=${binary:Package}\t${Version}\t${db:Status-Abbrev}\n",
             "cuda-cudart-*", "libcudnn*", "libcublas-*"],
            check=False, capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    observed: dict[str, set[str]] = {}
    for row in output.splitlines():
        columns = row.split("\t")
        if len(columns) != 3 or not columns[2].startswith("ii"):
            continue
        name, version, _ = columns
        name = name.split(":", 1)[0]
        if re.fullmatch(r"cuda-cudart-\d+-\d+", name):
            key = "cuda_runtime"
        elif re.fullmatch(r"libcudnn\d+(?:-cuda-\d+)?", name):
            key = "cudnn"
        elif re.fullmatch(r"libcublas-\d+-\d+", name):
            key = "cublaslt"
        else:
            continue
        version = version.split(":")[-1].split("-", 1)[0]
        if re.fullmatch(r"\d+(?:\.\d+)+", version):
            observed.setdefault(key, set()).add(version)
    # Co-installed versions do not identify which shared library will be loaded.
    return {key: next(iter(versions)) for key, versions in observed.items()
            if len(versions) == 1}


def _ptxas_metadata(capability: str) -> dict[str, str]:
    blackwell = bool(re.fullmatch(r"\d+\.\d+", capability)
                     and int(capability.split(".")[0]) >= 10)
    variable = "TRITON_PTXAS_BLACKWELL_PATH" if blackwell else "TRITON_PTXAS_PATH"
    executable = os.environ.get(variable)
    if not executable:
        try:
            distribution = importlib.metadata.distribution("triton")
            filename = "ptxas-blackwell" if blackwell else "ptxas"
            bundled = Path(str(distribution.locate_file("triton/backends/nvidia/bin/" + filename)))
            if bundled.is_file():
                executable = str(bundled)
        except importlib.metadata.PackageNotFoundError:
            pass
    if not executable:
        return {}
    try:
        output = subprocess.run([executable, "--version"], check=True, capture_output=True,
                                text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {"ptxas_path": executable}
    match = re.search(r"\bV(\d+(?:\.\d+)+)", output)
    return {"ptxas_path": executable, **({"ptxas": match.group(1)} if match else {})}


def collect_target_environment(device: str = "cuda") -> dict[str, Any]:
    """Observe this execution worker, not a guessed remote GPU profile.

    Multiple visible GPUs require an explicit CUDA_VISIBLE_DEVICES assignment.
    Package versions describe the installed runtime; nvcc is only recorded when
    present. Neither nvidia-smi's advertised maximum CUDA nor a wheel build tag
    is substituted for an installed CUDA runtime version.
    """
    result: dict[str, Any] = {
        "device": "cuda" if device.startswith("cuda") else device,
        "worker": current_worker_identity(),
        "platform": {"os": "windows" if sys.platform == "win32" else "linux"},
        "collection": {"status": "ok", "source": "local_read_only_metadata"},
    }
    if device == "cpu":
        return result
    try:
        build = _torch_build()
        suffix = "cu" + build.split(".")[0] if build else "cu13"
        result["software"] = {
            "torch": _version("torch"), "torch_cuda_build": build,
            "cuda_runtime": _version("nvidia-cuda-runtime-" + suffix,
                                     "nvidia-cuda-runtime"),
            "cublaslt": _version("nvidia-cublas-" + suffix, "nvidia-cublas"),
            "cudnn": _version("nvidia-cudnn-" + suffix, "nvidia-cudnn"),
            "transformer_engine": _version("transformer-engine"),
            "triton": _version("triton"),
        }
        if any(result["software"][key] is None for key in ("cuda_runtime", "cudnn", "cublaslt")):
            for key, value in _system_runtime_versions().items():
                if result["software"][key] is None:
                    result["software"][key] = value
        executable = shutil.which("nvidia-smi")
        if executable is None and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
            executable = "/usr/lib/wsl/lib/nvidia-smi"
        if executable is None:
            raise FileNotFoundError("nvidia-smi metadata collector is unavailable")
        output = subprocess.run(
            [executable, "--query-gpu=index,name,compute_cap,driver_version,uuid",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout
        rows = [list(map(str.strip, row)) for row in csv.reader(output.splitlines()) if row]
        if any(len(row) != 5 for row in rows):
            raise ValueError("unexpected nvidia-smi metadata columns")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ordinal = int(device.split(":")[1]) if ":" in device else 0
        if visible is not None:
            devices = visible.split(",")
            selected = devices[ordinal].strip() if ordinal < len(devices) else ""
            if (len(rows) > 1 and selected.isdigit()
                    and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
                result["collection"]["missing"] = (
                    "numeric CUDA assignment is ambiguous; use GPU UUIDs or PCI_BUS_ID order")
                return result
            rows = [row for row in rows if selected and
                    (row[0] == selected or row[4] == selected)]
        elif len(rows) == 1 and ordinal != 0:
            rows = []
        if len(rows) != 1:
            result["collection"] = {
                "status": "ok", "source": "local_read_only_metadata",
                "missing": "one unambiguous assigned GPU is required",
            }
            return result
        index, name, capability, driver, uuid = rows[0]
        result["gpu"] = {"index": index, "name": name, "uuid": uuid}
        if re.fullmatch(r"\d+\.\d+", capability):
            result["gpu"]["compute_capability"] = capability
        result["software"]["driver"] = driver
        if result["software"]["triton"] is not None:
            result["software"].update(_ptxas_metadata(capability))
        compiler = shutil.which("nvcc")
        if compiler:
            output = subprocess.run([compiler, "--version"], check=True, capture_output=True,
                                    text=True, timeout=10).stdout
            match = re.search(r"release\s+(\d+\.\d+)", output)
            if match:
                result["software"]["cuda_toolkit"] = match.group(1)
    except (OSError, ValueError, SyntaxError, subprocess.SubprocessError) as exc:
        result["collection"] = {"status": "failed", "source": "local_read_only_metadata",
                                "error": f"{type(exc).__name__}: {exc}"}
    return result


def target_environment_fingerprint(environment: dict[str, Any]) -> str:
    return submission_hash({key: environment.get(key) for key in
                            ("device", "worker", "gpu", "software", "platform")})


def verify_target_environment(submission: dict[str, Any]) -> None:
    """Verify declared target constraints on the actual GPU worker at training admission."""
    if submission["settings"]["device"] == "cpu":
        return
    expected = submission.get("target_environment")
    if not isinstance(expected, dict):
        raise ValueError("intended target environment metadata is missing")
    observed = collect_target_environment(submission["settings"]["device"])
    if observed["collection"]["status"] != "ok":
        raise ValueError("target environment metadata could not be refreshed")
    from model_preflight.checks.hardware.target_checker import gpu_model_key

    for category in ("gpu", "software", "platform", "worker"):
        for name, value in expected.get(category, {}).items():
            actual = observed.get(category, {}).get(name)
            if category == "gpu" and name == "name" and isinstance(actual, str):
                matches = gpu_model_key(value) == gpu_model_key(actual)
            else:
                matches = value == actual
            if not matches:
                raise ValueError(
                    f"target environment changed from the declared contract at {category}.{name}; "
                    "rerun preflight with the intended deployment environment")
    if expected.get("device") != observed.get("device"):
        raise ValueError("target device changed from the declared contract")
