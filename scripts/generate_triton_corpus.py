#!/usr/bin/env python3
"""Generate a fixed 500-case explicit Triton checker corpus without GPU discovery."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

from triton_corpus_templates import FAMILIES, template

from model_preflight.manifest.submission import current_worker_identity, submission_hash


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(root: Path, case_id: str, kind: str, specification: dict,
                   control: str, dependency_versions: dict[str, str]) -> dict:
    for name in ("output", "scratch"):
        (root / name).mkdir(exist_ok=True)
    standalone = kind == "triton"
    # These are declared test fixtures; no GPU environment is probed or observed.
    target = {
        "device": "cuda",
        "collection": {"status": "ok", "source": "declared_test_fixture_not_gpu_observation"},
        "gpu": {"name": "Orin (nvgpu)", "compute_capability": "8.7"},
        "platform": {"os": "linux"},
        "software": {"driver": "540.5.0", "cuda_runtime": "12.6.68", "torch": "2.11.0",
                     "torch_cuda_build": "12.6", "triton": "3.6.0", "ptxas": "12.6"},
    }
    if control == "target_sm70":
        target["gpu"] = {"name": "NVIDIA V100 declared incompatible fixture",
                         "compute_capability": "7.0"}
    dtype = specification["dtype"]
    operator = {
        "backend": "triton", "implementation": "candidate:implementation",
        "cpu_reference": "candidate:reference",
        "inputs": [{"shape": shape, "dtype": dtype}
                   for shape in specification["input_shapes"]],
        "gradient_inputs": specification["gradient_inputs"],
        "triton": {
            "kernels": ["candidate:" + name for name in specification["kernels"]],
            "rtol": 0.03 if dtype == "float16" else 0.0003,
            "atol": 0.004 if dtype == "float16" else 0.00003,
        },
    }
    if specification["output_shape"] == specification["input_shapes"][0]:
        operator["metadata"] = {"output_like": 0}
    if specification["configurations"]:
        operator["triton"]["configurations"] = {
            "candidate:" + key: value for key, value in specification["configurations"].items()
        }
    dependencies = [{"name": name, "version": version, "import_name": name, "required": True}
                    for name, version in dependency_versions.items()]
    if control == "missing_prerequisite":
        omitted = ("torch", "triton", "numpy")[FAMILIES.index(case_id.split("__")[0]) % 3]
        dependencies = [item for item in dependencies if item["name"] != omitted]
    submission = {
        "version": 1, "kind": kind,
        "entrypoint": "candidate:" + ("kernel_entrypoint" if standalone else "train"),
        "code_files": [{"path": str(root / "candidate.py"),
                        "sha256": digest(root / "candidate.py")}],
        "worker": current_worker_identity(), "dependencies": dependencies, "resources": [],
        "paths": {"workdir": str(root), "output_dir": str(root / "output"),
                  "scratch_dir": str(root / "scratch")},
        "inputs": {
            "source": "procedural",
            "features": {"x": {"shape": ["batch", *specification["raw_shape"]],
                                "dtype": dtype}},
            "target": None if standalone else {
                "shape": ["batch", *specification["output_shape"]], "dtype": "float32",
                "convention": "regression"},
        },
        "settings": {"seed": 1729, "train_batch_size": 1, "cpu_batch_size": 1,
                     "precision": "fp32", "device": "cuda", "parameters": {}},
        "pipeline": ({"inputs": "candidate:inputs"} if standalone else {
            name: "candidate:" + name for name in
            ("dataset", "transform", "collate", "model", "optimizer", "forward", "loss")}),
        "operators": {"operation": operator}, "target_environment": target,
        "requirements": {"features": [{"name": "jit", "backend": "triton",
                                       "operation": "forward"}]},
    }
    return {
        "schema_version": 1,
        "candidate": {"id": case_id, "root": str(root), "kind": kind,
                      "adapter": "candidate:unused_legacy_adapter"},
        "task": {"name": "generated_explicit_triton_cpu_interpreter"},
        "scenarios": {"train_batch_sizes": [1],
                      "input_shapes": {"normal": specification["raw_shape"]},
                      "precision": ["fp32"]},
        "target": {"profile": "unknown"}, "submission": submission,
        "execution": {"total_timeout_seconds": 300, "cpu_timeout_seconds": 300,
                      "maximum_cpu_memory_mb": 4096, "cache": False},
    }


def generate(output: Path) -> list[dict]:
    output = output.resolve()
    if (output / "index.json").exists() or (output / "cases").exists():
        raise ValueError("refusing to replace an existing corpus; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    versions = {name: importlib.metadata.version(name) for name in ("torch", "triton", "numpy")}
    rows = []
    for family in FAMILIES:
        for kind in ("triton", "pytorch"):
            for position in range(25):
                control = ("valid" if position < 20 else (
                    "wrong_output", "wrong_gradient", "target_sm70", "unsupported",
                    "missing_prerequisite")[position - 20])
                variant = (position if position < 20 else
                           (4 if family == "heuristics_pinned_autotune" else 0))
                suffix = f"v{position:02d}" if control == "valid" else control
                case_id = f"{family}__{kind}__{suffix}"
                root = output / "cases" / case_id
                root.mkdir(parents=True)
                source, specification = template(family, variant, kind, control)
                ast.parse(source, filename=case_id + "/candidate.py")
                (root / "candidate.py").write_text(source, encoding="utf-8")
                manifest = build_manifest(root, case_id, kind, specification, control, versions)
                manifest_path = root / "manifest.json"
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                category, expected_status, reason = (
                    ("valid", "PASS_WITH_RISK", "Supported mathematical implementation "
                     "with an independent Torch reference")
                    if control == "valid" else {
                        "wrong_output": ("candidate_bug", "FAIL", "Actual kernel wrapper "
                                         "adds an erroneous 0.75 output bias"),
                        "wrong_gradient": ("candidate_bug", "FAIL", "Actual custom backward "
                                           "adds an erroneous nonzero gradient bias"),
                        "target_sm70": ("target_incompatible", "FAIL", "Declared SM 7.0 target "
                                        "is below supported Triton architecture floor"),
                        "unsupported": ("unsupported", "PASS_INCONCLUSIVE", {
                            "reductions": "Atomic reduction is outside guarded interpreter support",
                            "jit_helpers": "Declared device helper has no completed execution",
                            "multikernel_composition": "Declared additional helper has no "
                                                       "completed execution",
                            "heuristics_pinned_autotune": "Autotuned launch has no uniquely "
                                                         "pinned configuration",
                        }.get(family, "BF16 interpretation is explicitly outside the "
                                      "supported dtype contract")),
                        "missing_prerequisite": ("contract_invalid", "BLOCK_INCONCLUSIVE",
                                                 "Required Torch, Triton or NumPy dependency "
                                                 "pin is intentionally absent"),
                    }[control]
                )
                rows.append({
                    "id": case_id, "family": family, "kind": kind, "category": category,
                    "expected_status": expected_status, "manifest": str(manifest_path),
                    "manifest_sha256": digest(manifest_path),
                    "source_sha256": digest(root / "candidate.py"),
                    "contract_sha256": submission_hash(manifest["submission"]),
                    "variant": (specification["description"] + "__fixture"
                                + str(specification["fixture"]) + "__" + control),
                    "reason": reason,
                    "target_metadata_provenance": "declared_test_fixture_not_gpu_observation",
                    "dtype": specification["dtype"], "raw_shape": specification["raw_shape"],
                    "input_shapes": specification["input_shapes"],
                    "output_shape": specification["output_shape"],
                    "gradient_inputs": specification["gradient_inputs"],
                    "kernels": specification["kernels"], "fixture": specification["fixture"],
                })
    assert len(rows) == len({row["id"] for row in rows}) == 500
    assert Counter(row["kind"] for row in rows) == {"triton": 250, "pytorch": 250}
    assert Counter(row["category"] for row in rows) == {
        "valid": 400, "candidate_bug": 40, "target_incompatible": 20,
        "unsupported": 20, "contract_invalid": 20,
    }
    (output / "index.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "generator_version": 1, "case_count": len(rows), "dependencies": versions,
        "index_sha256": digest(output / "index.json"),
        "source_files": {name: digest(Path(__file__).with_name(name))
                         for name in ("generate_triton_corpus.py", "triton_corpus_templates.py")},
        "target_metadata_provenance": "declared_test_fixture_not_gpu_observation",
        "labels": "Declared mathematical and contract intent; not inferred from checker results",
        "verification_scope": "CPU interpreter only; native CUDA equivalence is not established",
        "family_counts": dict(Counter(row["family"] for row in rows)),
        "category_counts": dict(Counter(row["category"] for row in rows)),
    }
    (output / "corpus_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                               encoding="utf-8")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = generate(args.output)
    print(json.dumps({"index": str(args.output.resolve() / "index.json"),
                      "cases": len(rows),
                      "categories": dict(Counter(row["category"] for row in rows))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
