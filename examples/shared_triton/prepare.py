"""Generate a pinned standalone or mixed contract on the actual checker worker."""

import argparse
import hashlib
import json
from pathlib import Path

from model_preflight.manifest.preparation import triton_dependency_pins
from model_preflight.manifest.submission import current_worker_identity


def build_manifest(root, output, target, kind="triton"):
    root, output = Path(root).resolve(), Path(output).resolve()
    for name in ("output", "scratch"):
        (output / name).mkdir(parents=True, exist_ok=True)
    standalone = kind == "triton"
    submission = {
        "version": 1, "kind": kind,
        "entrypoint": "candidate:" + ("kernel_entrypoint" if standalone else "train"),
        "code_files": [{"path": str(root / "candidate.py"), "sha256": hashlib.sha256(
            (root / "candidate.py").read_bytes()).hexdigest()}],
        "worker": current_worker_identity(),
        "dependencies": triton_dependency_pins(),
        "resources": [],
        "paths": {"workdir": str(output), "output_dir": str(output / "output"),
                  "scratch_dir": str(output / "scratch")},
        "inputs": {"source": "procedural", "features": {
            "x": {"shape": ["batch", 17], "dtype": "float32"}},
            "target": None if standalone else {
                "shape": ["batch", 17], "dtype": "float32", "convention": "regression"}},
        "settings": {"seed": 42, "train_batch_size": 1, "cpu_batch_size": 1,
                     "precision": "fp32", "device": "cuda", "parameters": {}},
        "pipeline": ({"inputs": "candidate:inputs"} if standalone else {
            role: "candidate:" + role for role in
            ("dataset", "transform", "collate", "model", "optimizer", "forward", "loss")}),
        "operators": {"scale": {
            "backend": "triton", "implementation": "candidate:implementation",
            "cpu_reference": "candidate:reference",
            "inputs": [{"shape": [None], "dtype": "float32"}], "gradient_inputs": [0],
            "metadata": {"output_like": 0},
            "triton": {"kernels": ["candidate:scale_kernel"], "rtol": 1e-4, "atol": 1e-5}}},
        "target_environment": target,
        "requirements": {"features": [{"name": "jit", "backend": "triton",
                                       "operation": "forward"}]},
    }
    return {"schema_version": 1,
            "candidate": {"id": "shared_" + kind + "_demo", "root": str(root), "kind": kind,
                          "adapter": "candidate:unused_legacy_adapter"},
            "task": {"name": "procedural_triton_control"},
            "scenarios": {"train_batch_sizes": [1], "input_shapes": {"normal": [17]},
                          "precision": ["fp32"]},
            "target": {"profile": "unknown"}, "submission": submission,
            "execution": {"total_timeout_seconds": 300, "cpu_timeout_seconds": 300,
                          "maximum_cpu_memory_mb": 4096, "cache": False}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-environment", required=True, type=Path)
    parser.add_argument("--kind", choices=("triton", "pytorch"), default="triton")
    args = parser.parse_args()
    manifest = build_manifest(Path(__file__).parent, args.output.parent,
                              json.loads(args.target_environment.read_text()), args.kind)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
