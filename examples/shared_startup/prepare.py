"""Write a worker-bound demonstration manifest without importing candidate code."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from model_preflight.manifest.submission import current_worker_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    for name in ("output", "scratch"):
        (output.parent / name).mkdir(exist_ok=True)
    digest = hashlib.sha256((root / "candidate.py").read_bytes()).hexdigest()
    submission = {
        "version": 1, "kind": "cpu", "entrypoint": "candidate:train",
        "code_files": [{"path": str(root / "candidate.py"), "sha256": digest}],
        "worker": current_worker_identity(),
        "dependencies": [{"name": "numpy", "version": importlib.metadata.version("numpy"),
                          "import_name": "numpy"}],
        "resources": [{"name": "rows", "kind": "dataset", "path": str(root / "rows.csv"),
                       "required": True, "startup_read": True}],
        "paths": {"workdir": str(output.parent), "output_dir": str(output.parent / "output"),
                  "scratch_dir": str(output.parent / "scratch")},
        "inputs": {"source": "files", "features": {
            "x": {"shape": ["batch", 1], "dtype": "float64"}},
            "target": {"shape": ["batch"], "dtype": "float64", "convention": "regression"}},
        "settings": {"seed": 42, "train_batch_size": 4, "cpu_batch_size": 2,
                     "precision": "fp32", "device": "cpu", "parameters": {}},
        "pipeline": {name: "candidate:" + name for name in
                     ("dataset", "transform", "collate", "model", "fit", "predict")},
    }
    manifest = {"schema_version": 1,
                "candidate": {"id": "shared_cpu_demo", "root": str(root), "kind": "cpu",
                              "adapter": "candidate:unused_legacy_adapter"},
                "task": {"name": "synthetic_demonstration"},
                "scenarios": {"train_batch_sizes": [2], "input_shapes": {"normal": [1]},
                              "precision": ["fp32"]},
                "target": {"profile": "cpu"}, "submission": submission,
                "execution": {"total_timeout_seconds": 300, "cpu_timeout_seconds": 300,
                              "cache": False}}
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
