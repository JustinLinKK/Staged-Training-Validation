"""Unit tests for the merged HWKD + Model Preflight code-quality database."""

from __future__ import annotations

import ast
import hashlib
import resource
from pathlib import Path

from model_preflight.checks.hardware.target_checker import run_target_compatibility_checks
from model_preflight.checks.source.code_quality_db import (
    check_source_against_code_quality_db,
    load_code_quality_database,
    lookup_hardware_capabilities,
)
from model_preflight.core.enums import Classification, Severity
from model_preflight.execution import resource_limits


def _check(code: str, **kwargs):
    tree = ast.parse(code)
    return check_source_against_code_quality_db(tree, Path("candidate.py"), **kwargs)


def test_merged_database_schema_and_hwkd_provenance():
    db = load_code_quality_database()
    assert db["schema_version"] == 1
    assert db["sources"]["hwkd_hardware_nodes"] == 76
    assert db["sources"]["hwkd_feature_nodes"] == 40
    assert len(db["hardware_capabilities"]) >= 76
    assert len(db["feature_rules"]) == 40
    rule_ids = {r["rule_id"] for r in db["code_rules"]}
    assert {
        "SRC_TORCH_API001",
        "SRC_DATALOADER_CUDA001",
        "DEV001",
        "DEV002",
        "BAT001",
        "HWK_AMP_BCE001",
        "HWK_GRAD_NOG001",
        "HWK_API_ADAMW001",
        "HWK_GPU_PREC001",
        "HWK_TOK_FAST001",
        "HWK_BF16_SCALER001",
        "HWK_DEBERTA_FP16001",
        "HWK_MODEL_HALF001",
        "HWK_BF16_NUMPY001",
    }.issubset(rule_ids)

    hwkd_graph = Path(__file__).resolve().parents[3] / "HWKD" / "hwkg" / "graph.json"
    if hwkd_graph.is_file():
        actual_sha = hashlib.sha256(hwkd_graph.read_bytes()).hexdigest()
        assert db["sources"]["hwkd_graph_sha256"] == actual_sha


def test_hwk_amp_bce_confirmed_and_good_patterns():
    bad = """
import torch
import torch.nn as nn
import torch.nn.functional as F
crit = nn.BCELoss()
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    loss1 = crit(logits, targets)
    loss2 = F.binary_cross_entropy(logits, targets)
"""
    diags = _check(bad, shared_pipeline=True, target_compute_capability="8.0")
    bce_diags = [d for d in diags if d.code == "HWK_AMP_BCE001"]
    assert len(bce_diags) == 2
    assert all(d.severity is Severity.ERROR for d in bce_diags)
    assert all(d.classification is Classification.CONFIRMED for d in bce_diags)
    assert all(d.evidence.get("pipeline_scope") == "shared_pipeline" for d in bce_diags)
    assert all(d.evidence.get("fix_hint") for d in bce_diags)

    good = """
import torch
import torch.nn as nn
import torch.nn.functional as F
crit = nn.BCEWithLogitsLoss()
bce = nn.BCELoss()
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    loss1 = crit(logits, targets)
    loss2 = F.binary_cross_entropy_with_logits(logits, targets)
    with torch.amp.autocast('cuda', enabled=False):
        loss3 = bce(probs.float(), targets.float())
"""
    good_diags = _check(good, target_compute_capability="8.0")
    assert not [d for d in good_diags if d.code == "HWK_AMP_BCE001"]


def test_hwk_grad_nograd_and_enable_grad():
    bad = """
import torch
with torch.no_grad():
    loss.backward()
@torch.inference_mode()
def step(loss):
    loss.backward()
"""
    diags = [d for d in _check(bad) if d.code == "HWK_GRAD_NOG001"]
    assert len(diags) == 2
    assert all(d.classification is Classification.CONFIRMED for d in diags)

    good = """
import torch
with torch.no_grad():
    with torch.enable_grad():
        loss.backward()
loss.backward()
"""
    assert not [d for d in _check(good) if d.code == "HWK_GRAD_NOG001"]


def test_hwk_api_adamw_version_and_try_except_guard():
    bad = "from transformers import AdamW\n"
    diags = _check(bad, transformers_version=(4, 57, 1))
    assert any(
        d.code == "HWK_API_ADAMW001" and d.classification is Classification.CONFIRMED
        for d in diags
    )

    assert not [
        d for d in _check(bad, transformers_version=(4, 49, 0))
        if d.code == "HWK_API_ADAMW001"
    ]

    guarded = """
try:
    from transformers import AdamW
except ImportError:
    from torch.optim import AdamW
"""
    assert not [
        d for d in _check(guarded, transformers_version=(4, 57, 1))
        if d.code == "HWK_API_ADAMW001"
    ]


def test_hwk_gpu_precision_compatibility():
    bf16_code = """
import torch
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    pass
"""
    diags_v100 = _check(bf16_code, target_compute_capability="7.0")
    assert any(
        d.code == "HWK_GPU_PREC001" and d.classification is Classification.CONFIRMED
        for d in diags_v100
    )
    assert not [
        d for d in _check(bf16_code, target_compute_capability="8.0")
        if d.code == "HWK_GPU_PREC001"
    ]

    bf16_guarded = """
import torch
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
if torch.cuda.is_bf16_supported():
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        pass
"""
    assert not [
        d for d in _check(bf16_guarded, target_compute_capability="7.0")
        if d.code == "HWK_GPU_PREC001"
    ]

    fp8_code = """
import transformer_engine.pytorch as te
with te.fp8_autocast():
    pass
"""
    assert any(
        d.code == "HWK_GPU_PREC001"
        for d in _check(fp8_code, target_compute_capability="8.0")
    )
    assert not [
        d for d in _check(fp8_code, target_compute_capability="8.9")
        if d.code == "HWK_GPU_PREC001"
    ]


def test_hwk_deberta_v3_tokenizer_missing_tiktoken():
    bad = """
from transformers import AutoTokenizer
MODEL_NAME = "microsoft/deberta-v3-base"
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
"""
    diags = _check(bad, missing_packages={"tiktoken"})
    tok_diags = [d for d in diags if d.code == "HWK_TOK_FAST001"]
    assert len(tok_diags) == 1
    assert tok_diags[0].classification is Classification.CONFIRMED
    assert not [d for d in _check(bad, missing_packages=set()) if d.code == "HWK_TOK_FAST001"]

    good_slow = """
from transformers import AutoTokenizer
MODEL_NAME = "microsoft/deberta-v3-base"
tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
"""
    assert not [
        d for d in _check(good_slow, missing_packages={"tiktoken"})
        if d.code == "HWK_TOK_FAST001"
    ]

    good_try = """
from transformers import AutoTokenizer
try:
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")
except ValueError:
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small", use_fast=False)
"""
    assert not [
        d for d in _check(good_try, missing_packages={"tiktoken"})
        if d.code == "HWK_TOK_FAST001"
    ]


def test_hwk_informational_advisories_never_error():
    code = """
import torch
MODEL_NAME = "microsoft/deberta-v3-base"
scaler = torch.amp.GradScaler()
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    arr = preds.detach().cpu().numpy()
    scaler.scale(loss).backward()
"""
    diags = _check(code, target_compute_capability="8.0", missing_packages=set())
    by_code = {d.code: d for d in diags}
    assert by_code["HWK_BF16_SCALER001"].severity is Severity.INFO
    assert by_code["HWK_BF16_SCALER001"].classification is Classification.INFORMATIONAL
    assert by_code["HWK_BF16_NUMPY001"].severity is Severity.INFO

    fp16_deb = """
import torch
MODEL_NAME = "microsoft/deberta-v3-base"
with torch.amp.autocast('cuda', dtype=torch.float16):
    pass
"""
    diags2 = _check(fp16_deb, target_compute_capability="8.0", missing_packages=set())
    assert any(d.code == "HWK_DEBERTA_FP16001" and d.severity is Severity.INFO for d in diags2)

    half_code = "model = model.half()\n"
    diags3 = _check(half_code, target_compute_capability="8.0")
    assert any(d.code == "HWK_MODEL_HALF001" and d.severity is Severity.INFO for d in diags3)


def test_target_checker_falls_back_to_merged_hwkd_gpu_db():
    cap = lookup_hardware_capabilities("GeForce RTX 4060")
    assert cap is not None
    assert "8.9" in cap["compute_capabilities"]

    target = {
        "device": "cuda",
        "platform": {"os": "linux"},
        "gpu": {"name": "GeForce RTX 4060"},
        "software": {"cuda_runtime": "12.4", "driver": "550.54.14", "torch_cuda_build": "12.4"},
    }
    res = run_target_compatibility_checks(target, {"gpu": {}, "features": [], "software": []})
    assert res.status.value == "PASS"
    assert "merged HWKD" in res.evidence.get("gpu_model_resolution", "")


def test_apply_resource_limits_respects_apply_nproc_limit_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(
        resource_limits.resource, "setrlimit", lambda kind, vals: calls.append((kind, vals))
    )
    monkeypatch.setattr(resource_limits.os, "getuid", lambda: 1002)

    resource_limits.apply_resource_limits(
        timeout_seconds=10,
        memory_mb=1024,
        maximum_processes=64,
        maximum_output_bytes=1024 * 1024,
        apply_nproc_limit=False,
    )
    assert all(kind != resource.RLIMIT_NPROC for kind, _ in calls)

    calls.clear()
    resource_limits.apply_resource_limits(
        timeout_seconds=10,
        memory_mb=1024,
        maximum_processes=64,
        maximum_output_bytes=1024 * 1024,
        apply_nproc_limit=True,
    )
    assert any(kind == resource.RLIMIT_NPROC for kind, _ in calls)


def test_subprocess_runner_passes_apply_nproc_limit_false_for_process_sandbox(
    tmp_path: Path, monkeypatch,
):
    import json

    from model_preflight.execution import subprocess_runner as sr
    from model_preflight.execution.worker_protocol import WorkerRequest
    from model_preflight.manifest.models import ExecutionConfig

    monkeypatch.setenv("MODEL_PREFLIGHT_ISOLATION", "process")
    captured = {}

    class _FakeProc:
        pid = 99999
        returncode = 0

        def communicate(self, input=None, timeout=None):
            captured["payload"] = json.loads(input)
            return json.dumps({
                "protocol_version": 1,
                "status": "PASS",
                "diagnostics": [],
                "evidence": {},
            }), ""

        def poll(self):
            return 0

    monkeypatch.setattr(sr.subprocess, "Popen", lambda *a, **k: _FakeProc())
    out_dir = tmp_path / "out"
    scr_dir = tmp_path / "scr"
    out_dir.mkdir()
    scr_dir.mkdir()
    runner = sr.SubprocessRunner(
        ExecutionConfig(
            reduced_workload=True,
            total_timeout_seconds=30.0,
            cpu_timeout_seconds=30.0,
            maximum_cpu_memory_mb=12288,
            maximum_processes=512,
            maximum_output_bytes=1_000_000,
        )
    )
    req = WorkerRequest(
        stage="startup",
        manifest={
            "resolved_submission": {
                "paths": {
                    "workdir": str(tmp_path),
                    "output_dir": str(out_dir),
                    "scratch_dir": str(scr_dir),
                },
                "code_files": [],
                "resources": [],
                "worker": {"python_executable": "python3"},
            }
        },
        scenario={"batch_size": 2},
    )
    runner._run_once(req, timeout_seconds=30.0)
    assert captured["payload"]["_startup_limits"]["apply_nproc_limit"] is False


def test_dataset_item_supports_dataframe_iloc_and_offline_hf_marker():
    from model_preflight.execution.startup_pipeline import _dataset_item, _is_offline_hub_cache_miss

    class _FakeIloc:
        def __init__(self, rows):
            self._rows = rows

        def __getitem__(self, idx):
            return self._rows[idx]

    class _FakeDF:
        def __init__(self, rows):
            self.iloc = _FakeIloc(rows)

        def __getitem__(self, key):
            raise KeyError(key)

    df = _FakeDF([{"text": "a"}, {"text": "b"}])
    assert _dataset_item(df, 0) == {"text": "a"}
    assert _dataset_item([10, 20], 1) == 20
    assert _is_offline_hub_cache_miss(
        OSError(
            "roberta-base does not appear to have a file named pytorch_model.bin "
            "or model.safetensors."
        )
    ) is True
