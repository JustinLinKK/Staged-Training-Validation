"""Merged HWKD + Model Preflight good/bad code database and AST checks."""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageName


@lru_cache(maxsize=1)
def load_code_quality_database() -> dict[str, Any]:
    """Load the bundled merged code-quality ruleset JSON."""
    db_path = Path(__file__).resolve().parents[2] / "profiles" / "code_quality_rules_v1.json"
    database = json.loads(db_path.read_text(encoding="utf-8"))
    if not isinstance(database, dict):
        raise ValueError("The bundled code-quality database must be a JSON object")
    return database


def _gpu_keys(name: str) -> list[str]:
    cleaned = re.sub(r"^(?:(?:nvidia|tesla|geforce|amd)\s+)+", "", str(name or "").strip().lower())
    compact = re.sub(r"[\s_-]+", "", cleaned)
    stripped = re.sub(r"(?:16|24|32|40|48|80|180)gb$", "", compact)
    keys = [compact]
    if stripped and stripped != compact:
        keys.append(stripped)
    return [k for k in keys if k]


def _parse_cc(value: str | None) -> tuple[int, int] | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", value)
    if match is None:
        return None
    return int(match[1]), int(match[2])


def lookup_hardware_capabilities(
    gpu_name: str | None,
    compute_capability: str | None = None,
) -> dict[str, Any] | None:
    """Resolve GPU capabilities and HWKD patterns without querying CUDA."""
    db = load_code_quality_database()
    caps: dict[str, dict[str, Any]] = db.get("hardware_capabilities", {})
    if gpu_name:
        for key in _gpu_keys(gpu_name):
            if key in caps:
                return caps[key]
    cc = _parse_cc(compute_capability)
    if cc is not None:
        cc_str = f"{cc[0]}.{cc[1]}"
        for entry in caps.values():
            if cc_str in (entry.get("compute_capabilities") or []):
                return entry
    return None


def _parse_version_tuple(raw: str) -> tuple[int, ...] | None:
    nums = re.findall(r"\d+", str(raw or ""))
    if not nums:
        return None
    return tuple(int(x) for x in nums[:3])


def _installed_transformers_version() -> tuple[int, ...] | None:
    try:
        return _parse_version_tuple(importlib.metadata.version("transformers"))
    except importlib.metadata.PackageNotFoundError:
        return None


def _default_missing_packages() -> set[str]:
    missing: set[str] = set()
    for pkg in ("tiktoken", "sentencepiece"):
        if importlib.util.find_spec(pkg) is None:
            missing.add(pkg)
    return missing


def _attr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _attr_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _short_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _rules_by_id() -> dict[str, dict[str, Any]]:
    return {
        rule["rule_id"]: rule
        for rule in load_code_quality_database().get("code_rules", [])
        if isinstance(rule, dict) and "rule_id" in rule
    }


def _emit(
    rule_id: str,
    message: str,
    path: Path,
    node: ast.AST | None,
    *,
    shared_pipeline: bool = False,
    operation: str | None = None,
    extra_evidence: dict[str, Any] | None = None,
) -> Diagnostic:
    rule = _rules_by_id().get(rule_id, {})
    is_error = rule.get("severity", "info") == "error"
    evidence: dict[str, Any] = {
        "origin": "hwkd_code_quality_db",
        "rule_id": rule_id,
        "bad_pattern": rule.get("bad_pattern", ""),
        "good_pattern": rule.get("good_pattern", ""),
        "fix_hint": rule.get("fix_hint", ""),
    }
    if shared_pipeline and is_error:
        evidence["pipeline_scope"] = "shared_pipeline"
    if extra_evidence:
        evidence.update(extra_evidence)
    return Diagnostic(
        code=rule_id,
        severity=Severity.ERROR if is_error else Severity.INFO,
        stage=StageName.STATIC_SOURCE.value,
        classification=(
            Classification.CONFIRMED if is_error else Classification.INFORMATIONAL
        ),
        message=message,
        file=str(path),
        line=getattr(node, "lineno", None),
        operation=operation,
        evidence=evidence,
        reproduction="model-preflight check preflight.yaml --only static_source",
    )


def _extract_constants(tree: ast.Module) -> tuple[dict[str, Any], set[str], set[str]]:
    """Collect simple top-level constants, torch aliases, and BCELoss instance names."""
    consts: dict[str, Any] = {}
    torch_aliases: set[str] = {"torch"}
    bce_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or "torch")

    def _eval_simple(expr: ast.AST) -> tuple[bool, Any]:
        if isinstance(expr, ast.Constant):
            return True, expr.value
        if isinstance(expr, ast.Name) and expr.id in consts:
            return True, consts[expr.id]
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.value, ast.Name)
            and expr.value.id in torch_aliases
            and expr.attr in {"bfloat16", "float16", "float32"}
        ):
            return True, f"torch.{expr.attr}"
        return False, None

    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            ok, val = _eval_simple(stmt.value)
            if ok:
                consts[stmt.targets[0].id] = val
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            ok, val = _eval_simple(stmt.value)
            if ok:
                consts[stmt.target.id] = val

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            val = node.value
            if isinstance(val, ast.Call) and _short_name(val.func) == "BCELoss":
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        bce_names.add(target.id)
    return consts, torch_aliases, bce_names


def _contains_float_cast(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            sname = _short_name(child.func)
            if sname == "float":
                return True
            if sname == "to":
                for arg in child.args:
                    if _short_name(arg) == "float32" or (
                        isinstance(arg, ast.Attribute) and arg.attr == "float32"
                    ):
                        return True
                for kw in child.keywords:
                    if kw.arg == "dtype" and (
                        _short_name(kw.value) == "float32"
                        or (isinstance(kw.value, ast.Attribute) and kw.value.attr == "float32")
                    ):
                        return True
    return False


def _test_has_bf16_guard(test: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Call) and _short_name(child.func) == "is_bf16_supported"
        for child in ast.walk(test)
    )


def _has_deberta_reference(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "deberta" in node.value.lower()
        ):
            return True
    return False


class _CodeQualityVisitor(ast.NodeVisitor):
    def __init__(
        self,
        display_path: Path,
        *,
        consts: dict[str, Any],
        torch_aliases: set[str],
        bce_names: set[str],
        target_cc: tuple[int, int] | None,
        missing_packages: set[str],
        transformers_version: tuple[int, ...] | None,
        shared_pipeline: bool,
        file_has_autocast: bool,
        file_has_deberta: bool,
    ) -> None:
        self.path = display_path
        self.consts = consts
        self.torch_aliases = torch_aliases
        self.bce_names = bce_names
        self.target_cc = target_cc
        self.missing_packages = missing_packages
        self.transformers_version = transformers_version
        self.shared_pipeline = shared_pipeline
        self.file_has_autocast = file_has_autocast
        self.file_has_deberta = file_has_deberta

        self.diagnostics: list[Diagnostic] = []
        self._autocast_stack: list[tuple[bool, str | None]] = []  # (enabled, dtype)
        self._grad_stack: list[bool] = []  # True=grad enabled, False=no_grad/inference_mode
        self._try_except_depth = 0
        self._bf16_guard_depth = 0
        self._bf16_autocast_nodes: list[ast.Call] = []
        self._fp16_autocast_nodes: list[ast.Call] = []
        self._scaler_names: dict[str, bool] = {}
        self._scaler_used_names: set[str] = set()
        self._scaler_nodes: dict[str, ast.Call] = {}
        self._seen_keys: set[tuple[str, int | None]] = set()

    def _add(
        self,
        rule_id: str,
        message: str,
        node: ast.AST | None,
        *,
        operation: str | None = None,
        extra_evidence: dict[str, Any] | None = None,
    ) -> None:
        key = (rule_id, getattr(node, "lineno", None))
        if key in self._seen_keys:
            return
        self._seen_keys.add(key)
        self.diagnostics.append(
            _emit(
                rule_id,
                message,
                self.path,
                node,
                shared_pipeline=self.shared_pipeline,
                operation=operation,
                extra_evidence=extra_evidence,
            )
        )

    def _resolve_val(self, node: ast.AST | None) -> Any:
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in self.consts:
            return self.consts[node.id]
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.torch_aliases
            and node.attr in {"bfloat16", "float16", "float32"}
        ):
            return f"torch.{node.attr}"
        return None

    def _active_autocast(self) -> tuple[bool, str | None]:
        if not self._autocast_stack:
            return False, None
        return self._autocast_stack[-1]

    def _grad_enabled(self) -> bool:
        if not self._grad_stack:
            return True
        return self._grad_stack[-1]

    def _autocast_info(self, expr: ast.AST) -> tuple[bool, str | None] | None:
        if not isinstance(expr, ast.Call):
            return None
        sname = _short_name(expr.func)
        if sname != "autocast":
            return None
        enabled = True
        dtype: str | None = None
        for kw in expr.keywords:
            if kw.arg == "enabled":
                val = self._resolve_val(kw.value)
                if val is False:
                    enabled = False
            elif kw.arg == "dtype":
                val = self._resolve_val(kw.value)
                if isinstance(val, str):
                    dtype = val
        return enabled, dtype

    def _grad_mode_ctx(self, expr: ast.AST) -> bool | None:
        if not isinstance(expr, ast.Call):
            return None
        sname = _short_name(expr.func)
        if sname in {"no_grad", "inference_mode"}:
            return False
        if sname == "enable_grad":
            return True
        return None

    def visit_Try(self, node: ast.Try) -> None:
        has_handler = bool(node.handlers)
        if has_handler:
            self._try_except_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        if has_handler:
            self._try_except_depth -= 1
        for handler in node.handlers:
            self.visit(handler)
        for stmt in node.orelse:
            self.visit(stmt)
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        guarded = _test_has_bf16_guard(node.test)
        if guarded:
            self._bf16_guard_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        if guarded:
            self._bf16_guard_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        guarded = _test_has_bf16_guard(node.test)
        if guarded:
            self._bf16_guard_depth += 1
        self.visit(node.body)
        if guarded:
            self._bf16_guard_depth -= 1
        self.visit(node.orelse)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        pushed = False
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and _short_name(dec.func) in {"no_grad", "inference_mode"}:
                self._grad_stack.append(False)
                pushed = True
                break
        self.generic_visit(node)
        if pushed:
            self._grad_stack.pop()

    def visit_With(self, node: ast.With) -> None:
        self._visit_with(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_with(node)

    def _visit_with(self, node: ast.With | ast.AsyncWith) -> None:
        ac_pushed = 0
        gm_pushed = 0
        for item in node.items:
            ac = self._autocast_info(item.context_expr)
            if ac is not None:
                self._autocast_stack.append(ac)
                ac_pushed += 1
            gm = self._grad_mode_ctx(item.context_expr)
            if gm is not None:
                self._grad_stack.append(gm)
                gm_pushed += 1
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
        for stmt in node.body:
            self.visit(stmt)
        for _ in range(ac_pushed):
            self._autocast_stack.pop()
        for _ in range(gm_pushed):
            self._grad_stack.pop()

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if (
            node.module == "transformers"
            and self._try_except_depth == 0
            and any(alias.name == "AdamW" for alias in node.names)
            and self.transformers_version is not None
            and self.transformers_version >= (4, 50, 0)
        ):
            self._add(
                "HWK_API_ADAMW001",
                "transformers.AdamW was removed in transformers >= 4.50; use torch.optim.AdamW",
                node,
                operation="from transformers import AdamW",
                extra_evidence={
                    "transformers_version": ".".join(str(x) for x in self.transformers_version)
                },
            )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Call) and _short_name(node.value.func) == "GradScaler":
            enabled = True
            for kw in node.value.keywords:
                if kw.arg == "enabled" and self._resolve_val(kw.value) is False:
                    enabled = False
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self._scaler_names[target.id] = enabled
                    self._scaler_nodes[target.id] = node.value
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        full_name = _attr_name(node.func)
        sname = _short_name(node.func)

        # Track GradScaler usage
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self._scaler_names
            and node.func.attr in {"scale", "step", "update"}
        ):
            self._scaler_used_names.add(node.func.value.id)

        # Track autocast dtype occurrences and check target GPU compatibility
        ac = self._autocast_info(node)
        if ac is not None:
            enabled, dtype = ac
            if enabled:
                if dtype == "torch.bfloat16":
                    self._bf16_autocast_nodes.append(node)
                    if (
                        self.target_cc is not None
                        and self.target_cc < (8, 0)
                        and self._bf16_guard_depth == 0
                        and self._try_except_depth == 0
                    ):
                        target_cc = f"{self.target_cc[0]}.{self.target_cc[1]}"
                        self._add(
                            "HWK_GPU_PREC001",
                            "torch.bfloat16 autocast requires compute capability >= 8.0 "
                            f"(target is {target_cc})",
                            node,
                            operation=full_name,
                            extra_evidence={"precision": "bf16", "target_cc": target_cc},
                        )
                elif dtype == "torch.float16":
                    self._fp16_autocast_nodes.append(node)
                    if self.file_has_deberta:
                        self._add(
                            "HWK_DEBERTA_FP16001",
                            "DeBERTa paired with FP16 autocast risks attention overflow/NaN; "
                            "prefer BF16 (SM >= 8.0) or FP32",
                            node,
                            operation=full_name,
                        )

        # FP8 / NVFP4 target compatibility checks
        if (
            sname in {"fp8_autocast", "DelayedScaling"}
            and self._try_except_depth == 0
            and self.target_cc is not None
            and self.target_cc < (8, 9)
        ):
            target_cc = f"{self.target_cc[0]}.{self.target_cc[1]}"
            self._add(
                "HWK_GPU_PREC001",
                f"FP8 requires compute capability >= 8.9 (target is {target_cc})",
                node,
                operation=full_name,
                extra_evidence={"precision": "fp8", "target_cc": target_cc},
            )
        if (
            self.target_cc is not None
            and self.target_cc < (10, 0)
            and self._try_except_depth == 0
            and ("nvfp4" in full_name.lower() or sname.lower() == "nvfp4")
        ):
            target_cc = f"{self.target_cc[0]}.{self.target_cc[1]}"
            self._add(
                "HWK_GPU_PREC001",
                f"NVFP4 requires compute capability >= 10.0 (target is {target_cc})",
                node,
                operation=full_name,
                extra_evidence={"precision": "nvfp4", "target_cc": target_cc},
            )

        # HWK_AMP_BCE001: BCELoss / binary_cross_entropy inside active autocast
        ac_enabled, _ac_dtype = self._active_autocast()
        if ac_enabled:
            is_bce = (
                sname == "binary_cross_entropy"
                or (isinstance(node.func, ast.Name) and node.func.id in self.bce_names)
                or (isinstance(node.func, ast.Call) and _short_name(node.func.func) == "BCELoss")
            )
            if is_bce:
                self._add(
                    "HWK_AMP_BCE001",
                    "BCELoss / binary_cross_entropy is unsafe inside active autocast; "
                    "use BCEWithLogitsLoss or autocast(enabled=False)",
                    node,
                    operation=full_name or sname,
                )

        # HWK_GRAD_NOG001: .backward() inside no_grad() / inference_mode()
        if sname == "backward" and not self._grad_enabled():
            self._add(
                "HWK_GRAD_NOG001",
                ".backward() called inside torch.no_grad()/inference_mode() without enable_grad()",
                node,
                operation=full_name or "backward",
            )

        # HWK_TOK_FAST001: DeBERTa-v3 AutoTokenizer without use_fast=False when tiktoken missing
        if (
            full_name.endswith("AutoTokenizer.from_pretrained")
            and "tiktoken" in self.missing_packages
            and self._try_except_depth == 0
            and node.args
        ):
            model_val = self._resolve_val(node.args[0])
            if isinstance(model_val, str) and "deberta-v3" in model_val.lower():
                use_fast_val = None
                for kw in node.keywords:
                    if kw.arg == "use_fast":
                        use_fast_val = self._resolve_val(kw.value)
                if use_fast_val is not False:
                    self._add(
                        "HWK_TOK_FAST001",
                        f"AutoTokenizer.from_pretrained({model_val!r}) requires tiktoken "
                        "unless use_fast=False is passed",
                        node,
                        operation="AutoTokenizer.from_pretrained",
                        extra_evidence={"model_name": model_val},
                    )

        # HWK_MODEL_HALF001: Manual whole-model .half() without autocast
        if (
            sname == "half"
            and isinstance(node.func, ast.Attribute)
            and not self.file_has_autocast
            and isinstance(node.func.value, ast.Name)
            and any(
                tok in node.func.value.id.lower() for tok in ("model", "net", "backbone", "encoder")
            )
        ):
            self._add(
                "HWK_MODEL_HALF001",
                f"Whole-model {full_name}() cast without autocast risks numerical instability; "
                "keep FP32 weights with autocast",
                node,
                operation=full_name,
            )

        # HWK_BF16_NUMPY001: .numpy() inside bfloat16 autocast without .float()
        if (
            sname == "numpy"
            and ac_enabled
            and _ac_dtype == "torch.bfloat16"
            and isinstance(node.func, ast.Attribute)
            and not _contains_float_cast(node.func.value)
        ):
            self._add(
                "HWK_BF16_NUMPY001",
                ".numpy() called inside bfloat16 autocast without casting to float32 first",
                node,
                operation=full_name,
            )

        self.generic_visit(node)

    def finalize(self) -> None:
        active_scalers = [
            name for name in self._scaler_used_names if self._scaler_names.get(name) is True
        ]
        if active_scalers and self._bf16_autocast_nodes and not self._fp16_autocast_nodes:
            node = self._scaler_nodes.get(active_scalers[0]) or self._bf16_autocast_nodes[0]
            self._add(
                "HWK_BF16_SCALER001",
                "Active GradScaler combined with BF16-only autocast is unnecessary; "
                "omit GradScaler for BF16",
                node,
                operation="GradScaler",
                extra_evidence={"scalers": sorted(active_scalers)},
            )


def check_source_against_code_quality_db(
    tree: ast.Module,
    display_path: Path,
    *,
    target_gpu_name: str | None = None,
    target_compute_capability: str | None = None,
    missing_packages: set[str] | None = None,
    transformers_version: tuple[int, ...] | None = None,
    shared_pipeline: bool = False,
) -> list[Diagnostic]:
    """Run merged HWKD + Model Preflight AST rules on a parsed module without importing it."""
    target_cc = _parse_cc(target_compute_capability)
    if target_cc is None and target_gpu_name:
        cap = lookup_hardware_capabilities(target_gpu_name)
        if cap and cap.get("compute_capabilities"):
            target_cc = _parse_cc(cap["compute_capabilities"][0])

    resolved_missing = (
        set(missing_packages) if missing_packages is not None else _default_missing_packages()
    )
    resolved_tf_ver = (
        transformers_version
        if transformers_version is not None
        else _installed_transformers_version()
    )
    consts, torch_aliases, bce_names = _extract_constants(tree)
    file_has_autocast = any(
        isinstance(n, ast.Call) and _short_name(n.func) == "autocast"
        for n in ast.walk(tree)
    )
    file_has_deberta = _has_deberta_reference(tree)

    visitor = _CodeQualityVisitor(
        display_path,
        consts=consts,
        torch_aliases=torch_aliases,
        bce_names=bce_names,
        target_cc=target_cc,
        missing_packages=resolved_missing,
        transformers_version=resolved_tf_ver,
        shared_pipeline=shared_pipeline,
        file_has_autocast=file_has_autocast,
        file_has_deberta=file_has_deberta,
    )
    visitor.visit(tree)
    visitor.finalize()
    return visitor.diagnostics
