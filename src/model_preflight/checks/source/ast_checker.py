"""Conservative AST checks that never import candidate code."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity, StageName, StageStatus
from model_preflight.core.results import StageResult
from model_preflight.manifest.models import Manifest

_GPU_ONLY_IMPORTS = {
    "bitsandbytes",
    "flash_attn",
    "transformer_engine",
    "triton",
}
_DISTRIBUTED_IMPORTS = {"torch.distributed", "torch.distributed.fsdp"}
_TENSOR_FACTORIES = {"empty", "full", "ones", "rand", "randn", "zeros"}


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _diagnostic(
    code: str,
    message: str,
    path: Path,
    node: ast.AST | None,
    *,
    severity: Severity = Severity.WARNING,
    classification: Classification = Classification.RISK,
    operation: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=severity,
        stage=StageName.STATIC_SOURCE.value,
        classification=classification,
        message=message,
        file=str(path),
        line=getattr(node, "lineno", None),
        operation=operation,
        evidence=evidence or {},
        reproduction="model-preflight check preflight.yaml --only static_source",
    )


class _Visitor(ast.NodeVisitor):
    def __init__(
        self,
        display_path: Path,
        actual_path: Path,
        candidate_root: Path,
        batch_sizes: set[int],
    ) -> None:
        self.path = display_path
        self.actual_path = actual_path
        self.candidate_root = candidate_root
        self.batch_sizes = batch_sizes
        self.diagnostics: list[Diagnostic] = []

    def visit_Import(self, node: ast.Import) -> None:
        self._check_imports(node, [alias.name for alias in node.names])
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._check_relative_import(node)
        if node.module:
            self._check_imports(node, [node.module])
        self.generic_visit(node)

    def _check_relative_import(self, node: ast.ImportFrom) -> None:
        if not (self.actual_path.parent / "__init__.py").is_file():
            exists = False
        else:
            base = self.actual_path.parent
            for _ in range(node.level - 1):
                base = base.parent
            if node.module:
                target = base.joinpath(*node.module.split("."))
                exists = target.with_suffix(".py").is_file() or (
                    target / "__init__.py"
                ).is_file()
            else:
                exists = all(
                    (base / alias.name).with_suffix(".py").is_file()
                    or (base / alias.name / "__init__.py").is_file()
                    for alias in node.names
                )
            try:
                base.resolve().relative_to(self.candidate_root)
            except ValueError:
                exists = False
        if not exists:
            self.diagnostics.append(
                _diagnostic(
                    "SRC002",
                    "relative import cannot be resolved within candidate.root",
                    self.path,
                    node,
                    severity=Severity.ERROR,
                    classification=Classification.CONFIRMED,
                    operation="relative_import",
                )
            )

    def _check_imports(self, node: ast.AST, names: list[str]) -> None:
        for imported in names:
            root = imported.split(".")[0]
            if root in _GPU_ONLY_IMPORTS or imported in _DISTRIBUTED_IMPORTS:
                self.diagnostics.append(
                    _diagnostic(
                        "GPU003",
                        (
                            f"{imported} may require CUDA and must be verified by "
                            "the target-GPU canary"
                        ),
                        self.path,
                        node,
                        classification=Classification.INCONCLUSIVE,
                        operation="import",
                        evidence={"import": imported},
                    )
                )

    def visit_Call(self, node: ast.Call) -> None:
        called = _name(node.func)
        if called == "torch.backends.cuda.is_available":
            self.diagnostics.append(
                _diagnostic(
                    "SRC_TORCH_API001",
                    (
                        "torch.backends.cuda has no is_available() API; use "
                        "torch.cuda.is_available() instead"
                    ),
                    self.path,
                    node,
                    severity=Severity.ERROR,
                    classification=Classification.CONFIRMED,
                    operation=called,
                )
            )
        if called.endswith(".cuda"):
            self.diagnostics.append(
                _diagnostic(
                    "DEV002",
                    "direct .cuda() call prevents device-independent CPU validation",
                    self.path,
                    node,
                    operation=called,
                )
            )
        if called == "torch.cuda.is_available":
            self.diagnostics.append(
                _diagnostic(
                    "GPU003",
                    "model behavior depends on torch.cuda.is_available(); verify the CUDA branch",
                    self.path,
                    node,
                    classification=Classification.RISK,
                    operation=called,
                )
            )
        if called.startswith(
            ("torch.cuda.Stream", "torch.cuda.stream", "torch.cuda.current_stream")
        ):
            self.diagnostics.append(
                _diagnostic(
                    "GPU003",
                    "CUDA stream behavior cannot be checked on CPU",
                    self.path,
                    node,
                    classification=Classification.INCONCLUSIVE,
                    operation=called,
                )
            )
        if called in {"torch.utils.cpp_extension.load", "torch.utils.cpp_extension.load_inline"}:
            self.diagnostics.append(
                _diagnostic(
                    "GPU003",
                    "custom extension compilation requires a separate build worker and GPU canary",
                    self.path,
                    node,
                    classification=Classification.INCONCLUSIVE,
                    operation=called,
                )
            )
        for keyword in node.keywords:
            if (
                keyword.arg == "device"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
                and keyword.value.value.startswith("cuda")
            ):
                self.diagnostics.append(
                    _diagnostic(
                        "DEV001",
                        "hard-coded CUDA device prevents the configured CPU path",
                        self.path,
                        keyword.value,
                        operation=called,
                        evidence={"device": keyword.value.value},
                    )
                )
        if called.endswith((".view", ".reshape")) and node.args:
            first = node.args[0]
            if (
                isinstance(first, ast.Constant)
                and isinstance(first.value, int)
                and first.value in self.batch_sizes
            ):
                self.diagnostics.append(
                    _diagnostic(
                        "BAT001",
                        "reshape/view appears to hard-code a configured batch size",
                        self.path,
                        first,
                        operation=called,
                        evidence={"literal_batch_size": first.value},
                    )
                )
        if called.startswith("torch.") and called.rsplit(".", 1)[-1] in _TENSOR_FACTORIES:
            self._check_factory_batch(node, called)
        self.generic_visit(node)

    def _check_factory_batch(self, node: ast.Call, called: str) -> None:
        if not node.args:
            return
        shape = node.args[0]
        first = (
            shape.elts[0]
            if isinstance(shape, (ast.Tuple, ast.List)) and shape.elts
            else shape
        )
        if (
            isinstance(first, ast.Constant)
            and isinstance(first.value, int)
            and first.value in self.batch_sizes
        ):
            self.diagnostics.append(
                _diagnostic(
                    "BAT001",
                    "tensor factory appears to hard-code a configured batch size",
                    self.path,
                    first,
                    operation=called,
                    evidence={"literal_batch_size": first.value},
                )
            )


def _entry_module_path(manifest: Manifest) -> Path:
    module_name = manifest.candidate.adapter.split(":", 1)[0]
    return manifest.candidate.root.joinpath(*module_name.split(".")).with_suffix(".py")


def _int_constants(tree: ast.AST) -> dict[str, int]:
    constants: dict[str, int] = {}
    for node in ast.walk(tree):
        value = None
        target = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
        ):
            target, value = node.targets[0].id, node.value.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
        ):
            target, value = node.target.id, node.value.value
        if target is not None and value is not None:
            constants[target] = value
    return constants


def _moves_tensor_to_dynamic_device(node: ast.AST) -> bool:
    for call in ast.walk(node):
        if not isinstance(call, ast.Call) or _name(call.func).split(".")[-1] != "to":
            continue
        values = list(call.args) + [keyword.value for keyword in call.keywords]
        if any(
            isinstance(value, ast.Name) and value.id in {"device", "gpu_device"}
            for value in values
        ):
            return True
        if any(
            isinstance(value, ast.Constant)
            and isinstance(value.value, str)
            and value.value.startswith("cuda")
            for value in values
        ):
            return True
    return False


def _collate_targets(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Lambda):
        return {
            child.id
            for child in ast.walk(node.body)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
    return set()


def _dataloader_cuda_worker_diagnostics(
    tree: ast.AST, path: Path
) -> list[Diagnostic]:
    constants = _int_constants(tree)
    cuda_collate_functions = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and _moves_tensor_to_dynamic_device(node)
    }
    diagnostics: list[Diagnostic] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _name(node.func).split(".")[-1] != "DataLoader":
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        workers = keywords.get("num_workers")
        if isinstance(workers, ast.Name):
            worker_count = constants.get(workers.id)
        elif isinstance(workers, ast.Constant) and isinstance(workers.value, int):
            worker_count = workers.value
        else:
            worker_count = None
        collate = keywords.get("collate_fn")
        if (
            worker_count is not None
            and worker_count > 0
            and collate is not None
            and _collate_targets(collate) & cuda_collate_functions
        ):
            diagnostics.append(
                _diagnostic(
                    "SRC_DATALOADER_CUDA001",
                    "DataLoader workers invoke a collate function that moves tensors to CUDA; "
                    "keep collation on CPU and move the batch in the parent training loop",
                    path,
                    node,
                    severity=Severity.ERROR,
                    classification=Classification.CONFIRMED,
                    operation="DataLoader",
                    evidence={"num_workers": worker_count},
                )
            )
    return diagnostics


def _cuda_autocast_bce_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Reject a provable BCE call reached through a local loss under CUDA autocast."""
    functional_names = {"torch.nn.functional"}
    direct_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            functional_names.update(
                alias.asname for alias in node.names
                if alias.name == "torch.nn.functional" and alias.asname
            )
        elif isinstance(node, ast.ImportFrom):
            if node.module == "torch.nn":
                functional_names.update(
                    alias.asname or alias.name for alias in node.names
                    if alias.name == "functional"
                )
            elif node.module == "torch.nn.functional":
                direct_names.update(
                    alias.asname or alias.name for alias in node.names
                    if alias.name == "binary_cross_entropy"
                )

    def unsafe(call: ast.Call) -> bool:
        called = _name(call.func)
        return called in direct_names or any(
            called == f"{prefix}.binary_cross_entropy" for prefix in functional_names
        )

    def direct_calls(statements: list[ast.stmt]) -> list[ast.Call]:
        conditional = (
            ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try,
            ast.With, ast.AsyncWith, ast.Match,
        )
        return [
            call for statement in statements if not isinstance(statement, conditional)
            for call in ast.walk(statement) if isinstance(call, ast.Call)
        ]

    unsafe_losses = {
        cls.name
        for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
        for method in cls.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        and method.name == "forward"
        and any(unsafe(item) for item in direct_calls(method.body))
    }
    unsafe_functions = {
        function.name for function in getattr(tree, "body", [])
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(unsafe(item) for item in direct_calls(function.body))
    }
    if not unsafe_losses and not unsafe_functions and not any(
        unsafe(item) for item in ast.walk(tree) if isinstance(item, ast.Call)
    ):
        return []

    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }

    diagnostics: list[Diagnostic] = []
    for block in ast.walk(tree):
        if not isinstance(block, (ast.With, ast.AsyncWith)):
            continue
        preceding: list[list[ast.stmt]] = []
        child: ast.AST = block
        while child in parents:
            parent = parents[child]
            for field in ("body", "orelse", "finalbody"):
                statements = getattr(parent, field, None)
                if isinstance(statements, list) and child in statements:
                    preceding.append(statements[:statements.index(child)])
                    break
            if isinstance(parent, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)):
                break
            child = parent
        assignments: dict[str, ast.AST] = {}
        for statements in reversed(preceding):
            for statement in statements:
                if isinstance(statement, ast.Assign):
                    for target in statement.targets:
                        if isinstance(target, ast.Name):
                            assignments[target.id] = statement.value

        def enabled(value: ast.AST, known: dict[str, ast.AST]) -> bool:
            if isinstance(value, ast.Constant):
                return value.value is True
            if isinstance(value, ast.Name):
                assigned = known.get(value.id)
                return (
                    isinstance(assigned, ast.Call)
                    and _name(assigned.func) == "torch.cuda.is_available"
                )
            return False

        def cuda_device_enabled(value: ast.AST, known: dict[str, ast.AST]) -> bool:
            if not isinstance(value, ast.Name):
                return False
            comparison = known.get(value.id)
            if not (
                isinstance(comparison, ast.Compare)
                and isinstance(comparison.left, ast.Attribute)
                and comparison.left.attr == "type"
                and isinstance(comparison.left.value, ast.Name)
                and len(comparison.ops) == len(comparison.comparators) == 1
                and isinstance(comparison.ops[0], ast.Eq)
                and isinstance(comparison.comparators[0], ast.Constant)
                and comparison.comparators[0].value == "cuda"
            ):
                return False
            device = known.get(comparison.left.value.id)
            if not (
                isinstance(device, ast.Call)
                and _name(device.func) == "torch.device"
                and len(device.args) == 1 and not device.keywords
                and isinstance(device.args[0], ast.IfExp)
            ):
                return False
            selected = device.args[0]
            return (
                isinstance(selected.test, ast.Call)
                and _name(selected.test.func) == "torch.cuda.is_available"
                and not selected.test.args and not selected.test.keywords
                and isinstance(selected.body, ast.Constant)
                and selected.body.value == "cuda"
                and isinstance(selected.orelse, ast.Constant)
                and selected.orelse.value == "cpu"
            )

        def autocast_call(value: ast.AST, known: dict[str, ast.AST]) -> bool:
            return (
                isinstance(value, ast.Call)
                and _name(value.func) == "torch.cuda.amp.autocast"
                and (
                    not any(keyword.arg == "enabled" for keyword in value.keywords)
                    or any(
                        keyword.arg == "enabled" and enabled(keyword.value, known)
                        for keyword in value.keywords
                    )
                )
            )

        helpers = {
            statement.name: statement
            for statements in reversed(preceding) for statement in statements
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        unsafe_visible_functions = (unsafe_functions - helpers.keys()) | {
            name for name, function in helpers.items()
            if any(unsafe(call) for call in direct_calls(function.body))
        }

        def helper_autocast(
            value: ast.AST,
            known: dict[str, ast.AST],
            local_helpers: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        ) -> bool:
            if not (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and not value.args and not value.keywords
            ):
                return False
            helper = local_helpers.get(value.func.id)
            if helper is None or helper.args.args or helper.args.kwonlyargs:
                return False
            body = helper.body
            if len(body) == 1 and isinstance(body[0], ast.Return):
                return autocast_call(body[0].value, known)
            return (
                len(body) == 2
                and isinstance(body[0], ast.If)
                and cuda_device_enabled(body[0].test, known)
                and len(body[0].body) == 1
                and isinstance(body[0].body[0], ast.Return)
                and autocast_call(body[0].body[0].value, known)
                and not body[0].orelse
                and isinstance(body[1], ast.Return)
                and isinstance(body[1].value, ast.Call)
                and _name(body[1].value.func) == "contextlib.nullcontext"
            )

        autocast = any(
            autocast_call(item.context_expr, assignments)
            or helper_autocast(item.context_expr, assignments, helpers)
            for item in block.items
        )
        if not autocast:
            continue
        loss_variables = {
            variable
            for variable, value in assignments.items()
            if isinstance(value, ast.Call) and _name(value.func) in unsafe_losses
        }
        offending = next(
            (
                call for call in direct_calls(block.body)
                if unsafe(call) or _name(call.func) in loss_variables
                or _name(call.func) in unsafe_visible_functions
            ),
            None,
        )
        if offending is not None:
            diagnostics.append(
                _diagnostic(
                    "AMP001",
                    "binary_cross_entropy reached inside CUDA autocast; "
                    "use a logits loss or run this loss outside autocast",
                    path,
                    offending,
                    severity=Severity.ERROR,
                    classification=Classification.CONFIRMED,
                    operation="torch.cuda.amp.autocast",
                )
            )
    return diagnostics


def _timm_efficientnet_img_size_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Catch a literal GPU ensemble member that its model factory cannot build."""
    if not isinstance(tree, ast.Module) or not any(
        isinstance(node, ast.Import)
        and any(alias.name == "timm" and alias.asname is None for alias in node.names)
        for node in tree.body
    ):
        return []

    def assignments(statements: list[ast.stmt], name: str) -> list[ast.AST]:
        return [
            statement.value
            for statement in statements
            if isinstance(statement, ast.Assign)
            for target in statement.targets
            if isinstance(target, ast.Name) and target.id == name
        ]

    def literal_members(value: ast.AST) -> set[str]:
        if not isinstance(value, (ast.List, ast.Tuple)):
            return set()
        return {
            item.value for item in value.elts
            if isinstance(item, ast.Constant) and type(item.value) is str
        }

    unsafe_models: dict[str, str] = {}
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        constructor = next(
            (item for item in cls.body
             if isinstance(item, ast.FunctionDef) and item.name == "__init__"), None
        )
        if constructor is None:
            continue
        for parameter in constructor.args.args:
            calls = [
                node for node in ast.walk(constructor)
                if isinstance(node, ast.Call)
                and _name(node.func) == "timm.create_model"
                and node.args and isinstance(node.args[0], ast.Name)
                and node.args[0].id == parameter.arg
            ]
            if calls and all(any(key.arg == "img_size" for key in call.keywords) for call in calls):
                unsafe_models[cls.name] = parameter.arg

    executable_blocks = [
        node.body for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        or (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and len(node.test.ops) == len(node.test.comparators) == 1
            and isinstance(node.test.ops[0], ast.Eq)
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__"
        )
    ]
    diagnostics: list[Diagnostic] = []
    for statements in executable_blocks:
        for position, branch in enumerate(statements):
            if not isinstance(branch, ast.If) or not (
                isinstance(branch.test, ast.Compare)
                and _name(branch.test.left).endswith(".type")
                and len(branch.test.ops) == len(branch.test.comparators) == 1
                and isinstance(branch.test.ops[0], ast.Eq)
                and isinstance(branch.test.comparators[0], ast.Constant)
                and branch.test.comparators[0].value == "cpu"
            ):
                continue
            for assignment in branch.orelse:
                if not isinstance(assignment, ast.Assign):
                    continue
                members = literal_members(assignment.value)
                if "efficientnet_b0" not in members:
                    continue
                variables = [
                    target.id for target in assignment.targets if isinstance(target, ast.Name)
                ]
                for variable in variables:
                    for loop in statements[position + 1:]:
                        if isinstance(loop, ast.Assign) and assignments([loop], variable):
                            break
                        if not isinstance(loop, ast.For):
                            continue
                        iterable = loop.iter
                        if (
                            isinstance(iterable, ast.Call)
                            and _name(iterable.func) == "enumerate"
                            and len(iterable.args) == 1 and not iterable.keywords
                        ):
                            iterable = iterable.args[0]
                        if not isinstance(iterable, ast.Name) or iterable.id != variable:
                            continue
                        target_names = {
                            item.id for item in ast.walk(loop.target) if isinstance(item, ast.Name)
                        }
                        found = any(
                            isinstance(call, ast.Call)
                            and isinstance(call.func, ast.Name)
                            and call.func.id in unsafe_models
                            and any(
                                key.arg == unsafe_models[call.func.id]
                                and isinstance(key.value, ast.Name)
                                and key.value.id in target_names
                                for key in call.keywords
                            )
                            for statement in loop.body
                            if not isinstance(statement, (
                                ast.If, ast.For, ast.AsyncFor, ast.While,
                                ast.Try, ast.With, ast.AsyncWith, ast.Match,
                            ))
                            for call in ast.walk(statement)
                        )
                        if found:
                            diagnostics.append(_diagnostic(
                                "TIM001",
                                "GPU ensemble includes efficientnet_b0, but its timm model "
                                "factory receives unsupported img_size",
                                path, assignment,
                                severity=Severity.ERROR,
                                classification=Classification.CONFIRMED,
                                operation="timm.create_model",
                                evidence={"model_name": "efficientnet_b0"},
                            ))
                            break
    return diagnostics


def _raw_memmap_npy_load_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Prove a main-path raw memmap write feeds a later NumPy-format load."""
    if not isinstance(tree, ast.Module):
        return []
    numpy_names = {
        alias.asname or "numpy"
        for node in tree.body if isinstance(node, ast.Import)
        for alias in node.names if alias.name == "numpy"
    }
    if not numpy_names:
        return []

    def np_call(call: ast.Call, method: str) -> bool:
        return _name(call.func) in {f"{alias}.{method}" for alias in numpy_names}

    def direct_call(statement: ast.stmt) -> ast.Call | None:
        value = statement.value if isinstance(statement, (ast.Expr, ast.Assign)) else None
        return value if isinstance(value, ast.Call) else None

    def path_key(expr: ast.AST, bindings: dict[str, str]) -> str | None:
        if isinstance(expr, ast.Name):
            return bindings.get(expr.id)
        if (
            isinstance(expr, ast.Call) and _name(expr.func) == "str"
            and len(expr.args) == 1 and not expr.keywords
        ):
            return path_key(expr.args[0], bindings)
        if (
            isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div)
            and isinstance(expr.right, ast.Constant)
            and isinstance(expr.right.value, str)
            and expr.right.value.endswith(".npy")
        ):
            return ast.dump(expr, include_attributes=False)
        return None

    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    raw_writers: dict[str, tuple[int, str]] = {}
    for name, function in functions.items():
        parameters = [arg.arg for arg in function.args.args]
        for statement in function.body:
            node = direct_call(statement)
            if node is None or not np_call(node, "memmap") or not node.args:
                continue
            mode = next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
            if not (
                isinstance(mode, ast.Constant) and isinstance(mode.value, str)
                and mode.value.startswith("w") and isinstance(node.args[0], ast.Name)
                and node.args[0].id in parameters
            ):
                continue
            raw_writers[name] = (parameters.index(node.args[0].id), node.args[0].id)
    if not raw_writers:
        return []

    writes: dict[str, set[str]] = {}
    loads: dict[str, dict[str, ast.Call]] = {}
    saved: set[str] = set()
    for name, function in functions.items():
        bindings: dict[str, str] = {}
        direct_calls = {
            id(call) for statement in function.body
            if (call := direct_call(statement)) is not None
        }
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                key = path_key(node.value, bindings)
                if key is not None:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            bindings[target.id] = key
                elif isinstance(node.value, ast.Tuple):
                    for target in node.targets:
                        if (
                            isinstance(target, ast.Tuple)
                            and len(target.elts) == len(node.value.elts)
                        ):
                            for name_node, value_node in zip(
                                target.elts, node.value.elts, strict=True
                            ):
                                item_key = path_key(value_node, bindings)
                                if isinstance(name_node, ast.Name) and item_key is not None:
                                    bindings[name_node.id] = item_key
        for node in ast.walk(function):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            called = _name(node.func)
            if called in raw_writers and id(node) in direct_calls:
                position, _ = raw_writers[called]
                if len(node.args) > position:
                    key = path_key(node.args[position], bindings)
                    if key is not None:
                        writes.setdefault(name, set()).add(key)
            elif np_call(node, "load"):
                key = path_key(node.args[0], bindings)
                if key is not None:
                    loads.setdefault(name, {})[key] = node
            elif np_call(node, "save"):
                key = path_key(node.args[0], bindings)
                if key is not None:
                    saved.add(key)

    for guard in tree.body:
        if not (
            isinstance(guard, ast.If)
            and isinstance(guard.test, ast.Compare)
            and isinstance(guard.test.left, ast.Name)
            and guard.test.left.id == "__name__"
            and len(guard.test.ops) == 1
            and isinstance(guard.test.ops[0], ast.Eq)
            and len(guard.test.comparators) == 1
            and isinstance(guard.test.comparators[0], ast.Constant)
            and guard.test.comparators[0].value == "__main__"
        ):
            continue
        prior_writes: set[str] = set()
        for statement in guard.body:
            value = direct_call(statement)
            if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
                continue
            called = value.func.id
            for key, load in loads.get(called, {}).items():
                if key in prior_writes and key not in saved:
                    return [_diagnostic(
                        "NUMPY_MEMMAP_LOAD001",
                        "raw numpy.memmap bytes are not a .npy file readable by numpy.load",
                        path, load,
                        severity=Severity.ERROR,
                        classification=Classification.CONFIRMED,
                        operation="numpy.load",
                    )]
            prior_writes.update(writes.get(called, set()))
    return []


def _sequential_mmap_risk_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn about mapped pages touched in a loop; this is not an OOM prediction."""
    if not isinstance(tree, ast.Module):
        return []
    numpy_names = {alias.asname or "numpy" for node in tree.body if isinstance(node, ast.Import)
                   for alias in node.names if alias.name == "numpy"}
    diagnostics: list[Diagnostic] = []
    for function in (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        assignments = [node for node in ast.walk(function) if isinstance(node, ast.Assign)]
        for assignment in assignments:
            if (len(assignment.targets) != 1 or not isinstance(assignment.targets[0], ast.Name)
                    or not isinstance(assignment.value, ast.Call)
                    or _name(assignment.value.func) not in {f"{alias}.load" for alias in numpy_names}):
                continue
            if not any(keyword.arg == "mmap_mode" and isinstance(keyword.value, ast.Constant)
                       and keyword.value.value in {"r", "r+", "c"} for keyword in assignment.value.keywords):
                continue
            variable = assignment.targets[0].id
            if sum(any(isinstance(target, ast.Name) and target.id == variable for target in item.targets)
                   for item in assignments) != 1:
                continue
            for loop in (node for node in ast.walk(function) if isinstance(node, (ast.For, ast.While))
                         and node.lineno > assignment.lineno):
                if any(isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                       and node.value.id == variable for node in ast.walk(loop)):
                    diagnostics.append(_diagnostic(
                        "HOST_MMAP001",
                        "sequential memory-mapped reads can charge file-backed pages to the container's "
                        "host-memory limit; assess the full dataset and available memory",
                        path, loop, severity=Severity.WARNING, classification=Classification.RISK,
                        operation="numpy.load",
                    ))
                    break
    return diagnostics


def _uw_png_only_id_parser_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Reject a parser whose every return needs a PNG path for a public UW ID."""
    public_id = "case123_day20_slice_0001"
    diagnostics: list[Diagnostic] = []

    def grouped_names(value: ast.AST) -> set[str] | None:
        if isinstance(value, ast.Tuple):
            parts = [grouped_names(item) for item in value.elts]
            return set().union(*parts) if all(part is not None for part in parts) else None
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "group" and isinstance(value.func.value, ast.Name)):
            return {value.func.value.id}
        return None

    def public_csv_path(value: ast.AST) -> bool:
        return any(
            isinstance(node, ast.Constant)
            and node.value in {"train.csv", "test.csv"}
            for node in ast.walk(value)
        )

    functions = {
        function.name: function for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
    }
    public_loaders = {
        name for name, function in functions.items()
        if any(isinstance(call, ast.Call) and _name(call.func) == "pd.read_csv"
               for call in ast.walk(function))
        and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == name and call.args and public_csv_path(call.args[0])
                for call in ast.walk(tree))
    }
    calls_on_public_id: set[str] = set()
    for loader_name in public_loaders:
        loader = functions[loader_name]
        csv_tables = {
            assignment.targets[0].id
            for assignment in ast.walk(loader)
            if isinstance(assignment, ast.Assign) and len(assignment.targets) == 1
            and isinstance(assignment.targets[0], ast.Name)
            and isinstance(assignment.value, ast.Call)
            and _name(assignment.value.func) == "pd.read_csv"
        }
        for loop in (node for node in ast.walk(loader) if isinstance(node, ast.For)):
            if not (isinstance(loop.iter, ast.Call)
                    and isinstance(loop.iter.func, ast.Attribute)
                    and loop.iter.func.attr == "groupby"
                    and isinstance(loop.iter.func.value, ast.Name)
                    and loop.iter.func.value.id in csv_tables
                    and loop.iter.args and isinstance(loop.iter.args[0], ast.Constant)
                    and loop.iter.args[0].value == "id"
                    and isinstance(loop.target, ast.Tuple) and loop.target.elts
                    and isinstance(loop.target.elts[0], ast.Name)):
                continue
            id_name = loop.target.elts[0].id
            public_rows = {
                assignment.targets[0].id
                for assignment in ast.walk(loop)
                if isinstance(assignment, ast.Assign) and len(assignment.targets) == 1
                and isinstance(assignment.targets[0], ast.Name)
                and isinstance(assignment.value, ast.Dict)
                and any(isinstance(key, ast.Constant) and key.value == "id"
                        and isinstance(value, ast.Name) and value.id == id_name
                        for key, value in zip(assignment.value.keys, assignment.value.values))
            }
            for call in (node for node in ast.walk(loop) if isinstance(node, ast.Call)
                         and isinstance(node.func, ast.Name) and node.args):
                first = call.args[0]
                if (isinstance(first, ast.Subscript) and isinstance(first.value, ast.Name)
                        and first.value.id in public_rows
                        and isinstance(first.slice, ast.Constant) and first.slice.value == "id"):
                    calls_on_public_id.add(call.func.id)
                if not (isinstance(first, ast.Name) and first.id in public_rows
                        and call.func.id in functions and functions[call.func.id].args.args):
                    continue
                wrapper = functions[call.func.id]
                row_parameter = wrapper.args.args[0].arg
                calls_on_public_id.update(
                    nested.func.id for nested in ast.walk(wrapper)
                    if isinstance(nested, ast.Call) and isinstance(nested.func, ast.Name)
                    and nested.args and isinstance(nested.args[0], ast.Subscript)
                    and isinstance(nested.args[0].value, ast.Name)
                    and nested.args[0].value.id == row_parameter
                    and isinstance(nested.args[0].slice, ast.Constant)
                    and nested.args[0].slice.value == "id"
                )
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        if function.name not in calls_on_public_id:
            continue
        # Exception handlers or nested functions may provide a successful
        # fallback that a local return-expression check cannot prove absent.
        if any(isinstance(node, (ast.ExceptHandler, ast.FunctionDef, ast.AsyncFunctionDef))
               for statement in function.body for node in ast.walk(statement)):
            continue
        bindings: dict[str, tuple[ast.Call, str]] = {}
        for node in ast.walk(function):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, ast.Call)
                    and _name(node.value.func) in {"re.search", "re.match", "re.fullmatch"}
                    and node.value.args and isinstance(node.value.args[0], ast.Constant)
                    and isinstance(node.value.args[0].value, str)):
                bindings[node.targets[0].id] = (node.value, node.value.args[0].value)
        returns = [node for node in ast.walk(function) if isinstance(node, ast.Return)]
        if not returns:
            continue
        blockers: list[ast.Call] = []
        for node in returns:
            names = grouped_names(node.value) if node.value is not None else None
            matches: list[ast.Call] = []
            for name in names or ():
                if name not in bindings:
                    continue
                call, pattern = bindings[name]
                if "slice_" not in pattern or "png" not in pattern:
                    continue
                try:
                    if re.search(pattern, public_id) is None:
                        matches.append(call)
                except re.error:
                    pass
            if not matches:
                break
            blockers.extend(matches)
        else:
            first = min(blockers, key=lambda node: node.lineno)
            diagnostics.append(_diagnostic(
                "UW_ID001",
                "UW public CSV IDs have no .png suffix; every parser return requires a PNG path",
                path, first, severity=Severity.ERROR,
                classification=Classification.CONFIRMED, operation="re.search",
                evidence={"public_id_example": public_id},
            ))
    return diagnostics


def _uw_full_table_mask_cache_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn when UW label rows are decoded into retained dense masks."""
    diagnostics: list[Diagnostic] = []
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        empty_maps = {
            target.id for statement in function.body
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Dict)
            and not statement.value.keys
            for target in statement.targets if isinstance(target, ast.Name)
        }
        for loop in (node for node in ast.walk(function) if isinstance(node, ast.For)):
            iterator = loop.iter
            if (not isinstance(iterator, ast.Call)
                    or not isinstance(iterator.func, ast.Attribute)
                    or iterator.func.attr != "itertuples"
                    or not any(isinstance(node, ast.Name) and node.id == "train_table"
                               for node in ast.walk(iterator.func.value))):
                continue
            for statement in ast.walk(loop):
                if (not isinstance(statement, ast.Assign)
                        or not isinstance(statement.value, ast.Call)
                        or _name(statement.value.func).split(".")[-1] != "decode_rle"):
                    continue
                if not any(
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in empty_maps
                    for target in statement.targets
                ):
                    continue
                diagnostics.append(_diagnostic(
                    "UW_MEM001",
                    "decoding every UW training-label row into retained dense masks can exceed "
                    "the candidate memory limit; decode on demand or bound the cache",
                    path, statement, severity=Severity.WARNING,
                    classification=Classification.RISK, operation="decode_rle",
                ))
        retained_lists = {
            target.id for statement in function.body
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.List) and not statement.value.elts
            for target in statement.targets if isinstance(target, ast.Name)
        }
        for loop in (node for node in ast.walk(function) if isinstance(node, ast.For)
                     and isinstance(node.iter, ast.Name)
                     and (node.iter.id == "validation_records"
                          or ("validation" in function.name
                              and node.iter.id in {"image_ids", "validation_ids"}))):
            for statement in (node for node in ast.walk(loop) if isinstance(node, ast.Assign)
                              and len(node.targets) == 1
                              and isinstance(node.targets[0], ast.Name)):
                mask_name = statement.targets[0].id
                if not (any(isinstance(node, ast.Call) and _name(node.func) == "np.stack"
                            for node in ast.walk(statement.value))
                        and any(isinstance(node, ast.Call)
                                and _name(node.func).split(".")[-1] == "decode_rle"
                                for node in ast.walk(statement.value))):
                    continue
                if not any(
                    isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in retained_lists and call.func.attr == "append"
                    and any(isinstance(node, ast.Name) and node.id == mask_name
                            for argument in call.args for node in ast.walk(argument))
                    for call in ast.walk(loop)
                ):
                    continue
                diagnostics.append(_diagnostic(
                    "UW_MEM002",
                    "eagerly retaining dense masks for every UW validation record can exceed "
                    "the candidate memory limit; decode on demand or bound the validation cache",
                    path, statement, severity=Severity.WARNING,
                    classification=Classification.RISK, operation="np.stack",
                ))
    return diagnostics


def _uw_shape_derived_hausdorff_spacing_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn when a 3D distance transform uses image shape in place of physical spacing."""
    diagnostics: list[Diagnostic] = []
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        shape_scales = {
            target.id for statement in ast.walk(function)
            if isinstance(statement, ast.Assign)
            and any(isinstance(node, ast.Attribute) and node.attr == "shape"
                    for node in ast.walk(statement.value))
            for target in statement.targets if isinstance(target, ast.Name)
        }
        for statement in (node for node in ast.walk(function)
                          if isinstance(node, ast.Assign) and len(node.targets) == 1
                          and isinstance(node.targets[0], ast.Name)):
            spacing_name = statement.targets[0].id
            if not (isinstance(statement.value, ast.BinOp)
                    and isinstance(statement.value.op, ast.Div)
                    and isinstance(statement.value.left, ast.Constant)
                    and statement.value.left.value in {1, 1.0}
                    and isinstance(statement.value.right, ast.Name)
                    and statement.value.right.id in shape_scales):
                continue
            if not any(
                isinstance(call, ast.Call)
                and _name(call.func).split(".")[-1] == "distance_transform_edt"
                and any(keyword.arg == "sampling" and isinstance(keyword.value, ast.Name)
                        and keyword.value.id == spacing_name for keyword in call.keywords)
                for call in ast.walk(function)
            ):
                continue
            diagnostics.append(_diagnostic(
                "UW_MET001",
                "3D Hausdorff distance uses spacing derived from array shape rather than "
                "physical slice/pixel spacing; validation may differ from the task metric",
                path, statement, severity=Severity.WARNING,
                classification=Classification.RISK, operation="distance_transform_edt",
            ))
    return diagnostics


def _uw_training_budget_default_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn when the candidate's default training clock exceeds the runner clock."""
    diagnostics: list[Diagnostic] = []
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and _name(node.func) == "os.environ.get" and len(node.args) >= 2):
        key, default = call.args[:2]
        if not (isinstance(key, ast.Constant)
                and key.value == "TRAINING_TIME_BUDGET_SECONDS"
                and isinstance(default, ast.Constant)
                and type(default.value) in {int, float}
                and default.value > 600):
            continue
        diagnostics.append(_diagnostic(
            "UW_TIME001",
            "default training-time budget exceeds the 600-second candidate runner limit; "
            "the internal stopping guard may fire only after the runner timeout",
            path, call, severity=Severity.WARNING,
            classification=Classification.RISK, operation="os.environ.get",
            evidence={"default_seconds": default.value, "runner_limit_seconds": 600},
        ))
    return diagnostics


def _uw_training_clock_after_data_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn when a bounded training clock omits eager dataset preparation."""
    diagnostics: list[Diagnostic] = []
    module_constants = {
        target.id: statement.value.value
        for statement in getattr(tree, "body", ())
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Constant)
        and type(statement.value.value) in {int, float}
        for target in statement.targets if isinstance(target, ast.Name)
    }
    scopes = [tree, *(node for node in ast.walk(tree)
                      if isinstance(node, (ast.FunctionDef, ast.If)))]
    for scope in scopes:
        body = getattr(scope, "body", ())
        prepared = [statement for statement in body if isinstance(statement, ast.Assign)
                    and isinstance(statement.value, ast.Call)
                    and _name(statement.value.func) in {
                        "load_competition_data", "GastroDataPreparation"}]
        clocks = [statement for statement in body if isinstance(statement, ast.Assign)
                  and any(isinstance(target, ast.Name)
                          and target.id in {"start_time", "training_started"}
                          for target in statement.targets)
                  and isinstance(statement.value, ast.Call)
                  and _name(statement.value.func) == "time.monotonic"]
        budgets = [node for statement in body for node in ast.walk(statement)
                   if isinstance(node, ast.Call) and _name(node.func) == "os.environ.get"
                   and len(node.args) >= 2
                   and isinstance(node.args[0], ast.Constant)
                   and node.args[0].value == "TRAINING_TIME_BUDGET_SECONDS"
                   and isinstance(node.args[1], ast.Constant)
                   and type(node.args[1].value) in {int, float}
                   and node.args[1].value <= 600]
        has_module_budget = (
            0 < module_constants.get("TRAIN_TIME_LIMIT_SECONDS", 0) <= 600
            and any(isinstance(node, ast.Name)
                    and node.id == "TRAIN_TIME_LIMIT_SECONDS"
                    for statement in body for node in ast.walk(statement))
        )
        long_epochs = (
            any(isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Constant)
                and type(statement.value.value) is int
                and statement.value.value >= 3
                and any(isinstance(target, ast.Name) and target.id == "epochs"
                        for target in statement.targets)
                for statement in body)
            or (module_constants.get("MAX_EPOCHS", 0) >= 3
                and any(isinstance(node, ast.Name) and node.id == "MAX_EPOCHS"
                        for statement in body for node in ast.walk(statement)))
        )
        if not (prepared and clocks and (budgets or has_module_budget) and long_epochs):
            continue
        for clock in clocks:
            if any(item.lineno < clock.lineno for item in prepared):
                diagnostics.append(_diagnostic(
                    "UW_TIME002",
                    "training timer starts after full dataset preparation, but the 600-second "
                    "runner limit includes loading; the internal budget may not leave enough "
                    "time for validation and submission",
                    path, clock, severity=Severity.WARNING,
                    classification=Classification.RISK, operation="time.monotonic",
                ))
    return diagnostics


def _uw_unbounded_repeat_validation_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn about the observed repeated full UW inference after training."""
    diagnostics: list[Diagnostic] = []
    for scope in (node for node in ast.walk(tree) if isinstance(node, ast.If)):
        body = scope.body
        has_full_holdout_targets = any(
            isinstance(node, ast.Call) and _name(node.func) == "_collect_validation_targets"
            for statement in body for node in ast.walk(statement)
        )
        training_loops = [
            node for statement in body for node in ast.walk(statement)
            if isinstance(node, ast.For)
            and any(isinstance(child, ast.Call)
                    and _name(child.func).endswith("backward")
                    for child in ast.walk(node))
        ]
        if not (has_full_holdout_targets and training_loops):
            continue
        training_end = max(loop.end_lineno for loop in training_loops)
        post_training_calls = [
            node for statement in body for node in ast.walk(statement)
            if isinstance(node, ast.Call) and _name(node.func) == "_predict"
            and node.lineno > training_end
        ]
        full_validation = any(any(isinstance(arg, ast.Name)
                                  and arg.id == "validation_loader" for arg in call.args)
                              for call in post_training_calls)
        full_test = [call for call in post_training_calls
                     if any(isinstance(arg, ast.Name) and arg.id == "test_loader"
                            for arg in call.args)
                     and any(isinstance(arg, ast.Call) and _name(arg.func) == "len"
                             and len(arg.args) == 1
                             and isinstance(arg.args[0], ast.Name)
                             and arg.args[0].id == "test_ids"
                             for arg in call.args)]
        if not (full_validation and full_test):
            continue
        has_training_clock = any(isinstance(node, ast.Call)
                                 and _name(node.func) in {"time.time", "time.monotonic"}
                                 for statement in body for node in ast.walk(statement))
        if has_training_clock:
            continue
        diagnostics.append(_diagnostic(
            "UW_TIME003",
            "full holdout targets and training are followed by repeated full validation "
            "and test inference without an end-to-end time guard; the 600-second "
            "candidate limit may expire before submission",
            path, full_test[0], severity=Severity.WARNING,
            classification=Classification.RISK, operation="_predict",
        ))
    return diagnostics


def _seti_full_test_after_multiepoch_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn about the observed full-test inference timeout risk in SETI runs."""
    diagnostics: list[Diagnostic] = []
    module_epochs = {
        target.id: statement.value.value
        for statement in getattr(tree, "body", ())
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Constant)
        and type(statement.value.value) is int
        for target in statement.targets if isinstance(target, ast.Name)
    }
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                     and node.name in {"main", "train_and_predict"}):
        epochs = module_epochs | {
            target.id: statement.value.value
            for statement in function.body
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Constant)
            and type(statement.value.value) is int
            for target in statement.targets if isinstance(target, ast.Name)
        }

        def epoch_limit(value: ast.AST) -> int:
            if isinstance(value, ast.Name):
                return epochs.get(value.id, 0)
            if (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)
                    and isinstance(value.left, ast.Name)
                    and isinstance(value.right, ast.Constant)
                    and value.right.value == 1):
                return epochs.get(value.left.id, 0)
            return 0

        training_loops = [
            loop for loop in ast.walk(function) if isinstance(loop, ast.For)
            and isinstance(loop.iter, ast.Call)
            and _name(loop.iter.func) == "range" and loop.iter.args
            and epoch_limit(loop.iter.args[-1]) >= 3
            and any(isinstance(node, ast.Call)
                    and _name(node.func).endswith("backward")
                    for node in ast.walk(loop))
        ]
        if not training_loops:
            continue
        sample_tables = {
            target.id for statement in function.body
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Call)
            and _name(statement.value.func) == "pd.read_csv"
            and any(isinstance(node, ast.Constant)
                    and node.value == "sample_submission.csv"
                    for argument in statement.value.args for node in ast.walk(argument))
            for target in statement.targets if isinstance(target, ast.Name)
        }
        test_ids = {
            target.id for statement in function.body
            if isinstance(statement, ast.Assign)
            and any(isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in sample_tables
                    and isinstance(node.slice, ast.Constant) and node.slice.value == "id"
                    for node in ast.walk(statement.value))
            for target in statement.targets if isinstance(target, ast.Name)
        }
        has_public_test_table = bool(sample_tables)
        for statement in ast.walk(function):
            if not isinstance(statement, ast.Assign) or statement.lineno <= training_loops[-1].end_lineno:
                continue
            for call in (node for node in ast.walk(statement.value)
                         if isinstance(node, ast.Call)
                         and _name(node.func) in {"predict", "predict_ids", "predict_loader"}):
                full_test_ids = (
                    _name(call.func) in {"predict", "predict_ids"}
                    and any(isinstance(argument, ast.Name) and argument.id in test_ids
                            for argument in call.args)
                )
                full_test_loader = (
                    _name(call.func) == "predict_loader"
                    and has_public_test_table
                    and any(isinstance(argument, ast.Name)
                            and argument.id == "test_loader" for argument in call.args)
                )
                if not (full_test_ids or full_test_loader):
                    continue
                diagnostics.append(_diagnostic(
                    "SETI_TIME001",
                    "SETI training plus full public-test inference after three or more epochs "
                    "may overrun the 600-second candidate limit; reserve inference time or reduce work",
                    path, call, severity=Severity.WARNING,
                    classification=Classification.RISK, operation="predict",
                ))
        for loop in (node for node in ast.walk(function) if isinstance(node, ast.For)
                     and node.lineno > training_loops[-1].end_lineno):
            iterator = loop.iter
            if not (isinstance(iterator, ast.Call) and _name(iterator.func) == "range"
                    and any(isinstance(argument, ast.Call)
                            and _name(argument.func) == "len"
                            and len(argument.args) == 1
                            and isinstance(argument.args[0], ast.Name)
                            and argument.args[0].id in test_ids
                            for argument in iterator.args)):
                continue
            if not (any(isinstance(node, ast.Call) and _name(node.func) == "model"
                        for node in ast.walk(loop))
                    and any(isinstance(node, ast.Constant) and node.value == "test"
                            for node in ast.walk(loop))):
                continue
            diagnostics.append(_diagnostic(
                "SETI_TIME001",
                "SETI training plus an inlined full public-test inference loop after three "
                "or more epochs may overrun the 600-second candidate limit",
                path, loop, severity=Severity.WARNING,
                classification=Classification.RISK, operation="test_inference_loop",
            ))
    return diagnostics


def _seti_partial_inference_fallback_diagnostics(tree: ast.AST, path: Path) -> list[Diagnostic]:
    """Warn when a timed public-test loop fills unseen rows with one statistic."""
    functions = {node.name: node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef)}
    inference = functions.get("run_inference")
    fallback = functions.get("fill_tail")
    if inference is None or fallback is None:
        return []
    has_public_sample = any(isinstance(node, ast.Constant)
                            and node.value == "sample_submission.csv"
                            for node in ast.walk(tree))
    has_time_gate = any(isinstance(node, ast.If)
                        and any(isinstance(child, ast.Call)
                                and _name(child.func) in {"time.time", "time.monotonic"}
                                for child in ast.walk(node.test))
                        and any(isinstance(child, ast.Break)
                                for statement in node.body for child in ast.walk(statement))
                        for node in ast.walk(inference))
    if not (has_public_sample and has_time_gate):
        return []
    diagnostics: list[Diagnostic] = []
    for statement in (node for node in ast.walk(fallback)
                      if isinstance(node, ast.Assign)):
        suffix = any(isinstance(target, ast.Subscript)
                     and isinstance(target.value, ast.Name)
                     and target.value.id == "preds"
                     and isinstance(target.slice, ast.Slice)
                     and isinstance(target.slice.lower, ast.Name)
                     and target.slice.lower.id == "done"
                     and target.slice.upper is None
                     for target in statement.targets)
        constant_fill = any(isinstance(node, ast.Call)
                            and _name(node.func) in {"np.median", "np.mean"}
                            for node in ast.walk(statement.value))
        if suffix and constant_fill:
            diagnostics.append(_diagnostic(
                "SETI_INF001",
                "time-gated full-test inference fills unprocessed submission rows with one "
                "statistic; a schema-valid file may contain partly unmodeled predictions",
                path, statement, severity=Severity.WARNING,
                classification=Classification.RISK, operation="partial_test_fallback",
            ))
    return diagnostics


def run_static_checks(manifest: Manifest) -> StageResult:
    diagnostics: list[Diagnostic] = []
    entry_path = _entry_module_path(manifest)
    package_path = entry_path.with_suffix("") / "__init__.py"
    if not entry_path.is_file() and not package_path.is_file():
        diagnostics.append(
            Diagnostic(
                code="SRC002",
                severity=Severity.ERROR,
                stage=StageName.STATIC_SOURCE.value,
                classification=Classification.CONFIRMED,
                message=f"adapter module cannot be resolved under candidate.root: {entry_path}",
                file=str(entry_path),
                reproduction="model-preflight check preflight.yaml --only static_source",
            )
        )

    paths = sorted(
        path
        for path in manifest.candidate.root.rglob("*.py")
        if not any(part.startswith(".") for part in path.relative_to(manifest.candidate.root).parts)
    )
    for path in paths:
        display_path = path.relative_to(manifest.candidate.root)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(display_path))
        except (OSError, UnicodeError) as exc:
            diagnostics.append(
                _diagnostic(
                    "SRC002",
                    f"cannot read Python source: {exc}",
                    display_path,
                    None,
                    severity=Severity.ERROR,
                    classification=Classification.CONFIRMED,
                )
            )
            continue
        except SyntaxError as exc:
            diagnostics.append(
                Diagnostic(
                    code="SRC001",
                    severity=Severity.ERROR,
                    stage=StageName.STATIC_SOURCE.value,
                    classification=Classification.CONFIRMED,
                    message=exc.msg,
                    file=str(display_path),
                    line=exc.lineno,
                    exception_type="SyntaxError",
                    evidence={"offset": exc.offset, "text": (exc.text or "").strip()},
                    reproduction="model-preflight check preflight.yaml --only static_source",
                )
            )
            continue
        visitor = _Visitor(
            display_path,
            path,
            manifest.candidate.root,
            set(manifest.scenarios.train_batch_sizes),
        )
        visitor.visit(tree)
        diagnostics.extend(visitor.diagnostics)
        diagnostics.extend(_dataloader_cuda_worker_diagnostics(tree, display_path))
        diagnostics.extend(_cuda_autocast_bce_diagnostics(tree, display_path))
        diagnostics.extend(_timm_efficientnet_img_size_diagnostics(tree, display_path))
        diagnostics.extend(_raw_memmap_npy_load_diagnostics(tree, display_path))
        diagnostics.extend(_sequential_mmap_risk_diagnostics(tree, display_path))
        if manifest.task.name == "uw-madison-gi-tract-image-segmentation":
            diagnostics.extend(_uw_png_only_id_parser_diagnostics(tree, display_path))
            diagnostics.extend(_uw_full_table_mask_cache_diagnostics(tree, display_path))
            diagnostics.extend(_uw_shape_derived_hausdorff_spacing_diagnostics(tree, display_path))
            if manifest.target.profile.startswith("nvidia/a10"):
                diagnostics.extend(_uw_training_budget_default_diagnostics(tree, display_path))
                diagnostics.extend(_uw_training_clock_after_data_diagnostics(tree, display_path))
                diagnostics.extend(_uw_unbounded_repeat_validation_diagnostics(tree, display_path))
        if (manifest.task.name == "seti-breakthrough-listen"
                and manifest.target.profile.startswith("nvidia/a10")):
            diagnostics.extend(_seti_full_test_after_multiepoch_diagnostics(tree, display_path))
            diagnostics.extend(_seti_partial_inference_fallback_diagnostics(tree, display_path))

    status = (
        StageStatus.FAIL
        if any(
            item.classification is Classification.CONFIRMED
            and item.severity is Severity.ERROR
            for item in diagnostics
        )
        else (
            StageStatus.INCONCLUSIVE
            if any(item.classification is Classification.INCONCLUSIVE for item in diagnostics)
            else StageStatus.PASS
        )
    )
    return StageResult(
        name=StageName.STATIC_SOURCE.value,
        status=status,
        diagnostics=diagnostics,
        evidence={"python_files_scanned": len(paths)},
    )
