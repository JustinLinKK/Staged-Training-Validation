"""Conservative AST checks that never import candidate code."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from model_preflight.checks.source.code_quality_db import (
    check_source_against_code_quality_db,
    load_code_quality_database,
    lookup_hardware_capabilities,
)
from model_preflight.checks.source.shapes import analyze_shapes, analyze_submission_shapes
from model_preflight.checks.source.triton import analyze_triton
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
_PRECISION_SELECTORS = {
    ast.dump(ast.parse(
        "precision = requested if requested in {'fp16', 'bf16', 'fp32'} else 'fp32'\n"
        "if precision != 'fp32' and not torch.cuda.is_available():\n    precision = 'fp32'\n"
        + capability + "return {'precision': precision}\n"
    )) for capability in (
        "", "if precision == 'bf16' and not torch.cuda.is_bf16_supported():\n"
            "    precision = 'fp32'\n",
    )
}
_DEVICE_SELECTORS = {
    ast.dump(ast.parse(body)) for body in (
        "if torch.cuda.is_available():\n    return 'cuda'\nreturn 'cpu'\n",
        "try:\n    if torch.cuda.is_available():\n        return 'cuda'\n"
        "except Exception:\n    pass\nreturn 'cpu'\n",
    )
}


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _bindings(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return {node.id}
    if isinstance(node, ast.arg):
        return {node.arg}
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
        return {node.name}
    if isinstance(node, ast.MatchMapping) and node.rest:
        return {node.rest}
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return set(node.names)
    if isinstance(node, ast.Import):
        return {alias.asname or alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return {alias.asname or alias.name for alias in node.names}
    return set()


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
        *, cpu_contract: bool = False,
    ) -> None:
        self.path = display_path
        self.actual_path = actual_path
        self.candidate_root = candidate_root
        self.batch_sizes = batch_sizes
        self.cpu_contract = cpu_contract
        self.diagnostics: list[Diagnostic] = []
        self.parents: dict[ast.AST, ast.AST] = {}
        self.data_loaders: set[str] = {"torch.utils.data.DataLoader"}
        self.torch_import = False

    def visit_Module(self, node: ast.Module) -> None:
        self.parents = {child: parent for parent in ast.walk(node)
                        for child in ast.iter_child_nodes(parent)}
        self.torch_import = any(isinstance(statement, ast.Import) and any(
            alias.name == "torch" and alias.asname in {None, "torch"} for alias in statement.names
        ) for statement in node.body)
        for statement in node.body:
            if isinstance(statement, ast.ImportFrom) and statement.module == "torch.utils.data":
                self.data_loaders.update(alias.asname or alias.name for alias in statement.names
                                         if alias.name == "DataLoader")
        for binding in ast.walk(node):
            if isinstance(binding, (ast.FunctionDef, ast.ClassDef)):
                self.data_loaders.discard(binding.name)
                if binding.name == "torch":
                    self.torch_import = False
            elif isinstance(binding, ast.Name) and isinstance(binding.ctx, ast.Store):
                self.data_loaders.discard(binding.id)
                if binding.id == "torch":
                    self.torch_import = False
            elif isinstance(binding, ast.arg):
                self.data_loaders.discard(binding.arg)
                if binding.arg == "torch":
                    self.torch_import = False
            elif isinstance(binding, (ast.Import, ast.ImportFrom)):
                if any((alias.asname or alias.name.split('.')[0]) == "torch"
                       and (isinstance(binding, ast.ImportFrom) or alias.name != "torch")
                       for alias in binding.names):
                    self.torch_import = False
        self.generic_visit(node)

    def _worker_count_only(self, node: ast.Call) -> bool:
        choice = self.parents.get(node)
        if (not self.torch_import or node.args or node.keywords
                or not isinstance(choice, ast.IfExp) or choice.test is not node
                or not all(isinstance(value, ast.Constant) and type(value.value) is int
                           and value.value >= 0 for value in (choice.body, choice.orelse))):
            return False
        tree: ast.AST = node
        while tree in self.parents:
            tree = self.parents[tree]
        if not isinstance(tree, ast.Module):
            return False
        nodes = list(ast.walk(tree))
        owner = self.parents.get(choice)
        target: ast.Name | None = None
        if (isinstance(owner, ast.Assign) and len(owner.targets) == 1
                and isinstance(owner.targets[0], ast.Name)):
            target = owner.targets[0]
            reads: list[ast.AST] = [item for item in nodes if isinstance(item, ast.Name)
                                   and isinstance(item.ctx, ast.Load) and item.id == target.id]
            block = self.parents.get(owner)
            if not isinstance(block, (ast.Module, ast.FunctionDef, ast.If)):
                return False
            statements = next((value for _, value in ast.iter_fields(block)
                               if isinstance(value, list) and owner in value), []) if block else []
            for read in reads:
                statement: ast.AST = read
                while statement in self.parents and not isinstance(statement, ast.stmt):
                    if isinstance(statement, (ast.Lambda, ast.ListComp, ast.SetComp,
                                              ast.DictComp, ast.GeneratorExp)):
                        return False
                    statement = self.parents[statement]
                if (statement not in statements
                        or statements.index(statement) <= statements.index(owner)):
                    return False
        else:
            reads = [choice]
        loaders: set[str] = set()
        for read in reads:
            keyword = self.parents.get(read)
            call = self.parents.get(keyword) if keyword else None
            if (not isinstance(keyword, ast.keyword) or keyword.arg != "num_workers"
                    or not isinstance(call, ast.Call) or _name(call.func) not in self.data_loaders
                    or len(call.args) > 1 or any(isinstance(arg, ast.Starred) for arg in call.args)
                    or any(item.arg not in {
                        "dataset", "batch_size", "shuffle", "num_workers",
                        "pin_memory", "drop_last",
                    } for item in call.keywords)):
                return False
            loaders.add(_name(call.func))
        if not loaders:
            return False
        protected = {"torch", *(name for name in self.data_loaders if "." not in name)}
        if target:
            protected.add(target.id)
        library_paths = {"torch.cuda.is_available", "torch.utils.data.DataLoader"}
        paths = library_paths | self.data_loaders
        for item in nodes:
            if item is target:
                continue
            bindings = _bindings(item)
            allowed: set[str] = set()
            if isinstance(item, ast.Import):
                if any(alias.name != "torch" and any(
                    path == alias.name or path.startswith(alias.name + ".")
                    for path in library_paths
                ) for alias in item.names):
                    return False
            elif (isinstance(item, ast.ImportFrom) and item.module != "torch.utils.data"
                  and any(any(path == f"{item.module}.{alias.name}"
                              or path.startswith(f"{item.module}.{alias.name}.")
                              for path in library_paths) for alias in item.names)):
                return False
            if item in tree.body and getattr(item, "lineno", node.lineno) < node.lineno:
                if isinstance(item, ast.Import):
                    allowed = {alias.asname or alias.name for alias in item.names
                               if alias.name == "torch" and alias.asname in {None, "torch"}}
                elif isinstance(item, ast.ImportFrom) and item.module == "torch.utils.data":
                    allowed = {alias.asname or alias.name for alias in item.names
                               if alias.name == "DataLoader"}
            if target:
                allowed.discard(target.id)
            if "*" in bindings or (bindings & protected) - allowed:
                return False
            if isinstance(item, (ast.Name, ast.Attribute)) and isinstance(item.ctx, ast.Load):
                path = _name(item)
                if isinstance(item, ast.Attribute) and item.attr.startswith("__"):
                    base = _name(item.value)
                    if any(name == base or name.startswith(base + ".") for name in paths):
                        return False
                if any(path == name or name.startswith(path + ".") for name in paths):
                    parent = self.parents.get(item)
                    if not ((isinstance(parent, ast.Attribute) and parent.value is item)
                            or (isinstance(parent, ast.Call) and parent.func is item)):
                        return False
            if isinstance(item, ast.Attribute) and isinstance(item.ctx, (ast.Store, ast.Del)):
                path = _name(item)
                if any(path == name or name.startswith(path + ".")
                       or path.startswith(name + ".") for name in paths):
                    return False
            if (isinstance(item, ast.Call)
                    and _name(item.func) in {"eval", "exec", "globals", "locals", "vars"}):
                return False
        return True

    def _ternary_allocator_cleanup_only(self, node: ast.Call) -> bool:
        choice = self.parents.get(node)
        if (not self.torch_import or node.args or node.keywords
                or not isinstance(choice, ast.IfExp) or choice.test is not node
                or not isinstance(self.parents.get(choice), ast.Expr)
                or not isinstance(choice.body, ast.Call)
                or _name(choice.body.func) != "torch.cuda.empty_cache"
                or choice.body.args or choice.body.keywords
                or not isinstance(choice.orelse, ast.Constant) or choice.orelse.value is not None):
            return False
        return self._torch_calls_stable({"torch.cuda.is_available", "torch.cuda.empty_cache"})

    def _torch_calls_stable(self, paths: set[str]) -> bool:
        for item in self.parents:
            bindings = _bindings(item)
            if "*" in bindings or "torch" in bindings and not (
                isinstance(item, ast.Import) and all(alias.name == "torch"
                    for alias in item.names
                    if (alias.asname or alias.name.split('.')[0]) == "torch")
            ):
                return False
            if isinstance(item, ast.Import) and any(
                (alias.name == "torch" and alias.asname not in {None, "torch"})
                or alias.name.startswith("torch.cuda") for alias in item.names
            ):
                return False
            if isinstance(item, ast.ImportFrom) and any(
                path == f"{item.module}.{alias.name}"
                or path.startswith(f"{item.module}.{alias.name}.")
                for path in paths for alias in item.names
            ):
                return False
            if isinstance(item, (ast.Name, ast.Attribute)):
                path = _name(item)
                if any(name == path or name.startswith(path + ".") for name in paths):
                    parent = self.parents.get(item)
                    if not (isinstance(item.ctx, ast.Load) and (
                        isinstance(parent, ast.Attribute) and parent.value is item
                        or isinstance(parent, ast.Call) and parent.func is item
                    )):
                        return False
                if (isinstance(item, ast.Attribute) and item.attr.startswith("__")
                        and _name(item.value) in {"torch", "torch.cuda", *paths}):
                    return False
            if (isinstance(item, ast.Call) and _name(item.func) in {
                "eval", "exec", "globals", "locals", "vars",
            } and not (isinstance(item.func, ast.Attribute) and item.func.attr == "eval"
                       and not item.args and not item.keywords)):
                return False
        return True

    def _availability_scope(self, node: ast.Call) -> str | None:
        if self._worker_count_only(node):
            return "data_loader_workers"
        if self._ternary_allocator_cleanup_only(node):
            return "allocator_cleanup"
        condition = self.parents.get(node)
        statement = self.parents.get(condition) if condition else None
        if (self.torch_import and not node.args and not node.keywords
                and isinstance(condition, ast.BoolOp) and isinstance(condition.op, ast.And)
                and len(condition.values) == 2 and condition.values[1] is node
                and isinstance(condition.values[0], ast.Compare)
                and isinstance(condition.values[0].left, ast.Name)
                and len(condition.values[0].ops) == 1
                and isinstance(condition.values[0].ops[0], ast.NotEq)
                and len(condition.values[0].comparators) == 1
                and isinstance(condition.values[0].comparators[0], ast.Constant)
                and condition.values[0].comparators[0].value == "cpu"
                and isinstance(statement, ast.If) and statement.test is condition
                and not statement.orelse and len(statement.body) == 1
                and isinstance(statement.body[0], ast.Expr)
                and isinstance(statement.body[0].value, ast.Call)
                and _name(statement.body[0].value.func) == "torch.cuda.empty_cache"
                and not statement.body[0].value.args and not statement.body[0].value.keywords
                and self._torch_calls_stable({
                    "torch.cuda.is_available", "torch.cuda.empty_cache"})):
            # The preceding comparison runs on CPU too; only allocator cleanup is conditional.
            return "allocator_cleanup"
        ancestor: ast.AST = node
        while ancestor in self.parents and not isinstance(ancestor, ast.FunctionDef):
            ancestor = self.parents[ancestor]
        if (self.torch_import and isinstance(ancestor, ast.FunctionDef)
                and not ancestor.decorator_list
                and not (ancestor.args.posonlyargs or ancestor.args.args
                         or ancestor.args.kwonlyargs or ancestor.args.vararg or ancestor.args.kwarg)
                and ast.dump(ast.Module(body=ancestor.body, type_ignores=[]))
                    in _DEVICE_SELECTORS
                and not any("Exception" in _bindings(item) for item in self.parents)
                and self._torch_calls_stable({"torch.cuda.is_available"})):
            return "device_selection"
        if (self.torch_import and isinstance(ancestor, ast.FunctionDef)
                and not ancestor.decorator_list
                and any(argument.arg == "requested" for argument in ancestor.args.args)
                and ast.dump(ast.Module(body=ancestor.body, type_ignores=[]))
                    in _PRECISION_SELECTORS):
            return "precision_selection"
        parent = self.parents.get(node)
        if (isinstance(parent, ast.IfExp) and parent.test is node
                and isinstance(parent.body, ast.Constant) and parent.body.value == "cuda"
                and isinstance(parent.orelse, ast.Constant) and parent.orelse.value == "cpu"):
            return "device_selection"
        if (isinstance(parent, ast.If) and parent.test is node and not parent.orelse
                and all(
                isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                and _name(statement.value.func) in {
                    "torch.cuda.manual_seed", "torch.cuda.manual_seed_all",
                }
                and all(isinstance(arg, (ast.Name, ast.Constant))
                        for arg in statement.value.args)
                and not statement.value.keywords
                for statement in parent.body
                )):
            return "seeding"
        if (isinstance(parent, ast.If) and parent.test is node and not parent.orelse
                and all(isinstance(statement, ast.Expr)
                        and isinstance(statement.value, ast.Call)
                        and _name(statement.value.func) == "torch.cuda.empty_cache"
                        and not statement.value.args and not statement.value.keywords
                        for statement in parent.body)):
            return "allocator_cleanup"
        if isinstance(parent, ast.keyword) and parent.arg == "pin_memory":
            call = self.parents.get(parent)
            if isinstance(call, ast.Call) and _name(call.func) in self.data_loaders:
                return "data_transfer"
        return None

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
            scope = self._availability_scope(node)
            cpu_probe = self.cpu_contract and not node.args and not node.keywords
            known_cuda_probe = (cpu_probe and self.torch_import
                                and self._torch_calls_stable({"torch.cuda.is_available"}))
            informational = cpu_probe or scope is not None and scope != "precision_selection"
            evidence: dict[str, Any] = {"availability_scope": scope or "computation"}
            message = (f"CUDA availability is used for {scope}; CUDA execution remains untested"
                       if scope else
                       "model behavior depends on torch.cuda.is_available(); "
                       "verify the CUDA branch")
            if scope == "data_loader_workers":
                message = ("CUDA availability only selects the DataLoader worker count; "
                           "multiprocessing behavior, worker RNG, data order and CUDA execution "
                           "remain untested")
                evidence.update(multiprocessing="NOT_RUN", worker_rng="NOT_RUN",
                                data_order="NOT_RUN")
            if cpu_probe:
                message = ("availability checks alone do not establish a CPU startup defect; "
                           "the declared CPU path is checked separately and CUDA execution "
                           "remains untested")
                evidence.update(resolution="contract_cpu_execution", cuda_branch_checked=False)
                if known_cuda_probe:
                    evidence.update(resolution="contract_cpu_branch", cuda_available=False)
                else:
                    evidence["availability_binding"] = "UNRESOLVED"
            self.diagnostics.append(
                _diagnostic(
                    "GPU003",
                    message,
                    self.path,
                    node,
                    severity=Severity.INFO if informational else Severity.WARNING,
                    classification=(Classification.INFORMATIONAL if informational else
                                    Classification.INCONCLUSIVE),
                    operation=called,
                    evidence=evidence,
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


def _adapter_signature_diagnostics(
    tree: ast.Module, adapter_name: str, path: Path,
) -> list[Diagnostic]:
    classes = [node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == adapter_name]
    if len(classes) != 1:
        return []
    adapter = classes[0]
    if adapter.bases or adapter.keywords or adapter.decorator_list:
        return []
    if any(not isinstance(node, (ast.FunctionDef, ast.Pass))
           and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
           for node in adapter.body):
        return []
    methods = {node.name: node for node in adapter.body if isinstance(node, ast.FunctionDef)}
    method = methods.get("build_model")
    if (method is None or any(name.startswith("__") and name != "__init__"
                              for name in methods)
            or len(methods) != sum(isinstance(node, ast.FunctionDef) for node in adapter.body)):
        return []

    def literal(node: ast.AST) -> bool:
        try:
            ast.literal_eval(node)
        except (ValueError, TypeError):
            return False
        return True

    # The first worker call is build_model(context). Prove its binding only for
    # plain classes whose definition and constructor cannot replace that method.
    statements = [node for node in tree.body if not (
        isinstance(node, ast.If)
        and ast.dump(node.test) == ast.dump(ast.parse("__name__ == '__main__'", mode="eval").body)
        and not node.orelse)]
    imports: dict[str, str] = {}
    for statement in statements:
        if (isinstance(statement, (ast.Import, ast.ImportFrom))
                and _bindings(statement) & {adapter_name, "__name__"}):
            return []
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name not in {"torch", "torch.nn", "torch.nn.functional", "torch.optim"}:
                    return []
                imports[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0])
        elif isinstance(statement, ast.ImportFrom):
            if statement.module != "torch" or any(alias.name != "nn" for alias in statement.names):
                return []
            imports.update({alias.asname or alias.name: "torch.nn" for alias in statement.names})

    def imported_name(node: ast.AST) -> str:
        parts = _name(node).split(".")
        return ".".join([imports.get(parts[0], ""), *parts[1:]])

    def declarations(nodes: list[ast.stmt]) -> bool:
        for node in nodes:
            if (node is not adapter and _bindings(node) & {adapter_name, "__name__", *imports}
                    and not isinstance(node, (ast.Import, ast.ImportFrom))):
                return False
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue
            if (isinstance(node, ast.Assign) and literal(node.value)
                    and all(isinstance(target, ast.Name) and target.id not in methods
                            and not (_bindings(target) & {adapter_name, "__name__", *imports})
                            for target in node.targets)):
                continue
            if isinstance(node, ast.FunctionDef):
                annotations = [node.returns, *(arg.annotation for arg in
                               [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]),
                               node.args.vararg.annotation if node.args.vararg else None,
                               node.args.kwarg.annotation if node.args.kwarg else None]
                if (not node.decorator_list and all(value is None for value in annotations)
                        and all(literal(value) for value in
                                [*node.args.defaults, *(d for d in node.args.kw_defaults
                                                      if d is not None)])):
                    continue
            if (isinstance(node, ast.ClassDef) and not node.decorator_list and not node.keywords
                    and all(imported_name(base) == "torch.nn.Module" for base in node.bases)
                    and declarations(node.body)):
                continue
            return False
        return True

    if not declarations(statements):
        return []
    initializer = methods.get("__init__")
    if initializer:
        parameters = initializer.args.posonlyargs + initializer.args.args
        if (len(parameters) != 1 or initializer.args.vararg or initializer.args.kwarg
                or initializer.args.kwonlyargs or parameters[0].arg in imports):
            return []
        for statement in initializer.body:
            if isinstance(statement, ast.Pass):
                continue
            if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                    or not isinstance(statement.targets[0], ast.Attribute)
                    or not isinstance(statement.targets[0].value, ast.Name)
                    or statement.targets[0].value.id != parameters[0].arg
                    or statement.targets[0].attr in methods
                    or statement.targets[0].attr.startswith("__")):
                return []
            value = statement.value
            if not literal(value) and not (
                isinstance(value, ast.Call)
                and imported_name(value.func) in {"torch.device", "torch.nn.MSELoss"}
                and all(literal(arg) for arg in value.args)
                and all(keyword.arg is not None and literal(keyword.value)
                        for keyword in value.keywords)
            ):
                return []

    parameters = method.args.posonlyargs + method.args.args
    required = len(parameters) - len(method.args.defaults)
    if (required <= 2 and (len(parameters) >= 2 or method.args.vararg is not None)
            and all(default is not None for default in method.args.kw_defaults)):
        return []
    return [_diagnostic(
        "SRC_ADAPTER_SIGNATURE001",
        f"adapter.build_model(context) cannot bind to build_model({ast.unparse(method.args)})",
        path, method, severity=Severity.ERROR, classification=Classification.CONFIRMED,
        operation="build_model",
        evidence={"backend": "adapter_signature", "candidate_imported": False,
                  "call": "adapter.build_model(context)", "signature": ast.unparse(method.args)},
    )]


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


def _resolve_target_hardware_hint(
    manifest: Manifest,
    resolved_submission: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    gpu_name: str | None = None
    compute_cap: str | None = None
    if isinstance(resolved_submission, dict):
        gpu_cfg = (resolved_submission.get("target_environment") or {}).get("gpu") or {}
        if isinstance(gpu_cfg, dict):
            raw_name = gpu_cfg.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                gpu_name = raw_name.strip()
            raw_cc = gpu_cfg.get("compute_capability")
            if isinstance(raw_cc, str) and raw_cc.strip():
                compute_cap = raw_cc.strip()
    if compute_cap is None and manifest.target.profile not in {"", "unknown", "auto"}:
        name = manifest.target.profile
        supplied = Path(name).expanduser()
        if supplied.is_absolute() or supplied.suffix in {".yaml", ".yml"}:
            prof_path = (
                supplied.resolve()
                if supplied.is_absolute()
                else (manifest.source_path.parent / supplied).resolve()
            )
        else:
            prof_path = Path(__file__).resolve().parents[2] / "profiles" / f"{name}.yaml"
        if prof_path.is_file():
            try:
                import yaml

                prof = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
                if isinstance(prof, dict):
                    if gpu_name is None and isinstance(prof.get("name"), str):
                        gpu_name = prof["name"]
                    if isinstance(prof.get("compute_capability"), str):
                        compute_cap = prof["compute_capability"]
            except (OSError, yaml.YAMLError):
                pass
    if compute_cap is None and gpu_name is not None:
        cap = lookup_hardware_capabilities(gpu_name)
        if cap and cap.get("compute_capabilities"):
            compute_cap = str(cap["compute_capabilities"][0])
    return gpu_name, compute_cap


def run_static_checks(manifest: Manifest, *,
                      resolved_submission: dict[str, Any] | None = None) -> StageResult:
    diagnostics: list[Diagnostic] = []
    target_gpu_name, target_cc = _resolve_target_hardware_hint(manifest, resolved_submission)
    cq_db = load_code_quality_database()
    entry_path = _entry_module_path(manifest)
    package_path = entry_path.with_suffix("") / "__init__.py"
    if (resolved_submission is None and not entry_path.is_file()
            and not package_path.is_file()):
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

    if resolved_submission is not None:
        paths = sorted({Path(item["path"]) for item in resolved_submission["code_files"]
                        if Path(item["path"]).suffix == ".py"})
    else:
        paths = sorted(
            path
            for path in manifest.candidate.root.rglob("*.py")
            if not any(part.startswith(".")
                       for part in path.relative_to(manifest.candidate.root).parts)
        )
    shape_results: list[dict[str, Any]] = []
    triton_result: dict[str, Any] = {}
    trees: dict[Path, ast.Module] = {}
    entry_module, adapter_name = manifest.candidate.adapter.split(":", 1)
    entry_path = Path(*entry_module.split(".")).with_suffix(".py")
    for path in paths:
        display_path = path.relative_to(manifest.candidate.root)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(display_path))
            compile(tree, str(display_path), "exec", dont_inherit=True)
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
        trees[path] = tree
        visitor = _Visitor(
            display_path,
            path,
            manifest.candidate.root,
            set(manifest.scenarios.train_batch_sizes),
            cpu_contract=resolved_submission is not None,
        )
        visitor.visit(tree)
        diagnostics.extend(visitor.diagnostics)
        diagnostics.extend(
            check_source_against_code_quality_db(
                tree,
                display_path,
                target_gpu_name=target_gpu_name,
                target_compute_capability=target_cc,
                shared_pipeline=(resolved_submission is not None),
            )
        )
        diagnostics.extend(_dataloader_cuda_worker_diagnostics(tree, display_path))
        if resolved_submission is None and display_path == entry_path:
            diagnostics.extend(_adapter_signature_diagnostics(tree, adapter_name, display_path))
        if (resolved_submission is None and manifest.candidate.kind == "pytorch"
                and display_path == entry_path):
            scenarios = manifest.scenarios.matrix()
            if manifest.scenarios.test_last_batch and not manifest.task.drop_last:
                scenarios += manifest.scenarios.cpu_scenarios()[1:]
            for scenario in scenarios:
                result = analyze_shapes(tree, adapter_name, scenario, manifest.to_dict())
                shape_results.append({"scenario": scenario, **result})
                if result["status"] == "FAIL":
                    diagnostics.append(Diagnostic(
                        code=result["code"], severity=Severity.ERROR,
                        stage=StageName.STATIC_SOURCE.value,
                        classification=Classification.CONFIRMED,
                        message=result["message"], file=str(display_path), line=result["line"],
                        scenario=scenario,
                        evidence={"backend": "source_shapes", "candidate_imported": False},
                    ))

    if resolved_submission is not None and any(
        declaration.get("backend") == "triton"
        for declaration in resolved_submission.get("operators", {}).values()
    ):
        triton_result = analyze_triton(trees, resolved_submission)
        handled = set(triton_result["handled_import_paths"])
        diagnostics = [item for item in diagnostics if not (
            item.code == "GPU003" and item.operation == "import"
            and item.evidence.get("import", "").split(".")[0] == "triton"
            and item.file is not None
            and str(manifest.candidate.root / item.file) in handled
        )]
        diagnostics.extend(triton_result.pop("diagnostics"))

    if resolved_submission is not None and resolved_submission["kind"] == "pytorch":
        result = analyze_submission_shapes(trees, resolved_submission)
        shape_results.append(result)
        if result["status"] == "FAIL":
            diagnostics.append(Diagnostic(
                code=result["code"], severity=Severity.ERROR,
                stage=StageName.STATIC_SOURCE.value,
                classification=Classification.CONFIRMED,
                message=result["message"], file=result["file"], line=result["line"],
                scenario=result.get("scenario", {}),
                evidence={"backend": "source_shapes", "candidate_imported": False,
                          "scope": result["scope"], "pipeline_scope": "shared_pipeline",
                          "callables": result["callables"]},
            ))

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
        evidence={"python_files_scanned": len(paths), "source_shapes": shape_results,
                  **({"triton": triton_result} if triton_result else {}),
                  "source_scope": "declared code files and actual shared pipeline"
                  if resolved_submission is not None else "legacy adapter component",
                  "python_files": [str(path) for path in paths],
                  "code_quality_db": {
                      "ruleset_version": cq_db.get("ruleset_version"),
                      "hardware_profiles_count": len(cq_db.get("hardware_capabilities", {})),
                      "feature_rules_count": len(cq_db.get("feature_rules", {})),
                      "code_rules_count": len(cq_db.get("code_rules", [])),
                      "matched_rules": sorted({
                          d.code for d in diagnostics
                          if d.evidence.get("origin") == "hwkd_code_quality_db"
                      }),
                  }},
    )
