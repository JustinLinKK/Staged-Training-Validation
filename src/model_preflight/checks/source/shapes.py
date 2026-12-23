"""Bounded, import-free shape propagation over a deliberately small Python subset.

The adapter's factory, batch builder and path to the first forward are interpreted.
Unknown control flow or operations stop that scenario; they never become a pass.
Candidate Python, imports, descriptors and operator overloads are never executed.
"""

from __future__ import annotations

import ast
import copy
import math
import operator
import os
import posixpath
import symtable
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path, PurePosixPath
from typing import Any

from model_preflight.checks.source.fixtures import (
    ColumnNames,
    FixtureMetadata,
    FixtureUnavailable,
    TableMetadata,
)


class Unsupported(Exception):
    pass


@dataclass
class SetOrderRequired(Exception):
    index: int
    items: set[Any]


class RandomBranchRequired(Exception):
    pass


@dataclass
class RandomScalar:
    """An unresolved scalar draw, never a sampled number or a tensor dimension."""


@dataclass
class RandomPredicate:
    pass


@dataclass
class UnknownValue:
    reason: str
    value_type: type[Any] | None = None


class ColumnValues(UnknownValue):
    """Unresolved CSV values, retained through supported pure data preparation."""


class ColumnLength(UnknownValue):
    """Unresolved dataset row count; never a proven model dimension."""


class DatasetIndices(UnknownValue):
    """Unresolved indices from a pure, explicitly seeded dataset split."""


class DirectoryEntries(list[str]):
    """Declared directory names with a separately bounded iteration budget."""


@dataclass
class ShapeError(Exception):
    code: str
    message: str
    line: int


@dataclass
class Tensor:
    shape: tuple[int, ...]
    floating: bool | None = field(default=None, kw_only=True)
    strided: bool | None = field(default=None, kw_only=True)
    requires_grad: bool | None = field(default=None, kw_only=True)
    leaf: bool | None = field(default=None, kw_only=True)
    storage_size: int | None = field(default=None, kw_only=True)
    storage_offset: int | None = field(default=None, kw_only=True)


@dataclass
class IntegerTensor(Tensor):
    values: tuple[int, ...]
    valid: list[bool] = field(default_factory=lambda: [True])


@dataclass
class TensorDtype:
    floating: bool | None


@dataclass
class TensorGrad:
    """A tensor gradient flag whose Boolean value is not statically resolved."""


def dtype_floating(value: Any) -> bool | None:
    if isinstance(value, TensorDtype):
        return value.floating
    if isinstance(value, Symbol):
        if value.name in {"torch.float16", "torch.half", "torch.float32", "torch.float",
                          "torch.float64", "torch.double", "torch.bfloat16"}:
            return True
        if value.name in {"torch.int8", "torch.int16", "torch.int32", "torch.int64",
                          "torch.uint8", "torch.long", "torch.int", "torch.bool"}:
            return False
    return None


def tensor_device(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, Device):
        return (value.type in {"cpu", "cuda", "meta"} and (value.index is None
                or type(value.index) is int and 0 <= value.index <= 127))
    if isinstance(value, str):
        parts = value.split(":")
        return (parts[0] in {"cpu", "cuda", "meta"} and (len(parts) == 1 or len(parts) == 2
                and parts[1].isdigit() and len(parts[1]) <= 3 and int(parts[1]) <= 127))
    return (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Tensor)
            and value[1] == "device")


@dataclass
class BooleanMask(Tensor):
    pass


@dataclass
class ConstantIndex(Tensor):
    values: tuple[int, ...] | None


@dataclass
class PermutationIndex(Tensor):
    valid: list[bool] = field(default_factory=lambda: [True])


@dataclass
class ForwardResult(Exception):
    output: Any


@dataclass
class Reduction:
    values: Tensor


@dataclass
class Symbol:
    name: str


@dataclass
class Device:
    type: str
    index: int | None = None


@dataclass
class Layer:
    name: str
    args: list[Any]
    kwargs: dict[str, Any]
    training: bool = True


@dataclass
class Transform:
    name: str
    args: list[Any]
    kwargs: dict[str, Any]


@dataclass
class Instance:
    definition: ast.ClassDef
    fields: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] | None = None


@dataclass
class LocalFunction:
    definition: ast.FunctionDef | ast.Lambda
    environment: dict[str, Any]


@dataclass
class LocalClass:
    definition: ast.ClassDef
    environment: dict[str, Any]


class Interpreter:
    def __init__(self, tree: ast.Module, set_orders: tuple[tuple[Any, ...], ...] = (),
                 fixture_root: str | None = None, *, cuda_available: bool | None = True,
                 environment: dict[str, str] | None = None,
                 filesystem_mutated: bool = False) -> None:
        self.env: dict[str, Any] = {}
        self.environment = environment
        self.fixtures = FixtureMetadata(fixture_root)
        self.environment_mutated = False
        self.filesystem_mutated = filesystem_mutated
        self.steps = 0
        self.depth = 0
        self.operations = 0
        self.strided_views = False
        self.inference_mode_seen = False
        self.gradient_mutated = False
        self.target_model: Any = None
        self.stop_after_forward = True
        self.target_model_called = False
        self.cuda_available = cuda_available
        self.set_orders = set_orders
        self.set_iteration = 0
        self.class_values: dict[int, dict[str, Any]] = {}
        self.function_locals: dict[int, set[str]] = {}
        self.function_closures: list[bool] = []
        self.module_ready = False
        nodes = list(tree.body)
        for index, node in enumerate(nodes):
            self.tick()
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                self.env[node.name] = node
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.env[alias.asname or alias.name.split('.')[0]] = self.import_symbol(
                        alias.name if alias.asname else alias.name.split('.')[0]
                    )
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    self.env[alias.asname or alias.name] = self.import_symbol(
                        f"{node.module}.{alias.name}"
                    )
            elif isinstance(node, ast.Assign):
                value = self.expr(node.value, self.env)
                for target in node.targets:
                    if isinstance(target, (ast.Name, ast.Tuple, ast.List)):
                        self.assign(target, value, self.env)
                    elif ((isinstance(target, ast.Subscript)
                           and isinstance(owner := self.expr(target.value, self.env), Symbol)
                           and owner.name == "os.environ") or
                          (isinstance(target, ast.Attribute)
                           and isinstance(owner := self.expr(target, self.env), Symbol)
                           and owner.name in {
                               "torch.backends.cuda.matmul.allow_tf32",
                               "torch.backends.cudnn.allow_tf32", "torch.backends.cudnn.benchmark",
                               "torch.backends.cudnn.deterministic",
                               "PIL.ImageFile.LOAD_TRUNCATED_IMAGES",
                           })):
                        if isinstance(target, ast.Subscript):
                            self.assign(target, value, self.env)
                        continue
                    else:
                        raise Unsupported("module-level mutation")
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                self.expr(node.value, self.env)
            elif isinstance(node, ast.Try) and not node.finalbody and not node.orelse:
                if self.cpu_probe_try(node, self.env):
                    nodes[index + 1:index + 1] = node.body
                    continue
                # Optional imports do not select a branch on the analysis host.
                # Only side-effect-free fallback definitions are modeled; their
                # bindings remain unknown if the checked path actually uses them.
                if not all(isinstance(n, (ast.Import, ast.ImportFrom)) or (
                    isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                    and all(isinstance(t, ast.Name) for t in n.targets)
                ) for n in node.body):
                    raise Unsupported("module-level try effects")
                bindings = {a.asname or a.name.split('.')[0] for n in node.body
                            if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
                bindings.update(t.id for n in node.body if isinstance(n, ast.Assign)
                                for t in n.targets if isinstance(t, ast.Name))
                for handler in node.handlers:
                    if handler.name or handler.type is None or ast.unparse(handler.type) not in {
                        "ImportError", "ModuleNotFoundError", "Exception",
                    }:
                        raise Unsupported("optional import handler")
                    for fallback in handler.body:
                        if isinstance(fallback, (ast.ClassDef, ast.FunctionDef)):
                            if fallback.decorator_list or (
                                isinstance(fallback, ast.ClassDef)
                                and (fallback.bases or fallback.keywords)
                            ):
                                raise Unsupported("optional import definition effects")
                            definitions = fallback.body if isinstance(fallback, ast.ClassDef) \
                                else [fallback]
                            for definition in definitions:
                                if isinstance(definition, ast.FunctionDef):
                                    defaults = definition.args.defaults + [
                                        d for d in definition.args.kw_defaults if d is not None]
                                    if (definition.decorator_list or any(
                                        not isinstance(d, ast.Constant) for d in defaults
                                    ) or any(isinstance(n, ast.Call) for annotation in [
                                        definition.returns, *(a.annotation for a in
                                        definition.args.posonlyargs + definition.args.args
                                        + definition.args.kwonlyargs),
                                    ] if annotation is not None for n in ast.walk(annotation))):
                                        raise Unsupported("optional import definition effects")
                                elif not (isinstance(definition, ast.Pass) or
                                          isinstance(definition, ast.Expr) and
                                          isinstance(definition.value, ast.Constant)):
                                    raise Unsupported("optional import class effects")
                            bindings.add(fallback.name)
                        elif (isinstance(fallback, ast.Assign)
                              and isinstance(fallback.value, ast.Constant)
                              and all(isinstance(t, ast.Name) for t in fallback.targets)):
                            bindings.update(t.id for t in fallback.targets
                                            if isinstance(t, ast.Name))
                        elif not isinstance(fallback, ast.Pass):
                            raise Unsupported("optional import fallback effects")
                for name in bindings:
                    self.env[name] = UnknownValue(f"optional import binding {name}")
            elif (isinstance(node, ast.If) and ast.unparse(node.test) in {
                "__name__ == '__main__'", "'__main__' == __name__",
            }) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                continue
            elif isinstance(node, ast.If):
                branch = node.body if self.truth(self.expr(node.test, self.env)) else node.orelse
                nodes[index + 1:index + 1] = branch
            else:
                raise Unsupported("imperative module-level setup")

        self.module_ready = True

    def cpu_probe_try(self, node: ast.Try, env: dict[str, Any]) -> bool:
        if self.cuda_available is not False or node.finalbody or node.orelse:
            return False
        for statement in node.body:
            if isinstance(statement, ast.If):
                probe = statement.test
                # The CPU branch may select a literal device or flag. More
                # general code can raise into the handler and needs separate analysis.
                for fallback in statement.orelse:
                    if isinstance(fallback, ast.Return) or (
                        isinstance(fallback, ast.Assign)
                        and all(isinstance(target, ast.Name) for target in fallback.targets)
                    ):
                        value = fallback.value
                    elif isinstance(fallback, ast.Pass):
                        continue
                    else:
                        return False
                    if not isinstance(value, ast.Constant):
                        return False
            elif (isinstance(statement, ast.Assign)
                  and all(isinstance(target, ast.Name) for target in statement.targets)):
                probe = statement.value
            else:
                return False
            if not isinstance(probe, ast.Call) or probe.args or probe.keywords:
                return False
            function = self.expr(probe.func, env)
            if not isinstance(function, Symbol) or function.name != "torch.cuda.is_available":
                return False
        # Valid probes are false in CPU simulation, so these statements cannot
        # enter a GPU-only body or raise an exception requiring its handler.
        return True

    def missing_file_handler(self, node: ast.Try,
                             env: dict[str, Any]) -> list[ast.stmt] | None:
        if node.finalbody or node.orelse or not node.body:
            return None
        guard = node.body[0]
        if not isinstance(guard, ast.If) or guard.orelse or len(guard.body) != 1:
            return None
        raised = guard.body[0]
        if (not isinstance(raised, ast.Raise) or raised.cause is not None
                or not isinstance(raised.exc, ast.Call)
                or not isinstance(raised.exc.func, ast.Name)
                or raised.exc.func.id != "FileNotFoundError"
                or "FileNotFoundError" in env or raised.exc.keywords
                or len(raised.exc.args) > 1
                or any(not isinstance(arg, ast.Constant) or type(arg.value) is not str
                       for arg in raised.exc.args)):
            return None
        for handler in node.handlers:
            names = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            if (handler.name is not None or not names
                    or any(not isinstance(name, ast.Name) or name.id in env
                           or name.id not in {"FileNotFoundError", "OSError", "Exception",
                                              "BaseException", "RuntimeError"} for name in names)):
                return None
            if any(isinstance(name, ast.Name) and name.id != "RuntimeError" for name in names):
                return handler.body if self.truth(self.expr(guard.test, env)) else None
        return None

    def import_symbol(self, name: str) -> Symbol:
        return Symbol(name)

    def tick(self) -> None:
        self.steps += 1
        if self.steps > 10000 or self.depth > 30:
            raise Unsupported("source analysis budget exhausted")

    def ordered_items(self, value: Any) -> Any:
        if isinstance(value, IntegerTensor):
            value.valid[0] = False
        if isinstance(value, ColumnNames):
            return list(value.names)
        if isinstance(value, Layer) and value.name == "Sequential":
            return value.args
        if isinstance(value, Layer) and value.name == "ModuleList":
            items = value.kwargs.get("modules", value.args[0] if value.args else [])
            if not isinstance(items, (list, tuple)):
                raise Unsupported("ModuleList contents")
            return items
        if isinstance(value, dict):
            return list(value)
        if not isinstance(value, set):
            return value
        if len(value) > 5:
            raise Unsupported("set iteration budget")
        index = self.set_iteration
        self.set_iteration += 1
        if index >= len(self.set_orders):
            raise SetOrderRequired(index, value)
        items = self.set_orders[index]
        if set(items) != value:
            raise Unsupported("set changed between analysis paths")
        return items

    def class_fields(self, definition: ast.ClassDef) -> dict[str, Any]:
        if id(definition) not in self.class_values:
            values: dict[str, Any] = {}
            methods: dict[str, Any] = {}
            self.class_values[id(definition)] = values
            for node in definition.body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if not all(isinstance(target, ast.Name) for target in targets):
                        raise Unsupported("class-level mutation")
                    value = self.expr(node.value, self.env | methods | values)
                    for target in targets:
                        self.assign(target, value, values)
                elif isinstance(node, ast.FunctionDef):
                    methods[node.name] = node
                elif not (isinstance(node, (ast.FunctionDef, ast.Pass, ast.AnnAssign))
                          or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                    raise Unsupported("imperative class setup")
        return self.class_values[id(definition)]

    def assign(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, ast.Attribute):
            instance = self.expr(target.value, env)
            if not isinstance(instance, Instance):
                raise Unsupported("assignment to external object")
            if instance.environment is not None and (target.attr in instance.fields
                    or target.attr.startswith("_") or target.attr in {
                    "T_destination", "add_module", "apply", "bfloat16", "buffers",
                    "call_super_init",
                    "children", "compile", "cpu", "cuda", "double", "dump_patches", "eval",
                    "extra_repr", "float", "forward", "get_buffer", "get_extra_state",
                    "get_parameter", "get_submodule", "half", "ipu", "load_state_dict", "modules",
                    "mtia", "named_buffers", "named_children", "named_modules", "named_parameters",
                    "parameters", "register_backward_hook", "register_buffer",
                    "register_forward_hook",
                    "register_forward_pre_hook", "register_full_backward_hook",
                    "register_full_backward_pre_hook", "register_load_state_dict_post_hook",
                    "register_load_state_dict_pre_hook", "register_module", "register_parameter",
                    "register_state_dict_post_hook", "register_state_dict_pre_hook",
                    "requires_grad_", "set_extra_state", "set_submodule", "share_memory",
                    "state_dict", "to", "to_empty",
                    "train", "type", "xpu", "zero_grad",
                    } or any(
                    isinstance(m, ast.FunctionDef) and m.name == target.attr
                    for m in instance.definition.body)):
                raise Unsupported("local class method or internal attribute mutation")
            if any(isinstance(member, ast.FunctionDef) and member.name == target.attr
                   and any(isinstance(d, ast.Name) and d.id == "property"
                           for d in member.decorator_list)
                   for member in instance.definition.body):
                raise Unsupported("assignment to readonly property")
            instance.fields[target.attr] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list)):
            if len(target.elts) != len(value):
                raise Unsupported("unpacking length")
            for item, part in zip(target.elts, value, strict=True):
                self.assign(item, part, env)
        elif isinstance(target, ast.Subscript):
            owner = self.expr(target.value, env)
            if isinstance(owner, Symbol) and owner.name == "os.environ":
                key = self.expr(target.slice, env)
                if (type(key) is not str or not key or "=" in key or "\0" in key
                        or type(value) is not str or "\0" in value):
                    raise Unsupported("environment assignment requires valid strings")
                if self.environment is not None:
                    self.environment[key] = value
                if key == "MLEVOLVE_INPUT_DIR":
                    self.environment_mutated = True
                return
            if isinstance(owner, Tensor):
                if self.strided_views:
                    raise Unsupported("tensor mutation after as_strided requires alias analysis")
                index = self.expr(target.slice, env)
                self.gradient_mutated = True
                if isinstance(index, BooleanMask):
                    if not index.shape:
                        raise Unsupported("scalar boolean indexing")
                    if index.shape != owner.shape[:len(index.shape)]:
                        raise ShapeError("SHP003", "boolean mask does not match indexed dimensions",
                                         target.lineno)
                    if not (type(value) in {int, float, bool}
                            or isinstance(value, Tensor) and not value.shape):
                        raise Unsupported("boolean assignment selection length is data-dependent")
                    if isinstance(owner, IntegerTensor):
                        owner.valid[0] = False
                    if isinstance(owner, ConstantIndex):
                        owner.values = None
                    if isinstance(owner, PermutationIndex):
                        owner.valid[0] = False
                    return
                # Evaluate the owner and index only once, including candidate helper effects.
                indexed = ast.copy_location(ast.Subscript(
                    value=ast.Name(id="_assignment_owner", ctx=ast.Load()),
                    slice=ast.Name(id="_assignment_index", ctx=ast.Load()), ctx=ast.Load()), target)
                selected = self.expr(indexed, env | {
                    "_assignment_owner": owner, "_assignment_index": index})
                if isinstance(owner, IntegerTensor):
                    owner.valid[0] = False
                if isinstance(owner, ConstantIndex):
                    owner.values = None
                if isinstance(owner, PermutationIndex):
                    owner.valid[0] = False
                if isinstance(value, Tensor):
                    shape = value.shape
                    while len(shape) > len(selected.shape) and shape[0] == 1:
                        shape = shape[1:]
                    value = Tensor(shape)
                if self.broadcast(selected, value, target.lineno).shape != selected.shape:
                    raise ShapeError("SHP003", "assignment cannot broadcast to indexed shape",
                                     target.lineno)
                return
            if not isinstance(owner, dict):
                raise Unsupported("subscript assignment")
            owner[self.expr(target.slice, env)] = value
        else:
            raise Unsupported("assignment target")

    def block(self, nodes: list[ast.stmt], env: dict[str, Any]) -> tuple[bool, Any]:
        for node in nodes:
            self.tick()
            if isinstance(node, ast.Return):
                return True, self.expr(node.value, env) if node.value else None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    env[alias.asname or alias.name.split('.')[0]] = self.import_symbol(
                        alias.name if alias.asname else alias.name.split('.')[0]
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level or any(alias.name == '*' for alias in node.names):
                    raise Unsupported("relative or wildcard import")
                for alias in node.names:
                    env[alias.asname or alias.name] = self.import_symbol(
                        f"{node.module}.{alias.name}")
            elif isinstance(node, ast.Assign):
                value = self.expr(node.value, env)
                for target in node.targets:
                    self.assign(target, value, env)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                self.assign(node.target, self.expr(node.value, env), env)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                previous = self.expr(node.target, env)
                if isinstance(previous, Tensor) and isinstance(
                    node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
                ):
                    if self.strided_views:
                        raise Unsupported(
                            "tensor mutation after as_strided requires alias analysis")
                    if isinstance(previous, IntegerTensor):
                        previous.valid[0] = False
                    if isinstance(previous, ConstantIndex):
                        previous.values = None
                    if isinstance(previous, PermutationIndex):
                        previous.valid[0] = False
                    value = self.broadcast(previous, self.expr(node.value, env), node.lineno)
                    if value.shape != previous.shape:
                        raise ShapeError("SHP003", "in-place operation cannot expand tensor shape",
                                         node.lineno)
                    self.gradient_mutated = True
                    continue
                if type(previous) not in {int, float}:
                    raise Unsupported("in-place mutation requires value semantics")
                expression = ast.copy_location(ast.BinOp(
                    left=node.target, op=node.op, right=node.value), node)
                value = self.expr(expression, env)
                if type(value) not in {int, float}:
                    raise Unsupported("in-place mutation requires value semantics")
                self.assign(node.target, value, env)
            elif isinstance(node, ast.If):
                returned, result = self.block(
                    node.body if self.truth(self.expr(node.test, env)) else node.orelse, env
                )
                if returned:
                    return True, result
            elif isinstance(node, ast.Try) and self.cpu_probe_try(node, env):
                returned, result = self.block(node.body, env)
                if returned:
                    return True, result
            elif isinstance(node, ast.Try):
                handler = self.missing_file_handler(node, env)
                if handler is None:
                    raise Unsupported(f"statement Try at line {node.lineno}")
                returned, result = self.block(handler, env)
                if returned:
                    return True, result
            elif isinstance(node, ast.While):
                while self.truth(self.expr(node.test, env)):
                    self.tick()
                    returned, result = self.block(node.body, env)
                    if returned:
                        return True, result
                returned, result = self.block(node.orelse, env)
                if returned:
                    return True, result
            elif isinstance(node, ast.For):
                if (isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Call)
                        and not node.iter.args and not node.iter.keywords and not node.orelse
                        and isinstance(node.iter.func, ast.Attribute)
                        and node.iter.func.attr == "parameters"
                        and all(isinstance(statement, ast.Assign)
                                and isinstance(statement.value, ast.Constant)
                                and type(statement.value.value) is bool
                                and all(isinstance(target, ast.Attribute)
                                        and isinstance(target.value, ast.Name)
                                        and target.value.id == node.target.id
                                        and target.attr == "requires_grad"
                                        for target in statement.targets)
                                for statement in node.body)):
                    method = self.expr(node.iter.func, env)
                    if (isinstance(method, tuple) and len(method) == 2
                            and isinstance(method[0], (Instance, Layer))
                            and method[1] == "parameters"):
                        continue  # Freezing registered parameters does not change shapes.
                items = self.ordered_items(self.expr(node.iter, env))
                if isinstance(items, Tensor) and items.shape and items.shape[0] <= 256:
                    if isinstance(items, PermutationIndex):
                        items.valid[0] = False
                    items = [Tensor(items.shape[1:]) for _ in range(items.shape[0])]
                if (not isinstance(items, (list, tuple, zip))
                        or isinstance(items, (list, tuple)) and len(items) > 256
                        and not isinstance(items, DirectoryEntries)):
                    raise Unsupported("loop iterable")
                for index, item in enumerate(items):
                    if index >= 256:
                        raise Unsupported("loop iteration budget")
                    self.assign(node.target, item, env)
                    returned, result = self.block(node.body, env)
                    if returned:
                        return True, result
                returned, result = self.block(node.orelse, env)
                if returned:
                    return True, result
            elif isinstance(node, ast.Expr):
                # nn.Module initialization has no shape effects.
                if ast.unparse(node.value) == "super().__init__()":
                    continue
                self.expr(node.value, env)
            elif isinstance(node, ast.FunctionDef) and not node.decorator_list:
                defaults = node.args.defaults + [
                    d for d in node.args.kw_defaults if d is not None]
                if any(not isinstance(default, ast.Constant) for default in defaults):
                    raise Unsupported("local function defaults require immutable constants")
                env[node.name] = LocalFunction(node, env)
            elif isinstance(node, ast.ClassDef):
                if (not self.module_ready or not self.function_closures
                        or self.function_closures[-1]):
                    raise Unsupported("local class inside a closure")
                if node.decorator_list or node.keywords or len(node.bases) != 1:
                    raise Unsupported("local class definition effects")
                base = self.expr(node.bases[0], env)
                if not isinstance(base, Symbol) or base.name != "torch.nn.Module":
                    raise Unsupported("local class base")
                for item in ast.walk(node):
                    name = (item.id if isinstance(item, ast.Name) else
                            item.arg if isinstance(item, ast.arg) else
                            item.attr if isinstance(item, ast.Attribute) else "")
                    if name == "__class__" or name.startswith("__") and not name.endswith("__"):
                        raise Unsupported("local class private name mangling")
                method_names: set[str] = set()
                for member in node.body:
                    if isinstance(member, ast.FunctionDef):
                        if (member.name in method_names or member.name not in {
                                "__init__", "forward", "forward_features"}):
                            raise Unsupported("local class special or repeated method")
                        method_names.add(member.name)
                        if member.name == "__init__" and (
                                "super" in env or not member.body
                                or ast.unparse(member.body[0]) != "super().__init__()"
                                or sum(isinstance(n, ast.Call) and ast.unparse(n) ==
                                       "super().__init__()" for n in ast.walk(member)) != 1):
                            raise Unsupported("local class initialization")
                        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                              ast.ClassDef, ast.Lambda, ast.Global, ast.Nonlocal))
                               for n in ast.walk(member) if n is not member):
                            raise Unsupported("local class method nested or redirected scope")
                        if member.name != "__init__" and any(
                                isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                                and n.func.id == "super" for n in ast.walk(member)):
                            raise Unsupported("local class super call outside initialization")
                        defaults = member.args.defaults + [
                            d for d in member.args.kw_defaults if d is not None]
                        parameters = member.args.posonlyargs + member.args.args \
                            + member.args.kwonlyargs + [p for p in
                                [member.args.vararg, member.args.kwarg] if p is not None]
                        if (member.decorator_list or member.returns is not None
                                or any(p.annotation is not None for p in parameters)
                                or any(not isinstance(d, ast.Constant) for d in defaults)):
                            raise Unsupported("local class method definition effects")
                    elif not (isinstance(member, ast.Pass) or isinstance(member, ast.Expr)
                              and isinstance(member.value, ast.Constant)):
                        raise Unsupported("local class body effects")
                env[node.name] = LocalClass(node, env)
            elif isinstance(node, ast.With):
                for item in node.items:
                    call = item.context_expr
                    if item.optional_vars is not None or not isinstance(call, ast.Call):
                        raise Unsupported("context manager")
                    function = self.expr(call.func, env)
                    if isinstance(function, Symbol) and function.name == "torch.set_grad_enabled":
                        if (len(call.args) != 1 or call.keywords
                                or not self.grad_mode_condition(call.args[0], env)):
                            raise Unsupported("gradient context condition")
                        continue
                    if not isinstance(function, Symbol) or function.name not in {
                        "torch.no_grad", "torch.enable_grad", "torch.inference_mode",
                    } or call.args or call.keywords:
                        raise Unsupported("context manager")
                    if function.name == "torch.inference_mode":
                        self.inference_mode_seen = True
                returned, result = self.block(node.body, env)
                if returned:
                    return True, result
            elif not isinstance(node, ast.Pass):
                raise Unsupported(f"statement {type(node).__name__} at line {node.lineno}")
        return False, None

    def grad_mode_condition(self, node: ast.AST, env: dict[str, Any]) -> bool:
        """Recognize pure boolean metadata without claiming a particular gradient mode."""
        if isinstance(node, ast.Constant):
            return type(node.value) is bool
        if isinstance(node, ast.BoolOp):
            return all(self.grad_mode_condition(value, env) for value in node.values)
        if not isinstance(node, ast.Call) or node.keywords:
            return False
        if any(not isinstance(part, (ast.Name, ast.Attribute, ast.Load))
               for part in ast.walk(node.func)):
            return False
        function = self.expr(node.func, env)
        if not isinstance(function, Symbol):
            return False
        if function.name == "torch.is_grad_enabled":
            return not node.args
        if function.name != "any" or len(node.args) != 1:
            return False
        generator = node.args[0]
        if not isinstance(generator, ast.GeneratorExp) or len(generator.generators) != 1:
            return False
        iterator = generator.generators[0]
        if (iterator.is_async or iterator.ifs or not isinstance(iterator.target, ast.Name)
                or not isinstance(generator.elt, ast.Attribute)
                or generator.elt.attr != "requires_grad"
                or not isinstance(generator.elt.value, ast.Name)
                or generator.elt.value.id != iterator.target.id
                or not isinstance(iterator.iter, ast.Call)
                or iterator.iter.args or iterator.iter.keywords):
            return False
        if any(not isinstance(part, (ast.Name, ast.Attribute, ast.Load))
               for part in ast.walk(iterator.iter.func)):
            return False
        method = self.expr(iterator.iter.func, env)
        return (isinstance(method, tuple) and len(method) == 2
                and isinstance(method[0], (Instance, Layer)) and method[1] == "parameters")

    def readonly_module_property(self, owner: Instance, getter: ast.FunctionDef,
                                 args: list[Any], kwargs: dict[str, Any]) -> Any:
        parameters = getter.args.posonlyargs + getter.args.args
        definitions = [member for member in owner.definition.body
                       if isinstance(member, ast.FunctionDef) and member.name == getter.name]
        if (args or kwargs or owner.environment is not None or len(definitions) != 1
                or "property" in self.env or "property" in self.class_fields(owner.definition)
                or any(isinstance(member, ast.FunctionDef) and member.name == "property"
                       for member in owner.definition.body)
                or any(isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                       and node.value.id == getter.name
                       for member in owner.definition.body if isinstance(member, ast.FunctionDef)
                       for decorator in member.decorator_list for node in ast.walk(decorator))
                or len(parameters) != 1 or parameters[0].annotation is not None
                or getter.args.vararg or getter.args.kwarg or getter.args.kwonlyargs
                or getter.args.defaults or getter.returns is not None
                or len(getter.body) != 1 or not isinstance(getter.body[0], ast.Return)):
            raise Unsupported("readonly module property definition")
        expression = getter.body[0].value
        if (not isinstance(expression, ast.Call) or expression.keywords
                or len(expression.args) != 1
                or not isinstance(expression.args[0], (ast.List, ast.Tuple))
                or not 1 <= len(expression.args[0].elts) <= 256):
            raise Unsupported("readonly module property expression")
        if any(not isinstance(part, (ast.Name, ast.Attribute, ast.Load))
               for part in ast.walk(expression.func)):
            raise Unsupported("readonly module property factory expression")
        factory = self.expr(expression.func, self.env)
        if not isinstance(factory, Symbol) or factory.name != "torch.nn.ModuleList":
            raise Unsupported("readonly module property factory")
        items = []
        for item in expression.args[0].elts:
            if (not isinstance(item, ast.Subscript) or not isinstance(item.value, ast.Attribute)
                    or not isinstance(item.value.value, ast.Name)
                    or item.value.value.id != parameters[0].arg
                    or not isinstance(item.slice, ast.Slice)):
                raise Unsupported("readonly module property view")
            for bound in (item.slice.lower, item.slice.upper, item.slice.step):
                if bound is not None and not (
                        isinstance(bound, ast.Constant) and type(bound.value) in {int, type(None)}
                        or isinstance(bound, ast.UnaryOp) and isinstance(bound.op, ast.USub)
                        and isinstance(bound.operand, ast.Constant)
                        and type(bound.operand.value) is int):
                    raise Unsupported("readonly module property slice")
            module = owner.fields.get(item.value.attr)
            if not isinstance(module, Layer) or module.name != "Sequential":
                raise Unsupported("readonly module property owner")
            items.append(self.expr(item, {parameters[0].arg: owner}))
        return Layer("ModuleList", [items], {})

    def function(self, node: ast.FunctionDef | ast.Lambda, args: list[Any], kwargs: dict[str, Any],
                 scope: dict[str, Any] | None = None) -> Any:
        if isinstance(node, ast.FunctionDef) and node.decorator_list and \
                [ast.unparse(d) for d in node.decorator_list] != \
                ['staticmethod']:
            raise Unsupported("decorated function")
        if any(isinstance(n, (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom))
               for n in ast.walk(node)):
            raise Unsupported("redirected or generator function scope")
        self.depth += 1
        self.function_closures.append(scope is not None)
        try:
            env = dict(self.env if scope is None else scope)
            if id(node) not in self.function_locals:
                symbols = symtable.symtable(ast.unparse(node), "<source>", "exec").get_children()[0]
                self.function_locals[id(node)] = {
                    symbol.get_name() for symbol in symbols.get_symbols() if symbol.is_local()}
            if (scope is not None and isinstance(node, ast.FunctionDef) and node.name == "__init__"
                    and "super" in self.function_locals[id(node)]):
                raise Unsupported("local class shadowed initialization")
            for name in self.function_locals[id(node)]:
                env[name] = UnknownValue(f"unbound local name {name}")
            parameters = node.args.posonlyargs + node.args.args
            if len(args) > len(parameters) and node.args.vararg is None:
                raise Unsupported("variadic positional arguments")
            if node.args.vararg is not None:
                if any(not isinstance(default, ast.Constant) for default in
                       node.args.defaults + [d for d in node.args.kw_defaults if d is not None]):
                    raise Unsupported("variadic function defaults require immutable constants")
                env[node.args.vararg.arg] = tuple(args[len(parameters):])
            defaults = dict(zip(
                [p.arg for p in parameters[len(parameters) - len(node.args.defaults):]],
                node.args.defaults, strict=True,
            ))
            remaining = dict(kwargs)
            for index, param in enumerate(parameters):
                if index < len(args):
                    if param not in node.args.posonlyargs and param.arg in remaining:
                        raise Unsupported("multiple values for argument")
                    env[param.arg] = args[index]
                elif param not in node.args.posonlyargs and param.arg in remaining:
                    env[param.arg] = remaining.pop(param.arg)
                elif param.arg in defaults:
                    env[param.arg] = self.expr(defaults[param.arg], self.env)
                else:
                    raise Unsupported(f"missing argument {param.arg}")
            for param, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                if param.arg in remaining:
                    env[param.arg] = remaining.pop(param.arg)
                elif default is not None:
                    env[param.arg] = self.expr(default, self.env)
                else:
                    raise Unsupported(f"missing argument {param.arg}")
            if node.args.kwarg:
                env[node.args.kwarg.arg] = remaining
            elif remaining:
                raise Unsupported("unexpected keyword arguments")
            return self.expr(node.body, env) if isinstance(node, ast.Lambda) \
                else self.block(node.body, env)[1]
        finally:
            self.function_closures.pop()
            self.depth -= 1

    def truth(self, value: Any) -> bool:
        if isinstance(value, (bool, int, float, str, tuple, list, dict, set)) or value is None:
            return bool(value)
        raise Unsupported("data-dependent condition")

    def expr(self, node: ast.AST, env: dict[str, Any]) -> Any:
        self.tick()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Lambda):
            defaults = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
            if any(not isinstance(default, ast.Constant) for default in defaults):
                raise Unsupported("lambda defaults require immutable constants")
            return LocalFunction(node, env)
        if isinstance(node, ast.Name):
            if node.id in env:
                if isinstance(env[node.id], UnknownValue):
                    raise Unsupported(env[node.id].reason)
                return env[node.id]
            if node.id in {"dict", "int", "float", "tuple", "list", "len", "isinstance",
                           "min", "max", "bool", "set", "sorted", "range", "any", "all",
                           "sum", "enumerate", "str", "print", "getattr", "zip"}:
                return Symbol(node.id)
            raise Unsupported(f"unresolved name {node.id}")
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    parts.append(part.value)
                elif isinstance(part, ast.FormattedValue) and part.format_spec is None:
                    value = self.expr(part.value, env)
                    if type(value) not in {str, int, float, bool, type(None)}:
                        raise Unsupported("formatted value requires a primitive constant")
                    if part.conversion in {-1, 115}:
                        parts.append(str(value))
                    elif part.conversion == 114:
                        parts.append(repr(value))
                    elif part.conversion == 97:
                        parts.append(ascii(value))
                    else:
                        raise Unsupported("formatted value conversion")
                else:
                    raise Unsupported("formatted string specification")
                if sum(map(len, parts)) > 10000:
                    raise Unsupported("formatted string budget")
            return ''.join(parts)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            values: list[Any] = []
            for item in node.elts:
                if isinstance(item, ast.Starred):
                    expanded = self.expr(item.value, env)
                    if not isinstance(expanded, (list, tuple)):
                        raise Unsupported("expanded sequence")
                    values.extend(expanded)
                else:
                    values.append(self.expr(item, env))
            if isinstance(node, ast.Set):
                return set(values)
            return tuple(values) if isinstance(node, ast.Tuple) else values
        if isinstance(node, ast.Dict):
            mapping: dict[Any, Any] = {}
            for key, value in zip(node.keys, node.values, strict=True):
                if key is None:
                    expanded = self.expr(value, env)
                    if not isinstance(expanded, dict):
                        raise Unsupported("dictionary expansion")
                    mapping.update(expanded)
                else:
                    mapping[self.expr(key, env)] = self.expr(value, env)
            return mapping
        if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.DictComp)) \
                and 1 <= len(node.generators) <= 4:
            result: list[Any] = []

            def expand(index: int, scope: dict[str, Any]) -> None:
                generator = node.generators[index]
                items = self.ordered_items(self.expr(generator.iter, scope))
                if isinstance(items, Tensor) and items.shape and items.shape[0] <= 256:
                    if isinstance(items, PermutationIndex):
                        items.valid[0] = False
                    items = [Tensor(items.shape[1:]) for _ in range(items.shape[0])]
                if (generator.is_async or not isinstance(items, (list, tuple, zip))
                        or isinstance(items, (list, tuple)) and len(items) > 256):
                    raise Unsupported("comprehension iterable")
                local = dict(scope)
                for item in items:
                    self.tick()
                    self.assign(generator.target, item, local)
                    if not all(self.truth(self.expr(test, local)) for test in generator.ifs):
                        continue
                    if index + 1 < len(node.generators):
                        expand(index + 1, local)
                    else:
                        if len(result) >= 256:
                            raise Unsupported("comprehension result budget")
                        result.append((self.expr(node.key, local), self.expr(node.value, local))
                                      if isinstance(node, ast.DictComp)
                                      else self.expr(node.elt, local))

            expand(0, env)
            return dict(result) if isinstance(node, ast.DictComp) else result
        if isinstance(node, ast.Attribute):
            value = self.expr(node.value, env)
            if isinstance(value, ColumnValues):
                if node.attr == "values":
                    return value
                if node.attr == "astype":
                    return value, node.attr
            if isinstance(value, UnknownValue):
                raise Unsupported(value.reason)
            if isinstance(value, TableMetadata):
                if node.attr == "columns":
                    return value.columns
                if node.attr == "shape":
                    return (UnknownValue("CSV row count requires runtime data"),
                            len(value.columns.names))
            if (isinstance(value, PurePosixPath)
                    and node.attr in {"parent", "name", "stem", "suffix"}):
                return getattr(value, node.attr)
            if isinstance(value, Symbol):
                if value.name == "torch.finfo.result" and node.attr not in {
                    "min", "max", "eps", "tiny", "smallest_normal",
                }:
                    raise Unsupported("floating-point metadata attribute")
                return Symbol(f"{value.name}.{node.attr}")
            if isinstance(value, TensorDtype):
                if node.attr == "is_floating_point" and value.floating is not None:
                    return value.floating
                raise Unsupported("unresolved tensor dtype attribute")
            if isinstance(value, Instance):
                if node.attr in value.fields:
                    return value.fields[node.attr]
                attributes = self.class_fields(value.definition)
                if node.attr in attributes:
                    attribute = attributes[node.attr]
                    if not isinstance(attribute, ast.FunctionDef):
                        return attribute
                else:
                    attribute = next((method for method in value.definition.body
                                      if isinstance(method, ast.FunctionDef)
                                      and method.name == node.attr), None)
                if isinstance(attribute, ast.FunctionDef):
                    if attribute.decorator_list:
                        if [ast.unparse(d) for d in attribute.decorator_list] == ['staticmethod']:
                            return attribute
                        if [ast.unparse(d) for d in attribute.decorator_list] == ['property']:
                            return self.call((value, attribute), [], {}, node.lineno)
                        raise Unsupported("decorated method")
                    return value, attribute
            if isinstance(value, ast.ClassDef):
                attributes = self.class_fields(value)
                if node.attr in attributes:
                    return attributes[node.attr]
                for method in value.body:
                    if (isinstance(method, ast.FunctionDef) and method.name == node.attr
                            and [ast.unparse(d) for d in method.decorator_list]
                                == ['staticmethod']):
                        return method
            if isinstance(value, Reduction) and node.attr == "values":
                return value.values
            if isinstance(value, Device) and node.attr in {"type", "index"}:
                return getattr(value, node.attr)
            if (isinstance(value, Layer) and (value.name.startswith(
                    ("timm.EfficientNet.", "timm.DinoV3.", "timm.ViT."))
                    or value.kwargs.get("_timm_children")) and node.attr != "parameters"):
                raise Unsupported("timm child module attributes require further analysis")
            if isinstance(value, Layer) and node.attr == "training":
                return value.training
            if isinstance(value, Layer) and value.name == "Conv2d" and node.attr == "weight":
                names = ("in_channels", "out_channels", "kernel_size", "stride", "padding",
                         "dilation", "groups")
                options = dict(zip(names, value.args, strict=False)) | value.kwargs
                inputs, outputs, kernel = (options.get(name) for name in names[:3])
                groups = options.get("groups", 1)
                kernel = (kernel, kernel) if type(kernel) is int else kernel
                if (type(inputs) is not int or type(outputs) is not int or type(groups) is not int
                        or min(inputs, outputs, groups) <= 0 or inputs % groups or outputs % groups
                        or not isinstance(kernel, (tuple, list)) or len(kernel) != 2
                        or any(type(size) is not int or size <= 0 for size in kernel)):
                    raise Unsupported("convolution weight metadata")
                return Tensor((outputs, inputs // groups, *kernel))
            if isinstance(value, Layer) and value.name in {"Embedding", "Linear"}:
                parameters = (("num_embeddings", "embedding_dim") if value.name == "Embedding"
                              else ("in_features", "out_features"))
                if value.name == "Linear" and node.attr == "bias":
                    linear_names = ("in_features", "out_features", "bias", "device", "dtype")
                    width = value.kwargs.get("out_features", value.args[1]
                                             if len(value.args) > 1 else None)
                    bias = value.kwargs.get("bias", value.args[2] if len(value.args) > 2 else True)
                    if (len(value.args) > len(linear_names)
                            or value.kwargs.keys() - set(linear_names)
                            or set(linear_names[:len(value.args)]) & value.kwargs.keys()
                            or type(width) is not int or width < 0 or type(bias) is not bool):
                        raise Unsupported("linear bias metadata")
                    return Tensor((width,)) if bias else None
                if value.name == "Embedding" and node.attr == "weight":
                    rows, columns = (value.kwargs.get(
                        name, value.args[i] if len(value.args) > i else None)
                        for i, name in enumerate(parameters))
                    weight = value.kwargs.get("_weight", value.args[7] if len(value.args) > 7
                                              else None)
                    if (weight is not None or type(rows) is not int or type(columns) is not int
                            or rows < 0 or columns < 0):
                        raise Unsupported("embedding weight metadata")
                    return Tensor((rows, columns))
                if node.attr in parameters:
                    index = parameters.index(node.attr)
                    dimension = value.kwargs.get(
                        node.attr, value.args[index] if len(value.args) > index else None)
                    if type(dimension) is not int or dimension < 0:
                        raise Unsupported("layer dimension metadata")
                    return dimension
            if isinstance(value, Tensor):
                if (isinstance(value, IntegerTensor) and node.attr not in {
                    "dtype", "shape", "ndim", "device", "expand", "prod", "item",
                    "size", "dim", "numel",
                }):
                    value.valid[0] = False
                if node.attr == "dtype":
                    return TensorDtype(value.floating)
                if node.attr == "requires_grad":
                    if value.strided is not True:
                        return UnknownValue("tensor gradient flag needs ordinary strided metadata")
                    return (False if value.floating is False else value.requires_grad
                            if value.requires_grad is not None and not self.gradient_mutated
                            else TensorGrad())
                if node.attr == "shape":
                    return value.shape
                if node.attr == "ndim":
                    return len(value.shape)
            return value, node.attr
        if isinstance(node, ast.Subscript):
            value = self.expr(node.value, env)
            index = self.expr(node.slice, env)
            if isinstance(value, ColumnValues):
                if isinstance(index, DatasetIndices):
                    return ColumnValues(value.reason)
                raise Unsupported(value.reason)
            if isinstance(value, Symbol) and value.name == "os.environ":
                return self.call(Symbol("os.environ.get"), [index], {}, node.lineno)
            if isinstance(value, Reduction):
                if type(index) is not int:
                    raise Unsupported("reduction result index requires an integer")
                if not -2 <= index < 2:
                    raise ShapeError("SHP001", "reduction result index is outside the pair",
                                     node.lineno)
                return value.values if index in {0, -2} else Tensor(
                    value.values.shape, floating=False)
            if isinstance(value, TableMetadata):
                if isinstance(index, str) and index in value.columns.names:
                    return ColumnValues("CSV row values require runtime data")
                if (isinstance(index, list)
                        and all(isinstance(c, str) and c in value.columns.names for c in index)):
                    return TableMetadata(ColumnNames(tuple(index)))
                raise Unsupported("CSV row values require runtime data")
            if isinstance(value, ColumnNames):
                if isinstance(index, slice):
                    return ColumnNames(value.names[index])
                if type(index) is int:
                    return value.names[index]
                raise Unsupported("CSV column indexing")
            if isinstance(value, Tensor):
                if isinstance(index, PermutationIndex):
                    if not index.valid[0]:
                        raise Unsupported("permutation index was mutated or passed to a call")
                    if not value.shape or index.shape[0] > value.shape[0]:
                        raise ShapeError("SHP001", "permutation exceeds indexed dimension",
                                         node.lineno)
                    return Tensor(index.shape + value.shape[1:], floating=value.floating)
                indices = index if isinstance(index, tuple) else (index,)
                if any(isinstance(i, ConstantIndex) and i.values is None for i in indices):
                    raise Unsupported("tensor index values are unresolved")
                indices = tuple(i.values if isinstance(i, ConstantIndex) else i for i in indices)
                shape = list(value.shape)
                result = []
                dimension = 0
                if any(i is Ellipsis for i in indices):
                    if sum(i is Ellipsis for i in indices) != 1:
                        raise Unsupported("multiple ellipses")
                    missing = len(shape) - sum(i is not None and i is not Ellipsis for i in indices)
                    if missing < 0:
                        raise Unsupported("too many tensor indices")
                    indices = tuple(part for i in indices
                                    for part in ([slice(None)] * missing if i is Ellipsis else [i]))
                advanced = [j for j, item in enumerate(indices) if isinstance(item, (list, tuple))]
                advanced_shape: tuple[int, ...] | None = None
                if advanced:
                    if any(not isinstance(i, (int, list, tuple))
                           for i in indices[advanced[0]:advanced[-1] + 1]):
                        raise Unsupported("separated advanced indices")
                    for j in advanced:
                        current = (len(indices[j]),)
                        advanced_shape = current if advanced_shape is None else self.broadcast(
                            Tensor(advanced_shape), Tensor(current), node.lineno).shape
                for item in indices:
                    if item is None:
                        result.append(1)
                        continue
                    size = shape[dimension]
                    if isinstance(item, slice):
                        result.append(len(range(*item.indices(size))))
                    elif isinstance(item, (list, tuple)) and all(
                        type(i) is int and -size <= i < size for i in item
                    ):
                        if advanced_shape is not None:
                            result.extend(advanced_shape)
                            advanced_shape = None
                    elif type(item) is int and not -size <= item < size:
                        raise ShapeError("SHP001", "tensor index is outside the dimension",
                                         node.lineno)
                    elif type(item) is not int:
                        raise Unsupported("tensor indexing")
                    dimension += 1
                selected_shape = tuple(result + shape[dimension:])
                if (isinstance(value, IntegerTensor) and value.valid[0]
                        and type(index) is int and value.shape):
                    width = math.prod(value.shape[1:])
                    start = (index % value.shape[0]) * width
                    return IntegerTensor(selected_shape, value.values[start:start + width],
                                         value.valid, floating=False)
                if isinstance(value, IntegerTensor):
                    value.valid[0] = False
                if isinstance(value, PermutationIndex):
                    value.valid[0] = False
                return Tensor(selected_shape, floating=value.floating, strided=value.strided,
                              requires_grad=False if value.requires_grad is False else None,
                              leaf=True if value.requires_grad is False else None)
            if isinstance(value, Layer) and value.name == "ModuleList":
                items = self.ordered_items(value)
                if isinstance(index, slice):
                    return Layer("ModuleList", [items[index]], {})
                value = items
            if isinstance(value, Layer) and value.name == "Sequential":
                if isinstance(index, slice):
                    return Layer("Sequential", value.args[index], {})
                if isinstance(index, int) and not -len(value.args) <= index < len(value.args):
                    raise ShapeError("SHP001", "Sequential index is outside the module list",
                                     node.lineno)
                return value.args[index]
            if isinstance(value, (tuple, list, dict)):
                selected = value[index]
                if isinstance(selected, UnknownValue):
                    raise Unsupported(selected.reason)
                return selected
        if isinstance(node, ast.Slice):
            return slice(*(self.expr(v, env) if v is not None else None
                           for v in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.UnaryOp):
            value = self.expr(node.operand, env)
            if isinstance(node.op, ast.Not):
                return not self.truth(value)
            if isinstance(value, Tensor) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert)):
                if isinstance(value, BooleanMask) and not isinstance(node.op, ast.Invert):
                    raise Unsupported("unary arithmetic on boolean tensor")
                if isinstance(value, IntegerTensor):
                    return Tensor(value.shape)
                if isinstance(value, PermutationIndex):
                    return Tensor(value.shape, floating=False)
                if isinstance(value, ConstantIndex):
                    if value.values is not None and isinstance(node.op, (ast.USub, ast.UAdd)):
                        sign = -1 if isinstance(node.op, ast.USub) else 1
                        return ConstantIndex(value.shape,
                                             tuple(sign * item for item in value.values))
                    return Tensor(value.shape)
                return value
            if isinstance(node.op, ast.USub) and isinstance(value, (int, float)):
                return -value
        if isinstance(node, ast.BoolOp):
            value = self.expr(node.values[0], env)
            for part in node.values[1:]:
                if self.truth(value) == isinstance(node.op, ast.Or):
                    return value
                value = self.expr(part, env)
            return value
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.truth(self.expr(node.test, env))
                             else node.orelse, env)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = self.expr(node.left, env), self.expr(node.comparators[0], env)
            if isinstance(left, RandomScalar) or isinstance(right, RandomScalar):
                if (isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                        and all(isinstance(value, RandomScalar) or type(value) in {int, float}
                                and -1e100 <= value <= 1e100 for value in (left, right))):
                    return RandomPredicate()
                raise Unsupported("random scalar comparison")
            for operand in (left, right):
                if isinstance(operand, UnknownValue):
                    raise Unsupported(operand.reason)
            if (isinstance(left, Tensor) or isinstance(right, Tensor)) and isinstance(
                node.ops[0], (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
            ):
                return BooleanMask(self.broadcast(left, right, node.lineno).shape, floating=False)
            if isinstance(node.ops[0], (ast.Is, ast.IsNot)) and right is None:
                return (left is None) == isinstance(node.ops[0], ast.Is)
            if (isinstance(node.ops[0], (ast.In, ast.NotIn)) and isinstance(left, str)
                    and isinstance(right, ColumnNames)):
                return (left in right.names) == isinstance(node.ops[0], ast.In)
            if isinstance(node.ops[0], (ast.In, ast.NotIn)) and isinstance(left, (str, int)) \
                    and isinstance(right, (dict, tuple, list, set)):
                return (left in right) == isinstance(node.ops[0], ast.In)
            if isinstance(left, (int, float, str, tuple, list)) and isinstance(right, type(left)):
                if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)) and any(
                    not isinstance(item, (int, str, float, bool)) for item in [*left, *right]
                ):
                    raise Unsupported("comparison of non-scalar sequence elements")
                comparisons = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
                               ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
                compare = comparisons.get(type(node.ops[0]))
                if compare:
                    return compare(left, right)
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left, env), self.expr(node.right, env)
            if isinstance(left, RandomScalar) or isinstance(right, RandomScalar):
                if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                    raise Unsupported("random scalar arithmetic")
                if isinstance(left, Tensor) or isinstance(right, Tensor):
                    return self.broadcast(left, right, node.lineno)
                if all(isinstance(value, RandomScalar) or type(value) in {int, float}
                       and -1e100 <= value <= 1e100 for value in (left, right)):
                    return RandomScalar()
                raise Unsupported("random scalar arithmetic operand")
            if (isinstance(node.op, ast.Div) and isinstance(left, PurePosixPath)
                    and isinstance(right, (str, PurePosixPath))):
                return left / right
            if isinstance(left, Tensor) or isinstance(right, Tensor):
                if isinstance(node.op, ast.MatMult):
                    return self.matmul(left, right, node.lineno)
                arithmetic = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
                operation = arithmetic.get(type(node.op))
                if operation and ((isinstance(left, ConstantIndex) and type(right) is int)
                                  or (type(left) is int and isinstance(right, ConstantIndex))):
                    index_tensor = left if isinstance(left, ConstantIndex) else right
                    if isinstance(index_tensor, ConstantIndex) and index_tensor.values is not None:
                        index_values = tuple(operation(item, right) if index_tensor is left
                                             else operation(left, item)
                                             for item in index_tensor.values)
                        if all(abs(item) <= 10**9 for item in index_values):
                            return ConstantIndex(index_tensor.shape, index_values)
                if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                                        ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr)):
                    if (isinstance(node.op, (ast.BitAnd, ast.BitOr))
                            and isinstance(left, BooleanMask) and isinstance(right, BooleanMask)):
                        return BooleanMask(self.broadcast(left, right, node.lineno).shape,
                                           floating=False)
                    binary_result = self.broadcast(left, right, node.lineno)
                    tensors = [operand for operand in (left, right) if isinstance(operand, Tensor)]
                    if (not isinstance(node.op, (ast.BitAnd, ast.BitOr))
                            and all(t.floating is True for t in tensors)):
                        binary_result.floating = True
                    if all(t.requires_grad is False for t in tensors):
                        binary_result.requires_grad = False
                        binary_result.leaf = True
                    if (isinstance(node.op, ast.Mult)
                            and all(t.strided is True and t.floating is True for t in tensors)):
                        binary_result.strided = True
                    if (binary_result.strided is True and len(binary_result.shape) == 1
                            and sum(bool(t.shape) for t in tensors) == 1
                            and all(len(t.shape) <= 1 for t in tensors)):
                        binary_result.storage_size = binary_result.shape[0]
                        binary_result.storage_offset = 0
                    return binary_result
                raise Unsupported("tensor binary operation")
            operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                          ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv,
                          ast.Mod: operator.mod}
            operation = operations.get(type(node.op))
            if operation and isinstance(left, (int, float)) and isinstance(right, (int, float)):
                value = operation(left, right)
                if abs(value) > 10**9:
                    raise Unsupported("dimension arithmetic budget")
                return value
            if (isinstance(node.op, ast.Pow) and type(left) in {int, float}
                    and type(right) in {int, float}):
                if not 0 <= left <= 10**9 or not -16 <= right <= 16:
                    raise Unsupported("dimension power budget")
                value = left ** right
                if not math.isfinite(value) or abs(value) > 10**9:
                    raise Unsupported("dimension power budget")
                return value
            if (isinstance(node.op, ast.Add) and isinstance(left, tuple)
                    and isinstance(right, tuple)):
                return left + right
            if (isinstance(node.op, ast.Add) and isinstance(left, list)
                    and isinstance(right, list)):
                return left + right
            if isinstance(node.op, ast.Add) and type(left) is str and type(right) is str:
                if len(left) + len(right) > 10000:
                    raise Unsupported("string arithmetic budget")
                return left + right
            if isinstance(node.op, ast.Mult):
                sequence, count = (left, right) if type(right) is int else (right, left)
                if isinstance(sequence, (str, tuple, list)) and type(count) is int:
                    if len(sequence) * max(0, count) > 10000:
                        raise Unsupported("sequence arithmetic budget")
                    return sequence * count
        if isinstance(node, ast.Call):
            args: list[Any] = []
            for argument in node.args:
                if isinstance(argument, ast.Starred):
                    expanded = self.expr(argument.value, env)
                    if not isinstance(expanded, (list, tuple)):
                        raise Unsupported("expanded arguments")
                    args.extend(expanded)
                else:
                    args.append(self.expr(argument, env))
            kwargs = {k.arg: self.expr(k.value, env) for k in node.keywords if k.arg}
            if len(kwargs) != sum(keyword.arg is not None for keyword in node.keywords):
                raise Unsupported("duplicate keyword arguments")
            for keyword in node.keywords:
                if keyword.arg is None:
                    expanded = self.expr(keyword.value, env)
                    if not isinstance(expanded, dict) or kwargs.keys() & expanded.keys():
                        raise Unsupported("expanded keyword arguments")
                    kwargs.update(expanded)
            return self.call(self.expr(node.func, env), args, kwargs, node.lineno)
        raise Unsupported(f"expression {type(node).__name__}")

    def broadcast(self, left: Any, right: Any, line: int) -> Tensor:
        a = left.shape if isinstance(left, Tensor) else ()
        b = right.shape if isinstance(right, Tensor) else ()
        if (not isinstance(left, (Tensor, int, float, RandomScalar))
                or not isinstance(right, (Tensor, int, float, RandomScalar))):
            raise Unsupported("broadcast operand")
        result = []
        for x, y in zip((1,) * max(0, len(b) - len(a)) + a,
                        (1,) * max(0, len(a) - len(b)) + b, strict=True):
            if x != y and x != 1 and y != 1:
                raise ShapeError("SHP003", f"cannot broadcast shapes {a} and {b}", line)
            result.append(y if x == 1 else x)
        return Tensor(tuple(result))

    def matmul(self, left: Any, right: Any, line: int) -> Tensor:
        if not isinstance(left, Tensor) or not isinstance(right, Tensor):
            raise Unsupported("matmul operands")
        if len(left.shape) < 2 or len(right.shape) < 2:
            raise Unsupported("vector matmul")
        if left.shape[-1] != right.shape[-2]:
            raise ShapeError("SHP002", f"cannot multiply {left.shape} and {right.shape}", line)
        batch = self.broadcast(Tensor(left.shape[:-2]), Tensor(right.shape[:-2]), line)
        return Tensor((*batch.shape, left.shape[-2], right.shape[-1]))

    def call(self, value: Any, args: list[Any], kw: dict[str, Any], line: int) -> Any:
        self.tick()
        if (self.strided_views and isinstance(value, Symbol)
                and value.name.startswith("torch.") and value.name.endswith("_")):
            raise Unsupported("tensor mutation after as_strided requires alias analysis")
        # Integer index proofs survive only direct range/scalar arithmetic. A call
        # may cast or mutate an alias, so do not retain its concrete index values.
        def forget_indices(item: Any) -> None:
            if isinstance(item, IntegerTensor):
                item.valid[0] = False
            elif isinstance(item, ConstantIndex):
                item.values = None
            elif isinstance(item, PermutationIndex):
                item.valid[0] = False
            elif isinstance(item, (tuple, list)):
                for part in item:
                    forget_indices(part)
            elif isinstance(item, dict):
                for part in item.values():
                    forget_indices(part)
        if (isinstance(value, tuple) and len(value) == 2
                and isinstance(value[0], IntegerTensor)
                and value[1] in {"expand", "prod", "item", "size", "dim", "numel"}):
            forget_indices((args, kw))
        else:
            forget_indices((value, args, kw))
        if (isinstance(value, tuple) and len(value) == 2
                and isinstance(value[0], ColumnValues) and value[1] == "astype"
                and len(args) == 1 and not kw and isinstance(args[0], Symbol)
                and args[0].name in {"numpy.float32", "numpy.float64", "numpy.int32",
                                     "numpy.int64", "str"}):
            return value[0]
        if (isinstance(value, Symbol) and value.name in {"pathlib.Path", "pathlib.PosixPath"}
                and not kw and any(isinstance(a, UnknownValue) for a in args)
                and all(isinstance(a, (str, PurePosixPath)) or isinstance(a, UnknownValue)
                        and a.value_type in {str, PurePosixPath} for a in args)):
            return UnknownValue("filesystem path requires declared fixture_root", PurePosixPath)
        for argument in [*args, *kw.values()]:
            if isinstance(argument, UnknownValue):
                raise Unsupported(argument.reason)
        class_scope = value.environment if isinstance(value, LocalClass) else self.env
        local_class = isinstance(value, LocalClass)
        if local_class:
            value = value.definition
        if isinstance(value, ast.ClassDef):
            if value.decorator_list or value.keywords or any(
                isinstance(m, ast.FunctionDef) and m.name in {
                    "__new__", "__call__", "__getattr__", "__getattribute__", "__setattr__",
                } for m in value.body
            ):
                raise Unsupported("custom class behavior")
            for base in value.bases:
                resolved = self.expr(base, class_scope)
                if not isinstance(resolved, Symbol) or resolved.name != "torch.nn.Module":
                    raise Unsupported("custom inheritance")
            instance = Instance(value, environment=class_scope if local_class else None)
            self.class_fields(value)
            if value.bases:
                instance.fields["training"] = True
            init = next((m for m in value.body if isinstance(m, ast.FunctionDef)
                         and m.name == "__init__"), None)
            if init:
                result = self.function(init, [instance, *args], kw, instance.environment)
                if local_class and result is not None:
                    raise Unsupported("local class initializer return")
            elif args or kw:
                raise Unsupported("inherited constructor")
            return instance
        if isinstance(value, ast.FunctionDef):
            return self.function(value, args, kw)
        if isinstance(value, LocalFunction):
            return self.function(value.definition, args, kw, value.environment)
        if isinstance(value, Instance):
            method = next((m for m in value.definition.body if isinstance(m, ast.FunctionDef)
                           and m.name == "forward"), None)
            if method:
                result = self.function(method, [value, *args], kw, value.environment)
                if value is self.target_model:
                    self.target_model_called = True
                    if self.stop_after_forward:
                        raise ForwardResult(result)
                return result
        if isinstance(value, tuple) and len(value) == 2:
            owner, method = value
            if (type(owner) is str and method in {"startswith", "endswith"}
                    and len(args) == 1 and not kw
                    and (type(args[0]) is str or isinstance(args[0], tuple)
                         and all(type(item) is str for item in args[0]))):
                return getattr(owner, method)(args[0])
            if (isinstance(owner, ColumnNames) and method in {"tolist", "to_list"}
                    and not args and not kw):
                return list(owner.names)
            if isinstance(owner, PurePosixPath) and not args and not kw:
                if method in {"is_file", "is_dir", "exists"}:
                    if self.filesystem_mutated:
                        raise Unsupported("filesystem observation after candidate mutation")
                    return getattr(self.fixtures.path(owner), method)()
                if method in {"resolve", "absolute"}:
                    return PurePosixPath(self.fixtures.path(owner))
            if isinstance(method, ast.FunctionDef):
                if (isinstance(owner, Instance)
                        and [ast.unparse(d) for d in method.decorator_list] == ['property']):
                    return self.readonly_module_property(owner, method, args, kw)
                if (isinstance(owner, Instance) and owner.environment is not None
                        and method.name == "__init__"):
                    raise Unsupported("local class repeated initialization")
                return self.function(method, [owner, *args], kw,
                                     owner.environment if isinstance(owner, Instance) else None)
            if isinstance(owner, dict):
                if method == "get":
                    return owner.get(*args)
                if method == "setdefault" and 1 <= len(args) <= 2:
                    return owner.setdefault(*args)
                if method == "copy" and not args:
                    return owner.copy()
                if method == "update" and len(args) == 1 and isinstance(args[0], dict):
                    owner.update(args[0])
                    return None
                if method in {"items", "values", "keys"} and not args:
                    return list(getattr(owner, method)())
            if isinstance(owner, set) and method == "update" and len(args) == 1:
                if not isinstance(args[0], (dict, list, tuple, set)):
                    raise Unsupported("set update")
                owner.update(args[0])
                return None
            if isinstance(owner, list) and method == "append" and len(args) == 1:
                owner.append(args[0])
                return None
            if isinstance(owner, (Instance, Layer)) and method in {
                "to", "cuda", "cpu", "float", "half", "double", "bfloat16",
            }:
                return owner
            if isinstance(owner, (Instance, Layer)) and method in {"train", "eval"}:
                training = args[0] if args else kw.get("mode", True)
                if method == "eval":
                    if args or kw:
                        raise Unsupported("eval arguments")
                    training = False
                elif len(args) > 1 or kw.keys() - {"mode"} or type(training) is not bool:
                    raise Unsupported("train arguments")
                if isinstance(owner, Layer):
                    owner.training = training
                    children = (self.ordered_items(owner) if owner.name == "ModuleList"
                                else owner.args)
                else:
                    owner.fields["training"] = training
                    children = list(owner.fields.values())
                for child in children:
                    if isinstance(child, (Instance, Layer)):
                        self.call((child, "train"), [training], {}, line)
                return owner
            if (isinstance(owner, Instance) and owner.environment is not None
                    and method == "register_buffer"):
                raise Unsupported("local class buffer registration")
            if (isinstance(owner, Instance) and method == "register_buffer"
                    and len(args) == 2 and isinstance(args[0], str)
                    and isinstance(args[1], Tensor)):
                owner.fields[args[0]] = args[1]
                return None
            if isinstance(owner, Tensor):
                return self.tensor_method(owner, method, args, kw, line)
        if isinstance(value, Layer):
            result = (self.multihead_attention(value, args, kw, line)
                      if value.name == "MultiheadAttention" else
                      self.transformer_encoder(value, args, kw, line)
                      if value.name in {"TransformerEncoder", "TransformerEncoderLayer"} else
                      self.layer(value, args[0], line))
            if value is self.target_model:
                self.target_model_called = True
                if self.stop_after_forward:
                    raise ForwardResult(result)
            return result
        if isinstance(value, Transform):
            return self.transform(value, args, kw, line)
        if isinstance(value, Symbol):
            name = value.name

            def contains_random(item: Any) -> bool:
                if isinstance(item, (RandomScalar, RandomPredicate)):
                    return True
                if isinstance(item, (tuple, list)):
                    return any(contains_random(part) for part in item)
                if isinstance(item, dict):
                    return any(contains_random(part) for part in item.values())
                return False

            if contains_random((args, kw)):
                if name == "bool" and len(args) == 1 and not kw:
                    return self.truth(args[0])
                if (name in {"torch.add", "torch.sub", "torch.mul"} and len(args) == 2
                        and not kw and any(isinstance(item, Tensor) for item in args)):
                    return self.broadcast(args[0], args[1], line)
                raise Unsupported(f"unresolved random scalar argument to {name}")
            if name == "numpy.random.rand":
                if args or kw:
                    raise Unsupported("random rand requires a scalar draw")
                return RandomScalar()
            if name == "numpy.random.beta":
                if (len(args) != 2 or kw or any(type(value) not in {int, float}
                        or not 0 < value <= 1e100 for value in args)):
                    raise Unsupported("random beta requires positive finite scalar parameters")
                return RandomScalar()
            if name == "torch.randperm":
                if (len(args) != 1 or type(args[0]) is not int or not 0 <= args[0] <= 10**9
                        or kw.keys() - {"device", "dtype"}
                        or kw.get("device", "cpu") not in ("cpu", Device("cpu"))
                        or "dtype" in kw and (not isinstance(kw["dtype"], Symbol)
                            or kw["dtype"].name not in {"torch.int64", "torch.long"})):
                    raise Unsupported("randperm requires a CPU int64 permutation of known length")
                return PermutationIndex((args[0],), floating=False)
            if name == "zip":
                if (not 1 <= len(args) <= 4 or kw
                        or any(not isinstance(arg, (list, tuple)) and not (
                            isinstance(arg, Layer) and arg.name == "ModuleList") for arg in args)):
                    raise Unsupported("zip requires bounded known sequences")
                sequences = [self.ordered_items(arg) for arg in args]
                if any(len(sequence) > 256 for sequence in sequences):
                    raise Unsupported("zip sequence budget")
                return zip(*sequences, strict=False)
            if name == "getattr":
                if (len(args) not in {2, 3} or kw or not isinstance(args[0], Instance)
                        or type(args[1]) is not str or args[1].startswith("_")):
                    raise Unsupported("getattr requires declared instance metadata")
                instance, attribute = args[:2]
                if attribute in instance.fields:
                    return instance.fields[attribute]
                fields = self.class_fields(instance.definition)
                if attribute in fields:
                    return fields[attribute]
                if any(isinstance(member, ast.FunctionDef) and member.name == attribute
                       for member in instance.definition.body):
                    raise Unsupported("getattr method or descriptor")
                if len(args) == 3 and attribute in {
                    "output_dim", "embed_dim", "num_features", "hidden_size",
                }:
                    return args[2]
                raise Unsupported("getattr unresolved attribute")
            if name == "print":
                if (any(type(arg) not in {str, int, float, bool, type(None)} for arg in args)
                        or set(kw) - {"sep", "end", "flush", "file"}
                        or any(kw.get(key) is not None and type(kw[key]) is not str
                               for key in ("sep", "end"))
                        or type(kw.get("flush", False)) is not bool or kw.get("file") is not None):
                    raise Unsupported("print requires primitive values and standard output")
                return None
            if name in {"os.environ.get", "os.getenv", "os.environ.setdefault", "os.environ.pop"}:
                if (name in {"os.environ.get", "os.getenv"}
                        and self.environment is not None and 1 <= len(args) <= 2 and not kw
                        and type(args[0]) is str and args[0] in self.environment):
                    return self.environment[args[0]]
                if (name in {"os.environ.get", "os.getenv"} and 1 <= len(args) <= 2 and not kw
                        and args[0] == "MLEVOLVE_INPUT_DIR" and self.fixtures.root is not None
                        and not self.environment_mutated):
                    return str(self.fixtures.root)
                if name in {"os.environ.setdefault", "os.environ.pop"}:
                    if (len(args) != 2 or kw or type(args[0]) is not str or not args[0]
                            or "=" in args[0] or "\0" in args[0]
                            or name == "os.environ.setdefault" and (
                                type(args[1]) is not str or "\0" in args[1])):
                        raise Unsupported("environment mutation requires explicit valid arguments")
                    if self.environment is not None and args[0] in self.environment:
                        if name == "os.environ.pop":
                            # Forget the binding; a subsequent read must not reuse it.
                            return self.environment.pop(args[0])
                        return self.environment[args[0]]
                    if args[0] == "MLEVOLVE_INPUT_DIR":
                        if (name == "os.environ.setdefault" and self.fixtures.root is not None
                                and not self.environment_mutated):
                            return str(self.fixtures.root)
                        self.environment_mutated = True
                value_type = (str if name in {"os.environ.get", "os.getenv"} and len(args) == 2
                              and not kw and all(type(a) is str for a in args) else None)
                return UnknownValue("environment value requires declared configuration", value_type)
            if name == "pandas.read_csv":
                return self.fixtures.read_csv(args, kw)
            if name in {"os.path.dirname", "posixpath.dirname"} and len(args) == 1 and not kw \
                    and isinstance(args[0], (str, PurePosixPath)):
                return posixpath.dirname(str(args[0]))
            if name in {"os.path.join", "posixpath.join"} and args and not kw \
                    and all(isinstance(a, (str, PurePosixPath)) for a in args):
                result = posixpath.join(*(str(a) for a in args))
                if len(result) > 16384:
                    raise Unsupported("filesystem path length budget")
                return result
            if name in {"os.path.isdir", "os.path.isfile", "os.path.exists"} \
                    and len(args) == 1 and not kw:
                if self.filesystem_mutated:
                    raise Unsupported("filesystem observation after candidate mutation")
                path_method = {"os.path.isdir": "is_dir", "os.path.isfile": "is_file",
                               "os.path.exists": "exists"}[name]
                return getattr(self.fixtures.path(args[0]), path_method)()
            if name in {"warnings.filterwarnings", "warnings.simplefilter", "os.makedirs",
                        "random.seed", "numpy.random.seed", "torch.manual_seed",
                        "torch.cuda.manual_seed", "torch.cuda.manual_seed_all",
                        "torch.set_num_threads", "torch.set_num_interop_threads"}:
                if name == "os.makedirs":
                    self.filesystem_mutated = True
                return None  # Configuration effects do not provide tensor values or shapes.
            if name in {"time.time", "time.perf_counter", "time.monotonic"}:
                return UnknownValue("clock value requires runtime execution")
            if name in {"pathlib.Path", "pathlib.PosixPath"}:
                if not kw and args and all(isinstance(a, (str, PurePosixPath)) for a in args):
                    return PurePosixPath(*args)
                raise Unsupported("filesystem path requires explicit arguments")
            if name in {"numpy.log", "math.log"} and len(args) == 1 \
                    and isinstance(args[0], (int, float)) and not kw:
                return math.log(args[0])
            if name in {"numpy.sqrt", "math.sqrt"} and len(args) == 1 and not kw \
                    and type(args[0]) in {int, float} and 0 <= args[0] <= 10**9:
                return math.sqrt(args[0])
            if name == "str" and len(args) == 1 and not kw \
                    and (type(args[0]) in {str, int, float, bool, type(None)}
                         or isinstance(args[0], PurePosixPath)):
                return str(args[0])
            if name.startswith("torchvision.transforms."):
                return self.transform_constructor(
                    name.removeprefix("torchvision.transforms."), args, kw)
            if name == "numpy.prod" and len(args) == 1 and not kw \
                    and isinstance(args[0], (list, tuple)) \
                    and all(type(v) is int for v in args[0]):
                return math.prod(args[0])
            if name == "range" and not kw and 1 <= len(args) <= 3 \
                    and all(type(v) is int for v in args):
                items = range(*args)
                if len(items) > 256:
                    raise Unsupported("range budget")
                return list(items)
            if name == "bool" and len(args) == 1 and not kw:
                return self.truth(args[0])
            if name in {"any", "all"} and len(args) == 1 and not kw \
                    and isinstance(args[0], (list, tuple)):
                values = [self.truth(v) for v in args[0]]
                return any(values) if name == "any" else all(values)
            if name == "sum" and 1 <= len(args) <= 2 and not kw \
                    and isinstance(args[0], (list, tuple)) \
                    and all(type(v) in {int, float} for v in args[0]) \
                    and (len(args) == 1 or type(args[1]) in {int, float}):
                return sum(*args)
            if name == "enumerate" and 1 <= len(args) <= 2 and not kw:
                items = self.ordered_items(args[0])
                start = args[1] if len(args) == 2 else 0
                if isinstance(items, (list, tuple)) and len(items) <= 256 and type(start) is int:
                    return list(enumerate(items, start))
                raise Unsupported("enumerate iterable")
            if name in {"set", "sorted"} and len(args) == 1 and not kw \
                    and isinstance(args[0], (dict, list, tuple, set)):
                if not all(isinstance(v, (str, int, float)) for v in args[0]):
                    raise Unsupported(f"{name} elements")
                return set(args[0]) if name == "set" else sorted(args[0])
            if name == "torch.is_tensor":
                return isinstance(args[0], Tensor)
            if name == "isinstance" and len(args) == 2:
                types = {"dict": dict, "tuple": tuple, "list": list, "int": int, "float": float}
                choices = args[1] if isinstance(args[1], tuple) else (args[1],)
                if all(isinstance(t, Symbol) and t.name in types for t in choices):
                    return isinstance(args[0], tuple(types[t.name] for t in choices))
            if name in {"int", "float", "len", "tuple", "list", "dict", "min", "max"}:
                builtins: dict[str, Any] = {
                    "int": int, "float": float, "len": len, "tuple": tuple,
                    "list": list, "dict": dict, "min": min, "max": max,
                }
                if name == "len" and len(args) == 1 and isinstance(args[0], ColumnNames):
                    return len(args[0].names)
                if name == "len" and len(args) == 1 and isinstance(args[0], Tensor):
                    if not args[0].shape:
                        raise Unsupported("len of scalar tensor")
                    return args[0].shape[0]
                if name in {"tuple", "list"} and len(args) == 1:
                    args = [self.ordered_items(args[0])]
                if any(isinstance(a, (Tensor, Instance, Symbol, Layer)) for a in args):
                    raise Unsupported(name)
                return builtins[name](*args, **kw)
            if name == "torch.cuda.is_available":
                if args or kw:
                    raise Unsupported("CUDA availability expects no arguments")
                if self.cuda_available is None:
                    raise Unsupported("CUDA availability requires runtime execution")
                return self.cuda_available
            if name == "torch.device" and len(args) == 1 and not kw:
                if isinstance(args[0], Device):
                    return args[0]
                if isinstance(args[0], str):
                    parts = args[0].split(":")
                    if parts[0] in {"cpu", "cuda", "meta"} and len(parts) <= 2:
                        return Device(parts[0], int(parts[1]) if len(parts) == 2 else None)
                raise Unsupported("device specification")
            if name in {"torch.remainder", "torch.fmod", "torch.add", "torch.sub",
                        "torch.mul", "torch.div", "torch.maximum", "torch.minimum"} \
                    and len(args) == 2 and not kw:
                return self.broadcast(args[0], args[1], line)
            if name == "torch.einsum" and args and isinstance(args[0], str) and not kw:
                equation = args[0].replace(" ", "")
                operands = args[1:]
                if len(operands) == 1 and isinstance(operands[0], (tuple, list)):
                    operands = list(operands[0])
                if equation.count("->") != 1 or "..." in equation:
                    raise Unsupported("einsum equation requires explicit labels and output")
                inputs, output = equation.split("->")
                labels = inputs.split(",")
                if (len(labels) != len(operands) or len(set(output)) != len(output)
                        or any(not c.isascii() or not c.isalpha()
                               for c in inputs.replace(",", "") + output)
                        or not all(isinstance(t, Tensor) for t in operands)):
                    raise Unsupported("einsum operands or labels")
                sizes: dict[str, int] = {}
                for subscripts, tensor in zip(labels, operands, strict=True):
                    if len(subscripts) != len(tensor.shape):
                        raise ShapeError("SHP003", "einsum labels do not match operand rank", line)
                    local_sizes: dict[str, int] = {}
                    for label, size in zip(subscripts, tensor.shape, strict=True):
                        if label in local_sizes and local_sizes[label] != size:
                            raise ShapeError(
                                "SHP003", "einsum diagonal dimensions must match", line)
                        local_sizes[label] = size
                        previous = sizes.get(label, 1)
                        if previous != size and previous != 1 and size != 1:
                            raise ShapeError("SHP003", "einsum dimensions cannot broadcast", line)
                        sizes[label] = size if previous == 1 else previous
                if not set(output) <= sizes.keys():
                    raise Unsupported("einsum output label absent from inputs")
                return Tensor(tuple(sizes[label] for label in output))
            if name == "torch.arange":
                if (kw.keys() - {"device", "dtype", "requires_grad"}
                        or not 1 <= len(args) <= 3
                        or not all(type(arg) is int for arg in args)
                        or type(kw.get("requires_grad", False)) is not bool
                        or not tensor_device(kw.get("device"))
                        or (len(args) == 3 and args[2] == 0)):
                    raise Unsupported("arange arguments")
                if len(args) >= 2 and (args[1] - args[0]) * (args[2] if len(args) == 3 else 1) < 0:
                    raise Unsupported("arange bounds disagree with step")
                range_values = range(*args)
                dtype = kw.get("dtype")
                if (dtype is not None and dtype_floating(dtype) is None
                        or isinstance(dtype, Symbol) and dtype.name == "torch.bool"
                        or kw.get("requires_grad") and dtype_floating(dtype) is not True):
                    raise Unsupported("arange dtype or gradient flag")
                storage = ("device" not in kw
                           and (dtype is None or dtype_floating(dtype) is not None)
                           and not (isinstance(dtype, Symbol) and dtype.name == "torch.bool")
                           and (not kw.get("requires_grad") or dtype_floating(dtype) is True))
                if (len(range_values) <= 10000 and all(abs(arg) <= 10**9 for arg in args)
                        and (dtype is None or isinstance(dtype, Symbol)
                             and dtype.name in {"torch.int64", "torch.long",
                                                "torch.int32", "torch.int"})):
                    return ConstantIndex((len(range_values),), tuple(range_values), floating=False,
                                         strided=True, requires_grad=False, leaf=True,
                                         storage_size=len(range_values) if storage else None,
                                         storage_offset=0 if storage else None)
                return Tensor((len(range_values),), floating=dtype_floating(dtype),
                              strided=True, requires_grad=kw.get("requires_grad", False), leaf=True,
                              storage_size=len(range_values) if storage else None,
                              storage_offset=0 if storage else None)
            if name == "torch.linspace":
                steps = kw.get("steps", args[2] if len(args) > 2 else None)
                if type(steps) is not int or not 0 <= steps <= 10**9:
                    raise Unsupported("linspace steps")
                return Tensor((steps,))
            if name == "torch.meshgrid":
                tensors = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) \
                    else args
                indexing = kw.get("indexing", "ij")
                if (kw.keys() - {"indexing"} or indexing not in {None, "ij", "xy"}
                        or not tensors or len(tensors) > 32
                        or not all(isinstance(t, Tensor) for t in tensors)):
                    raise Unsupported("meshgrid arguments")
                if any(len(t.shape) > 1 for t in tensors):
                    raise ShapeError("SHP003", "meshgrid expects scalar or vector inputs", line)
                dimensions = [t.shape[0] if t.shape else 1 for t in tensors]
                if indexing == "xy" and len(dimensions) > 1:
                    dimensions[0], dimensions[1] = dimensions[1], dimensions[0]
                self.operations += 1
                return tuple(Tensor(tuple(dimensions), floating=t.floating) for t in tensors)
            if name == "torch.finfo":
                if (len(args) != 1 or kw or not (
                    isinstance(args[0], TensorDtype) and args[0].floating is not False
                    or isinstance(args[0], Symbol) and args[0].name in {
                        "torch.float16", "torch.half", "torch.float32", "torch.float",
                        "torch.float64", "torch.double", "torch.bfloat16",
                    }
                )):
                    raise Unsupported("finfo requires floating dtype metadata")
                # Shape-only scalar: do not invent a value for numeric branches.
                # Concrete dtype validity remains part of CPU startup execution.
                return Symbol("torch.finfo.result")
            if (name in {"torch.zeros_like", "torch.ones_like",
                         "torch.empty_like", "torch.full_like"}
                    and args and isinstance(args[0], Tensor)):
                return Tensor(args[0].shape)
            if name == "torch.where" and len(args) == 3 and not kw:
                chosen = self.broadcast(args[1], args[2], line)
                return self.broadcast(args[0], chosen, line)
            if name in {"torch.cumsum", "torch.cummin", "torch.cummax"} \
                    and args and isinstance(args[0], Tensor):
                dim = kw.get("dim", args[1] if len(args) > 1 else None)
                if (len(args) > 2 or kw.keys() - {"dim", "dtype"}
                        or len(args) == 2 and "dim" in kw
                        or name != "torch.cumsum" and "dtype" in kw
                        or type(dim) is not int
                        or not -max(1, len(args[0].shape)) <= dim < max(1, len(args[0].shape))):
                    raise Unsupported("cumulative reduction arguments")
                return args[0] if name == "torch.cumsum" else Reduction(args[0])
            if name == "torch.tensor":
                if (len(args) != 1 or kw.keys() - {"dtype", "device", "requires_grad"}
                        or type(kw.get("requires_grad", False)) is not bool
                        or kw.get("dtype") is not None and dtype_floating(kw["dtype"]) is None
                        or not tensor_device(kw.get("device"))):
                    raise Unsupported("tensor literal arguments")
                scalar_types: set[type[Any]] = set()

                def literal_shape(data: Any) -> tuple[int, ...]:
                    self.tick()
                    if isinstance(data, (int, float)):
                        scalar_types.add(type(data))
                        return ()
                    if not isinstance(data, (list, tuple)):
                        raise Unsupported("tensor literal")
                    shapes = [literal_shape(item) for item in data]
                    if shapes and any(s != shapes[0] for s in shapes):
                        raise Unsupported("ragged tensor literal")
                    return (len(data), *(shapes[0] if shapes else ()))
                literal_dims = literal_shape(args[0])
                dtype = kw.get("dtype")
                if (len(args) == 1 and not kw.keys() - {"dtype", "device"}
                        and isinstance(dtype, Symbol)
                        and dtype.name in {"torch.int64", "torch.long"}
                        and math.prod(literal_dims) <= 256):
                    literal_values = [args[0]]
                    for _ in literal_dims:
                        literal_values = [item for sequence in literal_values for item in sequence]
                    if all(type(item) is int and abs(item) <= 10**9 for item in literal_values):
                        return IntegerTensor(literal_dims, tuple(literal_values), floating=False)
                floating = (dtype_floating(dtype) if dtype is not None
                            else not scalar_types or float in scalar_types)
                if kw.get("requires_grad") and floating is False:
                    raise Unsupported("integer tensor cannot require gradients")
                storage = "device" not in kw and (dtype is None or floating is not None)
                return Tensor(literal_dims, floating=floating,
                              strided=True,
                              requires_grad=kw.get("requires_grad", False)
                              if floating is not None else None,
                              leaf=True if floating is not None else None,
                              storage_size=math.prod(literal_dims) if storage else None,
                              storage_offset=0 if storage else None)
            if name == "torch.nn.Parameter":
                grad = kw.get("requires_grad", args[1] if len(args) > 1 else True)
                if (not 1 <= len(args) <= 2 or not isinstance(args[0], Tensor)
                        or kw.keys() - {"requires_grad"} or len(args) == 2 and kw
                        or type(grad) is not bool or grad and args[0].floating is False):
                    raise Unsupported("Parameter arguments or gradient dtype")
                return Tensor(args[0].shape, floating=args[0].floating, strided=args[0].strided,
                              requires_grad=grad, leaf=True if args[0].strided is True else None,
                              storage_size=args[0].storage_size,
                              storage_offset=args[0].storage_offset)
            if name == "torch.randint":
                dims = kw.get("size", args[-1] if args else None)
                if isinstance(dims, (tuple, list)) and all(isinstance(d, int) for d in dims):
                    return Tensor(tuple(dims))
            if name in {"torch.zeros", "torch.ones", "torch.empty", "torch.randn", "torch.rand",
                        "torch.full"}:
                factory_args = args
                if name == "torch.full":
                    args = [kw.get("size", args[0] if args else None)]
                elif not args and "size" in kw:
                    args = [kw["size"]]
                dims = tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list)) \
                    else tuple(args)
                if not all(isinstance(d, int) and 0 <= d <= 10**9 for d in dims):
                    raise Unsupported("tensor factory dimensions")
                floating = dtype_floating(kw.get("dtype"))
                storage = (name != "torch.full" and not kw.keys() - {"size", "dtype"}
                           and (bool(factory_args) or "size" in kw)
                           and not (factory_args and "size" in kw)
                           and all(type(d) is int for d in dims)
                           and (kw.get("dtype") is None or floating is not None)
                           and (name not in {"torch.randn", "torch.rand"} or floating is not False))
                return Tensor(dims, floating=floating,
                              strided=True if storage else None,
                              storage_size=math.prod(dims) if storage else None,
                              storage_offset=0 if storage else None)
            if name == "torch.nn.init.constant_":
                if (len(args) != 2 or kw or not isinstance(args[0], Tensor)
                        or type(args[1]) not in {int, float} or not -1e100 <= args[1] <= 1e100):
                    raise Unsupported("constant initialization arguments")
                return args[0]
            if name in {"torch.nn.utils.rnn.pack_padded_sequence",
                        "torch.nn.utils.rnn.pad_packed_sequence"}:
                raise Unsupported("packed-sequence metadata is not modeled")
            if name.startswith("torch.nn.") and ".functional." not in name:
                return Layer(name.removeprefix("torch.nn."), args, kw)
            if name in {"torch.cat", "torch.concat", "torch.stack"}:
                tensors = args[0]
                if not tensors or not all(isinstance(t, Tensor) for t in tensors):
                    raise Unsupported(name)
                shapes = [t.shape for t in tensors]
                rank = len(shapes[0]) + (name == "torch.stack")
                dim = kw.get("dim", args[1] if len(args) > 1 else 0)
                if not -rank <= dim < rank:
                    raise ShapeError("SHP001", f"invalid axis {dim} for rank {rank}", line)
                dim %= rank
                out = list(shapes[0])
                if name == "torch.stack":
                    if any(s != shapes[0] for s in shapes):
                        raise ShapeError("SHP003", f"stack shapes differ: {shapes}", line)
                    out.insert(dim, len(tensors))
                else:
                    if any(len(s) != rank or s[:dim] + s[dim + 1:] !=
                           shapes[0][:dim] + shapes[0][dim + 1:] for s in shapes):
                        raise ShapeError("SHP003", f"concatenation shapes differ: {shapes}", line)
                    out[dim] = sum(s[dim] for s in shapes)
                self.operations += 1
                return Tensor(tuple(out))
            if name == "torch.nn.functional.grid_sample":
                names = ["input", "grid", "mode", "padding_mode", "align_corners"]
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()):
                    raise Unsupported("grid_sample arguments")
                options = dict(zip(names, args, strict=False)) | kw
                tensor, grid = options.get("input"), options.get("grid")
                mode = options.get("mode", "bilinear")
                padding = options.get("padding_mode", "zeros")
                aligned = options.get("align_corners")
                if (not isinstance(tensor, Tensor) or not isinstance(grid, Tensor)
                        or not isinstance(mode, str)
                        or mode not in {"bilinear", "nearest", "bicubic"}
                        or not isinstance(padding, str)
                        or padding not in {"zeros", "border", "reflection"}
                        or aligned is not None and type(aligned) is not bool):
                    raise Unsupported("grid_sample input or options")
                rank = len(tensor.shape)
                if rank not in {4, 5} or len(grid.shape) != rank:
                    raise ShapeError("SHP003", "grid_sample expects matching 4D or 5D ranks", line)
                if tensor.shape[0] != grid.shape[0] or grid.shape[-1] != rank - 2:
                    raise ShapeError("SHP003", "grid_sample batch or coordinate dimensions differ",
                                     line)
                if any(size <= 0 for size in tensor.shape[2:]):
                    raise ShapeError("SHP004", "grid_sample input has an empty spatial dimension",
                                     line)
                if mode == "bicubic" and rank != 4:
                    raise Unsupported("bicubic grid_sample requires 4D input")
                self.operations += 1
                return Tensor(tensor.shape[:2] + grid.shape[1:-1], floating=tensor.floating)
            if name == "torch.nn.functional.unfold":
                names = ["input", "kernel_size", "dilation", "padding", "stride"]
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()):
                    raise Unsupported("unfold arguments")
                options = dict(zip(names, args, strict=False)) | kw
                tensor = options.get("input")
                if not isinstance(tensor, Tensor):
                    raise Unsupported("unfold input")
                if len(tensor.shape) != 4:
                    raise Unsupported("unfold supports only four-dimensional input")
                if any(s <= 0 for s in tensor.shape[1:]):
                    raise Unsupported("unfold empty dimensions")
                pairs = []
                for key, default in [("kernel_size", None), ("dilation", 1),
                                     ("padding", 0), ("stride", 1)]:
                    parameter = options.get(key, default)
                    pair = (parameter, parameter) if type(parameter) is int else parameter
                    minimum = 0 if key == "padding" else 1
                    if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                            or any(type(v) is not int or not minimum <= v <= 10**9 for v in pair)):
                        raise Unsupported("unfold dimensions")
                    pairs.append(pair)
                kernel, dilation, unfold_padding, stride = pairs
                spatial = tuple((size + 2 * pad - dil * (kern - 1) - 1) // step + 1
                                for size, pad, dil, kern, step in zip(
                                    tensor.shape[2:], unfold_padding, dilation, kernel, stride,
                                    strict=True))
                if any(size <= 0 for size in spatial):
                    raise ShapeError("SHP004", "unfold produces nonpositive spatial dimensions",
                                     line)
                unfold_output = (tensor.shape[0], tensor.shape[1] * math.prod(kernel),
                                 math.prod(spatial))
                if any(size > 10**9 for size in unfold_output):
                    raise Unsupported("unfold output dimensions exceed metadata budget")
                self.operations += 1
                return Tensor(unfold_output)
            if name in {"torch.flatten", "torch.reshape"}:
                return self.tensor_method(args[0], name.split('.')[-1], args[1:], kw, line)
            if name in {"torch.flip", "torch.roll"}:
                names = ["input", "dims"] if name == "torch.flip" else ["input", "shifts", "dims"]
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()):
                    raise Unsupported(f"{name} arguments")
                options = dict(zip(names, args, strict=False)) | kw
                tensor = options.pop("input", None)
                if not isinstance(tensor, Tensor):
                    raise Unsupported(f"{name} requires a tensor input")
                return self.tensor_method(tensor, name.removeprefix("torch."), [], options, line)
            if name in {"torch.mean", "torch.sum", "torch.amax", "torch.amin",
                        "torch.logsumexp", "torch.topk"}:
                return self.tensor_method(args[0], name.split('.')[-1], args[1:], kw, line)
            if name in {"torch.matmul", "torch.mm", "torch.bmm"}:
                return self.matmul(args[0], args[1], line)
            if name == "torch.lerp" and len(args) == 3:
                return self.broadcast(self.broadcast(args[0], args[1], line), args[2], line)
            if name == "torch.nn.functional.normalize" and isinstance(args[0], Tensor):
                dim = kw.get("dim", args[2] if len(args) > 2 else 1)
                if not isinstance(dim, int) or not -len(args[0].shape) <= dim < len(args[0].shape):
                    raise Unsupported("normalization axis")
                return args[0]
            if name == "torch.nn.functional.max_pool2d":
                names = ["input", "kernel_size", "stride", "padding", "dilation",
                         "ceil_mode", "return_indices"]
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()):
                    raise Unsupported("max_pool2d arguments")
                options = dict(zip(names, args, strict=False)) | kw
                value = options.pop("input", None)
                if (not isinstance(value, Tensor) or len(value.shape) not in {3, 4}
                        or any(size <= 0 for size in value.shape[-3:])):
                    raise Unsupported("max_pool2d input")
                for key, default in [("kernel_size", None), ("stride", None),
                                     ("padding", 0), ("dilation", 1)]:
                    parameter = options.get(key, default)
                    if key == "stride" and parameter is None:
                        continue
                    pair = (parameter, parameter) if type(parameter) is int else parameter
                    if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                            or any(type(item) is not int or abs(item) > 10**9 for item in pair)
                            or any(item < (0 if key == "padding" else 1) for item in pair)):
                        raise Unsupported("max_pool2d parameters")
                if (type(options.get("ceil_mode", False)) is not bool
                        or options.get("return_indices", False) is not False):
                    raise Unsupported("max_pool2d options")
                return self.layer(Layer("MaxPool2d", [], options), value, line)
            if name in {"torch.nn.functional.avg_pool2d",
                        "torch.nn.functional.adaptive_avg_pool2d",
                        "torch.nn.functional.adaptive_max_pool2d"}:
                layer_name = {"avg_pool2d": "AvgPool2d",
                              "adaptive_avg_pool2d": "AdaptiveAvgPool2d",
                              "adaptive_max_pool2d": "AdaptiveMaxPool2d"}[name.split('.')[-1]]
                return self.layer(Layer(layer_name, args[1:], kw), args[0], line)
            if name == "torch.nn.functional.conv2d" and len(args) >= 2:
                weight = args[1]
                if not isinstance(weight, Tensor) or len(weight.shape) != 4:
                    raise Unsupported("functional convolution weight")
                groups = kw.get("groups", args[6] if len(args) > 6 else 1)
                if type(groups) is not int or groups <= 0 or weight.shape[0] % groups:
                    raise Unsupported("functional convolution groups")
                bias = kw.get("bias", args[2] if len(args) > 2 else None)
                if bias is not None and (
                    not isinstance(bias, Tensor) or bias.shape != (weight.shape[0],)
                ):
                    raise Unsupported("functional convolution bias")
                params = {key: kw.get(key, args[i] if len(args) > i else default)
                          for key, i, default in [("stride", 3, 1), ("padding", 4, 0),
                                                  ("dilation", 5, 1)]}
                return self.layer(Layer("Conv2d", [weight.shape[1] * groups,
                                  weight.shape[0], weight.shape[2:]], params), args[0], line)
            if name == "torch.nn.functional.pad" and isinstance(args[0], Tensor):
                padding = kw.get("pad", args[1] if len(args) > 1 else None)
                shape = list(args[0].shape)
                if (not isinstance(padding, (tuple, list)) or len(padding) % 2
                        or len(padding) > 2 * len(shape)
                        or not all(type(p) is int for p in padding)
                        or kw.get("mode", args[2] if len(args) > 2 else "constant") != "constant"):
                    raise Unsupported("padding arguments")
                for i in range(len(padding) // 2):
                    shape[-i - 1] += padding[2 * i] + padding[2 * i + 1]
                if any(s < 0 for s in shape):
                    raise ShapeError("SHP004", "padding produces negative dimension", line)
                return Tensor(tuple(shape))
            if name in {"torch.as_strided", "torch.log_softmax"}:
                if not args or not isinstance(args[0], Tensor):
                    raise Unsupported(f"{name} requires a tensor input")
                return self.tensor_method(args[0], name.removeprefix("torch."), args[1:], kw, line)
            if name in {"torch.sin", "torch.cos", "torch.log1p", "torch.erf", "torch.rsqrt",
                        "torch.exp2", "torch.sinh", "torch.atan", "torch.cosh", "torch.expm1",
                        "torch.asinh", "torch.log2", "torch.neg"}:
                if len(args) > 1 or kw.keys() - {"input"} or args and kw:
                    raise Unsupported(f"{name} arguments")
                tensor = args[0] if args else kw.get("input")
                if not isinstance(tensor, Tensor):
                    raise Unsupported(f"{name} requires a tensor input")
                return self.tensor_method(tensor, name.removeprefix("torch."), [], {}, line)
            if name == "torch.nn.functional.log_softmax":
                names = ["input", "dim", "_stacklevel", "dtype"]
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()):
                    raise Unsupported("log_softmax arguments")
                options = dict(zip(names, args, strict=False)) | kw
                tensor = options.pop("input", None)
                if not isinstance(tensor, Tensor) or type(options.pop("_stacklevel", 3)) is not int:
                    raise Unsupported("log_softmax arguments")
                return self.tensor_method(tensor, "log_softmax", [], options, line)
            if name == "torch.nn.functional.layer_norm":
                names = ["input", "normalized_shape", "weight", "bias", "eps"]
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()):
                    raise Unsupported("layer_norm arguments")
                options = dict(zip(names, args, strict=False)) | kw
                tensor, normalized = options.get("input"), options.get("normalized_shape")
                eps = options.get("eps", 1e-5)
                if (not isinstance(tensor, Tensor) or tensor.floating is not True
                        or not isinstance(normalized, (tuple, list)) or not normalized
                        or len(normalized) > 32
                        or any(type(d) is not int or not 0 <= d <= 10**9 for d in normalized)
                        or type(eps) not in {int, float} or not math.isfinite(eps)):
                    raise Unsupported("layer_norm input or options")
                if (len(normalized) > len(tensor.shape)
                        or tensor.shape[-len(normalized):] != tuple(normalized)):
                    raise ShapeError("SHP003", "layer_norm normalized shape does not match input",
                                     line)
                if options.get("weight") is not None or options.get("bias") is not None:
                    raise Unsupported("layer_norm affine dtype requires further analysis")
                return Tensor(tensor.shape, floating=True)
            if name in {"torch.nn.functional.leaky_relu", "torch.nn.functional.elu",
                        "torch.nn.functional.hardswish", "torch.nn.functional.mish",
                        "torch.nn.functional.relu6", "torch.nn.functional.softsign"}:
                names = ["input"]
                if name == "torch.nn.functional.leaky_relu":
                    names.append("negative_slope")
                elif name == "torch.nn.functional.elu":
                    names.append("alpha")
                if name != "torch.nn.functional.softsign":
                    names.append("inplace")
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()):
                    raise Unsupported(f"{name} arguments")
                options = dict(zip(names, args, strict=False)) | kw
                tensor = options.get("input")
                if not isinstance(tensor, Tensor) or tensor.floating is not True:
                    raise Unsupported(f"{name} requires known floating dtype")
                if options.get("inplace", False) is not False:
                    raise Unsupported("inplace activation requires alias analysis")
                if any(type(options[key]) not in {int, float}
                       or abs(options[key]) > 10**100 or not math.isfinite(options[key])
                       for key in ("negative_slope", "alpha") if key in options):
                    raise Unsupported(f"{name} scalar arguments")
                return Tensor(tensor.shape, floating=True)
            if name in {"torch.nan_to_num", "torch.relu", "torch.sigmoid", "torch.softmax",
                        "torch.abs", "torch.square", "torch.round", "torch.sqrt", "torch.exp",
                        "torch.log", "torch.tanh", "torch.clamp",
                        "torch.nn.functional.relu",
                        "torch.nn.functional.gelu", "torch.nn.functional.silu",
                        "torch.nn.functional.softmax", "torch.nn.functional.softplus"}:
                if (self.strided_views and name in {"torch.nn.functional.relu",
                                                    "torch.nn.functional.silu"}
                        and kw.get("inplace", args[1] if len(args) > 1 else False) is not False):
                    raise Unsupported("tensor mutation after as_strided requires alias analysis")
                return args[0]
        label = value.name if isinstance(value, Symbol) else (
            f"{type(value[0]).__name__}.{value[1]}" if isinstance(value, tuple)
            and len(value) == 2 and isinstance(value[1], str) else type(value).__name__
        )
        raise Unsupported(f"call {label}")

    def transform_constructor(self, name: str, args: list[Any], kw: dict[str, Any]) -> Transform:
        signatures = {
            "Compose": (1, ("transforms",)),
            "Resize": (1, ("size", "interpolation", "max_size", "antialias")),
            "CenterCrop": (1, ("size",)),
            "RandomCrop": (1, ("size", "padding", "pad_if_needed", "fill", "padding_mode")),
            "RandomResizedCrop": (1, ("size", "scale", "ratio", "interpolation", "antialias")),
            "ToTensor": (0, ()), "PILToTensor": (0, ()),
            "ConvertImageDtype": (1, ("dtype",)),
            "Normalize": (2, ("mean", "std", "inplace")),
            "RandomHorizontalFlip": (0, ("p",)), "RandomVerticalFlip": (0, ("p",)),
            "ColorJitter": (0, ("brightness", "contrast", "saturation", "hue")),
            "RandomRotation": (1, ("degrees", "interpolation", "expand", "center", "fill")),
            "RandomAutocontrast": (0, ("p",)), "GaussianBlur": (1, ("kernel_size", "sigma")),
            "RandomErasing": (0, ("p", "scale", "ratio", "value", "inplace")),
            "FiveCrop": (1, ("size",)), "TenCrop": (1, ("size", "vertical_flip")),
        }
        if name not in signatures:
            raise Unsupported(f"transform constructor {name}")
        required, parameters = signatures[name]
        if (len(args) > len(parameters) or kw.keys() - set(parameters)
                or set(parameters[:len(args)]) & kw.keys()):
            raise Unsupported("transform constructor arguments")
        options = dict(zip(parameters, args, strict=False)) | kw
        if not set(parameters[:required]) <= options.keys():
            raise Unsupported("missing transform constructor arguments")

        def number(value: Any) -> bool:
            return (type(value) in {int, float} and abs(value) <= 10**100
                    and math.isfinite(value))

        def numbers(value: Any, length: int | None = None) -> bool:
            return (isinstance(value, (tuple, list)) and 0 < len(value) <= 4096
                    and (length is None or len(value) == length) and all(number(v) for v in value))

        for key, value in options.items():
            if key in {"size", "kernel_size"}:
                dims = (value,) if type(value) is int else value
                if (not isinstance(dims, (list, tuple)) or len(dims) not in {1, 2}
                        or any(type(v) is not int or not 0 < v <= 10**9 for v in dims)
                        or key == "kernel_size" and any(v % 2 == 0 for v in dims)):
                    raise Unsupported(f"transform {key}")
            elif key == "transforms":
                if not isinstance(value, (list, tuple)) or len(value) > 256:
                    raise Unsupported("transform composition")
            elif key in {"inplace", "pad_if_needed", "expand", "vertical_flip"}:
                if type(value) is not bool:
                    raise Unsupported(f"transform {key}")
            elif key == "antialias":
                if value is not None and type(value) is not bool:
                    raise Unsupported("transform antialias")
            elif key == "interpolation":
                if not (type(value) is int and value in {0, 1, 2, 3, 4, 5}) and not (
                    isinstance(value, Symbol) and value.name in {
                        f"torchvision.transforms.InterpolationMode.{mode}"
                        for mode in {"NEAREST", "NEAREST_EXACT", "BILINEAR", "BICUBIC",
                                     "BOX", "HAMMING", "LANCZOS"}
                    }
                ):
                    raise Unsupported("transform interpolation")
            elif key == "max_size" and value is not None:
                size = options["size"]
                size = (size,) if type(size) is int else size
                if (len(size) != 1 or type(value) is not int or not size[0] < value <= 10**9):
                    raise Unsupported("transform max_size")
            elif key in {"mean", "std"}:
                if not numbers(value) or key == "std" and any(v == 0 for v in value):
                    raise Unsupported("transform normalization parameters")
            elif key == "p":
                if not number(value) or not 0 <= value <= 1:
                    raise Unsupported("transform probability")
            elif key in {"scale", "ratio"}:
                if (not numbers(value, 2) or not 0 < value[0] <= value[1]
                        or name == "RandomErasing" and key == "scale" and value[1] > 1):
                    raise Unsupported(f"transform {key}")
            elif key in {"brightness", "contrast", "saturation", "hue"}:
                bound = 0.5 if key == "hue" else math.inf
                if not (number(value) and 0 <= value <= bound) and not (
                    numbers(value, 2) and (-0.5 if key == "hue" else 0)
                    <= value[0] <= value[1] <= bound
                ):
                    raise Unsupported(f"transform {key}")
            elif key == "degrees":
                if not (number(value) and value >= 0) and not (
                    numbers(value, 2) and value[0] <= value[1]
                ):
                    raise Unsupported("transform degrees")
            elif key == "center" and value is not None:
                if not numbers(value, 2):
                    raise Unsupported("transform center")
            elif key == "padding" and value is not None:
                padding = (value,) if type(value) is int else value
                if (not isinstance(padding, (list, tuple)) or len(padding) not in {1, 2, 4}
                        or any(type(v) is not int or v < 0 for v in padding)):
                    raise Unsupported("transform padding")
            elif key == "padding_mode":
                if not isinstance(value, str) or value not in {"constant", "edge", "reflect",
                                                             "symmetric"}:
                    raise Unsupported("transform padding mode")
            elif key == "fill":
                if value is not None and not number(value) and not numbers(value):
                    raise Unsupported("transform fill")
            elif key == "sigma":
                if not (number(value) and value > 0) and not (
                    numbers(value, 2) and 0 < value[0] <= value[1]
                ):
                    raise Unsupported("transform sigma")
            elif key == "value":
                if not (number(value) or numbers(value) or value == "random"):
                    raise Unsupported("transform erasing value")
            elif key == "dtype" and (
                not isinstance(value, Symbol) or value.name not in {
                    f"torch.{dtype}" for dtype in {"float16", "float32", "float64", "bfloat16",
                                                  "uint8", "int8", "int16", "int32", "int64"}
                }
            ):
                raise Unsupported("transform dtype")
        return Transform(name, args, kw)

    def transform(self, value: Transform, args: list[Any], kw: dict[str, Any],
                  line: int) -> Any:
        signatures = {
            "Compose": ("transforms",), "Normalize": ("mean", "std", "inplace"),
            "Resize": ("size", "interpolation", "max_size", "antialias"),
            "CenterCrop": ("size",), "RandomHorizontalFlip": ("p",),
            "RandomVerticalFlip": ("p",),
        }
        if value.name not in signatures or len(args) != 1 or kw:
            raise Unsupported(f"transform {value.name} requires supported image metadata")
        parameters = signatures[value.name]
        if (len(value.args) > len(parameters) or value.kwargs.keys() - set(parameters)
                or set(parameters[:len(value.args)]) & value.kwargs.keys()):
            raise Unsupported("transform constructor arguments")
        options = dict(zip(parameters, value.args, strict=False)) | value.kwargs
        tensor = args[0]
        if value.name == "Compose":
            transforms = options.get("transforms")
            if not isinstance(transforms, (list, tuple)) or len(transforms) > 256:
                raise Unsupported("transform composition")
            for transform in transforms:
                tensor = self.call(transform, [tensor], {}, line)
            return tensor
        if not isinstance(tensor, Tensor) or len(tensor.shape) < 2:
            raise Unsupported("transform requires tensor image metadata")
        self.operations += 1
        if value.name == "Normalize":
            mean, std = options.get("mean"), options.get("std")
            if (len(tensor.shape) < 3 or not isinstance(mean, (list, tuple))
                    or not isinstance(std, (list, tuple)) or not mean or not std
                    or any(type(v) not in {int, float} for v in [*mean, *std])
                    or any(v == 0 for v in std)
                    or type(options.get("inplace", False)) is not bool):
                raise Unsupported("normalization parameters")
            for channels in (len(mean), len(std)):
                if channels not in {1, tensor.shape[-3]}:
                    raise ShapeError("SHP003", "normalization channel count differs", line)
            return tensor
        if value.name in {"RandomHorizontalFlip", "RandomVerticalFlip"}:
            probability = options.get("p", 0.5)
            if type(probability) not in {int, float} or not 0 <= probability <= 1:
                raise Unsupported("flip probability")
            return tensor
        size = options.get("size")
        size = (size,) if type(size) is int else size
        if (not isinstance(size, (list, tuple)) or len(size) not in {1, 2}
                or any(type(s) is not int or not 0 < s <= 10**9 for s in size)):
            raise Unsupported("transform size")
        if value.name == "CenterCrop":
            output = tuple(size) if len(size) == 2 else (size[0], size[0])
        else:
            if len(tensor.shape) not in {3, 4} or any(s <= 0 for s in tensor.shape[-2:]):
                raise Unsupported("resize image rank or dimensions")
            interpolation = options.get("interpolation")
            if interpolation is not None and not (
                isinstance(interpolation, Symbol) and interpolation.name in {
                    f"torchvision.transforms.InterpolationMode.{mode}"
                    for mode in {"NEAREST", "NEAREST_EXACT", "BILINEAR", "BICUBIC"}
                }
            ):
                raise Unsupported("resize interpolation")
            if options.get("antialias", True) not in {None, True, False}:
                raise Unsupported("resize antialias")
            maximum = options.get("max_size")
            if len(size) == 2:
                if maximum is not None:
                    raise Unsupported("resize max_size requires a scalar size")
                output = tuple(size)
            else:
                height, width = tensor.shape[-2:]
                short, long = sorted((height, width))
                new_short, new_long = size[0], int(size[0] * long / short)
                if maximum is not None:
                    if type(maximum) is not int or not size[0] < maximum <= 10**9:
                        raise Unsupported("resize max_size")
                    if new_long > maximum:
                        new_short, new_long = int(maximum * new_short / new_long), maximum
                output = (new_short, new_long) if height <= width else (new_long, new_short)
            if any(s <= 0 for s in output):
                raise Unsupported("resize produces empty dimensions")
        return Tensor(tensor.shape[:-2] + output)

    def tensor_method(self, value: Tensor, method: str, args: list[Any],
                      kw: dict[str, Any], line: int) -> Any:
        shape = value.shape
        self.operations += 1
        if self.strided_views and method.endswith("_") and method != "requires_grad_":
            raise Unsupported("tensor mutation after as_strided requires alias analysis")
        if method == "requires_grad_":
            grad = kw.get("requires_grad", args[0] if args else True)
            if (len(args) > 1 or kw.keys() - {"requires_grad"} or args and kw
                    or type(grad) is not bool and not isinstance(grad, TensorGrad)
                    or value.leaf is not True or self.inference_mode_seen or self.gradient_mutated
                    or value.floating is None
                    or value.floating is not True and grad is not False):
                raise Unsupported(
                    "requires_grad_ needs a proven leaf and a compatible Boolean flag")
            value.requires_grad = grad if type(grad) is bool else None
            self.gradient_mutated = True
            return value
        if method in {"prod", "item"} and isinstance(value, IntegerTensor):
            if args or kw or not value.valid[0]:
                raise Unsupported("integer tensor reduction requires unchanged literal values")
            if method == "item":
                if math.prod(shape) != 1:
                    raise Unsupported("integer tensor item requires one element")
                return value.values[0]
            product = 1
            for item in value.values:
                product *= item
                if abs(product) > 10**9:
                    raise Unsupported("integer tensor product budget")
            return IntegerTensor((), (product,), floating=False)
        if method == "new_tensor" and len(args) == 1 and not kw:
            literal = self.call(Symbol("torch.tensor"), args, {}, line)
            if isinstance(literal, Tensor):
                return Tensor(literal.shape, floating=value.floating)
        if method == "expand_as" and len(args) == 1 and not kw and isinstance(args[0], Tensor):
            return self.tensor_method(value, "expand", [args[0].shape], {}, line)
        if method in {"view_as", "reshape_as"} and len(args) == 1 and not kw \
                and isinstance(args[0], Tensor):
            return self.tensor_method(value, method.removesuffix("_as"), [args[0].shape], {}, line)
        if method == "copy_" and len(args) == 1 and not kw and isinstance(args[0], Tensor):
            if self.broadcast(value, args[0], line).shape != shape:
                raise ShapeError("SHP003", "copy source cannot broadcast to destination", line)
            self.gradient_mutated = True
            return value
        if method == "norm":
            dim, keep = kw.get("dim"), kw.get("keepdim", False)
            if (args or kw.keys() - {"dim", "keepdim"} or type(dim) is not int
                    or type(keep) is not bool):
                raise Unsupported("norm requires a declared vector reduction axis")
            if not -len(shape) <= dim < len(shape):
                raise ShapeError("SHP001", "norm axis outside tensor rank", line)
            dim %= len(shape)
            return Tensor(tuple(1 if index == dim else size for index, size in enumerate(shape)
                                if keep or index != dim))
        if method == "dim":
            if args or kw:
                raise Unsupported("dim arguments")
            return len(shape)
        if method == "diagonal":
            names = ["offset", "dim1", "dim2"]
            if (len(args) > len(names) or kw.keys() - set(names)
                    or set(names[:len(args)]) & kw.keys()):
                raise Unsupported("diagonal arguments")
            options = dict(zip(names, args, strict=False)) | kw
            offset, dim1, dim2 = (options.get(name, default)
                                  for name, default in zip(names, [0, 0, 1], strict=True))
            if any(type(v) is not int for v in [offset, dim1, dim2]) or abs(offset) > 10**9:
                raise Unsupported("diagonal dimensions")
            if any(not -len(shape) <= d < len(shape) for d in [dim1, dim2]):
                raise ShapeError("SHP001", "diagonal axis outside tensor rank", line)
            dim1, dim2 = dim1 % len(shape), dim2 % len(shape)
            if dim1 == dim2:
                raise ShapeError("SHP003", "diagonal axes must differ", line)
            diagonal_size = max(0, min(shape[dim1], shape[dim2] - offset) if offset >= 0
                                else min(shape[dim1] + offset, shape[dim2]))
            return Tensor(tuple(s for i, s in enumerate(shape) if i not in {dim1, dim2})
                          + (diagonal_size,))
        if method == "size":
            dim = kw.get("dim", args[0] if args else None)
            return shape if dim is None else shape[dim]
        if method == "numel":
            return math.prod(shape)
        if method == "unbind":
            dim = kw.get("dim", args[0] if args else 0)
            if not isinstance(dim, int) or not -len(shape) <= dim < len(shape):
                raise Unsupported("unbind axis")
            dim %= len(shape)
            if shape[dim] > 256:
                raise Unsupported("unbind budget")
            return tuple(Tensor(shape[:dim] + shape[dim + 1:]) for _ in range(shape[dim]))
        if method == "gather":
            dim = kw.get("dim", args[0] if args else None)
            index = kw.get("index", args[1] if len(args) > 1 else None)
            if (not isinstance(dim, int) or not -len(shape) <= dim < len(shape)
                    or not isinstance(index, Tensor) or len(index.shape) != len(shape)):
                raise Unsupported("gather arguments")
            if any(s > shape[i] for i, s in enumerate(index.shape) if i != dim % len(shape)):
                raise ShapeError("SHP003", "gather index exceeds non-gather dimension", line)
            return Tensor(index.shape)
        if method in {"eq", "ne", "lt", "le", "gt", "ge"} and len(args) == 1 and not kw:
            return BooleanMask(self.broadcast(value, args[0], line).shape, floating=False)
        if method == "index_copy" and len(args) == 3 and not kw:
            dim, index, source = args
            if (type(dim) is not int or not -len(shape) <= dim < len(shape)
                    or not isinstance(index, Tensor) or not isinstance(source, Tensor)):
                raise Unsupported("index_copy arguments")
            dim %= len(shape)
            if (len(index.shape) != 1 or len(source.shape) != len(shape)
                    or source.shape[dim] != index.shape[0]
                    or any(a != b for i, (a, b) in enumerate(
                        zip(shape, source.shape, strict=False)) if i != dim)):
                raise ShapeError("SHP003", "index_copy source/index dimensions do not match", line)
            return value
        if method == "masked_fill" and len(args) == 2 and not kw:
            if self.broadcast(value, args[0], line).shape != shape:
                raise ShapeError("SHP003", "masked_fill mask would expand the destination", line)
            return value
        if method == "t" and not args and not kw:
            if len(shape) > 2:
                raise ShapeError("SHP003", "t expects a tensor of rank at most two", line)
            return Tensor(tuple(reversed(shape)), floating=value.floating,
                          strided=value.strided,
                          requires_grad=False if value.requires_grad is False else None,
                          leaf=True if value.requires_grad is False else None,
                          storage_size=value.storage_size, storage_offset=value.storage_offset)
        if method in {"float", "half", "long", "int", "bool", "double", "bfloat16"}:
            if args or kw.keys() - {"memory_format"}:
                raise Unsupported("tensor dtype conversion arguments")
            return Tensor(shape, floating=method in {"float", "half", "double", "bfloat16"})
        if method in {"sin", "cos", "sqrt", "tanh", "log1p", "expm1", "erf", "rsqrt", "exp",
                      "exp2", "sinh", "asinh", "atan", "log2", "neg", "cosh"}:
            if args or kw:
                raise Unsupported(f"{method} arguments")
            if value.floating is not True:
                raise Unsupported(f"{method} requires known floating dtype")
            return Tensor(shape, floating=True)
        if method == "to":
            names = (["dtype", "non_blocking", "copy"] if args and isinstance(
                args[0], (Symbol, TensorDtype)) else ["device", "dtype", "non_blocking", "copy"])
            if (len(args) > len(names) or kw.keys() - {*names, "memory_format"}
                    or set(names[:len(args)]) & kw.keys()):
                raise Unsupported("to arguments")
            options = dict(zip(names, args, strict=False)) | kw
            if any(type(options.get(name, False)) is not bool for name in ["non_blocking", "copy"]):
                raise Unsupported("to conversion flags")
            memory_format = options.get("memory_format")
            if memory_format is not None and (
                    not isinstance(memory_format, Symbol) or memory_format.name not in {
                        "torch.preserve_format", "torch.contiguous_format"}):
                raise Unsupported("to memory format")
            device = options.get("device")
            if device is not None and not (
                    isinstance(device, Device) and device.type in {"cpu", "cuda", "meta"}
                    and (device.index is None or type(device.index) is int
                         and 0 <= device.index <= 127)) and not (
                    isinstance(device, str) and device.split(":")[0] in {"cpu", "cuda", "meta"}
                    and (len(device.split(":")) == 1 or len(device.split(":")) == 2
                         and device.split(":")[1].isdigit()
                         and len(device.split(":")[1]) <= 3
                         and int(device.split(":")[1]) <= 127)):
                raise Unsupported("to device")
            dtype = options.get("dtype")
            if dtype is not None and dtype_floating(dtype) is None:
                raise Unsupported("to dtype")
            storage = (value.strided is True and len(shape) == 1
                       and value.storage_offset == 0 and value.storage_size == shape[0]
                       and (dtype is None or dtype_floating(dtype) is not None))
            floating = dtype_floating(dtype) if dtype is not None else value.floating
            no_grad = value.requires_grad is False
            return Tensor(shape, floating=floating, strided=value.strided,
                          requires_grad=False if no_grad else None, leaf=True if no_grad else None,
                          storage_size=shape[0] if storage else None,
                          storage_offset=0 if storage else None)
        if method == "log_softmax":
            names = ["dim", "dtype"]
            if (len(args) > len(names) or kw.keys() - set(names)
                    or set(names[:len(args)]) & kw.keys()):
                raise Unsupported("log_softmax arguments")
            options = dict(zip(names, args, strict=False)) | kw
            dim = options.get("dim")
            floating = (dtype_floating(options["dtype"]) if options.get("dtype") is not None
                        else value.floating)
            if type(dim) is not int or floating is not True:
                raise Unsupported("log_softmax dimension or dtype")
            if not -max(1, len(shape)) <= dim < max(1, len(shape)):
                raise ShapeError("SHP001", "log_softmax axis outside tensor rank", line)
            return Tensor(shape, floating=True)
        if method == "as_strided":
            names = ["size", "stride", "storage_offset"]
            if (len(args) > len(names) or kw.keys() - set(names)
                    or set(names[:len(args)]) & kw.keys()):
                raise Unsupported("as_strided arguments")
            options = dict(zip(names, args, strict=False)) | kw
            size, stride = options.get("size"), options.get("stride")
            offset = options.get("storage_offset")
            offset = value.storage_offset if offset is None else offset
            if (not isinstance(size, (tuple, list)) or not isinstance(stride, (tuple, list))
                    or len(size) != len(stride) or len(size) > 32
                    or any(type(d) is not int or not 0 <= d <= 10**9 for d in [*size, *stride])
                    or type(offset) is not int or not 0 <= offset <= 10**18):
                raise Unsupported("as_strided size, stride or offset")
            if value.storage_size is None:
                raise Unsupported("as_strided requires known storage bounds")
            if all(size) and offset + sum((d - 1) * s for d, s in zip(size, stride, strict=True)) \
                    >= value.storage_size:
                raise ShapeError("SHP004", "as_strided view exceeds tensor storage", line)
            self.strided_views = True
            return Tensor(tuple(size), floating=value.floating, strided=True,
                          storage_size=value.storage_size, storage_offset=offset)
        if method in {"cuda", "cpu", "contiguous", "clone", "detach",
                      "clamp", "clamp_min", "clamp_max", "relu", "sigmoid", "abs", "square",
                      "logical_not"}:
            floating = value.floating if method in {
                "cuda", "cpu", "contiguous", "clone", "detach", "relu", "abs", "square",
            } else False if method == "logical_not" else None
            return Tensor(shape, floating=floating)
        if method in {"new_zeros", "new_ones", "new_empty", "new_full"}:
            dims = (kw["size"] if "size" in kw else
                    args[0] if args and (len(args) == 1 or method == "new_full") else args)
            if (not isinstance(dims, (tuple, list))
                    or not all(type(d) is int and 0 <= d <= 10**9 for d in dims)):
                raise Unsupported("tensor factory dimensions")
            return Tensor(tuple(dims))
        if method in {"mean", "amax", "amin", "sum", "std", "max", "min", "median",
                      "logsumexp", "any", "all"}:
            dim = kw.get("dim", args[0] if args else tuple(range(len(shape))))
            dims = (dim,) if isinstance(dim, int) else dim
            if dims is None or dims == () or dims == []:
                dims = tuple(range(len(shape)))
            if not isinstance(dims, (tuple, list)) or any(type(d) is not int for d in dims):
                raise Unsupported("reduction dimensions")
            if not all(-len(shape) <= d < len(shape) for d in dims):
                raise ShapeError("SHP001", "reduction axis outside tensor rank", line)
            dims = tuple(d % len(shape) for d in dims)
            if len(set(dims)) != len(dims):
                raise ShapeError("SHP001", "reduction dimensions must be unique", line)
            keep_index = 2 if method == "std" else 1
            keep = kw.get("keepdim", args[keep_index] if len(args) > keep_index else False)
            floating = None
            if (method in {"mean", "sum", "amax", "amin"}
                    and len(args) <= 2 and not kw.keys() - {"dim", "keepdim", "dtype"}
                    and not set(["dim", "keepdim"][:len(args)]) & kw.keys()
                    and type(keep) is bool
                    and ("dtype" not in kw or method in {"mean", "sum"})):
                floating = (dtype_floating(kw["dtype"]) if kw.get("dtype") is not None
                            else True if value.floating is True else None)
                floating = True if floating is True else None
            result = Tensor(tuple(1 if i in dims else size for i, size in enumerate(shape)
                                  if keep or i not in dims), floating=floating)
            if method in {"max", "min", "median"} and (args or "dim" in kw):
                return Reduction(result)
            return result
        if method == "topk":
            size = kw.get("k", args[0] if args else None)
            dim = kw.get("dim", args[1] if len(args) > 1 else -1)
            if not isinstance(size, int) or not isinstance(dim, int):
                raise Unsupported("topk arguments")
            output = list(shape)
            if size < 0 or size > shape[dim]:
                raise ShapeError("SHP004", "topk exceeds selected dimension", line)
            output[dim] = size
            return Reduction(Tensor(tuple(output)))
        if method in {"flip", "roll"}:
            names = ["dims"] if method == "flip" else ["shifts", "dims"]
            if method == "flip" and args and not kw:
                args = [args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args]
            if (len(args) > len(names) or kw.keys() - set(names)
                    or set(names[:len(args)]) & kw.keys()):
                raise Unsupported(f"{method} arguments")
            options = dict(zip(names, args, strict=False)) | kw
            dims = options.get("dims", () if method == "roll" else None)
            if method == "roll":
                shifts = options.get("shifts")
                shifts = [shifts] if type(shifts) is int else shifts
                dims = [] if dims is None else [dims] if type(dims) is int else dims
                if (not isinstance(shifts, (list, tuple)) or not shifts
                        or any(type(shift) is not int or not -(2**63) <= shift < 2**63
                               for shift in shifts)
                        or not isinstance(dims, (list, tuple))
                        or len(shifts) != (len(dims) or 1)):
                    raise Unsupported("roll shifts and dimensions")
            rank = max(1, len(shape)) if method == "flip" else len(shape)
            if (not isinstance(dims, (list, tuple))
                    or any(type(dim) is not int or not -rank <= dim < rank for dim in dims)
                    or method == "flip" and len({dim % rank for dim in dims}) != len(dims)):
                raise Unsupported(f"{method} axes")
            return Tensor(shape, floating=value.floating)
        if method == "flatten":
            start = kw.get("start_dim", args[0] if args else 0) % len(shape)
            end = kw.get("end_dim", args[1] if len(args) > 1 else -1) % len(shape)
            if end < start:
                raise Unsupported("flatten axes")
            return Tensor(shape[:start] + (math.prod(shape[start:end + 1]),) + shape[end + 1:],
                          floating=value.floating)
        if method in {"reshape", "view"}:
            if not args and "shape" in kw:
                args = [kw["shape"]]
            dims = tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list)) \
                else tuple(args)
            if any(not isinstance(d, int) or d < -1 for d in dims) or dims.count(-1) > 1:
                raise Unsupported("reshape dimensions")
            count = math.prod(shape)
            known = math.prod(d for d in dims if d != -1)
            if -1 in dims:
                if known <= 0 or count % known:
                    raise ShapeError("SHP004", f"cannot reshape {shape} to {dims}", line)
                dims = tuple(count // known if d == -1 else d for d in dims)
            elif known != count:
                raise ShapeError("SHP004", f"cannot reshape {shape} to {dims}", line)
            return Tensor(dims, floating=value.floating, strided=value.strided,
                          requires_grad=False if value.requires_grad is False else None,
                          leaf=True if value.requires_grad is False else None)
        if method == "permute":
            dims = tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list)) \
                else tuple(args)
            if (kw or any(type(d) is not int or not -len(shape) <= d < len(shape) for d in dims)
                    or len(dims) != len(shape) or sorted(d % len(shape) for d in dims) !=
                    list(range(len(shape)))):
                raise Unsupported("permute axes")
            return Tensor(tuple(shape[d] for d in dims), floating=value.floating,
                          strided=value.strided,
                          requires_grad=False if value.requires_grad is False else None,
                          leaf=True if value.requires_grad is False else None,
                          storage_size=value.storage_size, storage_offset=value.storage_offset)
        if method == "transpose":
            if (len(args) != 2 or kw
                    or any(type(d) is not int or not -len(shape) <= d < len(shape) for d in args)):
                raise Unsupported("transpose axes")
            dims = list(shape)
            dims[args[0]], dims[args[1]] = dims[args[1]], dims[args[0]]
            return Tensor(tuple(dims), floating=value.floating,
                          strided=value.strided,
                          requires_grad=False if value.requires_grad is False else None,
                          leaf=True if value.requires_grad is False else None,
                          storage_size=value.storage_size, storage_offset=value.storage_offset)
        if method == "repeat":
            repeats = tuple(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple)) \
                else tuple(args)
            if len(repeats) < len(shape) or any(not isinstance(d, int) or d < 0 for d in repeats):
                raise Unsupported("repeat dimensions")
            padded = (1,) * (len(repeats) - len(shape)) + shape
            return Tensor(tuple(x * y for x, y in zip(padded, repeats, strict=True)))
        if method == "expand":
            dims = tuple(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple)) \
                else tuple(args)
            if len(dims) < len(shape) or any(type(d) is not int or d < -1 for d in dims):
                raise Unsupported("expand dimensions")
            leading = len(dims) - len(shape)
            if -1 in dims[:leading]:
                raise Unsupported("expand leading dimension")
            padded = (1,) * leading + shape
            expanded = tuple(old if new == -1 else new
                             for old, new in zip(padded, dims, strict=True))
            if any(old != new and old != 1 for old, new in zip(padded, expanded, strict=True)):
                raise ShapeError("SHP003", "expand changes a non-singleton dimension", line)
            if (isinstance(value, IntegerTensor) and value.valid[0] and not kw
                    and len(shape) == len(expanded) and shape and shape[0] == 1
                    and shape[1:] == expanded[1:] and math.prod(expanded) <= 256):
                return IntegerTensor(expanded, value.values * expanded[0], value.valid,
                                     floating=False)
            if isinstance(value, IntegerTensor):
                value.valid[0] = False
            return Tensor(expanded)
        if method == "squeeze":
            dim = kw.get("dim", args[0] if args else None)
            return Tensor(tuple(s for i, s in enumerate(shape)
                                if s != 1 or (dim is not None and i != dim % len(shape))))
        if method == "unsqueeze":
            dim = kw.get("dim", args[0] if args else 0) % (len(shape) + 1)
            return Tensor(shape[:dim] + (1,) + shape[dim:])
        raise Unsupported(f"tensor.{method}")

    def multihead_attention(self, layer: Layer, args: list[Any], kw: dict[str, Any],
                            line: int) -> tuple[Tensor, Tensor | None]:
        parameters = ["embed_dim", "num_heads", "dropout", "bias", "add_bias_kv",
                      "add_zero_attn", "kdim", "vdim", "batch_first", "device", "dtype"]
        names = ["query", "key", "value", "key_padding_mask", "need_weights", "attn_mask",
                 "average_attn_weights", "is_causal"]
        if (len(layer.args) > len(parameters) or layer.kwargs.keys() - set(parameters)
                or set(parameters[:len(layer.args)]) & layer.kwargs.keys()
                or len(args) > len(names) or kw.keys() - set(names)
                or set(names[:len(args)]) & kw.keys()):
            raise Unsupported("attention arguments")
        options = dict(zip(parameters, layer.args, strict=False)) | layer.kwargs
        inputs = dict(zip(names, args, strict=False)) | kw
        width, heads = options.get("embed_dim"), options.get("num_heads")
        key_width, value_width = options.get("kdim"), options.get("vdim")
        key_width = width if key_width is None else key_width
        value_width = width if value_width is None else value_width
        if any(type(v) is not int or v <= 0 for v in [width, heads, key_width, value_width]):
            raise Unsupported("attention dimensions")
        assert isinstance(width, int) and isinstance(heads, int)
        if width % heads:
            raise ShapeError("SHP002", "attention embedding width must divide into heads", line)
        batch_first = options.get("batch_first", False)
        need_weights = inputs.get("need_weights", True)
        averaged = inputs.get("average_attn_weights", True)
        bias_kv = options.get("add_bias_kv", False)
        zero_attention = options.get("add_zero_attn", False)
        if (any(type(v) is not bool for v in [batch_first, need_weights, averaged,
                                            bias_kv, zero_attention, options.get("bias", True)])
                or inputs.get("is_causal", False) is not False):
            raise Unsupported("attention flags or explicit causal hint")
        dropout = options.get("dropout", 0.0)
        if type(dropout) not in {int, float} or not 0 <= dropout <= 1:
            raise Unsupported("attention dropout")
        query, key, value = (inputs.get(name) for name in names[:3])
        if not isinstance(query, Tensor) or not isinstance(key, Tensor) \
                or not isinstance(value, Tensor):
            raise Unsupported("attention tensor inputs")
        if (len(query.shape) not in {2, 3}
                or any(len(v.shape) != len(query.shape) for v in [key, value])):
            raise Unsupported("attention input ranks")
        if (query.shape[-1] != width or key.shape[-1] != key_width
                or value.shape[-1] != value_width):
            raise ShapeError("SHP002", "attention input embedding width mismatch", line)
        batched = len(query.shape) == 3
        sequence_axis = 1 if batched and batch_first else 0
        batch_axis = 0 if batch_first else 1
        batch = query.shape[batch_axis] if batched else 1
        target, source = query.shape[sequence_axis], key.shape[sequence_axis]
        if (value.shape[sequence_axis] != source or batched and any(
            v.shape[batch_axis] != batch for v in [key, value]
        )):
            raise ShapeError("SHP003", "attention key/value lengths or batch sizes differ", line)
        for name, shapes in [
            ("key_padding_mask", {(batch, source)} if batched else {(source,)}),
            ("attn_mask", {(target, source), (batch * heads, target, source)}),
        ]:
            mask = inputs.get(name)
            if mask is not None:
                if not isinstance(mask, Tensor):
                    raise Unsupported("attention mask metadata")
                if mask.shape not in shapes:
                    raise ShapeError("SHP003", f"attention {name} shape mismatch", line)
        self.operations += 1
        weights = ((batch,) if batched else ()) + (() if averaged else (heads,)) + (
            target, source + bias_kv + zero_attention)
        return Tensor(query.shape), Tensor(weights) if need_weights else None

    def transformer_encoder(self, layer: Layer, args: list[Any], kw: dict[str, Any],
                            line: int) -> Tensor:
        def option(owner: Layer, key: str, index: int, default: Any = None) -> Any:
            return owner.kwargs.get(key, owner.args[index] if len(owner.args) > index else default)

        encoder = layer.name == "TransformerEncoder"
        names = ["src", "mask" if encoder else "src_mask", "src_key_padding_mask", "is_causal"]
        if len(args) > len(names) or kw.keys() - set(names) or set(names[:len(args)]) & kw.keys():
            raise Unsupported("transformer forward arguments")
        inputs = dict(zip(names, args, strict=False)) | kw
        value = inputs.get("src")
        block = option(layer, "encoder_layer", 0) if encoder else layer
        if not isinstance(block, Layer) or block.name != "TransformerEncoderLayer":
            raise Unsupported("custom transformer encoder layer")
        parameters = ["d_model", "nhead", "dim_feedforward", "dropout", "activation",
                      "layer_norm_eps", "batch_first", "norm_first", "bias", "device", "dtype"]
        if (len(block.args) > len(parameters) or block.kwargs.keys() - set(parameters)
                or set(parameters[:len(block.args)]) & block.kwargs.keys()):
            raise Unsupported("transformer constructor arguments")
        if encoder:
            parameters = ["encoder_layer", "num_layers", "norm",
                          "enable_nested_tensor", "mask_check"]
            if (len(layer.args) > len(parameters) or layer.kwargs.keys() - set(parameters)
                    or set(parameters[:len(layer.args)]) & layer.kwargs.keys()):
                raise Unsupported("transformer constructor arguments")
            layers = option(layer, "num_layers", 1)
            if type(layers) is not int or layers < 1:
                raise Unsupported("transformer layer count")
        width, heads = option(block, "d_model", 0), option(block, "nhead", 1)
        hidden = option(block, "dim_feedforward", 2, 2048)
        if any(type(v) is not int or v <= 0 for v in [width, heads, hidden]):
            raise Unsupported("transformer dimensions")
        if width % heads:
            raise ShapeError(
                "SHP002", "transformer embedding width must divide into attention heads", line)
        activation = option(block, "activation", 4, "relu")
        if not (isinstance(activation, str) and activation in {"relu", "gelu"}):
            raise Unsupported("custom transformer activation")
        if not isinstance(value, Tensor) or len(value.shape) not in {2, 3}:
            raise Unsupported("transformer input rank")
        if value.shape[-1] != width:
            raise ShapeError("SHP002", "transformer input embedding width mismatch", line)
        batch_first = option(block, "batch_first", 6, False)
        if type(batch_first) is not bool or inputs.get("is_causal") not in (None, False):
            raise Unsupported("transformer layout or explicit causal hint")
        batch = (value.shape[0] if batch_first else value.shape[1]) if len(value.shape) == 3 else 1
        sequence = value.shape[1] if batch_first and len(value.shape) == 3 else value.shape[0]
        for key, shapes in [
            (names[1], {(sequence, sequence), (batch * heads, sequence, sequence)}),
            ("src_key_padding_mask",
             {(batch, sequence)} if len(value.shape) == 3 else {(sequence,)}),
        ]:
            mask = inputs.get(key)
            if mask is not None:
                if not isinstance(mask, Tensor):
                    raise Unsupported("transformer mask metadata")
                if mask.shape not in shapes:
                    raise ShapeError("SHP003", f"transformer {key} shape mismatch", line)
        norm = option(layer, "norm", 2) if encoder else None
        self.operations += 1
        return self.call(norm, [value], {}, line) if norm is not None else value

    def layer(self, layer: Layer, value: Tensor, line: int) -> Tensor:
        if not isinstance(value, Tensor):
            raise Unsupported("non-tensor layer input")
        name, args, kw = layer.name, layer.args, layer.kwargs

        def parameter(key: str, index: int, default: Any = None) -> Any:
            return kw.get(key, args[index] if len(args) > index else default)

        self.operations += 1
        if name == "Sequential":
            for child in args:
                value = self.call(child, [value], {}, line)
            return value
        if name == "LazyLinear":
            if not value.shape:
                raise ShapeError("SHP002", "LazyLinear expects at least one input dimension", line)
            expected = layer.kwargs.setdefault("_inferred_features", value.shape[-1])
            if expected != value.shape[-1]:
                raise ShapeError("SHP002", f"initialized LazyLinear expects {expected} features, "
                                 f"but receives shape {value.shape}", line)
            return Tensor(value.shape[:-1] + (parameter("out_features", 0),))
        if name == "Linear":
            expected = parameter("in_features", 0)
            if not value.shape or value.shape[-1] != expected:
                raise ShapeError("SHP002", f"Linear expects {expected} features, "
                                 f"but receives shape {value.shape}", line)
            return Tensor(value.shape[:-1] + (parameter("out_features", 1),))
        if name == "Embedding":
            count, width = parameter("num_embeddings", 0), parameter("embedding_dim", 1)
            if type(count) is not int or type(width) is not int or count <= 0 or width <= 0:
                raise Unsupported("embedding dimensions")
            return Tensor((*value.shape, width))
        if name in {"Conv1d", "Conv2d", "Conv3d"}:
            spatial = int(name[4])
            if len(value.shape) not in {spatial + 1, spatial + 2}:
                raise ShapeError("SHP003", f"{name} requires rank {spatial + 1} or {spatial + 2}, "
                                 f"but receives shape {value.shape}", line)
            if len(value.shape) != spatial + 2:
                raise Unsupported("unbatched convolution")
            if value.shape[1] != parameter("in_channels", 0):
                raise ShapeError("SHP002", "convolution input channel mismatch", line)

            def dimensions(key: str, index: int, default: Any) -> tuple[int, ...]:
                item = parameter(key, index, default)
                if isinstance(item, int):
                    return (item,) * spatial
                if isinstance(item, (tuple, list)) and len(item) == spatial:
                    return tuple(item)
                raise Unsupported(f"convolution {key}")

            kernel, stride = dimensions("kernel_size", 2, None), dimensions("stride", 3, 1)
            padding, dilation = dimensions("padding", 4, 0), dimensions("dilation", 5, 1)
            output = tuple((size + 2 * p - d * (k - 1) - 1) // s + 1
                           for size, k, s, p, d in zip(value.shape[2:], kernel, stride,
                                                       padding, dilation, strict=True))
            if min(output) <= 0:
                raise ShapeError("SHP004", "convolution has an empty spatial output", line)
            return Tensor((value.shape[0], parameter("out_channels", 1), *output))
        if name == "LayerNorm":
            normalized = parameter("normalized_shape", 0)
            normalized = (normalized,) if isinstance(normalized, int) else tuple(normalized)
            if not normalized or any(type(v) is not int or v < 0 for v in normalized):
                raise Unsupported("LayerNorm dimensions")
            if value.shape[-len(normalized):] != normalized:
                raise ShapeError("SHP002", "LayerNorm normalized shape mismatch", line)
            return value
        if name in {"ReLU", "GELU", "SiLU", "Dropout", "Dropout2d", "Identity", "Sigmoid",
                    "Tanh", "GroupNorm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d"}:
            if (self.strided_views and name in {"ReLU", "SiLU", "Dropout", "Dropout2d"}
                    and parameter("inplace", 1 if name.startswith("Dropout") else 0,
                                  False) is not False):
                raise Unsupported("tensor mutation after as_strided requires alias analysis")
            return value
        if name == "Flatten":
            result = self.tensor_method(value, "flatten", args or [1], kw, line)
            assert isinstance(result, Tensor)
            return result
        if name in {"AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "AdaptiveAvgPool3d",
                    "AdaptiveMaxPool1d"}:
            spatial = 1 if name.endswith("1d") else 3 if name.endswith("3d") else 2
            size = parameter("output_size", 0)
            if name == "AdaptiveMaxPool1d":
                names: tuple[str, ...] = ("output_size", "return_indices")
                if (len(args) > 2 or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()
                        or type(parameter("return_indices", 1, False)) is not bool):
                    raise Unsupported("pool parameters")
                pool_dimensions = (size,) if type(size) is int else size
                if (not isinstance(pool_dimensions, (tuple, list)) or len(pool_dimensions) != 1
                        or type(pool_dimensions[0]) is not int or pool_dimensions[0] <= 0
                        or len(value.shape) not in {2, 3}):
                    raise Unsupported("pool dimensions")
                if parameter("return_indices", 1, False):
                    raise Unsupported("pool indices")
                return Tensor(value.shape[:-1] + tuple(pool_dimensions))
            output = (size,) * spatial if isinstance(size, int) else tuple(size)
            if len(value.shape) != spatial + 2 or len(output) != spatial:
                raise Unsupported("pool dimensions")
            output = tuple(old if new is None else new
                           for old, new in zip(value.shape[2:], output, strict=True))
            if name == "AdaptiveMaxPool2d" and parameter("return_indices", 1, False):
                raise Unsupported("pool indices")
            return Tensor(value.shape[:2] + output)
        if name in {"AvgPool2d", "MaxPool2d", "MaxPool1d"}:
            spatial = 1 if name == "MaxPool1d" else 2
            if len(value.shape) not in {spatial + 1, spatial + 2}:
                raise Unsupported("pool dimensions")
            if name == "MaxPool1d":
                names = ("kernel_size", "stride", "padding", "dilation",
                         "return_indices", "ceil_mode")
                if (len(args) > len(names) or kw.keys() - set(names)
                        or set(names[:len(args)]) & kw.keys()
                        or type(parameter("ceil_mode", 5, False)) is not bool
                        or type(parameter("return_indices", 4, False)) is not bool):
                    raise Unsupported("pool parameters")
            kernel = parameter("kernel_size", 0)
            stride = parameter("stride", 1)
            stride = kernel if stride is None else stride
            padding = parameter("padding", 2, 0)
            pool_dilation = parameter("dilation", 3, 1) if name.startswith("MaxPool") else 1
            if name.startswith("MaxPool") and parameter("return_indices", 4, False):
                raise Unsupported("pool indices")
            if spatial == 1 and any(
                    type(v) is not int and not (
                        isinstance(v, (tuple, list)) and len(v) == 1 and type(v[0]) is int)
                    for v in (kernel, stride, padding, pool_dilation)):
                raise Unsupported("pool parameters")
            pairs = [(v,) * spatial if isinstance(v, int) else tuple(v)
                     for v in (kernel, stride, padding, pool_dilation)]
            if any(len(pair) != spatial for pair in pairs):
                raise Unsupported("pool parameters")
            if spatial == 1 and any(type(v) is not int for pair in pairs for v in pair):
                raise Unsupported("pool parameters")
            pooled = []
            for size, k, s, p, d in zip(value.shape[-spatial:], *pairs, strict=True):
                if k <= 0 or s <= 0 or d <= 0 or p < 0 or p > k // 2:
                    raise Unsupported("pool parameters")
                ceil = parameter("ceil_mode", 5 if name.startswith("MaxPool") else 3, False)
                out = (size + 2 * p - d * (k - 1) - 1 + (s - 1 if ceil else 0)) // s + 1
                if ceil and (out - 1) * s >= size + p:
                    out -= 1
                if out <= 0:
                    raise ShapeError("SHP004", "pool has an empty output", line)
                pooled.append(out)
            return Tensor(value.shape[:-spatial] + tuple(pooled))
        raise Unsupported(f"layer {name}")


def _analyze_shapes_once(tree: ast.Module, adapter_name: str, scenario: dict[str, Any],
                         manifest: dict[str, Any],
                         set_orders: tuple[tuple[Any, ...], ...]) -> dict[str, Any]:
    interpreter: Interpreter | None = None
    try:
        interpreter = Interpreter(tree, set_orders, manifest["task"].get("fixture_root"))
        definition = interpreter.env.get(adapter_name)
        if not isinstance(definition, ast.ClassDef):
            raise Unsupported("adapter is not a local class")
        adapter = interpreter.call(definition, [], {}, definition.lineno)
        factory = next((n for n in definition.body if isinstance(n, ast.FunctionDef)
                        and n.name == "build_model"), None)
        if factory is None:
            raise Unsupported("missing model factory")
        context = {**manifest.get("scenarios", {}).get("parameters", {}),
                   "device": "cuda", "manifest": manifest, "scenario": scenario,
                   "fixture_root": manifest["task"].get("fixture_root")}
        model = interpreter.function(factory, [adapter, context], {})
        builder = next((n for n in definition.body if isinstance(n, ast.FunctionDef)
                        and n.name == "build_train_batch"), None)
        training = next((n for n in definition.body if isinstance(n, ast.FunctionDef)
                         and n.name == "training_step"), None)
        if builder is None or training is None:
            raise Unsupported("local batch builder and training_step required")
        batch = interpreter.function(builder, [adapter, scenario, "cuda"], {})
        interpreter.target_model = model
        try:
            interpreter.function(training, [adapter, model, batch, context], {})
        except ForwardResult as result:
            output = result.output
        else:
            raise Unsupported("training_step did not call the model")
        result_evidence: dict[str, Any] = {
            "status": "PASS", "operations": interpreter.operations,
            "scope": "first training forward shapes only",
        }
        if isinstance(output, Tensor):
            result_evidence["output_shape"] = list(output.shape)
        else:
            output_shapes = []

            def visit(value: Any, path: list[Any]) -> None:
                assert interpreter is not None
                interpreter.tick()
                if isinstance(value, Tensor):
                    output_shapes.append({"path": path, "shape": list(value.shape)})
                elif isinstance(value, (list, tuple, dict)):
                    items = value.items() if isinstance(value, dict) else enumerate(value)
                    for key, item in items:
                        if not isinstance(key, (str, int)):
                            raise Unsupported("forward output key")
                        visit(item, path + [key])
                elif value is not None:
                    raise Unsupported("non-tensor forward output")

            visit(output, [])
            if not output_shapes:
                raise Unsupported("non-tensor forward output")
            result_evidence["output_shapes"] = output_shapes
        return result_evidence
    except ShapeError as exc:
        return {"status": "FAIL", "code": exc.code, "message": exc.message, "line": exc.line,
                "operations": interpreter.operations if interpreter else 0}
    except (Unsupported, FixtureUnavailable, OSError, KeyError, TypeError, ValueError,
            IndexError, ZeroDivisionError,
            RecursionError) as exc:
        return {"status": "UNKNOWN", "reason": str(exc)[:200],
                "operations": interpreter.operations if interpreter else 0}


class SubmissionInterpreter(Interpreter):
    """Resolve ordinary imports from declared top-level modules without importing them."""

    random_choices: tuple[bool, ...] | None = None
    random_iteration: int = 0
    cpu_inputs: tuple[Tensor, ...] = ()

    def truth(self, value: Any) -> bool:
        if isinstance(value, RandomPredicate):
            if self.random_choices is None:
                raise Unsupported("random branching outside the shared forward")
            index = self.random_iteration
            self.random_iteration += 1
            if index >= len(self.random_choices):
                raise RandomBranchRequired()
            return self.random_choices[index]
        return super().truth(value)

    def missing_file_handler(self, node: ast.Try,
                             env: dict[str, Any]) -> list[ast.stmt] | None:
        known_missing = super().missing_file_handler(node, env)
        if known_missing is not None:
            return known_missing
        if (self.dependencies.get("timm") != "1.0.26" or node.finalbody or node.orelse
                or len(node.body) != 1 or len(node.handlers) != 1):
            return None
        handler = node.handlers[0]
        if (not isinstance(handler.type, ast.Name)
                or handler.type.id not in {"OSError", "Exception"}
                or handler.type.id in env or handler.name or len(handler.body) != 1):
            return None
        statements = [node.body[0], handler.body[0]]
        normalized = []
        for statement, pretrained in zip(statements, (True, False), strict=True):
            if not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Call):
                return None
            call = statement.value
            function = self.expr(call.func, env)
            if (not isinstance(function, Symbol) or function.name != "timm.create_model"
                    or len(call.args) != 1 or not isinstance(call.args[0], ast.Constant)
                    or call.args[0].value not in {"vit_base_patch16_dinov3.lvd1689m",
                                                 "vit_small_patch16_224.dino"}
                    or any(kw.arg not in {"pretrained", "num_classes", "global_pool"}
                           or not isinstance(kw.value, (ast.Constant, ast.Name)
                                                if kw.arg == "pretrained" else ast.Constant)
                           for kw in call.keywords)):
                return None
            flags = [kw.value for kw in call.keywords if kw.arg == "pretrained"]
            if len(flags) != 1 or self.expr(flags[0], env) is not pretrained:
                return None
            copied = copy.deepcopy(statement)
            assert isinstance(copied.value, ast.Call)
            copied.value.keywords = [kw for kw in copied.value.keywords if kw.arg != "pretrained"]
            normalized.append(ast.dump(copied))
        if normalized[0] != normalized[1]:
            return None
        # Both successful paths have the same architecture. Weight loading and
        # any uncaught exception still require the independent CPU startup check.
        return handler.body

    def __init__(self, tree: ast.Module, path: Path,
                 modules: dict[str, tuple[Path, ast.Module]], *,
                 resources: tuple[str, ...] = (),
                 paths: dict[str, str] | None = None,
                 dependencies: dict[str, str] | None = None,
                 parent: SubmissionInterpreter | None = None) -> None:
        self.modules = modules
        self.resources = resources
        self.paths: dict[str, str] = parent.paths if parent else (paths or {})
        self.dependencies: dict[str, str] = parent.dependencies if parent else (dependencies or {})
        self.library_paths: dict[str, str] = parent.library_paths if parent else {}
        self.module_bindings: dict[str, dict[str, Any]] = (parent.module_bindings
                                                        if parent else {})
        self.definition_scopes: dict[int, tuple[Path, dict[str, Any]]] = (
            parent.definition_scopes if parent else {})
        self.source_paths: list[str] = parent.source_paths if parent else [str(path)]
        self.loading: set[Path] = parent.loading if parent else set()
        self.resource_metadata: FixtureMetadata = (parent.resource_metadata
                                                  if parent else FixtureMetadata(None))
        self.failure_file: str | None = None
        self.loading.add(path)
        try:
            super().__init__(tree, cuda_available=False,
                             environment=parent.environment if parent else {},
                             filesystem_mutated=parent.filesystem_mutated if parent else False)
            self._register(tree, path, self.env)
        finally:
            self.loading.remove(path)

    def _register(self, tree: ast.Module, path: Path, env: dict[str, Any]) -> None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                self.definition_scopes[id(node)] = path, env
        for name, (module_path, _) in self.modules.items():
            if module_path == path:
                self.module_bindings[name] = env

    def import_symbol(self, name: str) -> Symbol:
        module = name.split('.', 1)[0]
        if module in self.modules and module not in self.module_bindings:
            if len(self.module_bindings) + len(self.loading) >= 32:
                raise Unsupported("declared module analysis budget")
            path, tree = self.modules[module]
            if path in self.loading:
                raise Unsupported("circular declared module setup")
            self.source_paths.append(str(path))
            try:
                imported = SubmissionInterpreter(tree, path, self.modules,
                                                 resources=self.resources, parent=self)
            except (Unsupported, FixtureUnavailable) as exc:
                raise Unsupported(f"declared module {module}: {exc}") from exc
            self.steps += imported.steps
            self.operations += imported.operations
            self.tick()
            self.environment_mutated |= imported.environment_mutated
            self.filesystem_mutated |= imported.filesystem_mutated
        return Symbol(name)

    def expr(self, node: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(node, ast.Name) and node.id == "hasattr" and node.id not in env:
            return Symbol("hasattr")
        if (isinstance(node, ast.Name) and isinstance(env.get(node.id),
                (ColumnValues, ColumnLength, DatasetIndices))):
            return env[node.id]
        if (isinstance(node, ast.Name) and isinstance(value := env.get(node.id), UnknownValue)
                and value.value_type is str):
            return value  # Pure path expressions can retain unresolved configuration.
        value = super().expr(node, env)
        if (isinstance(node, ast.Attribute) and node.attr == "device"
                and isinstance(value, tuple) and len(value) == 2
                and any(value[0] is tensor for tensor in self.cpu_inputs)):
            return Device("cpu")
        if (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Layer)
                and value[0].name in {"transformers.ViTConfig", "transformers.ViTModel",
                                      "transformers.ViTOutput", "transformers.Siglip2VisionConfig",
                                      "transformers.Siglip2VisionModel",
                                      "transformers.Siglip2Encoder"}
                and value[1] in value[0].kwargs):
            return value[0].kwargs[value[1]]
        if (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Layer)
                and value[0].name in {"timm.tf_efficientnet_b0.ns_jft_in1k",
                                      "timm.vit_small_patch16_224",
                                     "timm.vit_small_patch16_224.dino",
                                      "timm.vit_base_patch16_dinov3.lvd1689m"}
                and value[1] == "num_features"):
            return {"timm.tf_efficientnet_b0.ns_jft_in1k": 1280,
                    "timm.vit_small_patch16_224": 384,
                    "timm.vit_small_patch16_224.dino": 384,
                    "timm.vit_base_patch16_dinov3.lvd1689m": 768}[value[0].name]
        if (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Layer)
                and value[0].name in {"timm.vit_small_patch16_224",
                                      "timm.vit_small_patch16_224.dino",
                                      "timm.vit_base_patch16_dinov3.lvd1689m"}
                and value[1] == "num_prefix_tokens"):
            return 5 if value[0].name == "timm.vit_base_patch16_dinov3.lvd1689m" else 1
        if (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Layer)
                and value[0].name in {"timm.tf_efficientnet_b0.ns_jft_in1k",
                                      "timm.vit_small_patch16_224",
                                     "timm.vit_small_patch16_224.dino",
                                      "timm.vit_base_patch16_dinov3.lvd1689m"}
                and value[1] in value[0].kwargs["_children"]):
            return value[0].kwargs["_children"][value[1]]
        if isinstance(value, Symbol) and '.' in value.name:
            module, attribute = value.name.split('.', 1)
            if module in self.modules:
                self.import_symbol(module)
                bindings = self.module_bindings[module]
                name, _, suffix = attribute.partition('.')
                if name not in bindings:
                    raise Unsupported(f"unresolved declared module attribute {value.name}")
                value = bindings[name]
                if isinstance(value, UnknownValue):
                    raise Unsupported(value.reason)
                if suffix:
                    if not isinstance(value, Symbol):
                        raise Unsupported("nested declared module attribute")
                    value = Symbol(f"{value.name}.{suffix}")
        return value

    def call(self, value: Any, args: list[Any], kw: dict[str, Any], line: int) -> Any:
        if isinstance(value, Symbol) and value.name == "torch.as_tensor":
            dtype = kw.get("dtype")
            if (len(args) != 1 or kw.keys() - {"dtype"}
                    or dtype is not None and (not isinstance(dtype, Symbol) or dtype.name not in {
                        "torch.float16", "torch.half", "torch.float32", "torch.float",
                        "torch.float64", "torch.double", "torch.bfloat16", "torch.int8",
                        "torch.int16", "torch.int32", "torch.int64", "torch.uint8",
                        "torch.long", "torch.int", "torch.bool",
                    })):
                raise Unsupported("as_tensor literal arguments")
            return super().call(Symbol("torch.tensor"), args, kw, line)
        if isinstance(value, Symbol) and len(args) == 1 and not kw:
            if value.name == "len" and isinstance(args[0], (ColumnValues, DatasetIndices)):
                return ColumnLength(args[0].reason)
            if value.name == "numpy.arange" and isinstance(args[0], ColumnLength):
                return DatasetIndices(args[0].reason)
        if (isinstance(value, Symbol) and value.name == "sklearn.model_selection.train_test_split"
                and len(args) == 1 and isinstance(args[0], DatasetIndices)
                and kw.keys() == {"test_size", "random_state", "shuffle"}
                and type(kw["test_size"]) is float and 0 < kw["test_size"] < 1
                and type(kw["random_state"]) is int and 0 <= kw["random_state"] < 2**32
                and kw["shuffle"] is True):
            return DatasetIndices(args[0].reason), DatasetIndices(args[0].reason)
        if (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Layer)
                and value[0].name.startswith(("timm.EfficientNet.", "timm.DinoV3.", "timm.ViT."))):
            raise Unsupported("timm child module methods require further analysis")
        if (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Layer)
                and value[0].name == "timm.tf_efficientnet_b0.ns_jft_in1k"
                and value[1] == "reset_classifier"):
            classes = args[0] if len(args) == 1 and not kw else kw.get("num_classes")
            if (not (len(args) == 1 and not kw or not args and kw.keys() == {"num_classes"})
                    or type(classes) is not int or classes != 0):
                raise Unsupported("timm classifier reset requires zero classes and default pooling")
            value[0].kwargs["num_classes"] = 0
            return None
        if isinstance(value, Symbol) and value.name == "torch.nn.functional.interpolate":
            size = kw.get("size")
            if (len(args) != 1 or not isinstance(args[0], Tensor)
                    or args[0].floating is False
                    or kw.keys() != {"size", "mode", "align_corners"}
                    or kw["mode"] != "bilinear" or type(kw["align_corners"]) is not bool
                    or not isinstance(size, (tuple, list)) or len(size) != 2
                    or any(type(item) is not int for item in size)):
                raise Unsupported("interpolate requires a declared bilinear size and corner policy")
            if len(args[0].shape) != 4 or min(*args[0].shape, *size) <= 0:
                raise ShapeError("SHP003", "bilinear interpolation requires positive NCHW and size",
                                 line)
            self.operations += 1
            return Tensor((*args[0].shape[:2], *size), floating=args[0].floating)
        if (isinstance(value, Symbol) and value.name == "hasattr" and len(args) == 2
                and not kw and isinstance(args[0], Layer)
                and args[0].name in {"timm.tf_efficientnet_b0.ns_jft_in1k",
                                     "timm.vit_small_patch16_224",
                                     "timm.vit_small_patch16_224.dino",
                                     "timm.vit_base_patch16_dinov3.lvd1689m"}
                and type(args[1]) is str and args[1] in args[0].kwargs["_children"]):
            return True
        if (isinstance(value, Symbol) and value.name == "getattr" and len(args) in {2, 3}
                and not kw and isinstance(args[0], Layer)
                and args[0].name in {"timm.vit_small_patch16_224",
                                     "timm.vit_small_patch16_224.dino",
                                     "timm.vit_base_patch16_dinov3.lvd1689m"}
                and args[1] == "num_prefix_tokens"):
            return 5 if args[0].name == "timm.vit_base_patch16_dinov3.lvd1689m" else 1
        if (isinstance(value, Symbol) and value.name == "getattr" and len(args) in {2, 3}
                and not kw and isinstance(args[0], Layer)
                and args[0].name == "timm.tf_efficientnet_b0.ns_jft_in1k"
                and type(args[1]) is str and args[1] in args[0].kwargs["_children"]):
            return args[0].kwargs["_children"][args[1]]
        if (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Layer)
                and value[0].name == "transformers.Siglip2VisionModel"
                and value[1] == "requires_grad_" and len(args) == 1
                and type(args[0]) is bool and not kw):
            return value[0]
        if isinstance(value, Layer) and value.name == "transformers.Siglip2VisionModel":
            input_names = ("pixel_values", "pixel_attention_mask", "spatial_shapes")
            if len(args) > 3 or set(input_names[:len(args)]) & kw.keys():
                raise ShapeError("SHP003", "Siglip2 forward has repeated or excess arguments", line)
            inputs = dict(zip(input_names, args, strict=False)) | kw
            missing = set(input_names) - inputs.keys()
            if missing:
                raise ShapeError("SHP003", "Siglip2 forward requires " + ", ".join(sorted(missing)),
                                 line)
            if kw.keys() - set(input_names):
                raise Unsupported("Siglip2 forward options")
            pixels = inputs["pixel_values"]
            if not isinstance(pixels, Tensor):
                raise Unsupported("Siglip2 requires tensor pixel_values")
            config = value.kwargs["config"].kwargs
            width = config["num_channels"] * config["patch_size"] ** 2
            if not pixels.shape or pixels.shape[-1] != width:
                raise ShapeError("SHP002", f"Siglip2 patch projection expects {width} features, "
                                 f"but receives shape {pixels.shape}", line)
            raise Unsupported("Siglip2 spatial values and attention mask require further analysis")
        if isinstance(value, Layer) and value.name == "transformers.ViTModel":
            if (len(args) > 1 or args and "pixel_values" in kw
                    or kw.keys() - {"pixel_values", "interpolate_pos_encoding", "return_dict"}
                    or kw.get("interpolate_pos_encoding", False) is not False
                    or kw.get("return_dict", True) is not True):
                raise Unsupported("ViT forward options")
            pixels = args[0] if args else kw.get("pixel_values")
            if not isinstance(pixels, Tensor):
                raise Unsupported("ViT requires tensor pixel_values")
            config = value.kwargs["config"].kwargs
            shape = pixels.shape
            if (len(shape) != 4 or shape[0] <= 0 or shape[1] != config["num_channels"]
                    or shape[2:] != (config["image_size"], config["image_size"])):
                raise ShapeError("SHP003", "ViT pixels must match the configured NCHW shape", line)
            tokens = (config["image_size"] // config["patch_size"]) ** 2 + 1
            if value is self.target_model:
                self.target_model_called = True
            self.operations += 1
            return Layer("transformers.ViTOutput", [], {
                "last_hidden_state": Tensor((shape[0], tokens, config["hidden_size"])),
                "pooler_output": Tensor((shape[0], config["hidden_size"])),
            })
        model = (value[0] if isinstance(value, tuple) and len(value) == 2
                 and value[1] == "forward_features" else value)
        if isinstance(model, Layer) and model.name.startswith("timm."):
            if len(args) != 1 or kw or not isinstance(args[0], Tensor):
                raise Unsupported("timm forward arguments")
            shape = args[0].shape
            if len(shape) != 4 or shape[1] != 3 or min(shape) <= 0:
                raise ShapeError("SHP003", "timm input requires positive NCHW with 3 channels",
                                 line)
            features = model is not value
            self.operations += 1
            if model.name == "timm.tf_efficientnet_b0.ns_jft_in1k":
                spatial = tuple((size + 31) // 32 for size in shape[2:])
                if model.training and shape[0] * math.prod(spatial) == 1:
                    raise ShapeError("SHP004", "training BatchNorm requires more than one value",
                                     line)
                classes = 1280 if model.kwargs.get("num_classes") == 0 else 1000
                output = Tensor((shape[0], 1280, *spatial) if features else (shape[0], classes))
            elif model.name in {"timm.vit_small_patch16_224", "timm.vit_small_patch16_224.dino"}:
                if shape[2:] != (224, 224):
                    raise ShapeError("SHP003", "ViT requires the configured 224 by 224 image size",
                                     line)
                output = Tensor((shape[0], 197, 384) if features or not model.kwargs.get(
                    "global_pool", "token") else (shape[0], 384))
            elif model.name == "timm.vit_base_patch16_dinov3.lvd1689m":
                if any(size % 16 for size in shape[2:]):
                    raise ShapeError("SHP003", "DINOv3 image dimensions must be divisible by 16",
                                     line)
                tokens = math.prod(size // 16 for size in shape[2:]) + 5
                output = Tensor((shape[0], tokens, 768) if features or not model.kwargs.get(
                    "global_pool", "avg") else (shape[0], 768))
            else:
                raise Unsupported("unmodeled timm architecture")
            if model is self.target_model:
                self.target_model_called = True
            return output
        if isinstance(value, Symbol):
            if value.name == "transformers.Siglip2VisionConfig":
                if self.dependencies.get("transformers") != "5.16.1":
                    raise Unsupported("Siglip2 requires a supported declared Transformers version")
                config = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
                          "intermediate_size": 3072, "num_channels": 3, "patch_size": 16,
                          "num_patches": 256}
                if (args or kw.keys() - config.keys()
                        or any(type(item) is not int or item <= 0 for item in kw.values())):
                    raise Unsupported("Siglip2 config requires supported positive dimensions")
                config.update(kw)
                if config["num_hidden_layers"] > 128:
                    raise Unsupported("Siglip2 layer analysis budget")
                return Layer("transformers.Siglip2VisionConfig", [], config)
            if value.name == "transformers.Siglip2VisionModel":
                if (len(args) != 1 or kw or not isinstance(args[0], Layer)
                        or args[0].name != "transformers.Siglip2VisionConfig"):
                    raise Unsupported("Siglip2 factory requires the supported configuration")
                config = args[0].kwargs
                if config["hidden_size"] % config["num_attention_heads"]:
                    raise ShapeError("SHP002", "Siglip2 hidden size must divide into heads", line)
                encoder = Layer("transformers.Siglip2Encoder", [], {"layers": [
                    Layer("transformers.Siglip2EncoderLayer", [], {})
                    for _ in range(config["num_hidden_layers"])]})
                return Layer("transformers.Siglip2VisionModel", [], {
                    "config": args[0], "encoder": encoder,
                    "post_layernorm": Layer("LayerNorm", [config["hidden_size"]], {}),
                })
            if value.name == "transformers.ViTConfig":
                if self.dependencies.get("transformers") != "5.16.1":
                    raise Unsupported("ViT requires a supported declared Transformers version")
                config = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
                          "intermediate_size": 3072, "image_size": 224, "patch_size": 16,
                          "num_channels": 3}
                if (args or kw.keys() - config.keys()
                        or any(type(item) is not int or item <= 0 for item in kw.values())):
                    raise Unsupported("ViT config requires supported positive integer dimensions")
                config.update(kw)
                return Layer("transformers.ViTConfig", [], config)
            if value.name in {"transformers.AutoModel.from_config", "transformers.ViTModel"}:
                if (len(args) != 1 or kw or not isinstance(args[0], Layer)
                        or args[0].name != "transformers.ViTConfig"):
                    raise Unsupported("ViT factory requires the supported configuration")
                config = args[0].kwargs
                if config["hidden_size"] < config["num_attention_heads"]:
                    raise ShapeError("SHP002", "ViT attention head width must be positive", line)
                if config["patch_size"] > config["image_size"]:
                    raise ShapeError("SHP003", "ViT patch size exceeds the configured image", line)
                return Layer("transformers.ViTModel", [], {"config": args[0]})
            if value.name == "timm.create_model":
                if self.dependencies.get("timm") != "1.0.26":
                    raise Unsupported("timm factory requires a supported declared version")
                if (len(args) != 1 or type(args[0]) is not str
                        or kw.get("pretrained", False) is not False):
                    raise Unsupported("timm factory arguments or pretrained asset loading")
                if args[0] == "tf_efficientnet_b0.ns_jft_in1k":
                    if kw.keys() - {"pretrained"}:
                        raise Unsupported("timm EfficientNet factory options")
                elif args[0] in {"vit_small_patch16_224", "vit_small_patch16_224.dino",
                                 "vit_base_patch16_dinov3.lvd1689m"}:
                    if (kw.keys() - {"pretrained", "num_classes", "global_pool"}
                            or type(kw.get("num_classes")) is not int or kw["num_classes"] != 0
                            or kw.get("global_pool", "token") not in {"", "avg", "token"}):
                        raise Unsupported("timm ViT factory options")
                else:
                    raise Unsupported("unmodeled timm architecture")
                if args[0] == "tf_efficientnet_b0.ns_jft_in1k":
                    kw["_children"] = {
                        "blocks": Layer("Sequential", [
                            Layer(f"timm.EfficientNet.stage{index}", [], {}) for index in range(7)
                        ], {"_timm_children": True}),
                        "conv_head": Layer("timm.EfficientNet.conv_head", [], {}),
                        "bn2": Layer("timm.EfficientNet.bn2", [], {}),
                    }
                elif args[0] in {"vit_base_patch16_dinov3.lvd1689m", "vit_small_patch16_224",
                                 "vit_small_patch16_224.dino"}:
                    family = "DinoV3" if "dinov3" in args[0] else "ViT"
                    kw["_children"] = {
                        "blocks": Layer("Sequential", [
                            Layer(f"timm.{family}.block{index}", [], {}) for index in range(12)
                        ], {"_timm_children": True}),
                        "norm": Layer(f"timm.{family}.norm", [], {}),
                    }
                return Layer("timm." + args[0], [], kw)
            if value.name == "torch.hub.set_dir":
                if (len(args) != 1 or kw or not isinstance(args[0], (str, PurePosixPath))
                        or not Path(args[0]).is_absolute() or ".." in Path(args[0]).parts):
                    raise Unsupported("Torch Hub directory requires an explicit absolute path")
                self.library_paths["torch.hub"] = str(args[0])
                return None
            if value.name == "torch.hub.get_dir":
                if args or kw:
                    raise Unsupported("Torch Hub get_dir expects no arguments")
                if "torch.hub" not in self.library_paths:
                    return UnknownValue("Torch Hub directory requires declared configuration", str)
                return self.library_paths["torch.hub"]
            if (value.name == "os.makedirs" and len(args) == 1
                    and isinstance(args[0], (str, PurePosixPath))
                    and set(kw) == {"exist_ok"} and kw["exist_ok"] is True
                    and "workdir" in self.paths):
                path = Path(args[0])
                if ".." not in path.parts:
                    if not path.is_absolute():
                        path = Path(self.paths["workdir"]) / path
                    if (str(path) in {self.paths.get("output_dir"), self.paths.get("scratch_dir")}
                            and path.is_dir()
                            and not any(part.is_symlink() for part in (path, *path.parents))):
                        return None  # Existing declared directory: no filesystem mutation.
                    private = next((Path(self.paths[key]) for key in ("output_dir", "scratch_dir")
                                    if key in self.paths and Path(self.paths[key]).is_dir()
                                    and path.is_relative_to(self.paths[key])), None)
                    if (private is not None
                            and not any(part.is_symlink() for part in (path, *path.parents))
                            and all(not (resource.is_relative_to(private)
                                         or private.is_relative_to(resource))
                                    for resource in (Path(item).resolve()
                                                     for item in self.resources))):
                        # Private mkdir cannot change disjoint immutable input metadata.
                        # Its success and all reads of the private path remain unverified.
                        return None
            if value.name == "importlib.import_module":
                if len(args) != 1 or kw or type(args[0]) is not str or args[0] not in self.modules:
                    raise Unsupported("dynamic import requires a declared top-level module")
                return self.import_symbol(args[0])
            if (value.name in {"os.path.join", "posixpath.join", "os.path.dirname",
                               "posixpath.dirname"} and args and not kw
                    and (value.name.endswith(".join") or len(args) == 1)
                    and all(isinstance(arg, (str, PurePosixPath)) or (
                        isinstance(arg, UnknownValue) and arg.value_type is str) for arg in args)):
                unknown = next((arg for arg in args if isinstance(arg, UnknownValue)), None)
                if unknown is not None:
                    return unknown
            if value.name in {"pandas.read_csv", "os.path.isdir", "os.path.isfile",
                              "os.path.exists", "os.listdir"} and len(args) == 1 \
                    and isinstance(args[0], (str, PurePosixPath)):
                if self.filesystem_mutated:
                    raise Unsupported("filesystem observation after candidate mutation")
                path = Path(args[0])
                root = next((Path(resource) for resource in self.resources
                             if path == Path(resource) or path.is_relative_to(resource)), None)
                if root is None:
                    raise Unsupported("filesystem path is not a declared resource")
                self.resource_metadata.root = root.parent if path == root else root
                if value.name == "pandas.read_csv":
                    return self.resource_metadata.read_csv(args, kw)
                if value.name == "os.listdir" and not kw:
                    directory = self.resource_metadata.path(args[0])
                    if any(part.is_symlink() for part in (directory, *directory.parents)):
                        raise Unsupported("directory metadata through a symlink is unsupported")
                    names = DirectoryEntries()
                    name_bytes = 0
                    try:
                        with os.scandir(directory) as entries:
                            for entry in entries:
                                name_bytes += len(os.fsencode(entry.name))
                                if len(names) >= 100000 or name_bytes > 8 * 1024**2:
                                    raise Unsupported("directory metadata entry budget")
                                names.append(entry.name)
                    except OSError as exc:
                        raise Unsupported("cannot read declared directory metadata") from exc
                    return names
                if not kw:
                    method = {"os.path.isdir": "is_dir", "os.path.isfile": "is_file",
                              "os.path.exists": "exists"}[value.name]
                    return getattr(self.resource_metadata.path(args[0]), method)()
        definition = value.definition if isinstance(value, Instance) else value
        if isinstance(value, tuple) and len(value) == 2:
            definition = value[1]
        scope = self.definition_scopes.get(id(definition))
        previous = self.env
        if scope is not None:
            self.env = scope[1]
        try:
            return super().call(value, args, kw, line)
        except ShapeError:
            if scope is not None and self.failure_file is None:
                self.failure_file = str(scope[0])
            raise
        finally:
            self.env = previous

    def class_fields(self, definition: ast.ClassDef) -> dict[str, Any]:
        previous = self.env
        scope = self.definition_scopes.get(id(definition))
        if scope is not None:
            self.env = scope[1]
        try:
            return super().class_fields(definition)
        finally:
            self.env = previous


def _analyze_submission_shapes_once(trees: dict[Path, ast.Module],
                                    submission: dict[str, Any],
                                    random_choices: tuple[bool, ...]) -> dict[str, Any]:
    """Check the declared model and forward against the declared batch, without imports."""
    submission = copy.deepcopy(submission)
    result: dict[str, Any] = {
        "scope": "actual shared pipeline CPU model and forward under declared input shapes",
        "pipeline_scope": "shared_pipeline",
        "cuda_available": False, "cuda_branch_checked": False, "operator_mode": "cpu_reference",
        "callables": {role: submission["pipeline"][role] for role in ("model", "forward")},
        "candidate_imported": False, "preparation_executed": False,
        "device_execution": "NOT_RUN", "paths": [], "operations": 0,
    }
    interpreter: SubmissionInterpreter | None = None
    active_check = "callable_resolution"
    try:
        root = Path(submission["code_root"])
        references = {}
        for role, reference in result["callables"].items():
            module, name = reference.split(":", 1)
            path = root.joinpath(*module.split(".")).with_suffix(".py")
            if path not in trees:
                path = root.joinpath(*module.split("."), "__init__.py")
            if path not in trees:
                raise Unsupported(f"{role} source is not a parsed declared code file: {reference}")
            references[role] = path, name
            if str(path) not in result["paths"]:
                result["paths"].append(str(path))
        if references["model"][0] != references["forward"][0]:
            raise Unsupported("shared model and forward in separate modules are unsupported")
        path = references["model"][0]
        active_check = "module_setup"
        modules = {module_path.stem: (module_path, tree)
                   for module_path, tree in trees.items() if module_path.parent == root}
        interpreter = SubmissionInterpreter(trees[path], path, modules,
                                            resources=tuple(item["path"]
                                                            for item in submission["resources"]),
                                            paths=submission["paths"],
                                            dependencies={item["name"]: item.get("version", "")
                                                          for item in submission["dependencies"]})
        functions = {}
        for role, (_, name) in references.items():
            function = interpreter.env.get(name)
            if not isinstance(function, ast.FunctionDef):
                raise Unsupported(f"{role} is not a local declared function: {name}")
            functions[role] = function
        settings = submission["settings"]
        batch_size = settings["cpu_batch_size"]
        context = {
            "submission": submission, "settings": settings, "parameters": settings["parameters"],
            "resources": {item["name"]: item["path"] for item in submission["resources"]},
            "paths": submission["paths"], "seed": settings["seed"], "mode": "train",
            "device": "cpu", "batch_size": batch_size,
            "accumulation_steps": settings.get("cpu_accumulation_steps", 1),
            "precision": "fp32",
            "operators": {name: Symbol(declaration["cpu_reference"].replace(":", "."))
                          for name, declaration in submission.get("operators", {}).items()},
        }
        result["scenario"] = {key: context[key] for key in (
            "batch_size", "mode", "device", "precision")}
        active_check = "declared_batch"

        def tensor(spec: dict[str, Any]) -> Tensor:
            dimensions = tuple(batch_size if dim == "batch" else dim for dim in spec["shape"])
            if any(type(dim) is not int or dim < 0 for dim in dimensions):
                raise Unsupported("declared batch contains unresolved dimensions")
            dtype = spec["dtype"]
            floating = (dtype.startswith(("float", "bfloat")) if dtype.startswith(
                ("float", "bfloat", "int", "uint", "bool")) else None)
            return Tensor(dimensions, floating=floating,
                          strided=True if spec.get("tensor_layout") == "strided" else None)

        features = {name: tensor(spec)
                    for name, spec in submission["inputs"]["features"].items()}
        target = tensor(submission["inputs"]["target"])
        batch = {"features": features, "target": target}
        interpreter.cpu_inputs = (*features.values(), target)
        active_check = "model"
        model = interpreter.call(functions["model"], [context], {}, functions["model"].lineno)
        interpreter.target_model = model
        interpreter.stop_after_forward = False
        active_check = "forward"
        interpreter.random_choices = random_choices
        output = interpreter.call(functions["forward"], [model, batch, context], {},
                                  functions["forward"].lineno)
        if not interpreter.target_model_called:
            raise Unsupported("shared forward did not call the declared model")
        if isinstance(output, Tensor):
            result.update(status="PASS", output_shape=list(output.shape))
        elif (isinstance(output, (tuple, list)) and 0 < len(output) <= 256
              and all(isinstance(item, Tensor) for item in output)):
            result.update(status="PASS", output_shapes=[
                {"path": [index], "shape": list(item.shape)} for index, item in enumerate(output)])
        else:
            raise Unsupported("shared forward result is not a single tensor")
        if random_choices:
            result["_random_state"] = _random_shape_state((model, context))
    except ShapeError as exc:
        result.update(status="FAIL", code=exc.code, message=exc.message,
                      line=exc.line, file=interpreter.failure_file or str(path)
                      if interpreter else str(path))
    except SetOrderRequired:
        result.update(status="UNKNOWN", reason="shared pipeline set ordering is unsupported")
    except (Unsupported, FixtureUnavailable, OSError, KeyError, TypeError, ValueError,
            IndexError, ZeroDivisionError, RecursionError) as exc:
        result.update(status="UNKNOWN", reason=f"{active_check}: {str(exc)[:200]}")
    result["active_check"] = active_check
    result["operations"] = interpreter.operations if interpreter else 0
    if interpreter is not None:
        result["paths"] = interpreter.source_paths
    return result


def _random_shape_state(value: Any, depth: int = 0, budget: list[int] | None = None) -> Any:
    """Join only bounded final model/context shape state; never compare sampled values."""
    if budget is None:
        budget = [4096]
    budget[0] -= 1
    if depth > 32 or budget[0] < 0:
        raise Unsupported("random branch state budget")
    if type(value) in {str, int, float, bool, type(None)}:
        return value
    if isinstance(value, Tensor):
        return "tensor", value.shape
    if isinstance(value, (RandomScalar, RandomPredicate)):
        raise Unsupported("unresolved random value escapes into model or context")
    if isinstance(value, Symbol):
        return "symbol", value.name
    if isinstance(value, (Device, PurePosixPath)):
        return repr(value)
    if isinstance(value, Instance):
        return ("instance", ast.dump(value.definition),
                _random_shape_state(value.fields, depth + 1, budget))
    if isinstance(value, Layer):
        return ("layer", value.name, value.training,
                _random_shape_state((value.args, value.kwargs), depth + 1, budget))
    if isinstance(value, (tuple, list)) and len(value) <= 256:
        return type(value).__name__, tuple(_random_shape_state(part, depth + 1, budget)
                                          for part in value)
    if isinstance(value, dict) and len(value) <= 256 and all(type(key) is str for key in value):
        return "dict", tuple((key, _random_shape_state(value[key], depth + 1, budget))
                             for key in sorted(value))
    raise Unsupported("unresolved random branch model or context state")


def analyze_submission_shapes(trees: dict[Path, ast.Module],
                              submission: dict[str, Any]) -> dict[str, Any]:
    """Require compatible results for every bounded random-control alternative."""
    pending: list[tuple[bool, ...]] = [()]
    checked: list[dict[str, Any]] = []
    attempts = 0
    while pending:
        choices = pending.pop()
        attempts += 1
        try:
            current = _analyze_submission_shapes_once(trees, submission, choices)
        except RandomBranchRequired:
            pending.extend((choices + (False,), choices + (True,)))
        else:
            checked.append(current)
        if attempts >= 32 and pending:
            current = checked[0].copy() if checked else {
                "candidate_imported": False, "preparation_executed": False,
                "device_execution": "NOT_RUN", "operations": 0}
            current.update(status="UNKNOWN", reason="random branch analysis budget")
            break
    else:
        current = checked[0]
        constraints = ("status", "code", "line", "file", "output_shape", "output_shapes",
                       "_random_state")
        if any(part["status"] == "UNKNOWN" for part in checked):
            current = next(part for part in checked if part["status"] == "UNKNOWN")
        elif any(any(part.get(key) != current.get(key) for key in constraints)
                 for part in checked[1:]):
            current = current.copy()
            current.update(status="UNKNOWN", reason="random branches change forward constraints")
    current.pop("_random_state", None)
    if attempts > 1:
        current["random_paths_checked"] = len(checked)
        current["random_branch_attempts"] = attempts
        current["random_path_statuses"] = [part["status"] for part in checked]
    return current


def analyze_shapes(tree: ast.Module, adapter_name: str, scenario: dict[str, Any],
                   manifest: dict[str, Any]) -> dict[str, Any]:
    pending: list[tuple[tuple[Any, ...], ...]] = [()]
    result: dict[str, Any] | None = None
    checked = 0
    attempts = 0
    while pending:
        attempts += 1
        if attempts > 256:
            return {"status": "UNKNOWN", "reason": "set order analysis budget", "operations": 0}
        orders = pending.pop()
        try:
            current = _analyze_shapes_once(tree, adapter_name, scenario, manifest, orders)
        except SetOrderRequired as required:
            pending.extend(orders + (order,) for order in permutations(
                sorted(required.items, key=repr)))
            continue
        checked += 1
        if current['status'] == 'UNKNOWN':
            return current
        if result is not None and any(current.get(key) != result.get(key)
                                      for key in ('status', 'code', 'line',
                                                  'output_shape', 'output_shapes')):
            return {"status": "UNKNOWN", "reason": "set order changes forward constraints",
                    "operations": 0}
        result = current
    assert result is not None
    if checked > 1:
        result['set_orders_checked'] = checked
    return result
