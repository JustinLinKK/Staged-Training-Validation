"""Recognize an exact pinned matrix/target dataset view without invoking its accessors."""

from __future__ import annotations

import ast
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any

from model_preflight.execution.pinned_workflow import (
    NativeBatchBinding,
    _code_sha256,
    _compiled,
    capture_native_batch,
)


def matrix_rows_binding(
    dataset: Any, feature: str, model: Any, files: dict[str, str],
) -> tuple[NativeBatchBinding, dict[str, Any]]:
    """Bind the complete buffers of a verified Rows class, including their original order."""
    cls = type(dataset)
    methods = {'__init__', '__len__', '__getitem__'}
    if (cls.__bases__ != (object,) or cls.__name__ != 'Rows'
            or set(vars(cls)) - methods - {'__module__', '__dict__', '__weakref__', '__doc__'}):
        raise ValueError('held-out view is not the supported plain Rows class')
    functions = {name: vars(cls).get(name) for name in methods}
    if any(not isinstance(function, FunctionType) for function in functions.values()):
        raise ValueError('held-out view accessors are not ordinary pinned functions')
    path = Path(functions['__getitem__'].__code__.co_filename)
    if str(path) not in files:
        raise ValueError('held-out view source is not declared')
    compiled, digest = _compiled(path, files[str(path)])
    classes = [code for code in compiled.co_consts
               if isinstance(code, CodeType) and code.co_name == 'Rows']
    if len(classes) != 1:
        raise ValueError('held-out view requires one top-level Rows class')
    expected_codes = {code.co_name: code for code in classes[0].co_consts
                      if isinstance(code, CodeType)}
    if set(expected_codes) != methods or any(
        _code_sha256(functions[name].__code__) != _code_sha256(expected_codes[name])
        for name in methods
    ):
        raise ValueError('held-out view methods differ from pinned source')
    tree = ast.parse(path.read_bytes())
    classes_ast = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == 'Rows']
    if len(classes_ast) != 1 or classes_ast[0].decorator_list or classes_ast[0].keywords:
        raise ValueError('held-out view class definition is unsupported')
    initializers = [
        'self.matrix, self.target = matrix, target',
        'self.matrix = matrix\nself.target = target',
        "self.matrix = matrix\nself.target = target.to_numpy() if hasattr(target, 'to_numpy') "
        'else target',
    ]
    getters = ['self, index', 'self.matrix[index], self.target[index]',
               'self.matrix[index], self.target[index], bool(self.target.flags.f_contiguous)',
               'self.matrix[index], self.target[index], self.target.flags.f_contiguous',
               'self.matrix[index], self.target[index], bool(self.target.flags.f_contiguous), '
               'bool(self.matrix.flags.f_contiguous)']
    accepted = set()
    for initializer in initializers:
        for getter in getters:
            source = ('class Rows:\n    def __init__(self, matrix, target):\n        '
                      + initializer.replace('\n', '\n        ')
                      + '\n    def __len__(self):\n        return self.matrix.shape[0]'
                      + '\n    def __getitem__(self, index):\n        return ' + getter)
            accepted.add(ast.dump(ast.parse(source).body[0], include_attributes=False))
    if ast.dump(classes_ast[0], include_attributes=False) not in accepted:
        raise ValueError('held-out view is not an exact matrix/target projection')
    values = vars(dataset)
    if set(values) != {'matrix', 'target'}:
        raise ValueError('held-out view contains unexpected mutable state')
    count = values['matrix'].shape[0]
    if count <= 0 or values['target'].shape[0] != count:
        raise ValueError('held-out view population is incomplete')
    binding = capture_native_batch('heldout', {
        'features': {feature: values['matrix']}, 'target': values['target']},
        model, tuple(range(count)))
    return binding, {'source': str(path), 'source_sha256': digest, 'rows': count,
                     'proof': 'exact pinned Rows projection of complete matrix/target buffers',
                     'row_id_scope': 'ordered indices of the declared held-out dataset'}
