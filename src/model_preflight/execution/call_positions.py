"""Resolve exact call spans for workflow observers, including CPython 3.10."""

from __future__ import annotations

import ast
import dis
from functools import lru_cache
from pathlib import Path
from types import CodeType

from model_preflight.execution.pinned_workflow import _code_sha256

_Span = tuple[int, int, int, int]


@lru_cache(maxsize=64)
def _legacy_positions(filename: str, code: CodeType) -> dict[int, _Span]:
    # 3.10 has line tables but no columns. Recompile without executing, giving each
    # call a unique line. Only use offsets if the original and tagged bytecode agree.
    path = Path(filename)
    if not path.is_absolute() or not path.is_file():
        return {}
    source = path.read_bytes()
    tree = ast.parse(source, filename)
    original = compile(tree, filename, "exec", dont_inherit=True, optimize=0)
    spans = {}
    marker = len(source.splitlines())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.end_lineno and node.end_col_offset is not None:
            marker += 1
            spans[marker] = (node.lineno, node.end_lineno, node.col_offset, node.end_col_offset)
            node.lineno = node.end_lineno = marker
            if isinstance(node.func, ast.Attribute):
                node.func.lineno = node.func.end_lineno = marker
    tagged = compile(tree, filename, "exec", dont_inherit=True, optimize=0)
    pending = [(original, tagged)]
    matches = []
    while pending:
        before, after = pending.pop()
        if before == code and _code_sha256(before) == _code_sha256(code):
            matches.append(after)
        pending.extend((a, b) for a, b in zip(before.co_consts, after.co_consts, strict=True)
                       if isinstance(a, CodeType) and isinstance(b, CodeType))
    if len(matches) != 1 or matches[0].co_code != code.co_code:
        return {}
    return {offset: spans[line] for start, end, line in matches[0].co_lines()
            if line is not None and line in spans for offset in range(start, end, 2)}


def call_position(code: CodeType, instruction: dis.Instruction) -> _Span | None:
    if instruction.opname not in {"CALL", "CALL_KW", "CALL_FUNCTION", "CALL_FUNCTION_KW",
                                  "CALL_METHOD"}:
        return None
    position = getattr(instruction, "positions", None)
    if position is not None:
        return (position.lineno, position.end_lineno, position.col_offset, position.end_col_offset)
    if hasattr(code, "co_positions"):
        return None
    try:
        return _legacy_positions(code.co_filename, code).get(instruction.offset)
    except (OSError, SyntaxError, ValueError, RecursionError, OverflowError):
        return None
