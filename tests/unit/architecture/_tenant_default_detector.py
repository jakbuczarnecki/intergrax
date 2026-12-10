# © Artur Czarnecki. All rights reserved.

"""AST detector for silent default tenants (NT-TEN-10-3, FRZ-TEN-10)."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

_TENANT_NAMES = frozenset({"tenant_id", "default_tenant_id"})
_DEFAULT_LITERAL = "default"


def _is_default_literal(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == _DEFAULT_LITERAL


def _is_tenant_attr(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr in _TENANT_NAMES
    return isinstance(node, ast.Name) and node.id in _TENANT_NAMES


def tenant_default_findings(source: str) -> list[tuple[int, str]]:
    """Return (line, kind) for every silent default tenant pattern in ``source``."""
    tree = ast.parse(source)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id in _TENANT_NAMES
                and _is_default_literal(node.value)
            ):
                found.append((node.lineno, "field_default"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            positional = args.posonlyargs + args.args
            for arg, default in zip(positional[len(positional) - len(args.defaults) :], args.defaults, strict=True):
                if arg.arg in _TENANT_NAMES and _is_default_literal(default):
                    found.append((node.lineno, "argument_default"))
            for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                if arg.arg in _TENANT_NAMES and _is_default_literal(kw_default):
                    found.append((node.lineno, "argument_default"))
        elif isinstance(node, ast.keyword):
            if node.arg in _TENANT_NAMES and _is_default_literal(node.value):
                found.append((node.value.lineno, "keyword_default"))
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if _is_tenant_attr(node.values[0]) and any(_is_default_literal(v) for v in node.values[1:]):
                found.append((node.lineno, "or_fallback"))
    return sorted(found)


def scan_paths(root: Path, tops: Iterable[str]) -> dict[str, list[tuple[int, str]]]:
    """Scan product code (no tests) under ``root``; map relative path to findings."""
    out: dict[str, list[tuple[int, str]]] = {}
    for top in tops:
        for path in sorted((root / top).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if "/tests/" in rel or rel.startswith("tests/"):
                continue
            found = tenant_default_findings(path.read_text(encoding="utf-8"))
            if found:
                out[rel] = found
    return out
