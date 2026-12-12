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


def _tenant_operand(node: ast.AST) -> bool:
    """A tenant read: ``x.tenant_id``, ``x.get("tenant_id")``, or such a read wrapped in ``(...).strip()``/``str()``."""
    for sub in ast.walk(node):
        if _is_tenant_attr(sub):
            return True
        if isinstance(sub, ast.Constant) and sub.value in _TENANT_NAMES:
            return True
    return False


def _is_field_default(node: ast.AST | None) -> bool:
    """``Field(default="default")``, ``Field("default")``, ``Field(default_factory=lambda: "default")``."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    if name != "Field":
        return False
    if node.args and _is_default_literal(node.args[0]):
        return True
    for kw in node.keywords:
        if kw.arg == "default" and _is_default_literal(kw.value):
            return True
        if kw.arg == "default_factory" and isinstance(kw.value, ast.Lambda) and _is_default_literal(kw.value.body):
            return True
    return False


def _is_value_default(node: ast.AST | None) -> bool:
    return _is_default_literal(node) or _is_field_default(node)


def _is_conditional_default(node: ast.AST) -> bool:
    return isinstance(node, ast.IfExp) and (_is_default_literal(node.body) or _is_default_literal(node.orelse))


def _is_get_default(node: ast.Call) -> bool:
    """``x.get("tenant_id", "default")`` and ``getattr(x, "tenant_id", "default")``."""
    if not node.args:
        return False
    if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and len(node.args) >= 2:
        key, fallback = node.args[0], node.args[1]
    elif isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 3:
        key, fallback = node.args[1], node.args[2]
    else:
        return False
    return isinstance(key, ast.Constant) and key.value in _TENANT_NAMES and _is_default_literal(fallback)


def tenant_default_findings(source: str) -> list[tuple[int, str]]:
    """Return (line, kind) for every silent default tenant pattern in ``source``."""
    tree = ast.parse(source)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in _TENANT_NAMES:
                if _is_default_literal(node.value):
                    found.append((node.lineno, "field_default"))
                elif _is_field_default(node.value):
                    found.append((node.lineno, "field_call_default"))
                elif node.value is not None and _is_conditional_default(node.value):
                    found.append((node.lineno, "conditional_fallback"))
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in _TENANT_NAMES for t in node.targets):
                if _is_value_default(node.value):
                    found.append((node.lineno, "assign_default"))
                elif _is_conditional_default(node.value):
                    found.append((node.lineno, "conditional_fallback"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            positional = args.posonlyargs + args.args
            for arg, default in zip(positional[len(positional) - len(args.defaults) :], args.defaults, strict=True):
                if arg.arg in _TENANT_NAMES and _is_value_default(default):
                    found.append((node.lineno, "argument_default"))
            for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                if arg.arg in _TENANT_NAMES and _is_value_default(kw_default):
                    found.append((node.lineno, "argument_default"))
        elif isinstance(node, ast.keyword):
            if node.arg in _TENANT_NAMES and _is_value_default(node.value):
                found.append((node.value.lineno, "keyword_default"))
        elif isinstance(node, ast.Call):
            if _is_get_default(node):
                found.append((node.lineno, "get_default"))
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if _tenant_operand(node.values[0]) and any(_is_default_literal(v) for v in node.values[1:]):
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
