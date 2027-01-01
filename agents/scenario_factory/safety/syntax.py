# © Artur Czarnecki. All rights reserved.

"""Small AST helpers shared by the static gates."""

from __future__ import annotations

import ast
from collections.abc import Iterator


def dotted(expr: ast.AST) -> str:
    """``a.b.c`` of a name or attribute chain, ``""`` for anything else."""
    parts: list[str] = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return ""
    parts.append(expr.id)
    return ".".join(reversed(parts))


def attribute_path(expr: ast.Attribute) -> str:
    """Like ``dotted``, with ``?`` for a beginning that is no name: ``f().a.b`` is ``?.a.b``."""
    parts: list[str] = []
    node: ast.expr = expr
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    parts.append(node.id if isinstance(node, ast.Name) else "?")
    return ".".join(reversed(parts))


def import_bindings(tree: ast.AST) -> dict[str, str]:
    """Local name to the fully qualified name it was imported as."""
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bindings[alias.asname or alias.name] = f"{'.' * node.level}{node.module or ''}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                bindings[alias.asname or root] = alias.name if alias.asname else root
    return bindings


def name_bindings(tree: ast.AST) -> Iterator[tuple[int, str, str]]:
    """``(line, name, imported target)`` of everything that binds a name; the target is ``""`` without an import."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield node.lineno, alias.asname or alias.name, f"{'.' * node.level}{node.module or ''}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                yield node.lineno, alias.asname or root, alias.name if alias.asname else root
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.lineno, node.name, ""
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.lineno, node.name, ""
        elif isinstance(node, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)):
            yield node.lineno, node.name, ""
        elif isinstance(node, ast.MatchMapping) and node.rest:
            yield node.lineno, node.rest, ""
        elif isinstance(node, ast.arg):
            yield node.lineno, node.arg, ""
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            yield node.lineno, node.id, ""


def rebound_platform_names(tree: ast.AST, names: frozenset[str]) -> Iterator[tuple[int, str]]:
    """``(line, name)`` wherever one of ``names`` is bound to anything but the platform symbol of that name."""
    for line, name, target in name_bindings(tree):
        if name in names and not (target.startswith("intergrax.") and target.endswith(f".{name}")):
            yield line, name


def qualified(expr: ast.AST, bindings: dict[str, str]) -> str:
    """Dotted name with the leading import alias resolved."""
    name = dotted(expr)
    if not name:
        return ""
    root, _, rest = name.partition(".")
    resolved = bindings.get(root, root)
    return f"{resolved}.{rest}" if rest else resolved


def imports(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """``(line, fully qualified imported name)`` of every absolute import."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                yield node.lineno, f"{node.module}.{alias.name}"


def annotation_nodes(tree: ast.AST) -> set[int]:
    """Identities of the nodes that only annotate a type."""
    found: set[int] = set()
    for node in ast.walk(tree):
        annotation: ast.expr | None = None
        if isinstance(node, (ast.arg, ast.AnnAssign)):
            annotation = node.annotation
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotation = node.returns
        if annotation is not None:
            found.update(id(child) for child in ast.walk(annotation))
    return found


def call_functions(tree: ast.AST) -> set[int]:
    return {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
