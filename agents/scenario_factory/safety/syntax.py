# © Artur Czarnecki. All rights reserved.

"""Small AST helpers shared by the static gates."""

from __future__ import annotations

import ast
from collections.abc import Iterator

_LITERAL = frozenset({"typing.Literal", "typing_extensions.Literal"})
_ANNOTATED = frozenset({"typing.Annotated", "typing_extensions.Annotated"})
_TEXT_METHODS = frozenset(dir(str)) | {"decode"}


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


def _only_imports(tree: ast.AST) -> dict[str, str]:
    """The names that one import binds and nothing else does."""
    targets: dict[str, set[str]] = {}
    for _, name, target in name_bindings(tree):
        targets.setdefault(name, set()).add(target)
    return {name: next(iter(found)) for name, found in targets.items() if len(found) == 1 and "" not in found}


def _assigned_values(tree: ast.AST) -> dict[str, list[ast.expr]]:
    values: dict[str, list[ast.expr]] = {}
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.TypeAlias):
            targets, value = [node.name], node.value
        for target in targets:
            if isinstance(target, ast.Name) and value is not None:
                values.setdefault(target.id, []).append(value)
    return values


def _makes_text(call: ast.Call) -> bool:
    function = call.func
    return (isinstance(function, ast.Attribute) and function.attr in _TEXT_METHODS) or dotted(function) == "str"


def annotation_faults(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """``(line, fault)`` of every annotation that could hide code: readers of types evaluate a text they find there.

    A type is written with names, subscripts, ``|`` and texts that hold the same. The choices of ``Literal`` and
    what follows the type in ``Annotated`` are values. A name assigned in the module counts with what it was given.
    """
    only_imports = _only_imports(tree)
    assigned = _assigned_values(tree)
    followed: set[str] = set()
    pending: list[tuple[int, ast.expr, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
            pending.append((node.lineno, node.annotation, False))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            pending.append((node.lineno, node.returns, False))
    while pending:
        line, part, in_text = pending.pop()
        if isinstance(part, ast.Constant):
            if isinstance(part.value, str):
                try:
                    pending.append((line, ast.parse(part.value.strip(), mode="eval").body, True))
                except (SyntaxError, ValueError, RecursionError, MemoryError):
                    yield line, "an annotation holds a text that is no type"
        elif isinstance(part, ast.Call):
            if in_text or _makes_text(part):
                yield line, "calls a function in the text of an annotation"
        elif isinstance(part, ast.Name):
            if part.id in assigned and part.id not in followed:
                followed.add(part.id)
                pending.extend((line, value, False) for value in assigned[part.id])
        elif isinstance(part, ast.Subscript):
            special = qualified(part.value, only_imports)
            if special in _LITERAL | _ANNOTATED:
                items = part.slice.elts if isinstance(part.slice, ast.Tuple) else [part.slice]
                if in_text and any(isinstance(inner, ast.Call) for item in items for inner in ast.walk(item)):
                    yield line, "calls a function in the text of an annotation"
                if special in _ANNOTATED:
                    pending.extend((line, item, in_text) for item in items[:1])
            else:
                pending.extend(((line, part.value, in_text), (line, part.slice, in_text)))
        elif isinstance(part, (ast.Tuple, ast.List)):
            pending.extend((line, item, in_text) for item in part.elts)
        elif isinstance(part, ast.BinOp) and isinstance(part.op, ast.BitOr):
            pending.extend(((line, part.left, in_text), (line, part.right, in_text)))
        elif isinstance(part, ast.Starred):
            pending.append((line, part.value, in_text))
        elif not isinstance(part, ast.Attribute):
            yield line, "an annotation is composed of other things than types"


def call_functions(tree: ast.AST) -> set[int]:
    return {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
