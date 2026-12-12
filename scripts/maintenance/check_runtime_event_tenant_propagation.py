#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""UAEP-AUDIT-01 — RuntimeEvent emitters must populate tenant_id (§42.44.2)."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

PRODUCT_ROOTS = (
    REPO_ROOT / "intergrax",
    REPO_ROOT / "agents",
    REPO_ROOT / "applications",
)

_SKIPPED_DIR_NAMES = frozenset({"tests", "__pycache__", "node_modules"})


_BASE_NAME = "RuntimeEvent"


def _runtime_event_names(tree: ast.AST) -> frozenset[str]:
    """``RuntimeEvent`` plus names it is imported or assigned under (``import ... as X``, ``X = RuntimeEvent``)."""
    names = {_BASE_NAME}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom | ast.Import):
            for alias in node.names:
                if alias.name.rsplit(".", 1)[-1] == _BASE_NAME and alias.asname:
                    names.add(alias.asname)
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Name)
            and node.value.id in names
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            names.add(node.targets[0].id)
    return frozenset(names)


def _is_runtime_event_call(node: ast.AST, names: frozenset[str] = frozenset({_BASE_NAME})) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in names
    return isinstance(func, ast.Attribute) and func.attr in names


def _binds_tenant(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg != "tenant_id":
            continue
        value = keyword.value
        if not isinstance(value, ast.Constant):
            return True
        return isinstance(value.value, str) and bool(value.value.strip())
    return False


def _passes_tenant_keyword(call: ast.Call) -> bool:
    """A factory caller must name ``tenant_id=`` itself; an explicit ``None`` is a visible choice."""
    return any(keyword.arg == "tenant_id" for keyword in call.keywords)


def _call_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _has_optional_tenant_parameter(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    args = func.args
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    pairs = list(zip(positional, defaults, strict=True)) + list(zip(args.kwonlyargs, args.kw_defaults, strict=True))
    for arg, default in pairs:
        if arg.arg != "tenant_id":
            continue
        if isinstance(default, ast.Constant) and default.value is None:
            return True
        return arg.annotation is not None and "None" in ast.unparse(arg.annotation) and default is not None
    return False


def _forwards_tenant_param(func: ast.FunctionDef | ast.AsyncFunctionDef, is_target: object) -> bool:
    """True when ``func`` hands its own ``tenant_id`` parameter to a RuntimeEvent or a known factory call."""
    for node in ast.walk(func):
        if not isinstance(node, ast.Call) or not is_target(node):  # type: ignore[operator]
            continue
        for keyword in node.keywords:
            if keyword.arg == "tenant_id" and isinstance(keyword.value, ast.Name) and keyword.value.id == "tenant_id":
                return True
    return False


def forwarding_factories(trees: Sequence[ast.AST]) -> frozenset[str]:
    """Names of functions that forward their own optional ``tenant_id`` parameter into a RuntimeEvent.

    Transitive: a function that forwards it to such a factory is a factory too.
    """
    factories: set[str] = set()
    functions: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, frozenset[str]]] = []
    for tree in trees:
        names: frozenset[str] | None = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _has_optional_tenant_parameter(node):
                names = names if names is not None else _runtime_event_names(tree)
                functions.append((node, names))
    changed = True
    while changed:
        changed = False
        for func, names in functions:
            if func.name in factories:
                continue

            def is_target(call: ast.Call, names: frozenset[str] = names) -> bool:
                return _is_runtime_event_call(call, names) or _call_name(call) in factories

            if _forwards_tenant_param(func, is_target):
                factories.add(func.name)
                changed = True
    return frozenset(factories)


def _parse(path: Path) -> tuple[ast.AST | None, str]:
    relative = path.relative_to(REPO_ROOT).as_posix()
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=relative), relative
    except SyntaxError as error:
        return None, f"{relative}:{error.lineno}: invalid Python syntax"
    except (OSError, UnicodeDecodeError):
        return None, f"{relative}: unreadable product file (the gate fails closed)"


def _check_tree(tree: ast.AST, relative: str, factories: frozenset[str]) -> list[str]:
    names = _runtime_event_names(tree)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _is_runtime_event_call(node, names) and not _binds_tenant(node):
            found.append((node.lineno, "RuntimeEvent missing tenant_id="))
        else:
            name = _call_name(node)
            if name in factories and not _passes_tenant_keyword(node):
                found.append((node.lineno, f"call to {name}() does not pass tenant_id= (lost through a factory)"))
    return [f"{relative}:{line}: {message}" for line, message in sorted(found)]


def _check_file(path: Path, factories: frozenset[str] = frozenset()) -> list[str]:
    if not path.is_file():
        return [f"missing emitter file: {path.relative_to(REPO_ROOT).as_posix()}"]
    tree, relative = _parse(path)
    if tree is None:
        return [relative]
    return _check_tree(tree, relative, factories)


def _is_scanned(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return not any(part in _SKIPPED_DIR_NAMES for part in parts[:-1]) and not parts[-1].startswith("test_")


def _product_files(roots: Sequence[Path]) -> list[tuple[Path, str | None]]:
    """(path, text); text is None when the file cannot be read, so the gate reports it instead of skipping it."""
    files: list[tuple[Path, str | None]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if not _is_scanned(path, root):
                continue
            try:
                files.append((path, path.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError):
                files.append((path, None))
    return files


def _has_event_call(tree: ast.AST) -> bool:
    names = _runtime_event_names(tree)
    return any(_is_runtime_event_call(node, names) for node in ast.walk(tree))


def _parsed_files(roots: Sequence[Path]) -> list[tuple[Path, ast.AST | None, str]]:
    """(path, tree or None when unparsable, text); files that cannot matter are not parsed."""
    out: list[tuple[Path, ast.AST | None, str]] = []
    for path, text in _product_files(roots):
        if text is None:
            out.append((path, None, ""))
            continue
        if "tenant_id" not in text and "RuntimeEvent" not in text:
            continue
        try:
            out.append((path, ast.parse(text, filename=str(path)), text))
        except SyntaxError:
            out.append((path, None, text))
    return out


def discover_emitter_files(roots: Sequence[Path] = PRODUCT_ROOTS) -> tuple[Path, ...]:
    """Every product module that builds a RuntimeEvent(...) call (AST, aliases included, not a fixed list).

    An unparsable product file stays in the set so the gate reports it.
    """
    return tuple(
        path
        for path, tree, text in _parsed_files(roots)
        if tree is None or ("RuntimeEvent" in text and _has_event_call(tree))
    )


def discover_factories(roots: Sequence[Path] = PRODUCT_ROOTS) -> frozenset[str]:
    return forwarding_factories([tree for _, tree, _ in _parsed_files(roots) if tree is not None])


EMITTER_FILES = discover_emitter_files()


def audit(roots: Sequence[Path] = PRODUCT_ROOTS) -> list[str]:
    parsed = _parsed_files(roots)
    factories = forwarding_factories([tree for _, tree, _ in parsed if tree is not None])
    violations: list[str] = []
    for path, tree, text in parsed:
        relative = path.relative_to(REPO_ROOT).as_posix()
        if tree is None:
            violations.append(_check_file(path)[0])
        elif ("RuntimeEvent" in text and _has_event_call(tree)) or any(name in text for name in factories):
            violations.extend(_check_tree(tree, relative, factories))
    return violations


def main(roots: Sequence[Path] = PRODUCT_ROOTS) -> int:
    violations = audit(roots)
    if violations:
        print("runtime event tenant propagation audit failed:")
        for item in violations:
            print(f"  - {item}")
        return 1
    print("runtime event tenant propagation audit: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
