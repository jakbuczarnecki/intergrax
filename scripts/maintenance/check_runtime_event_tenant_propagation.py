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


def _is_runtime_event_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "RuntimeEvent"
    return isinstance(func, ast.Attribute) and func.attr == "RuntimeEvent"


def _binds_tenant(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg != "tenant_id":
            continue
        value = keyword.value
        if not isinstance(value, ast.Constant):
            return True
        return isinstance(value.value, str) and bool(value.value.strip())
    return False


def _check_file(path: Path) -> list[str]:
    if not path.is_file():
        return [f"missing emitter file: {path.relative_to(REPO_ROOT).as_posix()}"]
    relative = path.relative_to(REPO_ROOT).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
    except SyntaxError as error:
        return [f"{relative}:{error.lineno}: invalid Python syntax"]
    lines = sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _is_runtime_event_call(node) and not _binds_tenant(node)
    )
    return [f"{relative}:{line}: RuntimeEvent missing tenant_id=" for line in lines]


def _is_scanned(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return not any(part in _SKIPPED_DIR_NAMES for part in parts[:-1]) and not parts[-1].startswith("test_")


def discover_emitter_files(roots: Sequence[Path] = PRODUCT_ROOTS) -> tuple[Path, ...]:
    """Every product module that builds a RuntimeEvent(...) call (AST, not a fixed list)."""
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if not _is_scanned(path, root):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "RuntimeEvent" not in text:
                continue
            try:
                tree = ast.parse(text, filename=str(path))
            except SyntaxError:
                # An unparsable product file is reported by _check_file, so keep it in the set.
                found.append(path)
                continue
            if any(_is_runtime_event_call(node) for node in ast.walk(tree)):
                found.append(path)
    return tuple(found)


EMITTER_FILES = discover_emitter_files()


def main(roots: Sequence[Path] = PRODUCT_ROOTS) -> int:
    violations: list[str] = []
    for path in discover_emitter_files(roots):
        violations.extend(_check_file(path))
    if violations:
        print("runtime event tenant propagation audit failed:")
        for item in violations:
            print(f"  - {item}")
        return 1
    print("runtime event tenant propagation audit: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
