#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Fail when lower-layer packages import Tier-3 application composition."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SCAN_ROOTS = (
    REPO_ROOT / "agents",
    REPO_ROOT / "intergrax",
)
# The Tier-3 composition namespace itself is not a lower layer.
TIER3_NAMESPACE = REPO_ROOT / "intergrax" / "applications"


def _import_base(node: ast.ImportFrom, package: str) -> str | None:
    """Absolute dotted base of a from-import; None when a relative import leaves the package root."""
    if node.level == 0:
        return node.module
    parts = package.split(".") if package else []
    if node.level - 1 > len(parts):
        return None
    base = parts[: len(parts) - (node.level - 1)]
    if node.module:
        base.append(node.module)
    return ".".join(base) or None


def _imported_modules(tree: ast.AST, package: str = "") -> list[str]:
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _import_base(node, package)
            if base:
                modules.append(base)
                modules.extend(f"{base}.{alias.name}" for alias in node.names)
    return modules


def imports_application(source: str, package: str = "") -> bool:
    """True for a real import statement; template text that merely contains one is not.

    `package` is the dotted package of the file (`intergrax.runtime` for `intergrax/runtime/x.py`); it resolves
    relative imports such as `from ..applications import x`.
    """
    return any(
        name == root or name.startswith(f"{root}.")
        for name in _imported_modules(ast.parse(source), package)
        for root in ("applications", "intergrax.applications")
    )


def main() -> int:
    violations: list[str] = []
    for scan_root in SCAN_ROOTS:
        if not scan_root.is_dir():
            continue
        for path in scan_root.rglob("*.py"):
            if "tests" in path.parts or path.is_relative_to(TIER3_NAMESPACE):
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            package = ".".join(path.relative_to(REPO_ROOT).parent.parts)
            if imports_application(path.read_text(encoding="utf-8-sig"), package):
                violations.append(rel)
    if violations:
        print("Lower layers must not import applications/ or intergrax.applications:")
        for item in sorted(set(violations)):
            print(f"  - {item}")
        return 1
    print("no upward application imports: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
