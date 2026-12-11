#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""UAEP-AUDIT-01 — RuntimeEvent emitters must populate tenant_id (§42.44.2)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EMITTER_FILES = (
    REPO_ROOT / "intergrax/runtime/nexus/uaep/uaep_executor.py",
    REPO_ROOT / "intergrax/runtime/middleware/trace_middleware.py",
    REPO_ROOT / "intergrax/contracts/runtime_execution_context.py",
    REPO_ROOT / "intergrax/runtime/events/context_skill_recording.py",
)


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


def main() -> int:
    violations: list[str] = []
    for path in EMITTER_FILES:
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
