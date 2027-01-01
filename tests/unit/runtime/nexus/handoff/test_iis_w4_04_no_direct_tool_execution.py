# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Question, evidence and handoff exchange has no way to execute a tool (IIS-W4-04 P1)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[5]
_EXCHANGE = (
    "intergrax/contracts/agent_message.py",
    "intergrax/contracts/agent_handoff.py",
    "intergrax/runtime/nexus/handoff",
)
_TOOL_MODULE_PARTS = frozenset({"tools", "tool_runtime", "tool_gateway", "mcp"})
_TOOL_NAMES = frozenset({"RuntimeToolInvoker", "ToolInvoker", "ToolRuntime", "ToolGateway", "ToolExecutor"})


def _exchange_files() -> list[Path]:
    files: list[Path] = []
    for entry in _EXCHANGE:
        path = _REPO_ROOT / entry
        files.extend([path] if path.suffix == ".py" else sorted(path.rglob("*.py")))
    return files


def test_exchange_modules_import_and_call_no_tool_execution() -> None:
    files = _exchange_files()
    assert len(files) >= 5
    violations: list[str] = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
            modules: list[str] = []
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                names = [node.func.attr] if node.func.attr in {"invoke", "invoke_tool", "execute_tool"} else []
                violations.extend(f"{path.name}:{node.lineno} calls {name}" for name in names)
                continue
            violations.extend(
                f"{path.name} imports {module}" for module in modules if _TOOL_MODULE_PARTS & set(module.split("."))
            )
            violations.extend(f"{path.name} imports {name}" for name in names if name in _TOOL_NAMES)
    assert violations == []
