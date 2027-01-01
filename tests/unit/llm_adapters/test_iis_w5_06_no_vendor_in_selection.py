# © Artur Czarnecki. All rights reserved.

"""IIS-W5-01 N1, W5-06 N1: tool and model selection name no vendor of their own."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3] / "intergrax"
_SELECTION_OWNERS = (
    _ROOT / "llm_adapters" / "registry" / "model_router.py",
    *sorted((_ROOT / "llm_adapters" / "routing").glob("*.py")),
    *sorted(
        path
        for path in (_ROOT / "runtime" / "nexus" / "tools").rglob("*.py")
        if "select" in path.name or "planner" in path.name or "planning" in path.name
    ),
)
_PROVIDERS = frozenset(provider.value for provider in LLMProvider)
# No vendor is allowed today. The OpenAI tool schema exporter is a wire format, not a choice,
# and is not matched: only provider ids, LLMProvider members and provider adapter imports are.
_ADAPTER_PACKAGE = "intergrax.llm_adapters.providers"


def _vendor_choices(tree: ast.Module) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.split(":", 1)[0].lower() in _PROVIDERS:
                found.append(f"{node.lineno}: {node.value!r}")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "LLMProvider":
            if node.attr in LLMProvider.__members__:
                found.append(f"{node.lineno}: LLMProvider.{node.attr}")
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(_ADAPTER_PACKAGE):
            found.append(f"{node.lineno}: import {node.module}")
        elif isinstance(node, ast.Import):
            found.extend(
                f"{node.lineno}: import {alias.name}" for alias in node.names if alias.name.startswith(_ADAPTER_PACKAGE)
            )
    return found


def test_selection_owners_hard_code_no_vendor() -> None:
    names = {path.name for path in _SELECTION_OWNERS}
    assert {"model_router.py", "tool_selection.py", "hierarchical_tool_selector.py"} <= names

    offenders = {
        path.relative_to(_ROOT).as_posix(): found
        for path in _SELECTION_OWNERS
        if (found := _vendor_choices(ast.parse(path.read_text(encoding="utf-8"))))
    }

    assert offenders == {}
