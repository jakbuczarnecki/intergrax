# © Artur Czarnecki. All rights reserved.

"""EC-17 WL-K1-B-04: AST-based lower-layer import gate that also sees dynamic imports.

The regex script ``scripts/maintenance/check_intergrax_no_applications_imports.py`` only matches
statement-form ``import`` lines. This gate parses the same scan roots with ``ast`` and additionally
refuses ``importlib.import_module("applications...")``, ``__import__("applications...")`` and
``from intergrax import applications``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.utils.attribute_access import optional as optional_attr

pytestmark = [pytest.mark.unit, pytest.mark.gate]

REPO_ROOT = Path(__file__).resolve().parents[4]

SCAN_ROOTS = (
    "agents",
    "intergrax/agents",
    "intergrax/runtime",
    "intergrax/contracts",
    "intergrax/rag",
    "intergrax/tools",
    "intergrax/skills",
    "intergrax/llm_adapters",
)

_TIER3_PREFIXES = ("applications", "intergrax.applications")
_DYNAMIC_CALLEES = {"import_module", "__import__"}


def _is_tier3(module: str) -> bool:
    return any(module == p or module.startswith(p + ".") for p in _TIER3_PREFIXES)


def tier3_references(source: str) -> list[str]:
    """Return human-readable Tier-3 references found in ``source`` (static and literal-dynamic)."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.extend(f"import {a.name}" for a in node.names if _is_tier3(a.name))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and _is_tier3(module):
                found.append(f"from {module}")
            elif node.level == 0 and module == "intergrax":
                found.extend(f"from intergrax import {a.name}" for a in node.names if a.name == "applications")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else optional_attr(func, "id", None)
            if name in _DYNAMIC_CALLEES and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_tier3(arg.value):
                    found.append(f"{name}({arg.value!r})")
    return found


def test_scanner_flags_static_import_forms() -> None:
    assert tier3_references("import applications.x") == ["import applications.x"]
    assert tier3_references("from intergrax.applications.y import z") == ["from intergrax.applications.y"]
    assert tier3_references("from intergrax import applications") == ["from intergrax import applications"]


def test_scanner_flags_literal_dynamic_imports() -> None:
    src = "import importlib\nimportlib.import_module('intergrax.applications.a')\n__import__('applications')\n"
    assert tier3_references(src) == [
        "import_module('intergrax.applications.a')",
        "__import__('applications')",
    ]


def test_scanner_accepts_lower_layer_imports_and_lookalikes() -> None:
    src = (
        "import importlib\n"
        "from intergrax.runtime import x\n"
        "from intergrax import contracts\n"
        "import applications_like\n"
        "importlib.import_module('intergrax.runtime.y')\n"
        "importlib.import_module(name)\n"
    )
    assert tier3_references(src) == []


def test_lower_layers_have_no_tier3_references() -> None:
    violations: list[str] = []
    for root in SCAN_ROOTS:
        base = REPO_ROOT / root
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if "tests" in path.parts:
                continue
            refs = tier3_references(path.read_text(encoding="utf-8"))
            violations.extend(f"{path.relative_to(REPO_ROOT).as_posix()}: {ref}" for ref in refs)
    assert violations == []
