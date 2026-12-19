# © Artur Czarnecki. All rights reserved.

"""ECS-S0-03 (EQOA-A4-007): every dynamic import in the shared application loaders is allowlist-guarded.

The scanner flags a function that calls ``import_module`` with a non-literal module name and does
not call ``require_import_allowed``. It is proven on a seeded violation and on the product tree.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.applications._shared.import_allowlist import (
    ImportAllowlistRequiredError,
    ImportPathNotAllowedError,
    ImportPrefixAllowlist,
)
from intergrax.applications._shared.wiring import load_callable
from testing_support.relocated_application_modules import relocated_application_module_paths

pytestmark = [pytest.mark.unit]

_SHARED = Path(__file__).resolve().parents[4] / "intergrax" / "applications" / "_shared"
_GUARD = "require_import_allowed"

# Reviewed exemption: imports `<package>.contract` of a class that resolve_agent_type_from_binding
# already resolved under the allowlist (agent_resolution.resolve_agent_contract_from_binding).
_EXEMPT = {("agent_resolution.py", "resolve_agent_contract_from_binding")}


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def unguarded_import_functions(source: str) -> list[str]:
    """Names of functions with a non-literal ``import_module`` call and no guard call."""
    found: list[str] = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        dynamic = [
            c for c in calls if _call_name(c) == "import_module" and c.args and not isinstance(c.args[0], ast.Constant)
        ]
        if dynamic and not any(_call_name(c) == _GUARD for c in calls):
            found.append(fn.name)
    return found


def test_scanner_fails_on_seeded_violation() -> None:
    seeded = "import importlib\n\ndef load(path):\n    return importlib.import_module(path)\n"
    assert unguarded_import_functions(seeded) == ["load"]


def test_scanner_passes_on_guarded_seed() -> None:
    guarded = (
        "import importlib\n\ndef load(path, allow):\n"
        "    require_import_allowed(path, allow, fail_closed=True, purpose='x')\n"
        "    return importlib.import_module(path)\n"
    )
    assert unguarded_import_functions(guarded) == []


def test_product_shared_loaders_guard_every_dynamic_import() -> None:
    offenders = []
    scanned = 0
    for path in (*sorted(_SHARED.glob("*.py")), *relocated_application_module_paths(_SHARED.parents[2])):
        scanned += 1
        for name in unguarded_import_functions(path.read_text(encoding="utf-8")):
            if (path.name, name) not in _EXEMPT:
                offenders.append(f"{path.name}:{name}")
    assert scanned > 5
    assert offenders == []


def test_exemption_still_matches_a_real_unguarded_function() -> None:
    source = (_SHARED / "agent_resolution.py").read_text(encoding="utf-8")
    assert unguarded_import_functions(source) == ["resolve_agent_contract_from_binding"]


def test_load_callable_refuses_outside_allowlist_before_import() -> None:
    with pytest.raises(ImportPathNotAllowedError):
        load_callable("zz_not_allowed.mod.fn", allowed_prefixes=ImportPrefixAllowlist(("echo",)))
    with pytest.raises(ImportAllowlistRequiredError):
        load_callable("zz_not_allowed.mod.fn", fail_closed=True)
