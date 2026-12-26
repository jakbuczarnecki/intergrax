# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 (M-5): only the authorising service holds, compacts or purges ADAS data.

The store methods take no caller, so reachability is what protects them: no production module that
can obtain an ADAS store may call them, except ``AdasDataLifecycleService``, which authorises first.
The scan is static and matches names (attribute access and literal ``getattr``); it does not see a
store handed to a module that never imports the package.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[5]
_PACKAGE = "intergrax.runtime.adaptive.agent_design_search"
_PACKAGE_DIR = _PACKAGE.replace(".", "/") + "/"
_SERVICE = _PACKAGE_DIR + "data_lifecycle.py"
_GUARDED = frozenset({"place_legal_hold", "release_legal_hold", "compact", "purge_scope"})


def _production_sources() -> dict[str, str]:
    return {
        path.relative_to(_ROOT).as_posix(): path.read_text(encoding="utf-8-sig")
        for top in ("intergrax", "agents", "applications", "scripts")
        for path in (_ROOT / top).rglob("*.py")
    }


def _unauthorised_uses(sources: Mapping[str, str]) -> list[str]:
    found: list[str] = []
    for path, source in sorted(sources.items()):
        if path == _SERVICE or not (path.startswith(_PACKAGE_DIR) or "agent_design_search" in source):
            continue
        for node in ast.walk(ast.parse(source)):
            name = None
            if isinstance(node, ast.Attribute):
                name = node.attr
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                literal = node.args[1] if len(node.args) > 1 else None
                name = literal.value if isinstance(literal, ast.Constant) else None
            if name in _GUARDED and isinstance(node, ast.expr):
                found.append(f"{path}:{node.lineno}:{name}")
    return found


def test_only_the_authorising_service_reaches_the_destructive_operations() -> None:
    sources = _production_sources()

    assert _SERVICE in sources
    assert _unauthorised_uses(sources) == []


@pytest.mark.parametrize(
    "seeded",
    [
        "archive.purge_scope('t', 'w')",
        "self.stores.archive.compact(policy)",
        "host.archive.release_legal_hold('c', tenant_id='t', workspace_id='w')",
        "hold = archive.place_legal_hold",
        "getattr(archive, 'purge_scope')('t', 'w')",
    ],
)
@pytest.mark.parametrize(
    "path",
    [_PACKAGE_DIR + "seeded.py", "applications/seeded/host.py"],
)
def test_a_seeded_violation_is_detected(path: str, seeded: str) -> None:
    source = f"from {_PACKAGE} import archive\n{seeded}\n"

    assert len(_unauthorised_uses({path: source})) == 1
