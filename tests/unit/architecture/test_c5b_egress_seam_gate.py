# © Artur Czarnecki. All rights reserved.

"""C5-fix-B (F3) - every intergrax outbound HTTP path passes the background egress guard.

``assert_outbound_egress_permitted`` only holds if no code path reaches the network around it.
Clients are built through ``intergrax.utils.egress_http_clients`` (request event hook); the few
call sites that cannot use a client (``httpx.post`` style helpers that existing tests patch,
``urllib.request.urlopen``) call the guard explicitly and are listed here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = _ROOT / "intergrax"
_SEAM = "intergrax/utils/egress_http_clients.py"
_CLIENT_NAMES = {"Client", "AsyncClient"}
_MODULE_VERBS = {"get", "post", "put", "patch", "delete", "head", "options", "request", "stream"}
_GUARD_CALL = "assert_outbound_egress_permitted("

# Direct outbound calls that are not client constructions: each file must call the guard itself.
_EXPLICIT_GUARD_ALLOW_LIST: dict[str, str] = {
    "intergrax/integrations/providers/collaboration_suite/ms365_graph/opens.py": "httpx.post token request",
    "intergrax/integrations/providers/document_parser/docling/opens.py": "httpx.post / httpx.get docling server",
    "intergrax/integrations/providers/llm_guardrail/_vendor_opens.py": "httpx.post guardrail vendor scan",
    "intergrax/integrations/providers/collaboration_suite/google_workspace/tenant_connection_auth.py": "urlopen",
    "intergrax/integrations/providers/collaboration_suite/ms365_graph/tenant_connection_auth.py": "urlopen",
    "intergrax/integrations/providers/conversation_channel/slack/tenant_connection_auth.py": "urlopen",
    "intergrax/llm_adapters/tracking/prometheus_push.py": "urlopen",
    "intergrax/runtime/sandbox/session.py": "urlopen browser fetch",
}


def _relative(path: Path) -> str:
    return path.relative_to(_ROOT).as_posix()


def _python_files() -> list[Path]:
    return sorted(path for path in _PACKAGE.rglob("*.py") if "__pycache__" not in path.parts)


def _call_kinds(tree: ast.AST) -> set[str]:
    """``client`` for a bare httpx client construction, ``direct`` for httpx helpers / urlopen."""
    from_httpx: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "httpx":
            from_httpx.update(alias.asname or alias.name for alias in node.names)
    kinds: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "httpx":
            if func.attr in _CLIENT_NAMES:
                kinds.add("client")
            elif func.attr in _MODULE_VERBS:
                kinds.add("direct")
        elif isinstance(func, ast.Name) and func.id in from_httpx and func.id in _CLIENT_NAMES:
            kinds.add("client")
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "urlopen"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "request"
        ):
            kinds.add("direct")
    return kinds


def _scan() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in _python_files():
        kinds = _call_kinds(ast.parse(path.read_text(encoding="utf-8")))
        if kinds:
            found[_relative(path)] = kinds
    return found


def test_no_bare_httpx_client_is_constructed_outside_the_egress_seam() -> None:
    offenders = sorted(relative for relative, kinds in _scan().items() if "client" in kinds and relative != _SEAM)
    assert offenders == [], (
        "build httpx clients with intergrax.utils.egress_http_clients.build_egress_client / "
        f"build_egress_async_client: {offenders}"
    )


def test_the_seam_is_the_only_client_constructor_and_it_still_constructs_clients() -> None:
    assert "client" in _scan()[_SEAM]


def test_direct_outbound_calls_are_explicitly_allow_listed_and_guarded() -> None:
    direct = {relative for relative, kinds in _scan().items() if "direct" in kinds}
    assert sorted(direct - set(_EXPLICIT_GUARD_ALLOW_LIST)) == [], (
        "a direct httpx.<verb> / urlopen call must go through a guarded client or call "
        "assert_outbound_egress_permitted and be listed in the allow-list"
    )
    stale = sorted(set(_EXPLICIT_GUARD_ALLOW_LIST) - direct)
    assert stale == [], f"allow-list entries without a direct outbound call: {stale}"
    unguarded = [
        relative
        for relative in _EXPLICIT_GUARD_ALLOW_LIST
        if _GUARD_CALL not in (_ROOT / relative).read_text(encoding="utf-8")
    ]
    assert unguarded == [], f"allow-listed direct outbound calls without the egress guard: {unguarded}"
