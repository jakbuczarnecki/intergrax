# © Artur Czarnecki. All rights reserved.

"""NT-TEN-10-3 (FRZ-TEN-10): the AST detector flags silent default tenants; live hits are an explicit allowlist."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.architecture._tenant_default_detector import scan_paths, tenant_default_findings

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]

_SEED = """
from pydantic import BaseModel, Field


class Body(BaseModel):
    tenant_id: str = "default"
    other_id: str = "default"


class ToolInput(BaseModel):
    tenant_id: str = Field(default="default")
    tenant_id2: str = Field("x")


class PositionalField(BaseModel):
    tenant_id: str = Field("default")


def route(body, tenant, *, tenant_id: str = "default"):
    tenant_id = "default" if tenant is None else tenant
    resolved = body.tenant_id or "default"
    other = body.get("tenant_id", "default")
    via_get = body.get("tenant_id") or "default"
    stripped = (body.get("tenant_id") or "").strip() or "default"
    return build(tenant_id="default", resolved=resolved, other=other)


def positional(tenant_id="default"):
    return tenant_id
"""

_SEED_KINDS = {
    "field_default",
    "field_call_default",
    "argument_default",
    "keyword_default",
    "or_fallback",
    "conditional_fallback",
    "get_default",
}

# Residual live hits, keyed by path (not line): path -> reason. The allowlist must not grow (see the size test).
# Each entry is not a request-serving schema default: the three serving schemas and the LKW route were fixed
# by T-IGX-051-A (#1017, #1191).
_ALLOWLIST: dict[tuple[str, str], tuple[int, str]] = {
    ("intergrax/applications/_shared/agent_platform_admin_routes.py", "keyword_default"): (
        1,
        "explicit local-dev admin bypass, only reachable when _local_dev_auth_bypass_allowed() is true",
    ),
    ("intergrax/contracts/request_identity_spine.py", "argument_default"): (
        2,
        "argument default used only when tenant_required is False; strict callers pass tenant_required=True",
    ),
    ("intergrax/llm_adapters/contracts/routing_profile.py", "field_default"): (
        1,
        "LLM routing context field, not a serving or storage isolation input; open for a later item",
    ),
    ("intergrax/multimedia/video_smart_loader.py", "argument_default"): (
        1,
        "local video loader metadata label; not wired to any tenant boundary; open for a later item",
    ),
    ("intergrax/runtime/interactions/router.py", "conditional_fallback"): (
        1,
        "unbound intake route: the tenant may come from the verified payload (Teams team_id, slash command); "
        "rejecting a missing query tenant here breaks that flow, so a fail-closed fix needs adapter changes; "
        "bound hosts use tenant_authority",
    ),
    ("agents/model_routing_qualifier/steps/model_routing_job.py", "conditional_fallback"): (
        1,
        "qualifier job metadata fallback for the routing context; open for a later item",
    ),
}
_ALLOWLIST_MAX_ENTRIES = 6
_ALLOWLIST_MAX_FINDINGS = 7


def test_seed_fixture_contains_every_pattern_and_is_flagged() -> None:
    findings = tenant_default_findings(_SEED)
    assert {kind for _, kind in findings} == _SEED_KINDS
    assert len(findings) == 11


def test_clean_source_is_not_flagged() -> None:
    clean = (
        "class B:\n    tenant_id: str\n    other: str = 'default'\n\n\n"
        "def f(tenant_id: str, other='default'):\n    return tenant_id or None\n"
    )
    assert tenant_default_findings(clean) == []


def test_live_product_tree_matches_the_allowlist_by_path_kind_and_count() -> None:
    live: dict[tuple[str, str], int] = {}
    for rel, findings in scan_paths(_ROOT, ("intergrax", "agents", "applications")).items():
        for _, kind in findings:
            live[(rel, kind)] = live.get((rel, kind), 0) + 1
    expected = {key: count for key, (count, _) in _ALLOWLIST.items()}
    assert live == expected


def test_allowlist_does_not_grow_and_has_reasons() -> None:
    assert len(_ALLOWLIST) <= _ALLOWLIST_MAX_ENTRIES
    assert sum(count for count, _ in _ALLOWLIST.values()) <= _ALLOWLIST_MAX_FINDINGS
    assert all(reason.strip() for _, reason in _ALLOWLIST.values())
