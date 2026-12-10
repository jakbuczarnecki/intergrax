# © Artur Czarnecki. All rights reserved.

"""NT-TEN-10-3 (FRZ-TEN-10): the AST detector flags silent default tenants; live hits are an explicit allowlist."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.architecture._tenant_default_detector import scan_paths, tenant_default_findings

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]

_SEED = """
from pydantic import BaseModel


class Body(BaseModel):
    tenant_id: str = "default"


def route(body, *, tenant_id: str = "default"):
    return build(tenant_id="default", resolved=body.tenant_id or "default")


def positional(tenant_id="default"):
    return tenant_id
"""

# Residual live hits, keyed by path (not line): path -> reason. The allowlist must not grow (see the size test).
# Each entry is not a request-serving schema default: the three serving schemas and the LKW route were fixed
# by T-IGX-051-A (#1017, #1191).
_ALLOWLIST: dict[str, str] = {
    "intergrax/applications/_shared/agent_platform_admin_routes.py": (
        "explicit local-dev admin bypass, only reachable when _local_dev_auth_bypass_allowed() is true"
    ),
    "intergrax/contracts/request_identity_spine.py": (
        "argument default used only when tenant_required is False; strict callers pass tenant_required=True"
    ),
    "intergrax/llm_adapters/contracts/routing_profile.py": (
        "LLM routing context field, not a serving or storage isolation input; open for a later item"
    ),
    "intergrax/multimedia/video_smart_loader.py": (
        "local video loader metadata label; not wired to any tenant boundary; open for a later item"
    ),
}
_ALLOWLIST_MAX = 4


def test_seed_fixture_contains_every_pattern_and_is_flagged() -> None:
    kinds = {kind for _, kind in tenant_default_findings(_SEED)}
    assert kinds == {"field_default", "argument_default", "keyword_default", "or_fallback"}
    assert len(tenant_default_findings(_SEED)) == 5


def test_clean_source_is_not_flagged() -> None:
    clean = "class B:\n    tenant_id: str\n\n\ndef f(tenant_id: str, other='default'):\n    return tenant_id or None\n"
    assert tenant_default_findings(clean) == []


def test_live_product_tree_matches_the_allowlist() -> None:
    hits = scan_paths(_ROOT, ("intergrax", "agents", "applications"))
    assert set(hits) == set(_ALLOWLIST), {
        "unexpected": sorted(set(hits) - set(_ALLOWLIST)),
        "stale": sorted(set(_ALLOWLIST) - set(hits)),
    }


def test_allowlist_does_not_grow_and_has_reasons() -> None:
    assert len(_ALLOWLIST) <= _ALLOWLIST_MAX
    assert all(reason.strip() for reason in _ALLOWLIST.values())
