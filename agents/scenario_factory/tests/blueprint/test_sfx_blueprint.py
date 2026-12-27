# © Artur Czarnecki. All rights reserved.

"""SFS-W1-06: blueprint, profile, integration plan and semantic diff [SFX-P7-02..04, R2-W4-03]."""

from __future__ import annotations

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import (
    BlueprintError,
    BlueprintState,
    compose_integration_plan,
    compose_sandbox_profile,
    semantic_diff,
)
from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.tests.blueprint.support import Composed, budgets, composed
from agents.scenario_factory.tests.resolution.support import AUTHOR, NOW

pytestmark = pytest.mark.unit


def _setup(**overrides: object) -> c.IntegrationSetup:
    return c.IntegrationSetup(
        **{
            "integration_id": "erp",
            "kind": "FIXTURE_ADAPTER",
            "adapter_ref": "erp.fixture",
            "settings": {"page_size": 50},
            "secret_refs": (c.SecretBinding(name="erp_auth", secret_ref="secretref:invoice_matching/erp/erp_auth"),),
            "network_egress": c.NetworkEgress(mode="DENY_ALL", allowlist=()),
            "prod_q_required": True,
            **overrides,
        }
    )


def _plan(item: Composed, *setups: c.IntegrationSetup) -> c.IntegrationSetupPlan:
    return compose_integration_plan(
        item.spec,
        item.blueprint,
        setups,
        artifact_id="integrations-1",
        version=1,
        created_at=NOW,
        created_by=AUTHOR,
    )


def _state(item: Composed) -> BlueprintState:
    return BlueprintState(item.spec, item.report, item.blueprint)


def test_blueprint_and_profile_digests_ignore_input_order() -> None:
    first, second = composed(), composed(reverse=True)
    assert first.blueprint.canonical_digest == second.blueprint.canonical_digest
    profiles = [compose_sandbox_profile(item.blueprint, budgets(), authority_level="L2") for item in (first, second)]
    assert profiles[0].digest == profiles[1].digest


def test_unresolved_requirements_get_no_binding_and_no_tool() -> None:
    item = composed()
    bound = {b.requirement_id for b in item.blueprint.capability_bindings}
    assert bound == {"erp", "invoice", "vat"}
    assert item.blueprint.environment_profile == "LAB"


def test_the_profile_is_lab_deny_all_with_explicit_budgets() -> None:
    profile = compose_sandbox_profile(composed().blueprint, budgets(), authority_level="L1")
    assert profile.network_egress.mode == "DENY_ALL"
    assert profile.to_run_budget().max_llm_calls == 50
    assert profile.environment_profile == "LAB"


@pytest.mark.parametrize(
    ("level", "egress"),
    [
        ("L3", c.NetworkEgress(mode="DENY_ALL", allowlist=())),
        ("L2", c.NetworkEgress(mode="ALLOWLIST", allowlist=("erp.example.test",))),
    ],
)
def test_l3_and_open_egress_are_refused(level: str, egress: c.NetworkEgress) -> None:
    with pytest.raises(BlueprintError):
        compose_sandbox_profile(composed().blueprint, budgets(), authority_level=level, network_egress=egress)


def test_the_plan_holds_secret_references_and_no_secret_values() -> None:
    plan = _plan(composed(), _setup())
    body = canonical_json_bytes(plan).decode("utf-8")
    assert "secretref:invoice_matching/erp/erp_auth" in body


@pytest.mark.parametrize(
    "overrides",
    [
        {"settings": {"note": "sk-" + "a1B2c3D4" * 6}},
        {"secret_refs": (c.SecretBinding(name="x", secret_ref="env:sk-" + "a1B2c3D4" * 6),)},
        {"kind": "LIVE_VENDOR"},
        {"network_egress": c.NetworkEgress(mode="ALLOWLIST", allowlist=("erp.example.test",))},
    ],
)
def test_secret_values_live_vendors_and_open_egress_are_refused(overrides: dict) -> None:
    with pytest.raises(BlueprintError) as refused:
        _plan(composed(), _setup(**overrides))
    assert "a1B2c3D4" not in str(refused.value)


def test_the_plan_covers_exactly_the_required_integrations() -> None:
    with pytest.raises(BlueprintError):
        _plan(composed())


def test_the_diff_is_stable_and_shows_the_goal_change() -> None:
    old = composed()
    new = composed(objective="Block payment on mismatch", previous=old.blueprint)
    first = semantic_diff(_state(old), _state(new))
    assert first.digest == semantic_diff(_state(old), _state(new)).digest
    assert first.goal_changed
    assert [(x.section, x.key, x.change) for x in first.changes] == [("goal", "objective", "CHANGED")]
    assert new.blueprint.version == old.blueprint.version + 1
    assert not semantic_diff(_state(old), _state(composed(reverse=True))).changes


def test_records_of_different_tenants_are_never_mixed() -> None:
    mine, theirs = composed(), composed(tenant_id="tenant-other")
    with pytest.raises(BlueprintError):
        semantic_diff(_state(mine), _state(theirs))
    with pytest.raises(BlueprintError):
        compose_integration_plan(
            mine.spec,
            theirs.blueprint,
            (_setup(),),
            artifact_id="integrations-1",
            version=1,
            created_at=NOW,
            created_by=AUTHOR,
        )
