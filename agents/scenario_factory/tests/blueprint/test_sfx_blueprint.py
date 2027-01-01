# © Artur Czarnecki. All rights reserved.

"""SFS-W1-06: blueprint, profile, integration plan and semantic diff [SFX-P7-02..04, R2-W4-03]."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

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
        {"secret_refs": (c.SecretBinding(name="x", secret_ref="secretref:lab/" + "a1B2c3D4" * 6),)},
        {"kind": "LIVE_VENDOR"},
        {"network_egress": c.NetworkEgress(mode="ALLOWLIST", allowlist=("erp.example.test",))},
    ],
)
def test_secret_values_live_vendors_and_open_egress_are_refused(overrides: dict) -> None:
    with pytest.raises(BlueprintError) as refused:
        _plan(composed(), _setup(**overrides))
    assert "a1B2c3D4" not in str(refused.value)


@pytest.mark.parametrize(
    "name",
    [
        "smtp_pass",
        "db_password2",
        "encryption_key",
        "max_secret_tokens",
        "refresh_token",
        "shared_key",
        "subscription_key",
        "session_key",
        "ssh_key",
        "connection_string",
        "passcode",
        "token_url_secret",
        "db_pass_prod",
        "auth_old",
        "secretary_token",
    ],
)
def test_a_setting_named_like_a_credential_is_refused(name: str) -> None:
    with pytest.raises(ValidationError, match="secret_refs"):
        _setup(settings={name: "blue"})


def test_a_limit_of_model_tokens_is_an_ordinary_setting() -> None:
    settings = {
        "bypass": False,
        "max_output_tokens": 300,
        "max_tokens": 1200,
        "oauth_token_url": "/token",
        "secretary_email": "office",
        "shared_keywords": "invoice",
        "tokenizer_name": "basic",
        "token_limit": 900,
        "token_url": "/oauth/token",
    }
    (stored,) = _plan(composed(), _setup(settings=settings)).integrations
    assert dict(stored.settings) == settings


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


@pytest.mark.parametrize(
    ("field", "value", "key"),
    [
        ("actors", [{"actor_id": "clerk", "role": "Controller", "kind": "HUMAN"}], "actor:clerk"),
        (
            "inputs",
            [{"input_id": "invoice", "description": "Scan", "data_classification": "CONFIDENTIAL"}],
            "input:invoice",
        ),
        ("outputs", [{"output_id": "decision", "description": "Payment order"}], "output:decision"),
        (
            "integrations_required",
            [{"integration_id": "erp", "purpose": "Post payments", "direction": "OUTBOUND"}],
            "integration:erp",
        ),
        ("non_functional", {"latency_p95_target_ms": 9000, "volume_per_day": 10}, "non_functional"),
    ],
)
def test_the_diff_shows_a_change_of_each_part_of_the_goal(field: str, value: Any, key: str) -> None:
    changes = semantic_diff(_state(composed()), _state(composed(**{field: value}))).changes
    assert ("goal", key, "CHANGED") in [(item.section, item.key, item.change) for item in changes]


def test_every_field_of_the_specification_is_diffed_or_named_as_not_semantic() -> None:
    envelope = set(c.SfxArtifactRecord.model_fields)
    shown = {
        "title",
        "objective",
        "actors",
        "inputs",
        "outputs",
        "business_rules",
        "decision_points",
        "integrations_required",
        "non_functional",
        "acceptance_criteria",
        "authority_level_requested",
        "scenario_type",
        "scenario_slug",  # shown as the slug of the blueprint
    }
    not_semantic = {"schema_version", "discovery_record_ref", "field_provenance"}
    assert set(c.BusinessScenarioSpecification.model_fields) - envelope - not_semantic == shown - envelope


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
