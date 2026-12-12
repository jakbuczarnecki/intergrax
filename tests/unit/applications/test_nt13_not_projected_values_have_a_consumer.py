# © Artur Czarnecki. All rights reserved.

"""NT-13 enforcement evidence: every Tier-3-only (``not_projected``) value has a consumer.

A value left out of a profile projection is only acceptable if something enforces it. Two layers:

* structural: the module named in the projection reason reads the field as an attribute;
* behavioural: the value changes what the consumer produces (flag on versus off, value carried).

Retention, scope boundary and consolidation are covered by ``test_memory_profile_runtime_bridge.py``;
cost limits and enforcement mode by ``test_harness_cost_wiring.py`` (both ``no_ci`` marked, so the
checks below deliberately cover the values that had no behavioural evidence at all).

Known product gap, pinned so it cannot go unnoticed: ``AdaptiveProfile.business_outcome_webhook`` is
read by no production code (``BusinessOutcomeWebhookVerifier`` is built only in its own unit test).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.applications._shared import runtime_boundary_adapters as boundary
from intergrax.applications._shared.compensation_wiring import resolve_compensation_flow
from intergrax.applications._shared.cost_forecast_wiring import resolve_cost_forecast_wiring
from intergrax.applications._shared.cost_optimization_wiring import resolve_cost_optimization_wiring
from intergrax.applications._shared.memory_runtime_bridge import apply_memory_profile_to_runtime_config
from intergrax.applications._shared.tenant_quota_wiring import resolve_tenant_quota_wiring
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile, MemoryProfile
from intergrax.runtime.nexus.config import RuntimeConfig
from testing_support.builder import FakeLLMAdapter

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SHARED = _REPO_ROOT / "intergrax" / "applications" / "_shared"

_PROJECTIONS = {
    "policy_rules": boundary.POLICY_RULES_PROJECTION,
    "memory": boundary.MEMORY_PROJECTION,
    "cost": boundary.COST_PROJECTION,
    "reliability": boundary.RELIABILITY_PROJECTION,
    "adaptive": boundary.ADAPTIVE_PROJECTION,
}

# Not consumed by any production module: a product gap (reported, not fixed here).
_UNCONSUMED = {("adaptive", "business_outcome_webhook")}


def _consumer_reads_field(module_file: str, field: str) -> bool:
    tree = ast.parse((_SHARED / module_file).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.Attribute) and node.attr == field for node in ast.walk(tree))


def _all_pairs() -> list[tuple[str, str, str]]:
    return [
        (name, field, reason.rsplit("/", 1)[1])
        for name, projection in _PROJECTIONS.items()
        for field, reason in sorted(projection.not_projected.items())
    ]


def test_every_not_projected_value_is_read_by_its_named_consumer_except_the_pinned_gap() -> None:
    unconsumed = {(name, field) for name, field, module in _all_pairs() if not _consumer_reads_field(module, field)}
    assert unconsumed == _UNCONSUMED


def test_pinned_gap_has_no_production_caller() -> None:
    hits = [
        path.relative_to(_REPO_ROOT).as_posix()
        for root in ("intergrax", "agents", "applications")
        for path in (_REPO_ROOT / root).rglob("*.py")
        if "BusinessOutcomeWebhookVerifier(" in path.read_text(encoding="utf-8", errors="ignore")
        and path.name != "business_outcome_webhook_verifier.py"
    ]
    assert hits == []


def test_memory_values_without_other_evidence_reach_the_runtime_config() -> None:
    config = RuntimeConfig(llm_adapter=FakeLLMAdapter(), production_mode=False)
    memory = MemoryProfile(
        include_cross_session_episodic=False,
        session_index_top_k=7,
        session_index_score_threshold=0.42,
        vector_index_namespace="ns-nt13",
    )
    apply_memory_profile_to_runtime_config(config, memory)
    assert config.include_cross_session_episodic is False
    assert config.session_index_top_k == 7
    assert config.session_index_score_threshold == 0.42
    assert config.vector_index_namespace == "ns-nt13"


def _product_env(**cost_or_reliability: bool) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.product_defaults()
    cost_fields = {k: v for k, v in cost_or_reliability.items() if k in type(env.cost_profile).model_fields}
    reliability_fields = {k: v for k, v in cost_or_reliability.items() if k not in cost_fields}
    if cost_fields:
        env.cost_profile = env.cost_profile.model_copy(update=cost_fields)
    if reliability_fields:
        env.reliability_profile = env.reliability_profile.model_copy(update=reliability_fields)
    return env


def test_tenant_fairness_flag_enables_and_disables_the_quota_plan() -> None:
    on = resolve_tenant_quota_wiring(_product_env(tenant_fairness_quotas_enabled=True))
    off = resolve_tenant_quota_wiring(_product_env(tenant_fairness_quotas_enabled=False))
    assert on.enabled is True and on.plan is not None
    assert off.enabled is False and off.plan is None


def test_forecasting_flag_enables_and_disables_the_forecast() -> None:
    assert resolve_cost_forecast_wiring(_product_env(forecasting_enabled=True)).report is not None
    assert resolve_cost_forecast_wiring(_product_env(forecasting_enabled=False)).report is None


def test_optimization_flag_enables_and_disables_the_recommendations() -> None:
    assert resolve_cost_optimization_wiring(_product_env(optimization_recommendations_enabled=True)).report is not None
    assert resolve_cost_optimization_wiring(_product_env(optimization_recommendations_enabled=False)).report is None


def test_compensation_flag_enables_and_disables_the_flow() -> None:
    assert resolve_compensation_flow(_product_env(compensation_enabled=True)) is not None
    assert resolve_compensation_flow(_product_env(compensation_enabled=False)) is None


def test_partial_results_flag_attaches_and_omits_the_contract() -> None:
    from intergrax.applications._shared.partial_results_wiring import apply_partial_results_task_defaults
    from intergrax.runtime.task.task import Task

    def _task() -> Task:
        return Task(tenant_id="tenant-nt13", user_id="user-nt13", message="partial result probe")

    on = apply_partial_results_task_defaults(_task(), _product_env(partial_results_enabled=True))
    off = apply_partial_results_task_defaults(_task(), _product_env(partial_results_enabled=False))
    assert "partial_result_contract.v1" in on.metadata
    assert "partial_result_contract.v1" not in off.metadata
