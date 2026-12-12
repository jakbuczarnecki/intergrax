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

# Pinned product gaps (reported, not fixed here):
# * ``_UNCONSUMED``: the named module never reads the field from a profile at all.
# * ``_NO_PRODUCTION_CALLER``: the named module reads the field, but no production module imports it (only tests
#   and maintenance scripts do), so the value is not enforced in a running host.
_UNCONSUMED = {("adaptive", "business_outcome_webhook")}
_NO_PRODUCTION_CALLER = {
    ("adaptive", "business_outcome_webhook"),
    ("cost", "tenant_fairness_quotas_enabled"),
    ("reliability", "delegated_invocation_correlation_durability"),
}
_PRODUCT_ROOTS = ("intergrax", "agents", "applications")


def _source_reads_field(source: str, field: str) -> bool:
    """True when the source loads (``ast.Load``) an attribute of that name; a store or a keyword does not count."""
    return any(
        isinstance(node, ast.Attribute) and node.attr == field and isinstance(node.ctx, ast.Load)
        for node in ast.walk(ast.parse(source))
    )


def _consumer_reads_field(module_file: str, field: str) -> bool:
    return _source_reads_field((_SHARED / module_file).read_text(encoding="utf-8"), field)


def _production_importers(module_file: str) -> list[str]:
    """Production modules that import the consumer (the boundary table only names it as a string)."""
    stem = module_file.removesuffix(".py")
    needles = (f"_shared.{stem}", f"_shared import {stem}")
    importers: list[str] = []
    for root in _PRODUCT_ROOTS:
        for path in (_REPO_ROOT / root).rglob("*.py"):
            if path.name in {module_file, "runtime_boundary_adapters.py"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if any(needle in text for needle in needles):
                importers.append(path.relative_to(_REPO_ROOT).as_posix())
    return importers


def _all_pairs() -> list[tuple[str, str, str]]:
    return [
        (name, field, reason.rsplit("/", 1)[1])
        for name, projection in _PROJECTIONS.items()
        for field, reason in sorted(projection.not_projected.items())
    ]


def test_every_not_projected_value_is_read_by_its_named_consumer_except_the_pinned_gap() -> None:
    unconsumed = {(name, field) for name, field, module in _all_pairs() if not _consumer_reads_field(module, field)}
    assert unconsumed == _UNCONSUMED


def test_every_named_consumer_has_a_production_caller_except_the_pinned_gaps() -> None:
    without_caller = {(name, field) for name, field, module in _all_pairs() if not _production_importers(module)}
    assert without_caller == _NO_PRODUCTION_CALLER


def test_consumer_check_is_a_load_read_not_any_attribute() -> None:
    assert not _source_reads_field("def f(obj):\n    obj.flag = 1\n    return Config(flag=2)\n", "flag")
    assert _source_reads_field("def f(obj):\n    return obj.flag\n", "flag")


def test_pinned_gap_has_no_production_caller() -> None:
    hits = [
        path.relative_to(_REPO_ROOT).as_posix()
        for root in _PRODUCT_ROOTS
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
