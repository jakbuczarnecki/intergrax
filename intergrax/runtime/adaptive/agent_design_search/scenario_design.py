# © Artur Czarnecki. All rights reserved.

"""Scenario design consumption of ADAS (AHE-W8-03).

A consumer compares configurations it already executed through its own admitted path and gets the
canonical W3 selection and W5 recommendation. This module has no executor, so a consumer cannot
turn it into a second harness.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalDataset
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import select_among_candidates
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
    AdasSearchRequest,
    ConsumerContractError,
    ScenarioDesignAdvice,
    ScenarioDesignRequest,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasTaskTrial,
    recommend_model_and_tools,
)


@dataclass(frozen=True, slots=True)
class ScenarioResourceQuestion:
    """Trials and admitted capabilities for an advisory model and tool recommendation.

    Trials carry no tenant: their binding to the request tenant is asserted by the caller.
    """

    trials: Sequence[AdasTaskTrial]
    admitted_models: frozenset[str]
    admitted_tools: frozenset[str]
    min_tasks: int
    min_success_rate: float
    forbidden_tools: frozenset[str] = frozenset()


def advise_scenario_design(
    request: ScenarioDesignRequest,
    *,
    blinding_salt: bytes,
    resources: ScenarioResourceQuestion | None = None,
) -> ScenarioDesignAdvice:
    """Compare the executed arms; tenant and dataset binding are enforced by the W3 selection."""
    recommendation = None
    if resources is not None:
        tasks = {scenario.scenario_id for scenario in request.dataset.scenarios}
        if any(trial.task_id not in tasks for trial in resources.trials):
            raise ConsumerContractError("a resource trial names a task outside the scenario dataset")
        recommendation = recommend_model_and_tools(
            resources.trials,
            admitted_models=resources.admitted_models,
            admitted_tools=resources.admitted_tools,
            forbidden_tools=resources.forbidden_tools,
            min_tasks=resources.min_tasks,
            min_success_rate=resources.min_success_rate,
        )
    decision = select_among_candidates(
        tenant_id=request.tenant_id,
        dataset=request.dataset,
        policy=request.policy,
        baseline=request.baseline,
        candidates=request.candidates,
        blinding_salt=blinding_salt,
    )
    return ScenarioDesignAdvice(
        tenant_id=request.tenant_id,
        scenario_ref=request.scenario_ref,
        policy_digest=stable_payload_hash(request.policy.model_dump(mode="json")),
        decision=decision,
        resource_recommendation=recommendation,
    )


def scenario_search_request(
    dataset: EvalDataset,
    *,
    objective_id: str,
    tenant_id: str,
    workspace_id: str,
    task_class: str,
    target_capability: str,
    goal_summary: str,
    success_metric: str,
    acceptance_criteria_ref: str,
    baseline_version_id: str,
    aggregate_token_allowance: float,
    aggregate_monetary_allowance: float,
    deadline_at: datetime,
    created_by: str,
    created_at: datetime,
) -> AdasSearchRequest:
    """Ask for a search over a generated scenario dataset, pinned by id and content digest."""
    return AdasSearchRequest(
        objective_id=objective_id,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        task_class=task_class,
        target_capability=target_capability,
        goal_summary=goal_summary,
        success_metric=success_metric,
        dataset_id=dataset.dataset_id,
        dataset_content_digest=dataset.content_digest,
        acceptance_criteria_ref=acceptance_criteria_ref,
        baseline_version_id=baseline_version_id,
        aggregate_token_allowance=aggregate_token_allowance,
        aggregate_monetary_allowance=aggregate_monetary_allowance,
        deadline_at=deadline_at,
        created_by=created_by,
        created_at=created_at,
    )
