# © Artur Czarnecki. All rights reserved.

"""Scenario design consumption of ADAS (AHE-W8-03).

A consumer compares configurations it already executed through its own admitted path and gets the
canonical W3 selection and W5 recommendation. This module has no executor, so a consumer cannot
turn it into a second harness.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import select_among_candidates
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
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
