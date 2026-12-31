# © Artur Czarnecki. All rights reserved.

"""
Give the planner validated experience of the caller's own scope (IIS-W7-03).

Composition only: patterns come from the host's pattern source over the Memory trusted
experience port. Experience is advisory data; it never changes the agent list, a budget,
a policy or a permission, and no retrieval failure stops planning. A host opts in by wrapping its
planner; without the wrapper the planner is unchanged.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Protocol

from intergrax.experiments.persistence_contract import ExperimentPersistence
from intergrax.memory.contracts.trusted_experience import (
    ExperienceOutcomeKind,
    ExperienceReference,
    ExperienceScope,
)
from intergrax.runtime.execution.verified_outcome_feed import VERIFIED_SIGNAL_ID_PREFIX
from intergrax.runtime.nexus.planning.nexus_llm_plan_builder import PLAN_EXPERIENCE_METADATA_KEY
from intergrax.runtime.nexus.planning.nexus_planner_protocol import NexusTaskPlannerProtocol
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.nexus.posture_contract import declared_production_mode
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task

ARM_KEY = "experience_arm"
STATUS_KEY = "experience_status"
RETRIEVED_KEY = "experience_retrieved"
EXPERIMENT_KEY = "experience_experiment_id"
ENABLED_ARM = "enabled"
DISABLED_ARM = "disabled"

_LOGGER = logging.getLogger(__name__)
_PLAIN = re.compile(r"[A-Za-z0-9._:=/@-]{1,200}")


# The planner port a host wraps.
type HostTaskPlanner = NexusTaskPlannerProtocol


class ApplicablePatternSource(Protocol):
    """Advisory patterns whose declared conditions hold; ``StrategyPatternPublisher`` satisfies it."""

    def applicable(
        self,
        *,
        task_class: str,
        conditions: frozenset[str],
        max_age: timedelta,
        min_confidence: float,
        limit: int,
        at: datetime,
    ) -> tuple[ExperienceReference, ...]: ...


class ExperienceAwarePlanner:
    """One scope's planner with experience reuse, split into two comparable arms."""

    def __init__(
        self,
        inner: NexusTaskPlannerProtocol,
        *,
        publisher: ApplicablePatternSource,
        scope: ExperienceScope,
        application_id: str,
        experiment_id: str,
        enabled_percent: int,
        max_age: timedelta,
        min_confidence: float,
        max_items: int,
        scan_limit: int,
        revoked_signal_ids: Callable[[], frozenset[str]],
        excluded_refs: frozenset[str],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """
        ``excluded_refs`` are the signal and experience ids of held-out evidence; a pattern resting
        on any of them is not used. ``revoked_signal_ids`` is read on every retrieval.
        """
        if not 0 <= enabled_percent <= 100 or max_items < 1 or scan_limit < 1:
            raise ValueError("enabled_percent must be 0..100, max_items and scan_limit positive")
        if not (application_id.strip() and experiment_id.strip()):
            raise ValueError("application_id and experiment_id must be non-empty")
        self._inner = inner
        self._publisher = publisher
        self._scope = scope
        self._application_id = application_id
        self._experiment_id = experiment_id
        self._enabled_percent = enabled_percent
        self._max_age = max_age
        self._min_confidence = min_confidence
        self._max_items = max_items
        self._scan_limit = scan_limit
        self._revoked_signal_ids = revoked_signal_ids
        self._excluded_refs = excluded_refs
        self._clock = clock

    @property
    def production_mode(self) -> bool:
        return declared_production_mode(self._inner) is True

    def arm(self, task: Task) -> str:
        """Fixed per experiment, tenant and task, so a resumed or re-planned task keeps its arm."""
        key = json.dumps([self._experiment_id, task.tenant_id, str(task.task_id)])
        bucket = int(sha256(key.encode("utf-8")).hexdigest(), 16) % 100
        return ENABLED_ARM if bucket < self._enabled_percent else DISABLED_ARM

    def plan(self, task: Task, registry: AgentRegistryRead) -> NexusPlan:
        # Reserved key: nothing but this retrieval may reach the planner under it.
        task.metadata.pop(PLAN_EXPERIENCE_METADATA_KEY, None)
        arm = self.arm(task)
        status, references = self._retrieve(task, registry)
        if arm == ENABLED_ARM and references:
            task.metadata[PLAN_EXPERIENCE_METADATA_KEY] = references
        try:
            plan = self._inner.plan(task, registry)
        finally:
            task.metadata.pop(PLAN_EXPERIENCE_METADATA_KEY, None)
        retrieved = [
            {
                "ref": item.experience_id,
                "confidence": round(item.confidence, 4),
                "observed_at": item.observed_at.isoformat(),
            }
            for item in references
        ]
        metadata = {
            **plan.plan_metadata,
            EXPERIMENT_KEY: self._experiment_id,
            ARM_KEY: arm,
            STATUS_KEY: status,
            # Recorded in both arms, so the arms can be compared on tasks that had experience.
            RETRIEVED_KEY: json.dumps(retrieved),
        }
        return plan.model_copy(update={"plan_metadata": metadata})

    def link_run(self, experiments: ExperimentPersistence, *, run_id: str) -> None:
        """Attach a run of either arm to the experiment; its cost and quality are read by run id."""
        experiments.link_run(self._experiment_id, run_id, tenant_id=self._scope.tenant_id)

    def _retrieve(self, task: Task, registry: AgentRegistryRead) -> tuple[str, tuple[ExperienceReference, ...]]:
        if (task.tenant_id, task.metadata.get("workspace_id")) != (self._scope.tenant_id, self._scope.workspace_id):
            return "scope_refused", ()
        try:
            found = self._applicable(task, registry)
            barred = self._excluded_refs | self._revoked_signal_ids()
        except Exception:
            _LOGGER.exception("experience retrieval failed for task %s; planning without it", task.task_id)
            return "retrieval_failed", ()
        usable = [item for item in found.values() if self._usable(item, barred)]
        usable.sort(key=lambda item: (-item.confidence, -item.observed_at.timestamp(), item.experience_id))
        references = tuple(usable[: self._max_items])
        return ("retrieved" if references else "none_applicable"), references

    def _applicable(self, task: Task, registry: AgentRegistryRead) -> dict[str, ExperienceReference]:
        """Patterns per routable agent: the only conditions claimed are those true before planning."""
        found: dict[str, ExperienceReference] = {}
        at = self._clock()
        for agent_id in registry.list_routable_agent_ids(production_mode=self.production_mode):
            task_class = str(task.classification or task.context.capability or agent_id)
            conditions = frozenset(
                {
                    f"application={self._application_id}",
                    f"task_class={task_class}",
                    f"agent={agent_id}",
                    "hitl=false",
                }
            )
            for item in self._publisher.applicable(
                task_class=task_class,
                conditions=conditions,
                max_age=self._max_age,
                min_confidence=self._min_confidence,
                limit=self._scan_limit,
                at=at,
            ):
                found[item.experience_id] = item
        return found

    def _usable(self, item: ExperienceReference, barred: frozenset[str]) -> bool:
        """The port checks no caller identity, so the returned scope is checked here again."""
        return (
            item.scope == self._scope
            and item.outcome is ExperienceOutcomeKind.VERIFIED_IMPROVEMENT
            and bool(item.evaluation_refs)
            and all(ref.startswith(VERIFIED_SIGNAL_ID_PREFIX) for ref in item.evaluation_refs)
            and item.experience_id not in barred
            and barred.isdisjoint(item.evaluation_refs)
            and all(_PLAIN.fullmatch(value) for value in (item.experience_id, *item.applicable_conditions))
        )
