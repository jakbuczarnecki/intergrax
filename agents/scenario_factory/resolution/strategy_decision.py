# © Artur Czarnecki. All rights reserved.

"""The human decision on a strategy comparison, and the gate on blueprints (SFP-S8-06).

The decision is a platform decision with a Collaborative Work binding, made by a person who wrote
no version of the comparison or of its criteria. The record repeats it; the binding is what makes
it valid, and it covers the comparison digest, the chosen class and the reason.
"""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Literal

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint import ScenarioApprovalService
from ..canonical import canonical_digest
from ..contracts.base import ArtifactVersionRef, Identifier, PrincipalRef, SfxArtifactRecord
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import STRATEGY_COMPARISON_KIND, STRATEGY_DECISION_KIND
from ..services.errors import SfxError
from .strategy import SolutionClass, SolutionStrategyComparison, StrategyCriteria, Text

CHOICE_KIND = "STRATEGY_DECISION"


class StrategyDecision(SfxArtifactRecord):
    """The class a person chose from one exact comparison version."""

    SCHEMA_ID: ClassVar[str] = "sfx.strategy_decision.v1"

    schema_version: Literal["sfx.strategy_decision.v1"]
    comparison_ref: ArtifactVersionRef
    chosen_class: SolutionClass
    reason: Text
    binding_id: Identifier


def _choice_digest(comparison: ArtifactVersionRef, chosen_class: str, reason: str) -> str:
    return canonical_digest({"comparison": comparison.canonical_digest, "chosen_class": chosen_class, "reason": reason})


def _authors(
    records: SfxArtifactStore, scope: SfxScope, comparison: SolutionStrategyComparison
) -> tuple[PrincipalRef, ...]:
    """Everybody who wrote a version of the comparison or of its criteria up to the decided one."""
    criteria = records.history(scope, comparison.criteria_ref.artifact_id, StrategyCriteria)
    written = [item for item in criteria if item.version <= comparison.criteria_ref.version]
    comparisons = records.history(scope, comparison.artifact_id, SolutionStrategyComparison)
    versions = [item for item in comparisons if item.version <= comparison.version]
    people = {item.created_by.principal_id: item.created_by for item in (*written, *versions)}
    return tuple(people[key] for key in sorted(people))


def _current_comparison(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str
) -> SolutionStrategyComparison | None:
    artifact_id = sfx_artifact_id(scenario_id, STRATEGY_COMPARISON_KIND)
    return records.current(scope, artifact_id, SolutionStrategyComparison)


class StrategyDecisionService:
    def __init__(self, *, records: SfxArtifactStore, approvals: ScenarioApprovalService) -> None:
        self._records = records
        self._approvals = approvals

    def decide(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        comparison_ref: ArtifactVersionRef,
        chosen_class: SolutionClass,
        reason: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        decided_at: datetime,
    ) -> StrategyDecision:
        """``approver`` and ``principal`` come from the door's authenticated request."""
        comparison = _current_comparison(self._records, scope, scenario_id)
        if comparison is None or comparison.artifact_ref() != comparison_ref:
            raise SfxError(
                "sfx.strategy.stale_comparison",
                "decide on the current comparison of this scenario",
                pointer="/comparison_ref",
            )
        if chosen_class not in {option.solution_class for option in comparison.options}:
            raise SfxError(
                "sfx.strategy.not_compared",
                f"{chosen_class} was not compared; compare it first",
                pointer="/chosen_class",
            )
        if not reason.strip():
            raise SfxError("sfx.strategy.no_reason", "state why this class was chosen", pointer="/reason")
        stored = self._records.require_reference(scope, scenario_id, comparison_ref)
        choice = self._approvals.choose(
            choice_kind=CHOICE_KIND,
            artifact=comparison,
            choice_digest=_choice_digest(comparison_ref, chosen_class, reason),
            version_ref=WorkArtifactVersionRef(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=stored.work_item_id,
                work_artifact_id=stored.work_artifact_id,
                work_artifact_version_id=stored.work_artifact_version_id,
            ),
            approver=approver,
            principal=principal,
            contributors=_authors(self._records, scope, comparison),
            reason=reason,
        )
        artifact_id = sfx_artifact_id(scenario_id, STRATEGY_DECISION_KIND)
        current = self._records.current(scope, artifact_id, StrategyDecision)
        if current is not None and current.binding_id == choice.binding_id:
            return current
        record = StrategyDecision.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=comparison.work_item_id,
            scenario_id=scenario_id,
            artifact_id=artifact_id,
            version=self._records.current_version_number(scope, artifact_id) + 1,
            created_at=decided_at.isoformat(),
            created_by=PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN"),
            comparison_ref=comparison_ref,
            chosen_class=chosen_class,
            reason=reason,
            binding_id=choice.binding_id,
        )
        self._records.append_envelope(scope, record)
        return record


def require_strategy_decision(
    records: SfxArtifactStore, approvals: ScenarioApprovalService | None, scope: SfxScope, scenario_id: str
) -> None:
    """Refuse a blueprint of a compared scenario without a valid decision to build.

    A scenario with no comparison passes: the doors that record one are a later task (SFP-S13-01).
    """
    comparison = _current_comparison(records, scope, scenario_id)
    if comparison is None:
        return
    artifact_id = sfx_artifact_id(scenario_id, STRATEGY_DECISION_KIND)
    decision = records.current(scope, artifact_id, StrategyDecision)
    if approvals is None or decision is None or decision.comparison_ref != comparison.artifact_ref():
        raise SfxError(
            "sfx.strategy.undecided",
            "a person who did not write the comparison decides on its current version first",
        )
    decision.verify_digest()
    approvals.require_choice(
        choice_kind=CHOICE_KIND,
        artifact=comparison,
        choice_digest=_choice_digest(decision.comparison_ref, decision.chosen_class, decision.reason),
        binding_id=decision.binding_id,
        approver_principal_id=decision.created_by.principal_id,
        contributors=_authors(records, scope, comparison),
    )
    if decision.chosen_class == "NO_BUILD":
        raise SfxError("sfx.strategy.no_build", "the decision is to build nothing; no blueprint is made")
