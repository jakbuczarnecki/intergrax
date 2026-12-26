# © Artur Czarnecki. All rights reserved.

"""Typed ports for the Evaluation and Execution evidence owners (AHE-W6-02, 03).

Evaluation gives verdicts, Execution reports observed external effects. This adapter only joins
them into the attestations the promotion boundary checks; it never issues or upgrades a verdict.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionEvidenceAttestation,
    PromotionEvidenceKind,
)


class _Bound(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)


class EvaluationVerdict(_Bound):
    kind: PromotionEvidenceKind
    evidence_bundle_digest: str
    stage_operation_id: str | None = None
    passed: bool
    evidence_ref: str = Field(min_length=1)
    issued_by: str = Field(min_length=1)


class ExecutionEffectObservation(_Bound):
    evidence_bundle_digest: str = Field(min_length=1)
    stage_operation_id: str = Field(min_length=1)
    external_effects_observed: int | None = Field(default=None, ge=0)
    execution_ref: str = Field(min_length=1)


class EvaluationVerdictPort(Protocol):
    def verdicts_for(self, request: AgentCandidatePromotionRequest) -> Sequence[EvaluationVerdict]: ...


class ExecutionEffectPort(Protocol):
    def effects_for(
        self, request: AgentCandidatePromotionRequest, *, stage_operation_id: str
    ) -> ExecutionEffectObservation | None: ...


@dataclass(frozen=True)
class OwnerPromotionEvidence:
    """``PromotionEvidencePort`` built from the two owner ports."""

    evaluation: EvaluationVerdictPort
    execution: ExecutionEffectPort

    def attestations_for(self, request: AgentCandidatePromotionRequest) -> Sequence[PromotionEvidenceAttestation]:
        return tuple(
            PromotionEvidenceAttestation(
                **verdict.model_dump(),
                external_effects_observed=self._effects(request, verdict),
            )
            for verdict in self.evaluation.verdicts_for(request)
        )

    def _effects(self, request: AgentCandidatePromotionRequest, verdict: EvaluationVerdict) -> int | None:
        """Unknown stays ``None``: no observation, or one bound to something else."""
        stage_operation_id = verdict.stage_operation_id
        if stage_operation_id is None:
            return None
        observed = self.execution.effects_for(request, stage_operation_id=stage_operation_id)
        if observed is None:
            return None
        bound = (
            observed.tenant_id,
            observed.workspace_id,
            observed.candidate_id,
            observed.evidence_bundle_digest,
            observed.stage_operation_id,
        )
        expected = (
            request.tenant_id,
            request.workspace_id,
            request.candidate_id,
            request.evidence_bundle_digest,
            stage_operation_id,
        )
        return observed.external_effects_observed if bound == expected else None
