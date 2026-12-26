# © Artur Czarnecki. All rights reserved.

"""What happens to experience after a search (AHS-W4-02, AHS-W4-04).

Publication and the LAB follow-up run after the run is recorded completed and evidence is sealed. Their
failures are stated in the result; they never change the search decision.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Protocol, cast

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.experience_consent import ExperienceConsentDenied, ExperiencePublicationGrant
from intergrax.memory.contracts.trusted_experience import ExperienceScope
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentDesignObjective,
    SearchSelectionOutcome,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperiencePublicationDenied,
    ExperiencePublicationFailed,
)
from intergrax.runtime.adaptive.agent_design_search.experience_feedback import ExperienceFeedbackReport

_LOGGER = logging.getLogger(__name__)


class ExperiencePublicationStatus(StrEnum):
    PUBLISHED = "published"
    DENIED = "denied"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ExperiencePublicationResult:
    candidate_id: str
    status: ExperiencePublicationStatus
    experience_id: str | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ExperienceFollowUpResult:
    setting_recorded: bool
    feedback: ExperienceFeedbackReport | None
    #: Stated failures, for example ``feedback_failed:ExperienceWriteFailed``.
    failures: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AdasSearchExperienceResult:
    """The experience side of one search run; it is not part of the search decision."""

    search_run_id: str
    follow_up: ExperienceFollowUpResult | None
    publications: tuple[ExperiencePublicationResult, ...] = ()


class AdasExperienceFollowUp(Protocol):
    """Composition-owned: record the search setting and apply feedback."""

    def after_search(
        self,
        *,
        objective: AgentDesignObjective | W2AgentDesignObjective,
        search_run_id: str,
        retrieval_enabled: bool,
    ) -> ExperienceFollowUpResult: ...


class _Publisher(Protocol):
    def publish(
        self,
        identity: RequestIdentity,
        *,
        objective: AgentDesignObjective,
        candidate_id: str,
        retention: timedelta,
    ) -> object: ...


class _PublicationSettings(Protocol):
    @property
    def publisher(self) -> _Publisher: ...

    @property
    def identity(self) -> RequestIdentity: ...

    @property
    def retention(self) -> timedelta: ...

    @property
    def grant(self) -> ExperiencePublicationGrant: ...


def publish_experience(
    settings: _PublicationSettings | None,
    objective: AgentDesignObjective | W2AgentDesignObjective,
    candidate_id: str,
    outcome: SearchSelectionOutcome,
) -> ExperiencePublicationResult | None:
    """Offer one sealed outcome to Memory; ``None`` when nothing was to be published."""
    if settings is None or outcome is SearchSelectionOutcome.ABSTAIN:
        return None
    try:
        # Re-checked at every publication: a revoked consent, a foreign workspace or a non-LAB
        # environment refuses here, and nothing reaches Memory.
        settings.grant.assert_active(ExperienceScope(objective.tenant_id, objective.workspace_id))
        reference = settings.publisher.publish(
            settings.identity,
            # The publisher only reads the fields both objective versions carry and digests the whole record.
            objective=cast(AgentDesignObjective, objective),
            candidate_id=candidate_id,
            retention=settings.retention,
        )
    except ExperiencePublicationFailed as exc:
        # A subclass of the denial: Memory did not store it, which is not a refusal.
        _LOGGER.warning("ADAS experience publication failed: %s", type(exc).__name__)
        return ExperiencePublicationResult(candidate_id, ExperiencePublicationStatus.FAILED, reason=type(exc).__name__)
    except (ExperienceConsentDenied, ExperiencePublicationDenied) as exc:
        _LOGGER.info("ADAS experience publication refused: %s", type(exc).__name__)
        return ExperiencePublicationResult(candidate_id, ExperiencePublicationStatus.DENIED, reason=type(exc).__name__)
    except Exception as exc:
        _LOGGER.warning("ADAS experience publication failed: %s", type(exc).__name__)
        return ExperiencePublicationResult(candidate_id, ExperiencePublicationStatus.FAILED, reason=type(exc).__name__)
    experience_id = reference.experience_id if isinstance(reference, AdasExperienceReference) else None
    return ExperiencePublicationResult(candidate_id, ExperiencePublicationStatus.PUBLISHED, experience_id=experience_id)
