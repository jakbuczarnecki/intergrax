# © Artur Czarnecki. All rights reserved.

"""IIS-W7-06: a rollback restores the resolved profile content, not only the version id."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.controlled_promotion_wiring import ControlledPromotion
from intergrax.applications.contracts.environment_profile import AdaptiveProfile
from intergrax.rag.profiles.rag_profile import RagProfile
from intergrax.runtime.adaptive.adaptation_models import AdaptationProposalPackage
from intergrax.runtime.adaptive.profile_rag_router import apply_rag_profile_version
from intergrax.runtime.adaptive.profile_resolution import resolve_profile_versions_for_request
from tests.unit.applications.test_iis_w7_06_promotion_rollback import (
    _ARTIFACT,
    _BAD,
    _GOOD,
    _SCOPE,
    _grant,
    _Host,
    _measure,
    _package,
    _start,
)

pytestmark = [pytest.mark.unit]

_PRIOR = {"deep_query_min_words": 11, "route_mode": "off"}
_CANDIDATE = {"deep_query_min_words": 3, "route_mode": "auto"}


def _with_payload(proposal_id: str, version_id: str, payload: dict[str, object]) -> AdaptationProposalPackage:
    package = _package(proposal_id, version_id)
    draft = package.candidate.profile_draft.model_copy(update={"artifact_payload": payload})
    return package.model_copy(update={"candidate": package.candidate.model_copy(update={"profile_draft": draft})})


def _resolved(host: _Host) -> tuple[dict[str, object], RagProfile]:
    """What a request resolves: the active payload and the profile it produces."""
    resolved = resolve_profile_versions_for_request(
        tenant_id=_SCOPE.tenant_id,
        task_class=_SCOPE.task_class,
        routing_key="request-1",
        adaptive_profile=AdaptiveProfile(enabled=True),
        profile_store=host.versions,
        pointer_store=host.pointers,
    )
    active = resolved.active[_ARTIFACT.value]
    return dict(active.artifact_payload), apply_rag_profile_version(RagProfile(), active)


def _promoted(host: _Host) -> tuple[ControlledPromotion, str, str]:
    baseline = host.issue(_with_payload("p0", "v0", _PRIOR))
    executor = host.plain_executor()
    executor.shadow(baseline, tenant_id=_SCOPE.tenant_id, task_class=_SCOPE.task_class)
    executor.apply(
        baseline,
        tenant_id=_SCOPE.tenant_id,
        task_class=_SCOPE.task_class,
        version_id="v0",
        expected_active_version_id=None,
    )
    promotion = host.wire()
    trial = _start(promotion, host.issue(_with_payload("p1", "v1", _CANDIDATE)))
    trial.record_shadow(_measure(_GOOD, "shadow-1"))
    trial.start_canary()
    trial.record_canary(_measure(_GOOD, "canary-1"))
    receipt = trial.promote(_grant(host))
    assert receipt.restore_version_id == "v0"
    return promotion, receipt.restore_version_id, receipt.experiment_id


def test_rollback_restores_the_resolved_profile_content(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    prior_profile = apply_rag_profile_version(RagProfile(), None)
    promotion, restore_version_id, experiment_id = _promoted(host)
    promoted_payload, promoted_profile = _resolved(host)
    assert promoted_payload == _CANDIDATE
    assert (promoted_profile.deep_query_min_words, promoted_profile.route_mode) == (3, "auto")

    restored = promotion.rollback_on_regression(
        _measure(_BAD, "prod-1"),
        artifact_type=_ARTIFACT,
        version_id="v1",
        restore_version_id=restore_version_id,
        experiment_id=experiment_id,
    )

    assert restored is not None
    payload, profile = _resolved(_Host(tmp_path))
    assert payload == _PRIOR
    assert (profile.deep_query_min_words, profile.route_mode) == (11, "off")
    assert profile != promoted_profile
    assert profile != prior_profile
