# © Artur Czarnecki. All rights reserved.

"""AHS-W6-05: LAB composition of promotion, restart verification, composite payloads and host wiring."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasChangeScope,
    W2CompositeConfigurationDelta,
    W2ConfigurationDelta,
)
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    PortExperienceMemory,
    RefusedExperienceRecall,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_composition import (
    AdasPromotionComposition,
    AdasPromotionCompositionError,
    AdasPromotionStores,
    compose_lab_adas_promotion,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionApprovalError,
    PromotionConflictError,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.static_gate import w2_configuration_digest
from intergrax.runtime.adaptive.contracts import HarnessOutcomeSignal, OutcomeEvalMode
from intergrax.runtime.adaptive.control_plane_governance import DirectAhiTenantScopeResolver
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore, SQLiteProfileVersionStore
from intergrax.runtime.adaptive.signal_store import InMemorySignalStore, SQLiteSignalStore
from intergrax.runtime.adaptive.verification_models import VerificationContext
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from tests.unit.runtime.adaptive.agent_design_search.test_experience import _IDENTITY, _query
from tests.unit.runtime.adaptive.agent_design_search.test_strategies import w2_objective
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import (
    _PRINCIPAL,
    _SCOPE,
    _activate,
    _World,
    _world,
)

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = pytest.mark.unit

_NAMED: dict[str, Any] = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}


def _lab() -> ExperienceEnvironment:
    return ExperienceEnvironment.LAB


def _production() -> ExperienceEnvironment:
    return ExperienceEnvironment.PRODUCTION


def _stores(tmp_path: Path, approvals: Path) -> AdasPromotionStores:
    return AdasPromotionStores(
        archive=SQLiteAgentDesignArchive(tmp_path / "archive.db"),
        profile_versions=SQLiteProfileVersionStore(tmp_path / "profiles.db"),
        active_pointers=SQLiteProfileActivePointerStore(tmp_path / "profiles.db"),
        profile_mutations=SQLiteAdaptiveProfileMutationStore(tmp_path / "profiles.db"),
        signals=SQLiteSignalStore(tmp_path / "signals.db"),
        journal_path=tmp_path / "journal.db",
        registrations_path=tmp_path / "registrations.db",
        stage_approvals_path=approvals,
    )


def _compose(world: _World, stores: AdasPromotionStores, **changes: Any) -> AdasPromotionComposition:
    arguments: dict[str, Any] = {
        "stores": stores,
        "control_plane": ControlPlaneMutationAuthorizationBoundary(evaluator=world.policy),
        "tenant_resolver": DirectAhiTenantScopeResolver(),
        "events": world.events,
        "evidence": world.evidence,
        "rollback_window": timedelta(hours=1),
        "environment": _lab,
    }
    return compose_lab_adas_promotion(**{**arguments, **changes})


def _record(store: SQLiteSignalStore, at: datetime, *, utility: float, count: int = 3) -> None:
    for _ in range(count):
        store.append(
            HarnessOutcomeSignal(
                run_id="run",
                tenant_id="tenant-a",
                workspace_id="ws-a",
                application_id="adas",
                agent_id="agent",
                task_class="merge-lab",
                eval_mode=OutcomeEvalMode.ONLINE,
                utility=utility,
                timestamp=at,
            )
        )


def _approvals_path(world: _World) -> Path:
    return Path(world.approvals.directory.name) / "approvals.db"


async def test_the_composition_is_refused_outside_the_lab(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    stores = _stores(tmp_path, _approvals_path(world))
    with pytest.raises(AdasPromotionCompositionError):
        _compose(world, stores, environment=_production)
    with pytest.raises(AdasPromotionCompositionError):
        _compose(world, stores, rollback_window=timedelta(0))


async def test_in_memory_and_unnamed_stores_are_refused(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    stores = _stores(tmp_path, _approvals_path(world))
    for changes in (
        {"archive": InMemoryAgentDesignArchive()},
        {"profile_versions": InMemoryProfileVersionStore()},
        {"signals": InMemorySignalStore()},
        {"journal_path": Path(":memory:")},
        {"registrations_path": Path("")},
        {"stage_approvals_path": Path(":memory:")},
    ):
        with pytest.raises(AdasPromotionCompositionError):
            replace(stores, **changes)


async def test_composing_activates_and_verifies_nothing(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    composition = _compose(world, _stores(tmp_path, _approvals_path(world)))
    assert world.active() == "baseline-v1"
    assert composition.bridge.journal.unverified_activations(**_SCOPE) == ()


async def test_a_restart_verifies_recorded_activations_under_the_same_authority(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    activation = _activate(world)
    restarted = _compose(world, _stores(tmp_path, _approvals_path(world)))
    journal = restarted.bridge.journal
    assert [item.operation_id for item in journal.unverified_activations(**_SCOPE)] == [activation.operation_id]
    for foreign in ({**_SCOPE, "workspace_id": "ws-b"}, {**_SCOPE, "tenant_id": "tenant-b"}):
        assert journal.unverified_activations(**foreign) == ()
    with pytest.raises(PromotionApprovalError):
        restarted.resume_verifications(
            RequestIdentity(tenant_id="tenant-b", user_id="operator-b"), context=VerificationContext(), **_NAMED
        )

    signals = SQLiteSignalStore(tmp_path / "signals.db")
    _record(signals, activation.recorded_at - timedelta(minutes=5), utility=0.5)

    (waiting,) = restarted.resume_verifications(_PRINCIPAL, context=VerificationContext(), **_NAMED)

    assert waiting.refusal is None and waiting.result is not None and waiting.result.pending
    assert not waiting.result.rolled_back
    assert waiting.activation.approval_id == activation.approval_id
    assert activation.request.stage is PromotionStage.PRODUCTION

    _record(signals, activation.recorded_at + timedelta(seconds=1), utility=0.8)
    again = _compose(world, _stores(tmp_path, _approvals_path(world)))
    (resumed,) = again.resume_verifications(_PRINCIPAL, context=VerificationContext(), **_NAMED)

    assert resumed.result is not None and resumed.result.passed
    assert resumed.activation.operation_id == activation.operation_id
    assert resumed.activation.approval_id == activation.approval_id
    assert again.resume_verifications(_PRINCIPAL, context=VerificationContext(), **_NAMED) == ()


def _delta(field: str, prior: str | int | None, replacement: str | int) -> W2ConfigurationDelta:
    return W2ConfigurationDelta(
        admitted_field=field,
        prior_value=prior,
        replacement_value=replacement,
        change_scope=AdasChangeScope.INVARIANT,
    )


async def _payload(delta: object, approved_digest: str) -> dict[str, object]:
    world = await _world()
    profiles = InMemoryProfileVersionStore()
    objective = w2_objective(profiles)
    bridge = replace(world.bridge, profile_store=profiles)
    request = SimpleNamespace(
        tenant_id="tenant-a",
        task_class="merge-lab",
        artifact_type=objective.baseline.artifact_type,
        baseline_version_id=objective.baseline.baseline_version_id,
        candidate_configuration_digest=approved_digest,
    )
    record = SimpleNamespace(configuration_delta=delta, baseline=objective.baseline)
    return bridge._candidate_payload(request, SimpleNamespace(candidate_record=record))  # type: ignore[arg-type]


_MERGE = _delta("merge_strategy", "last_wins", "concat")
_WIDTH = _delta("max_parallel_nodes", None, 2)
_COMPOSITE = W2CompositeConfigurationDelta(parent_candidate_ids=("c1", "c2"), components=(_MERGE, _WIDTH))


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (_COMPOSITE, {"merge_strategy": "concat", "max_parallel_nodes": 2}),
        (_MERGE, {"merge_strategy": "concat"}),
        (_WIDTH, {"merge_strategy": "last_wins", "max_parallel_nodes": 2}),
    ],
)
async def test_every_admitted_field_of_the_delta_is_applied(delta: object, expected: dict[str, object]) -> None:
    digest = w2_configuration_digest(
        MergeStrategy(str(expected["merge_strategy"])), 2 if "max_parallel_nodes" in expected else None
    )
    assert await _payload(delta, digest) == expected


@pytest.mark.parametrize(
    "delta",
    [
        _delta("model", "a", "b"),
        _delta("merge_strategy", "last_wins", "unknown"),
        _delta("max_parallel_nodes", None, 0),
    ],
)
async def test_anything_else_in_the_delta_is_refused(delta: W2ConfigurationDelta) -> None:
    with pytest.raises(PromotionConflictError):
        await _payload(delta, w2_configuration_digest(MergeStrategy.CONCAT, None))


async def test_a_payload_that_differs_from_the_approved_digest_is_refused() -> None:
    with pytest.raises(PromotionConflictError):
        await _payload(_COMPOSITE, w2_configuration_digest(MergeStrategy.CONCAT, 3))


def test_a_recall_without_a_read_grant_is_stated_as_refused() -> None:
    memory = PortExperienceMemory(port=InMemoryTrustedExperienceService(), archive=InMemoryAgentDesignArchive())
    recall = memory.recall(_IDENTITY, _query(reference_time=datetime.now(UTC)))
    assert isinstance(recall, RefusedExperienceRecall)
    assert recall.experiences == () and recall.truncated
    assert recall.reason_code == "experience_read_not_authorized"


@pytest.mark.parametrize("wired", [True, False])
async def test_the_host_passes_stage_approvals_to_the_composition_context(tmp_path: Path, wired: bool) -> None:
    world = await _world(tmp_path)
    store = world.approvals.store if wired else None
    settings = LabApplicationSettings.from_env()
    wiring = wire_application_environment(
        build_lab_manifest(settings),
        ApplicationEnvironmentProfile.lab_defaults(profile_id="ahs.w6-05"),
        stage_approvals=store,
    )
    assert wiring.composition.stage_approvals is store
