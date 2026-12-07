# © Artur Czarnecki. All rights reserved.

"""AHE-W6: data written before deployment states and workspace pointers existed stays usable."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.archive import AgentCandidateDeploymentState
from intergrax.runtime.adaptive.agent_design_search.contracts import AgentCandidateStatus
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionOperation,
    PromotionOperationState,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_registration import (
    AgentActiveRegistration,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionStatus
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import (
    _SCOPE,
    _activate,
    _World,
    _world,
)

pytestmark = pytest.mark.unit

_POINTER = {"task_class": "merge-lab", "artifact_type": ProfileArtifactType.ORCHESTRATION}
_STAGES = (PromotionStage.SHADOW, PromotionStage.CANARY, PromotionStage.PRODUCTION)


def _run_as_before(world: _World, patch: pytest.MonkeyPatch, stages: int) -> list[PromotionOperation]:
    """Run stages leaving what the first release left: tenant pointer, no states, no registration."""
    mutations = world.bridge.mutation_store

    def tenant_apply(*, workspace_id: str, **arguments: object) -> object:
        return mutations.commit_apply(**arguments)

    with patch.context() as legacy:
        legacy.setattr(mutations, "commit_workspace_apply", tenant_apply)
        legacy.setattr(world.bridge.archive, "append_deployment_state", lambda state: state)
        legacy.setattr(world.bridge.registrations, "record", lambda entry: None)
        return [world.promote(stage) for stage in _STAGES[:stages]]


def _states(world: _World) -> list[AgentCandidateStatus]:
    history = world.bridge.archive.get_deployment_history(world.candidate_id, **_SCOPE)
    return [entry.status for entry in history]


def _history(world: _World, objective_id: str) -> list[AgentActiveRegistration]:
    scope = ("tenant-a", "ws-a", world.bridge.application_id, objective_id)
    return world.bridge.registrations.history(scope)


def _version_status(world: _World, version_id: str) -> ProfileVersionStatus:
    record = world.versions.get(version_id)
    assert record is not None
    return record.status


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("done_before", [1, 2])
async def test_candidate_staged_before_states_can_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, durable: bool, done_before: int
) -> None:
    world = await _world(tmp_path if durable else None)
    _run_as_before(world, monkeypatch, done_before)
    assert _states(world) == []

    for stage in _STAGES[done_before:]:
        assert world.promote(stage).state is PromotionOperationState.COMMITTED

    assert _states(world) == [
        AgentCandidateStatus.SHADOW,
        AgentCandidateStatus.CANARY,
        AgentCandidateStatus.PROMOTED,
    ]


@pytest.mark.parametrize("durable", [False, True])
async def test_tenant_wide_activation_can_be_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, durable: bool
) -> None:
    world = await _world(tmp_path if durable else None)
    activation = _run_as_before(world, monkeypatch, 3)[-1]
    target = activation.request.target_version_id
    assert _version_status(world, "baseline-v1") is ProfileVersionStatus.RETIRED

    rolled = world.rollback(activation)

    assert rolled.state is PromotionOperationState.COMMITTED
    assert world.rollback(activation) == rolled
    assert world.active() == "baseline-v1"
    pointer = world.pointers.get_pointer(tenant_id="tenant-a", **_POINTER)
    assert pointer is not None and pointer.active_version_id == "baseline-v1"
    assert _version_status(world, "baseline-v1") is ProfileVersionStatus.ACTIVE
    assert _version_status(world, target) is ProfileVersionStatus.DRAFT
    assert _states(world) == [
        AgentCandidateStatus.SHADOW,
        AgentCandidateStatus.CANARY,
        AgentCandidateStatus.PROMOTED,
        AgentCandidateStatus.RETIRED,
    ]
    entries = _history(world, activation.request.objective_id)
    assert [(e.candidate_id, e.version_id) for e in entries] == [
        (world.candidate_id, target),
        (None, "baseline-v1"),
    ]


@pytest.mark.parametrize("durable", [False, True])
async def test_workspace_rollback_revives_a_retired_baseline(tmp_path: Path, durable: bool) -> None:
    world = await _world(tmp_path if durable else None)
    activation = _activate(world)
    baseline = world.versions.get("baseline-v1")
    assert baseline is not None
    world.versions.save_status(baseline.model_copy(update={"status": ProfileVersionStatus.RETIRED}))

    world.rollback(activation)

    assert _version_status(world, "baseline-v1") is ProfileVersionStatus.ACTIVE


def _fail(*_: object) -> None:
    raise OSError("crash before the rollback was recorded")


@pytest.mark.parametrize("durable", [False, True])
async def test_superseded_pending_rollback_is_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, durable: bool
) -> None:
    world = await _world(tmp_path if durable else None)
    activation = _activate(world)
    objective_id = activation.request.objective_id
    record: Callable[[AgentActiveRegistration], None] = world.bridge.registrations.record
    with monkeypatch.context() as crash:
        crash.setattr(world.bridge.registrations, "record", _fail)
        with pytest.raises(OSError):
            world.rollback(activation)
    assert world.active() == "baseline-v1"

    # A later activation of another candidate in the same workspace.
    world.pointers.swap_active(
        **_SCOPE, **_POINTER, new_active_version_id="later-v1", expected_active_version_id="baseline-v1"
    )
    later = _history(world, objective_id)[-1].model_copy(
        update={"candidate_id": "later", "version_id": "later-v1", "operation_id": "later-op"}
    )
    record(later)

    assert world.rollback(activation).state is PromotionOperationState.COMMITTED
    assert _history(world, objective_id)[-1] == later
    assert _states(world)[-1] is AgentCandidateStatus.RETIRED

    # Rolling the later one back must not name the candidate that was rolled back before it.
    record(
        later.model_copy(
            update={
                "candidate_id": None,
                "version_id": "baseline-v1",
                "operation_id": "later-op_rollback",
                "rollback_of": "later-op",
            }
        )
    )
    assert _history(world, objective_id)[-1].candidate_id is None


@pytest.mark.parametrize("durable", [False, True])
async def test_new_shadow_restarts_the_deployment_cycle(tmp_path: Path, durable: bool) -> None:
    world = await _world(tmp_path if durable else None)
    activation = _activate(world)
    rolled = world.rollback(activation)

    world.bridge.archive.append_deployment_state(
        AgentCandidateDeploymentState(
            candidate_id=world.candidate_id,
            status=AgentCandidateStatus.SHADOW,
            operation_id="second-cycle",
            recorded_at=rolled.recorded_at,
            **_SCOPE,
        )
    )

    assert _states(world)[-1] is AgentCandidateStatus.SHADOW
