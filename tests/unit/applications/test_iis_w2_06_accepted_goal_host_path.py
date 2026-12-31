# © Artur Czarnecki. All rights reserved.

"""IIS-W2-06: an accepted goal reaches the harness host from its durable owner after a restart."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.applications._shared.application_decision_composition import GoalCriterionVerificationRecipe
from intergrax.applications._shared.goal_consumer_adapter import GoalConsumer, GoalConsumerAdapter
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.accepted_goal import GoalChange, revise_accepted_goal
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.decision_verification_stage import VerificationStageRegistration
from intergrax.contracts.goal_consumption import (
    GoalConsumptionStatus,
    GoalSubmissionRefusalReason,
    GoalSubmissionRefusedError,
)
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.long_running.accepted_goal_store import (
    AcceptedGoalStoreError,
    AcceptedGoalStoreRefusal,
    DocumentAcceptedGoalStore,
)
from tests.unit.applications.test_iis_w8_07_consumer_contract import (
    _ADOPTERS,
    _STAGE,
    _TENANT,
    _actor,
    _goal,
    _Oracle,
    _request,
)

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_ADOPTER = _ADOPTERS[0]


def _host(tmp_path: Path, source: DocumentAcceptedGoalStore) -> HarnessHostRuntime:
    manifest = ApplicationManifest.lab(
        app_id="accepted_goal_test",
        name="Accepted Goal Test",
        route_prefix="/v1/accepted_goal_test",
        env_prefix="ACCEPTED_GOAL_TEST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    recipe = GoalCriterionVerificationRecipe(
        verification_ref=_ADOPTER.verification_ref,
        contract=EchoAgent().get_contract(),
        deterministic_stages=(
            VerificationStageRegistration(kind=_STAGE, stage=_Oracle(_ADOPTER.message), required=True),
        ),
    )
    return build_harness_host_runtime(
        manifest,
        ApplicationEnvironmentProfile.lab_defaults(profile_id="accepted_goal_test.lab"),
        tenant_id=_TENANT,
        use_in_memory_trace=True,
        checkpoints_db_path=tmp_path / "checkpoints.db",
        accepted_goal_source=source,
        goal_criterion_recipes=(recipe,),
    )


async def _submit(runtime: HarnessHostRuntime, goal, *, record: DocumentAcceptedGoalStore | None = None):
    adapter = GoalConsumerAdapter(
        consumer=GoalConsumer(_ADOPTER.family),
        execution=runtime.execution,
        recorder=record,
    )
    return await adapter.submit_payload(_request(_ADOPTER, goal).to_wire(), actor=_actor())


async def test_a_goal_accepted_before_a_restart_is_loaded_and_submitted(tmp_path: Path) -> None:
    documents = InMemoryDocumentStore()
    accepted = _goal(_ADOPTER)
    DocumentAcceptedGoalStore(documents).accept(accepted, actor=_actor(), human_submission_ref="submission:1")

    reopened = DocumentAcceptedGoalStore(documents, serving_tenant_id=_TENANT)
    loaded = reopened.load_current_accepted_goal(tenant_id=_TENANT, goal_id=accepted.goal_id)
    assert loaded == accepted
    runtime = _host(tmp_path, reopened)
    try:
        result = await _submit(runtime, loaded)
    finally:
        runtime.close()

    assert result.status is not GoalConsumptionStatus.REFUSED
    assert result.goal_ref == accepted.revision_ref


async def test_the_human_submission_records_the_acceptance(tmp_path: Path) -> None:
    store = DocumentAcceptedGoalStore(InMemoryDocumentStore())
    goal = _goal(_ADOPTER)
    runtime = _host(tmp_path, store)
    try:
        result = await _submit(runtime, goal, record=store)
    finally:
        runtime.close()

    assert result.status is not GoalConsumptionStatus.REFUSED
    assert store.load_current_accepted_goal(tenant_id=_TENANT, goal_id=goal.goal_id) == goal


async def test_a_goal_nobody_accepted_is_refused(tmp_path: Path) -> None:
    runtime = _host(tmp_path, DocumentAcceptedGoalStore(InMemoryDocumentStore()))
    try:
        result = await _submit(runtime, _goal(_ADOPTER))
    finally:
        runtime.close()

    assert result.status is GoalConsumptionStatus.REFUSED
    assert result.refusal_reason == "accepted_goal_unavailable"


async def test_a_stale_revision_is_refused(tmp_path: Path) -> None:
    store = DocumentAcceptedGoalStore(InMemoryDocumentStore())
    first = _goal(_ADOPTER)
    second = revise_accepted_goal(
        first,
        GoalChange(
            goal_id=first.goal_id,
            tenant_id=_TENANT,
            expected_revision=1,
            accepted_by_kind=ActorKind.USER,
            accepted_by_actor_id="user-1",
            accepted_at=first.accepted_at,
            objective="revised",
        ),
    )
    for goal in (first, second):
        store.accept(goal, actor=_actor(), human_submission_ref="submission:1")
    runtime = _host(tmp_path, store)
    try:
        result = await _submit(runtime, first, record=store)
    finally:
        runtime.close()

    assert result.status is GoalConsumptionStatus.REFUSED
    assert store.load_current_accepted_goal(tenant_id=_TENANT, goal_id=first.goal_id) == second


async def test_another_tenant_is_refused_and_records_nothing(tmp_path: Path) -> None:
    store = DocumentAcceptedGoalStore(InMemoryDocumentStore(), serving_tenant_id=_TENANT)
    foreign = replace(_goal(_ADOPTER), tenant_id="tenant-other")
    runtime = _host(tmp_path, store)
    try:
        with pytest.raises(GoalSubmissionRefusedError) as crossed:
            await _submit(runtime, foreign, record=store)
        adapter = GoalConsumerAdapter(GoalConsumer(_ADOPTER.family), runtime.execution, recorder=store)
        with pytest.raises(AcceptedGoalStoreError) as unserved:
            await adapter.submit_payload(
                _request(_ADOPTER, foreign).to_wire(),
                actor=_actor(tenant_id="tenant-other"),
            )
    finally:
        runtime.close()

    assert crossed.value.reason is GoalSubmissionRefusalReason.TENANT_MISMATCH
    assert unserved.value.reason is AcceptedGoalStoreRefusal.FOREIGN_TENANT


async def test_a_tampered_record_stops_the_submission(tmp_path: Path) -> None:
    documents = InMemoryDocumentStore()
    store = DocumentAcceptedGoalStore(documents)
    goal = _goal(_ADOPTER)
    store.accept(goal, actor=_actor(), human_submission_ref="submission:1")
    ((partition, row),) = list(documents._rows)
    record = documents.get(partition, row)
    entry = record.data["revisions"][0]
    altered = {**entry, "goal": {**entry["goal"], "objective": "altered"}}
    documents.put(record.model_copy(update={"data": {**record.data, "revisions": [altered]}}))
    runtime = _host(tmp_path, store)
    try:
        with pytest.raises(AcceptedGoalStoreError) as refused:
            await _submit(runtime, goal)
    finally:
        runtime.close()

    assert refused.value.reason is AcceptedGoalStoreRefusal.CORRUPT_RECORD
