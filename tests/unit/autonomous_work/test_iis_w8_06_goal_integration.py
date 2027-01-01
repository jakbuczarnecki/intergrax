# © Artur Czarnecki. All rights reserved.

"""IIS-W8-06 — persistent goals across admitted executions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta

import pytest
from intergrax.applications._shared.autonomous_work_goal_wiring import (
    compose_autonomous_work_goals,
)
from intergrax.autonomous_work.goal_evaluation_ports import MappingGoalEvaluationCadenceResolver
from intergrax.autonomous_work.in_memory_recovery_episode_repository import (
    InMemoryWorkerRecoveryEpisodeRepository,
)
from intergrax.autonomous_work.in_memory_repository import (
    InMemoryGoalEvaluationCadenceStateRepository,
    InMemoryResponsibilityRepository,
    InMemoryWorkContinuityStateRepository,
    InMemoryWorkerDefinitionRepository,
    InMemoryWorkerGoalRepository,
    InMemoryWorkerInstanceRepository,
    InMemoryWorkerWakeUpReceiptRepository,
)
from intergrax.autonomous_work.in_memory_worker_accounting_repository import (
    InMemoryWorkerAccountingRepository,
)
from intergrax.autonomous_work.persistence import AutonomousWorkRepositories
from intergrax.autonomous_work.recovery_orchestration_ports import (
    CanonicalExecutionTerminalDisposition,
    CanonicalExecutionTerminalOutcome,
)
from intergrax.autonomous_work.worker_budget_profile_resolver import (
    StaticWorkerBudgetProfileResolver,
)
from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.contracts.autonomous_work import (
    WorkerExecutionDispatchDisposition,
    WorkerExecutionDispatchRejectionReason,
    WorkerExecutionDispatchRequest,
    WorkerExecutionSource,
    WorkerExecutionSourceKind,
    WorkerLifecycleState,
    initial_revision,
    mint_responsibility_id,
    mint_wake_up_id,
    mint_worker_goal_id,
)
from intergrax.contracts.autonomous_work.goal_evaluation import (
    GoalEvaluationDecision,
    GoalEvaluationDisposition,
)
from intergrax.contracts.autonomous_work.obstacle_recovery import (
    RecoveryDecisionReasonCode,
    RecoveryStrategy,
    WorkerObstacleKind,
    WorkerObstacleSourceKind,
    WorkerRecoveryDecision,
)
from intergrax.contracts.autonomous_work.recovery_orchestration import (
    RecoveryEpisodeStatus,
    WorkerOriginalWorkSource,
    WorkerRecoveryOrchestrationDisposition,
    WorkerRecoveryOrchestrationRequest,
    WorkerRecoveryResumeTarget,
    WorkerRecoveryResumeTargetKind,
)
from intergrax.contracts.autonomous_work.references import WakeUpSourceRef
from intergrax.contracts.autonomous_work.wake_up import (
    WorkerWakeUpDisposition,
    WorkerWakeUpSignal,
    WorkerWakeUpSourceKind,
)
from intergrax.contracts.autonomous_work.worker_budget_accounting import WorkerBudgetPolicy
from intergrax.contracts.execution_request import ExecutionCapability, ExecutionRequest
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.runtime.governance.default_root_execution_launcher import (
    DefaultRootExecutionLauncher,
)
from tests.unit.autonomous_work import repository_contracts as contract_suite
from tests.unit.autonomous_work.test_worker_execution_dispatch import (
    _READ,
    _TENANT,
    _UTC,
    _WORKSPACE,
    ProbePayload,
    RecordingExecutionIntake,
    _explicit_allow_root_admission,
    _seed_binding_and_authority,
)

pytestmark = pytest.mark.unit


@dataclass
class _Store:
    def close(self) -> None:
        return None


class _Projections:
    def resolve(self, *, projection_ref, goal):
        return projection_ref


class _AlwaysActionRequired:
    def evaluate(self, *, goal, projection, evaluated_at, continuity_state, wake_up_id):
        return GoalEvaluationDecision(
            goal_id=goal.goal_id,
            goal_revision=goal.revision,
            evaluated_at=evaluated_at,
            disposition=GoalEvaluationDisposition.ACTION_REQUIRED,
            reason="criteria not met",
            wake_up_id=wake_up_id,
        )


class _Host:
    """One worker with one persistent goal, composed over one repository bundle."""

    def __init__(self, *, lifecycle_state=WorkerLifecycleState.ACTIVE) -> None:
        self.now = _UTC
        worker_id, bindings, memberships, grants, delegations = _seed_binding_and_authority()
        self.worker_id = worker_id
        self.repositories = AutonomousWorkRepositories(
            worker_definition=InMemoryWorkerDefinitionRepository(),
            worker_instance=InMemoryWorkerInstanceRepository(),
            responsibility=InMemoryResponsibilityRepository(),
            worker_goal=InMemoryWorkerGoalRepository(),
            work_continuity_state=InMemoryWorkContinuityStateRepository(),
            goal_evaluation_cadence_state=InMemoryGoalEvaluationCadenceStateRepository(),
            worker_principal_binding=bindings,
            worker_wake_up_receipt=InMemoryWorkerWakeUpReceiptRepository(),
            worker_accounting=InMemoryWorkerAccountingRepository(),
            worker_recovery_episode=InMemoryWorkerRecoveryEpisodeRepository(),
            store=_Store(),
        )
        worker = contract_suite.worker_instance(
            worker_instance_id=worker_id,
            lifecycle_state=lifecycle_state,
            revision=initial_revision(),
        )
        self.repositories.worker_instance.create(worker)
        self.repositories.worker_definition.create(
            contract_suite.worker_definition(
                worker_definition_id=worker.worker_definition_id,
                revision=worker.definition_revision,
            )
        )
        self.responsibility_id = mint_responsibility_id()
        self.repositories.responsibility.create(
            contract_suite.responsibility(
                responsibility_id=self.responsibility_id,
                worker_instance_id=worker_id,
            )
        )
        self.goal_id = mint_worker_goal_id()
        self.repositories.worker_goal.create(
            contract_suite.worker_goal(
                goal_id=self.goal_id,
                responsibility_id=self.responsibility_id,
            )
        )
        self.intake = RecordingExecutionIntake()
        self.inputs = dict(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            repositories=self.repositories,
            authority_resolver=CollaborativeWorkAuthorityResolver(
                membership_repository=memberships,
                delegation_repository=delegations,
                principal_authority_repository=grants,
                clock=lambda: _UTC,
            ),
            budget_profile_resolver=StaticWorkerBudgetProfileResolver(WorkerBudgetPolicy()),
            root_execution_launcher=DefaultRootExecutionLauncher(
                root_authority_admission=_explicit_allow_root_admission(),
                execution_intake=self.intake,
            ),
            cadence_resolver=MappingGoalEvaluationCadenceResolver({}, default_interval_seconds=60),
            progress_projection_resolver=_Projections(),
            goal_evaluator=_AlwaysActionRequired(),
            production_mode=False,
            clock=lambda: self.now,
        )

    def compose(self):
        return compose_autonomous_work_goals(**self.inputs)

    def signal(self) -> WorkerWakeUpSignal:
        wake_up_id = mint_wake_up_id()
        return WorkerWakeUpSignal(
            wake_up_id=wake_up_id,
            worker_instance_id=self.worker_id,
            source_kind=WorkerWakeUpSourceKind.SCHEDULE,
            source_ref=WakeUpSourceRef("schedule/goal"),
            occurred_at=self.now,
            delivery_identity=wake_up_id,
        )

    def goal_request(self, decision: GoalEvaluationDecision) -> WorkerExecutionDispatchRequest:
        return WorkerExecutionDispatchRequest(
            worker_instance_id=self.worker_id,
            worker_revision=self.repositories.worker_instance.get(worker_instance_id=self.worker_id).revision,
            requested_scopes=(_READ,),
            runtime_request=ExecutionRequest(
                input=ProbePayload(value="goal"),
                capabilities=frozenset({ExecutionCapability.AGENT}),
            ),
            source=WorkerExecutionSource(
                source_kind=WorkerExecutionSourceKind.GOAL_DECISION,
                source_ref="caller/ref",
            ),
            requested_at=self.now,
            goal_id=decision.goal_id,
            goal_revision=decision.goal_revision,
            responsibility_id=self.responsibility_id,
            wake_up_id=decision.wake_up_id,
        )


class _Ending:
    """An outcome reader whose answer the test sets."""

    def __init__(self, disposition: CanonicalExecutionTerminalDisposition) -> None:
        self.disposition = disposition

    def get_terminal_outcome(self, execution_id):
        return CanonicalExecutionTerminalOutcome(disposition=self.disposition, execution_id=execution_id)


def _woken(host: _Host, goals):
    result, batch = goals.wake_up(host.signal(), max_goals=5)
    assert batch is not None
    return result, batch.decisions[0]


@pytest.mark.asyncio
async def test_goal_keeps_identity_across_executions_and_recomposition() -> None:
    host = _Host()
    first_goals = host.compose()
    wake_up, decision = _woken(host, first_goals)
    first = await first_goals.dispatch_goal_work(
        wake_up=wake_up, decision=decision, request=host.goal_request(decision)
    )

    # Interruption: a new composition over the same repositories resumes the same goal.
    host.now += timedelta(minutes=5)
    resumed_goals = host.compose()
    wake_up, resumed = _woken(host, resumed_goals)
    second = await resumed_goals.dispatch_goal_work(
        wake_up=wake_up, decision=resumed, request=host.goal_request(resumed)
    )

    assert first.disposition is WorkerExecutionDispatchDisposition.DISPATCHED
    assert second.disposition is WorkerExecutionDispatchDisposition.DISPATCHED
    assert first.correlation.goal_id == second.correlation.goal_id == host.goal_id
    assert first.correlation.execution_id != second.correlation.execution_id
    assert [call.tenant_id for call in host.intake.calls] == [_TENANT, _TENANT]


@pytest.mark.asyncio
async def test_duplicate_wake_up_and_duplicate_dispatch_are_rejected() -> None:
    host = _Host()
    goals = host.compose()
    signal = host.signal()
    wake_up, batch = goals.wake_up(signal, max_goals=5)
    decision = batch.decisions[0]
    request = host.goal_request(decision)
    await goals.dispatch_goal_work(wake_up=wake_up, decision=decision, request=request)

    repeated, repeated_batch = goals.wake_up(signal, max_goals=5)
    replay = await host.compose().dispatch_goal_work(
        wake_up=wake_up,
        decision=decision,
        request=replace(
            request,
            source=WorkerExecutionSource(
                source_kind=WorkerExecutionSourceKind.GOAL_DECISION,
                source_ref="another/ref",
            ),
        ),
    )

    assert repeated.disposition is WorkerWakeUpDisposition.DUPLICATE
    assert repeated_batch is None
    assert replay.rejection_reason is WorkerExecutionDispatchRejectionReason.BUDGET_CONFLICT
    assert len(host.intake.calls) == 1


@pytest.mark.asyncio
async def test_background_work_without_approval_is_rejected() -> None:
    host = _Host()
    goals = host.compose()
    signal = host.signal()
    wake_up, batch = goals.wake_up(signal, max_goals=5)
    decision = batch.decisions[0]
    duplicate, _ = goals.wake_up(signal, max_goals=5)
    request = host.goal_request(decision)

    without_wake_up = await goals.dispatch_goal_work(wake_up=duplicate, decision=decision, request=request)
    without_need = await goals.dispatch_goal_work(
        wake_up=wake_up,
        decision=replace(decision, disposition=GoalEvaluationDisposition.NO_ACTION),
        request=request,
    )
    beyond_authority = await goals.dispatch_goal_work(
        wake_up=wake_up,
        decision=decision,
        request=replace(request, requested_scopes=("workspace.admin",)),
    )

    assert without_wake_up.disposition is WorkerExecutionDispatchDisposition.REJECTED
    assert without_need.disposition is WorkerExecutionDispatchDisposition.REJECTED
    assert beyond_authority.rejection_reason is (WorkerExecutionDispatchRejectionReason.COLLABORATIVE_AUTHORITY_DENIED)
    assert host.intake.calls == []


def test_second_goal_store_and_non_durable_production_are_refused() -> None:
    host = _Host()

    class _OtherGoalStore(InMemoryWorkerGoalRepository):
        @property
        def capabilities(self):
            return replace(super().capabilities, backend_id="private.goal_store.sqlite")

    with pytest.raises(IntegrationConfigurationError):
        compose_autonomous_work_goals(
            **{
                **host.inputs,
                "repositories": replace(host.repositories, worker_goal=_OtherGoalStore()),
            }
        )
    with pytest.raises(IntegrationConfigurationError):
        compose_autonomous_work_goals(**{**host.inputs, "production_mode": True})
    with pytest.raises(IntegrationConfigurationError):
        compose_autonomous_work_goals(**{**host.inputs, "budget_profile_resolver": None})


@pytest.mark.asyncio
async def test_changed_tenant_between_executions_is_refused() -> None:
    host = _Host()
    goals = host.compose()
    wake_up, decision = _woken(host, goals)
    other = compose_autonomous_work_goals(**{**host.inputs, "tenant_id": "tenant-b"})

    with pytest.raises(ValueError, match="another tenant"):
        other.wake_up(host.signal(), max_goals=5)
    result = await other.dispatch_goal_work(wake_up=wake_up, decision=decision, request=host.goal_request(decision))

    assert result.rejection_reason is WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH
    assert host.intake.calls == []


@pytest.mark.asyncio
async def test_changed_goal_scope_between_executions_is_refused() -> None:
    host = _Host()
    goals = host.compose()
    wake_up, decision = _woken(host, goals)
    foreign = await goals.dispatch_goal_work(
        wake_up=wake_up,
        decision=decision,
        request=replace(host.goal_request(decision), responsibility_id=mint_responsibility_id()),
    )
    goal = host.repositories.worker_goal.get(goal_id=host.goal_id)
    host.repositories.worker_goal.replace(
        replace(goal, objective="Changed scope."),
        expected_revision=goal.revision,
    )

    stale = await goals.dispatch_goal_work(wake_up=wake_up, decision=decision, request=host.goal_request(decision))

    assert stale.rejection_reason is WorkerExecutionDispatchRejectionReason.STALE_SOURCE
    assert foreign.rejection_reason is WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH
    assert host.intake.calls == []


def _recovery_request(
    host: _Host,
) -> tuple[WorkerRecoveryOrchestrationRequest, WorkerExecutionDispatchRequest]:
    wake_up_id = mint_wake_up_id()
    obstacle_id = f"{host.worker_id}:execution_failure:failed-1"
    request = WorkerRecoveryOrchestrationRequest(
        decision=WorkerRecoveryDecision(
            decision_id=f"{obstacle_id}:aw-6a.v1",
            obstacle_id=obstacle_id,
            obstacle_kind=WorkerObstacleKind.TRANSIENT_FAILURE,
            strategy=RecoveryStrategy.RETRY,
            decision_reason_code=RecoveryDecisionReasonCode.TRANSIENT_RETRY_BOUNDED,
            evidence_refs=(),
            decided_at=_UTC,
            source_ref="failed-1",
            max_attempts=2,
            resume_target_ref=str(host.goal_id),
        ),
        original_source=WorkerOriginalWorkSource(
            worker_instance_id=host.worker_id,
            source_kind=WorkerObstacleSourceKind.EXECUTION_FAILURE,
            source_ref="failed-1",
        ),
        resume_target=WorkerRecoveryResumeTarget(
            kind=WorkerRecoveryResumeTargetKind.GOAL_DECISION,
            source_ref=str(host.goal_id),
            goal_id=host.goal_id,
            goal_revision=initial_revision(),
            responsibility_id=host.responsibility_id,
            wake_up_id=wake_up_id,
            requested_scopes=(_READ,),
        ),
        pre_recovery_lifecycle_state=WorkerLifecycleState.WORKING,
    )
    dispatch_request = replace(
        host.goal_request(
            GoalEvaluationDecision(
                goal_id=host.goal_id,
                goal_revision=initial_revision(),
                evaluated_at=_UTC,
                disposition=GoalEvaluationDisposition.ACTION_REQUIRED,
                reason="criteria not met",
                wake_up_id=wake_up_id,
            )
        ),
        source=WorkerExecutionSource(
            source_kind=WorkerExecutionSourceKind.RECOVERY,
            source_ref="caller/ref",
        ),
    )
    return request, dispatch_request


@pytest.mark.asyncio
async def test_recovery_resumes_the_same_goal_and_keeps_unbound_ports_explicit() -> None:
    host = _Host(lifecycle_state=WorkerLifecycleState.WORKING)
    host.inputs["execution_outcome_reader"] = _Ending(CanonicalExecutionTerminalDisposition.SUCCEEDED)
    goals = host.compose()
    request, dispatch_request = _recovery_request(host)

    result = await goals.recover(request, dispatch_request=dispatch_request)
    again = await goals.recover(request, dispatch_request=dispatch_request)

    assert result.disposition is WorkerRecoveryOrchestrationDisposition.RESUMED
    assert result.resume_intent.resume_target.goal_id == host.goal_id
    assert again.episode.attempt_count == 1
    assert len(host.intake.calls) == 1
    assert "replan" in goals.unbound_recovery_ports
    assert "escalation" in goals.unbound_recovery_ports


@pytest.mark.asyncio
@pytest.mark.parametrize("disposition", [None, CanonicalExecutionTerminalDisposition.UNAVAILABLE])
async def test_recovery_without_a_recorded_ending_is_not_a_success(disposition) -> None:
    host = _Host(lifecycle_state=WorkerLifecycleState.WORKING)
    if disposition is not None:
        host.inputs["execution_outcome_reader"] = _Ending(disposition)
    goals = host.compose()
    request, dispatch_request = _recovery_request(host)

    result = await goals.recover(request, dispatch_request=dispatch_request)
    again = await goals.recover(request, dispatch_request=dispatch_request)

    for seen in (result, again):
        assert seen.disposition is WorkerRecoveryOrchestrationDisposition.UNAVAILABLE
        assert seen.resume_intent is None
        assert seen.episode.status is RecoveryEpisodeStatus.IN_PROGRESS
        assert seen.episode.last_execution_id is not None
    assert len(host.intake.calls) == 1


@pytest.mark.asyncio
async def test_recovery_resumes_once_the_ending_is_recorded() -> None:
    host = _Host(lifecycle_state=WorkerLifecycleState.WORKING)
    ending = _Ending(CanonicalExecutionTerminalDisposition.UNAVAILABLE)
    host.inputs["execution_outcome_reader"] = ending
    goals = host.compose()
    request, dispatch_request = _recovery_request(host)
    await goals.recover(request, dispatch_request=dispatch_request)

    ending.disposition = CanonicalExecutionTerminalDisposition.SUCCEEDED
    result = await goals.recover(request, dispatch_request=dispatch_request)

    assert result.disposition is WorkerRecoveryOrchestrationDisposition.RESUMED
    assert result.episode.status is RecoveryEpisodeStatus.SUCCEEDED
    assert len(host.intake.calls) == 1
