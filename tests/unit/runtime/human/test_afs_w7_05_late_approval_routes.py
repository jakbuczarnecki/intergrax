# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AFS-W7-05 (INV-27): a refused answer announces no resume and no outcome, and leaves the task answerable."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.harness_task_routes import mount_canonical_harness_task_routes
from intergrax.contracts.agent_decision import AgentDecisionType
from intergrax.contracts.execution_event_position import AsOfBoundary
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.human_approver import local_development_approver_evidence
from intergrax.contracts.runtime_policy import EnforcementLevel, PolicyAction, PolicyDecision
from intergrax.debug.app import _certified_admission, create_debug_app
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.events.asof_projection import (
    RunExecutionLifecycleStatus,
    reconstruct_run_execution_as_of,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.store import open_runtime_event_store
from intergrax.runtime.execution.harness_task_execution_port import (
    build_harness_root_task_execution_port,
)
from intergrax.runtime.execution.nexus_host_execution import build_host_task_execution
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.governance.execution_admission_composition import (
    build_reference_allowing_root_execution_authority_admission,
)
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.pause import HumanApprovalResolutionError
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.resume_planner import (
    build_checkpoint_resume_task,
    execution_identity_from_checkpoint,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from intergrax.utils.time_provider import SystemTimeProvider
from testing_support.admitted_root_governance_identity import (
    lab_admitted_root_governance_identity_for_task,
)
from tests.unit.runtime.human.test_afs_w7_05_late_approval import _CAPABILITY, _GatedAgent

pytestmark = pytest.mark.unit

_KEY = "test-key"
_HEADERS = {"X-Api-Key": _KEY}
_ANNOUNCEMENTS = {
    RuntimeEventType.RESUMED,
    RuntimeEventType.TASK_COMPLETED,
    RuntimeEventType.TASK_FAILED,
}
_ROUTES = ("debug", "resume")


class _Allow:
    def evaluate(self, request: object) -> PolicyDecision:
        return PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="test",
            enforcement_level=EnforcementLevel.MANDATORY,
            policy_rule_id="rule",
            decision_id="decision",
        )


class _Paused:
    def __init__(
        self,
        tmp_path: Path,
        *,
        orchestration_triggers: frozenset[str] = frozenset({_CAPABILITY}),
    ) -> None:
        self.agent = _GatedAgent(AgentDecisionType.FAIL)
        registry = AgentRegistry()
        registry.register(self.agent)
        store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
        events = open_runtime_event_store(tmp_path / "events.db")
        loop = NexusLoop(
            registry,
            runtime_event_store=events,
            checkpoint_store=store,
            notification_adapter=LoggingNotificationAdapter(),
            production_mode=False,
        )
        host = build_host_task_execution(
            loop,
            orchestration_triggers=orchestration_triggers,
            root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
            admit_root_governance_identity=_certified_admission("ws1"),
        )
        app = create_debug_app(
            registry=registry,
            checkpoint_store=store,
            host_execution=host,
            runtime_event_store=events,
            db_path=tmp_path / "trace.db",
            experiments_db_path=tmp_path / "experiments.db",
        )
        app.state.harness_auth = HarnessAuthState(
            resolved_api_key=_KEY,
            api_key_principal_tenant_id="t1",
            api_key_principal_service_id="svc",
        )
        mount_canonical_harness_task_routes(
            app,
            task_executor=HostTaskExecutionExecutor(host),
            host_execution=host,
            checkpoint_store=store,
            mutation_boundary=ControlPlaneMutationAuthorizationBoundary(evaluator=_Allow()),
        )
        self.host = host
        self.events = events
        self.registry = registry
        self.store = store
        self.client = TestClient(app, raise_server_exceptions=False)
        task = Task(
            tenant_id="t1",
            user_id="u1",
            message="gated",
            context=TaskContext(capability=_CAPABILITY),
            options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True)),
            metadata={"workspace_id": "ws1"},
        )
        # Only orchestration can create a pause, whatever the resuming host routes to.
        runner = UnifiedTaskRunner(
            build_harness_root_task_execution_port(loop),
            admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
        )
        result = asyncio.run(runner.run_task(task))
        assert result.state.value == "waiting_for_human"
        self.task_id = result.task_id
        self.resume_token = result.summary.resume_token
        checkpoint = store.get_latest(self.task_id, "t1")
        assert checkpoint is not None
        expires_at = Task.model_validate(checkpoint.task_snapshot).runtime.governance.human_request_expires_at
        assert expires_at is not None
        self.deadline = datetime.fromisoformat(expires_at)

    def persisted(self) -> list[RuntimeEventType]:
        return [event.event_type for event in self.events.list_for_task(self.task_id, tenant_id="t1")]

    def as_of(self) -> list[tuple[RunExecutionLifecycleStatus, bool]]:
        """Per run: status the projection reaches, and whether only repeated closures follow it.

        Every completed run publishes TASK_COMPLETED more than once, refusal or not, and the
        projection rejects anything after the first closure; the prefix up to it must be accepted.
        """
        grouped = self.events.list_positioned_for_task_grouped_by_run(self.task_id, tenant_id="t1")
        projections = []
        for run_id, positioned in grouped.runs:
            types = [item.event.event_type for item in positioned]
            end = (
                types.index(RuntimeEventType.TASK_COMPLETED)
                if RuntimeEventType.TASK_COMPLETED in types
                else len(types) - 1
            )
            projection = reconstruct_run_execution_as_of(
                persistence=self.events,
                tenant_id="t1",
                boundary=AsOfBoundary(run_id=run_id, position=positioned[end].position),
            )
            assert len(projection.source_events) == end + 1
            closures_only = all(item == RuntimeEventType.TASK_COMPLETED for item in types[end + 1 :])
            projections.append((projection.lifecycle_status, closures_only))
        return projections

    def _clock(self, offset_seconds: float):
        return patch.object(
            SystemTimeProvider,
            "utc_now",
            return_value=self.deadline + timedelta(seconds=offset_seconds),
        )

    def execute(self, verdict: HumanResponseVerdict, *, offset_seconds: float):
        """The same answer handed to the host, without an HTTP route in front of it."""
        checkpoint = self.store.get_latest(self.task_id, "t1")
        assert checkpoint is not None
        task = build_checkpoint_resume_task(checkpoint, target_task_id=self.task_id, target_tenant_id="t1")
        pause = task.runtime.governance.pause_record
        assert pause is not None
        task.options.long_running.resume_token = self.resume_token
        task.options.human.verdict = verdict.value
        task.options.human.pause_id = pause.pause_id
        task.options.human.human_request_id = pause.human_request_id
        task.options.human.approver = local_development_approver_evidence(tenant_id="t1")
        run_id, attempt_id = execution_identity_from_checkpoint(checkpoint)
        with self._clock(offset_seconds):
            return asyncio.run(
                self.host.execute(task, run_id=run_id, attempt_id=attempt_id, resume_checkpoint=checkpoint)
            )

    def approve(self, route: str, *, offset_seconds: float):
        return self.answer(
            route,
            "approve" if route == "debug" else {"verdict": "approve"},
            offset_seconds=offset_seconds,
        )

    def answer(self, route: str, answer: object, *, offset_seconds: float):
        """``answer`` is the debug route's ``response`` or the resume route's ``operator_input``."""
        with self._clock(offset_seconds):
            if route == "debug":
                return self.client.post(
                    f"/debug/tasks/{self.task_id}/human-response",
                    params={"tenant": "t1"},
                    headers=_HEADERS,
                    json={"response": answer},
                )
            return self.client.post(
                f"/v1/tasks/{self.task_id}/resume",
                headers=_HEADERS,
                json={
                    "resume_token": self.resume_token,
                    "tenant_id": "t1",
                    "mutation_id": "m1",
                    "operator_input": answer,
                },
            )


@pytest.fixture
def published() -> Iterator[list[RuntimeEventType]]:
    seen: list[RuntimeEventType] = []
    real_publish = RuntimeEventBus.publish

    async def _publish(bus: RuntimeEventBus, event: RuntimeEvent) -> None:
        seen.append(event.event_type)
        await real_publish(bus, event)

    with patch.object(RuntimeEventBus, "publish", _publish):
        yield seen


@pytest.mark.parametrize("route", _ROUTES)
def test_late_approval_is_a_conflict_that_announces_nothing(
    tmp_path: Path, published: list[RuntimeEventType], route: str
) -> None:
    paused = _Paused(tmp_path)
    published.clear()

    response = paused.approve(route, offset_seconds=1)

    assert response.status_code == 409, response.text
    assert paused.agent.effects == []
    assert [event for event in published if event in _ANNOUNCEMENTS] == []


def test_resume_route_conflict_detail_is_generic(tmp_path: Path) -> None:
    response = _Paused(tmp_path).approve("resume", offset_seconds=1)

    assert response.json() == {"detail": "human approval refused"}


@pytest.mark.parametrize("route", _ROUTES)
def test_timely_approval_resumes_once(tmp_path: Path, published: list[RuntimeEventType], route: str) -> None:
    paused = _Paused(tmp_path)
    published.clear()

    response = paused.approve(route, offset_seconds=-30)

    assert response.status_code == 200, response.text
    assert paused.agent.effects
    assert published.count(RuntimeEventType.RESUMED) == 1
    assert RuntimeEventType.TASK_COMPLETED in published
    assert RuntimeEventType.TASK_FAILED not in published


@pytest.mark.parametrize("route", _ROUTES)
def test_host_without_trigger_resolves_a_timely_approval_canonically(
    tmp_path: Path, published: list[RuntimeEventType], route: str
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=frozenset())
    published.clear()

    response = paused.approve(route, offset_seconds=-30)

    assert response.status_code == 200, response.text
    assert paused.agent.effects
    assert RuntimeEventType.TASK_COMPLETED in published
    assert RuntimeEventType.TASK_FAILED not in published


@pytest.mark.parametrize("route", _ROUTES)
def test_host_without_trigger_refuses_a_late_approval(
    tmp_path: Path, published: list[RuntimeEventType], route: str
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=frozenset())
    published.clear()

    response = paused.approve(route, offset_seconds=1)

    assert response.status_code == 409, response.text
    assert paused.agent.effects == []
    assert [event for event in published if event in _ANNOUNCEMENTS] == []


def test_answer_without_the_pausing_authority_leaves_the_task_answerable(
    tmp_path: Path, published: list[RuntimeEventType]
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=frozenset())
    other_process = create_debug_app(registry=paused.registry, checkpoint_store=paused.store, workspace_id="ws1")
    published.clear()

    with patch.object(SystemTimeProvider, "utc_now", return_value=paused.deadline - timedelta(seconds=30)):
        refused = TestClient(other_process, raise_server_exceptions=False).post(
            f"/debug/tasks/{paused.task_id}/human-response",
            params={"tenant": "t1"},
            json={"response": "approve"},
        )

    assert refused.status_code == 409, refused.text
    assert paused.agent.effects == []
    assert RuntimeEventType.TASK_FAILED not in published
    assert paused.approve("debug", offset_seconds=-20).status_code == 200
    assert paused.agent.effects


_REFUSALS = [
    pytest.param("resume", {}, -30, 422, id="resume-no-input"),
    pytest.param("resume", {"response_text": "please go on"}, -30, 422, id="resume-text-only"),
    pytest.param("resume", {"response_text": "approve"}, -30, 422, id="resume-text-approve"),
    pytest.param("resume", {"verdict": "banana"}, -30, 422, id="resume-unknown-string"),
    pytest.param("resume", {"verdict": "APPROVE"}, -30, 422, id="resume-wrong-case"),
    pytest.param("debug", "banana", -30, 422, id="debug-unknown-string"),
    pytest.param("debug", "unknown", -30, 422, id="debug-unknown-verdict"),
    pytest.param("debug", "approve", 1, 409, id="debug-late"),
    pytest.param("resume", {"verdict": "approve"}, 1, 409, id="resume-late"),
]


@pytest.fixture
def notified() -> Iterator[list[str]]:
    subjects: list[str] = []
    real_notify = LongRunningCoordinator.notify_progress

    async def _notify(task: Task, *, subject: str, **kwargs: object) -> None:
        subjects.append(subject)
        await real_notify(task, subject=subject, **kwargs)

    with patch.object(LongRunningCoordinator, "notify_progress", _notify):
        yield subjects


def _assert_still_waiting_then_approvable(paused: _Paused, before: list[RuntimeEventType], notified: list[str]) -> None:
    added = paused.persisted()[len(before) :]
    assert [event for event in added if event in _ANNOUNCEMENTS] == []
    assert "Task resumed" not in notified
    assert paused.agent.effects == []
    assert paused.as_of() == [(RunExecutionLifecycleStatus.PAUSED, True)]

    response = paused.approve("debug", offset_seconds=-20)

    assert response.status_code == 200, response.text
    assert response.json()["state"] == "completed"
    assert len(paused.agent.effects) == 1
    assert paused.as_of() == [(RunExecutionLifecycleStatus.COMPLETED, True)]


@pytest.mark.parametrize("triggers", [frozenset({_CAPABILITY}), frozenset()], ids=["routing", "direct"])
@pytest.mark.parametrize(("route", "answer", "offset", "status_code"), _REFUSALS)
def test_refused_answer_leaves_the_task_waiting_and_its_history_complete(
    tmp_path: Path,
    notified: list[str],
    triggers: frozenset[str],
    route: str,
    answer: object,
    offset: float,
    status_code: int,
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=triggers)
    before = paused.persisted()
    notified.clear()

    response = paused.answer(route, answer, offset_seconds=offset)

    assert response.status_code == status_code, response.text
    _assert_still_waiting_then_approvable(paused, before, notified)


def test_answer_the_authority_cannot_resolve_announces_no_resume(tmp_path: Path, notified: list[str]) -> None:
    paused = _Paused(tmp_path)
    other_process = create_debug_app(
        registry=paused.registry,
        checkpoint_store=paused.store,
        runtime_event_store=paused.events,
        workspace_id="ws1",
    )
    before = paused.persisted()
    notified.clear()

    with patch.object(SystemTimeProvider, "utc_now", return_value=paused.deadline - timedelta(seconds=30)):
        refused = TestClient(other_process, raise_server_exceptions=False).post(
            f"/debug/tasks/{paused.task_id}/human-response",
            params={"tenant": "t1"},
            json={"response": "approve"},
        )

    assert refused.status_code == 409, refused.text
    _assert_still_waiting_then_approvable(paused, before, notified)


@pytest.mark.parametrize("answer", [{}, {"verdict": "banana"}], ids=["no-input", "unknown-string"])
def test_foreign_and_nonexistent_tasks_answer_identically(tmp_path: Path, answer: object) -> None:
    paused = _Paused(tmp_path)

    def _post(task_id: str):
        return paused.client.post(
            f"/v1/tasks/{task_id}/resume",
            headers=_HEADERS,
            json={"resume_token": "nope", "tenant_id": "t1", "mutation_id": "m1", "operator_input": answer},
        )

    own, other = _post(paused.task_id), _post("task_does_not_exist")

    assert (own.status_code, own.json()) == (other.status_code, other.json())


_ENTRIES = (*_ROUTES, "host")
_HOSTS = [pytest.param(frozenset({_CAPABILITY}), id="routing"), pytest.param(frozenset(), id="direct")]


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize("entry", _ENTRIES)
def test_timely_escalation_succeeds_and_is_recorded_on_the_run(
    tmp_path: Path, triggers: frozenset[str], entry: str
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=triggers)
    before = len(paused.persisted())

    if entry == "host":
        state = paused.execute(HumanResponseVerdict.ESCALATE, offset_seconds=-30).state.value
    else:
        answer = "escalate" if entry == "debug" else {"verdict": "escalate"}
        response = paused.answer(entry, answer, offset_seconds=-30)
        assert response.status_code == 200, response.text
        state = response.json()["state"]

    assert state == "waiting_for_human"
    assert paused.agent.effects == []
    added = paused.events.list_for_task(paused.task_id, tenant_id="t1")[before:]
    escalated = [event for event in added if event.event_type is RuntimeEventType.INTERRUPT_ESCALATED]
    assert [event.phase for event in escalated] == [ExecutionPhase.INTERRUPT_HANDLING]
    types = [event.event_type for event in added]
    assert RuntimeEventType.TASK_FAILED not in types
    assert RuntimeEventType.TASK_COMPLETED not in types
    assert paused.as_of() == [(RunExecutionLifecycleStatus.PAUSED, True)]


def _answer_twice_over(paused: _Paused, entry: str) -> object:
    """One timely approval through ``entry``; the status code, or the raised refusal's type."""
    if entry == "host":
        try:
            return paused.execute(HumanResponseVerdict.APPROVE, offset_seconds=-30).state.value
        except HumanApprovalResolutionError:
            return 409
    response = paused.approve(entry, offset_seconds=-30)
    return response.json()["state"] if response.status_code == 200 else response.status_code


def _assert_only_the_winner_is_recorded(paused: _Paused, before: int, notified: list[str]) -> None:
    added = paused.persisted()[before:]
    assert len(paused.agent.effects) == 1
    assert added.count(RuntimeEventType.RESUMED) == 1
    assert RuntimeEventType.TASK_FAILED not in added
    assert notified.count("Task resumed") == 1
    assert paused.as_of() == [(RunExecutionLifecycleStatus.COMPLETED, True)]


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize("entry", _ENTRIES)
def test_answer_to_an_answered_task_is_refused_without_a_trace(
    tmp_path: Path, notified: list[str], published: list[RuntimeEventType], triggers: frozenset[str], entry: str
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=triggers)
    before = len(paused.persisted())
    notified.clear()
    assert _answer_twice_over(paused, entry) == "completed"
    recorded = paused.persisted()
    published.clear()

    assert _answer_twice_over(paused, entry) == 409

    assert published == []
    assert paused.persisted() == recorded
    _assert_only_the_winner_is_recorded(paused, before, notified)


@pytest.mark.parametrize("triggers", _HOSTS)
@pytest.mark.parametrize("entry", _ENTRIES)
def test_concurrent_double_answers_have_one_winner(
    tmp_path: Path, notified: list[str], triggers: frozenset[str], entry: str
) -> None:
    paused = _Paused(tmp_path, orchestration_triggers=triggers)
    before = len(paused.persisted())
    notified.clear()

    with (
        patch.object(SystemTimeProvider, "utc_now", return_value=paused.deadline - timedelta(seconds=30)),
        patch.object(_Paused, "_clock", lambda self, offset_seconds: nullcontext()),
        ThreadPoolExecutor(max_workers=12) as pool,
    ):
        outcomes = list(pool.map(lambda _: _answer_twice_over(paused, entry), range(12)))

    assert sorted(outcomes, key=str) == [409] * 11 + ["completed"]
    _assert_only_the_winner_is_recorded(paused, before, notified)
