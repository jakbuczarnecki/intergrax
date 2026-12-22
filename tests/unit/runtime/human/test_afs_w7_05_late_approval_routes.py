# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AFS-W7-05 (INV-27): a refused late answer is a 409 and announces no resume and no outcome."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.harness_task_routes import mount_canonical_harness_task_routes
from intergrax.contracts.agent_decision import AgentDecisionType
from intergrax.contracts.runtime_policy import EnforcementLevel, PolicyAction, PolicyDecision
from intergrax.debug.app import _certified_admission, create_debug_app
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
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
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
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
        loop = NexusLoop(
            registry,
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
            runtime_events_db_path=tmp_path / "events.db",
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

    def approve(self, route: str, *, offset_seconds: float):
        with patch.object(
            SystemTimeProvider,
            "utc_now",
            return_value=self.deadline + timedelta(seconds=offset_seconds),
        ):
            if route == "debug":
                return self.client.post(
                    f"/debug/tasks/{self.task_id}/human-response",
                    params={"tenant": "t1"},
                    headers=_HEADERS,
                    json={"response": "approve"},
                )
            return self.client.post(
                f"/v1/tasks/{self.task_id}/resume",
                headers=_HEADERS,
                json={
                    "resume_token": self.resume_token,
                    "tenant_id": "t1",
                    "mutation_id": "m1",
                    "operator_input": {"verdict": "approve"},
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
