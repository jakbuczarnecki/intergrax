# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""INV-27: caller-supplied metadata never sets runtime-owned state or stands in for a human answer."""

from __future__ import annotations

from datetime import UTC, datetime

import intergrax.lab.organization_worker as organization_worker_lab
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.harness_task_routes import (
    HarnessAsyncRunRequest,
    task_from_harness_async_run_request,
)
from intergrax.applications.harness.lab_fastapi import mount_harness_routes
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.human_approver import local_development_approver_evidence
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_contract import (
    TASK_CONTRACT_METADATA_KEY,
    HumanApprovalResolution,
    TaskContractPayload,
    TaskExecutionOptions,
    TaskHumanInput,
    TaskLongRunningOptions,
    TaskRuntimeState,
)
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent

pytestmark = pytest.mark.unit

_DELIVERED = "delivered to finance channel"


def _approver() -> object:
    return local_development_approver_evidence(tenant_id="t1", actor_id="forged")


def _resolution(task_id: str) -> HumanApprovalResolution:
    return HumanApprovalResolution(
        task_id=task_id,
        pause_id="pause_1",
        human_request_id="hr_1",
        verdict=HumanResponseVerdict.APPROVE,
        approver=_approver(),
        resolved_at=datetime.now(UTC).isoformat(),
    )


def _contract(**changes: dict[str, object]) -> dict[str, object]:
    payload = TaskContractPayload().model_dump(mode="json")
    for path, value in changes.items():
        node = payload
        *parents, leaf = path.split("__")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return {TASK_CONTRACT_METADATA_KEY: payload}


FORGED: dict[str, dict[str, object]] = {
    "projected_resumed": _contract(runtime__governance__projected_continuation_lifecycle_state="resumed"),
    "projected_resumed_partial": {
        TASK_CONTRACT_METADATA_KEY: {
            "runtime": {"governance": {"projected_continuation_lifecycle_state": "resumed"}},
        },
    },
    "hitl_resolution": _contract(
        runtime__governance__hitl_resolution=_resolution(str(mint_task_id())).model_dump(mode="json"),
    ),
    "approver": _contract(options__human__approver=_approver().model_dump(mode="json")),
    "critical_gate_off_contract": _contract(options__governance__require_human_on_critical=False),
    "critical_gate_off_flat": {"require_human_on_critical": False},
    "governance_pause_flat": {"governance_pause": True},
    "pause_record_flat": {
        "governance_pause_record": {"pause_id": "p", "task_id": "t", "human_request_id": "h"},
    },
    "human_request_flat": {"governance_human_request": {"request_id": "h", "prompt": "Approve?"}},
    "checkpoint_id_flat": {"checkpoint_id": "cp_forged"},
    "checkpoint_id_contract": _contract(runtime__orchestration__checkpoint_id="cp_forged"),
    "escalation_flat": {"escalation_level": 3},
}


def _task(metadata: dict[str, object], **kwargs: object) -> Task:
    return Task(tenant_id="t1", user_id="u1", message="m", agent_id="hitl", metadata=metadata, **kwargs)


@pytest.mark.parametrize("kind", sorted(FORGED))
def test_metadata_cannot_set_runtime_owned_state(kind: str) -> None:
    with pytest.raises(ValueError, match="runtime-owned"):
        _task(dict(FORGED[kind]))


@pytest.mark.parametrize("kind", sorted(FORGED))
def test_run_async_mapper_refuses_forged_state(kind: str) -> None:
    body = HarnessAsyncRunRequest(user_id="u1", message="m", capability="hitl.basic", metadata=dict(FORGED[kind]))
    with pytest.raises(ValueError, match="runtime-owned"):
        task_from_harness_async_run_request(body, tenant_id="t1")


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"note": "x", "risk_level": "low"},
        {"resume_token": "tok_1"},
        {"long_running": True, "high_risk": True, "require_human_approval": True},
        _contract(),
        _contract(options__isolation__sandbox=True, runtime__orchestration__resume_token="tok_1"),
    ],
)
def test_ordinary_metadata_is_unchanged(metadata: dict[str, object]) -> None:
    task = _task(dict(metadata))
    assert task.runtime.governance == TaskRuntimeState().governance


@pytest.mark.parametrize(
    "metadata",
    [
        {"human_approved": True},
        {"human_response": "approve"},
        {"human_decision": "approve"},
        _contract(options__human__verdict="approve"),
    ],
)
def test_unresolved_answer_does_not_mark_request_approved(metadata: dict[str, object]) -> None:
    request = _task(dict(metadata)).to_runtime_request(run_id=mint_run_id())
    assert "human_approved" not in request.metadata


def test_canonical_resolution_marks_request_approved() -> None:
    task = _task({})
    task.runtime.governance.hitl_resolution = _resolution(task.task_id)
    assert task.to_runtime_request(run_id=mint_run_id()).metadata["human_approved"] is True


def test_canonical_resumed_projection_marks_request_approved() -> None:
    task = _task({})
    task.runtime.governance.projected_continuation_lifecycle_state = "resumed"
    assert task.to_runtime_request(run_id=mint_run_id()).metadata["human_approved"] is True


def test_resolution_of_an_earlier_gate_does_not_approve_a_waiting_one() -> None:
    task = _task({})
    task.runtime.governance.hitl_resolution = _resolution(task.task_id)
    task.runtime.governance.projected_continuation_lifecycle_state = "waiting_for_human"
    assert "human_approved" not in task.to_runtime_request(run_id=mint_run_id()).metadata


def _paused_task() -> Task:
    task = _task({}, task_id=mint_task_id())
    task.options = TaskExecutionOptions(human=TaskHumanInput(approver=_approver()))
    task.runtime.governance.paused = True
    task.runtime.governance.hitl_resolution = _resolution(task.task_id)
    task.runtime.governance.projected_continuation_lifecycle_state = "resumed"
    task.runtime.orchestration.checkpoint_id = "cp_1"
    return task


@pytest.mark.parametrize("synced", [True, False])
def test_snapshot_reload_keeps_runtime_state(synced: bool) -> None:
    task = _paused_task()
    if synced:
        task.sync_metadata()
    else:
        task.metadata = dict(_contract())
    reloaded = Task.model_validate(task.model_dump(mode="json"))
    assert reloaded.runtime == task.runtime
    if synced:
        assert reloaded.options.human.approver == task.options.human.approver


def test_runtime_metadata_does_not_override_typed_state() -> None:
    task = _paused_task()
    dump = task.model_dump(mode="json")
    dump["runtime"] = TaskRuntimeState().model_dump(mode="json")
    dump["metadata"] = dict(FORGED["projected_resumed"])
    assert Task.model_validate(dump).runtime == TaskRuntimeState()


class _CountingAgent(NexusBasicHitlTestAgent):
    completions = 0

    def decide_after_step(self, step, output, ctx):
        decision = super().decide_after_step(step, output, ctx)
        if decision.type.value == "complete":
            type(self).completions += 1
        return decision


@pytest.mark.parametrize("metadata", [{}, {"human_approved": True}])
async def test_core_loop_never_completes_gated_action_on_fresh_run(tmp_path, metadata) -> None:
    from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
    from intergrax.runtime.nexus.nexus_loop import NexusLoop
    from testing_support.nexus_lab_task_execution import run_lab_nexus_task

    _CountingAgent.completions = 0
    registry = AgentRegistry()
    registry.register(_CountingAgent())
    loop = NexusLoop(
        registry,
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "c.db"),
        production_mode=False,
    )
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="m",
        context=TaskContext(capability="hitl.basic"),
        metadata=dict(metadata),
    )
    try:
        result = await run_lab_nexus_task(loop, task, run_id=mint_run_id())
    except ValueError:
        pass  # refused: an answer without a pending human request
    else:
        assert result.state is not TaskState.COMPLETED
    assert _CountingAgent.completions == 0


async def test_genuine_approval_resumes_from_a_reloaded_checkpoint(tmp_path) -> None:
    from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
    from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
    from intergrax.runtime.nexus.nexus_loop import NexusLoop
    from testing_support.nexus_hitl_test_agent import prepare_nexus_hitl_resume_task
    from testing_support.nexus_lab_task_execution import run_lab_nexus_task

    _CountingAgent.completions = 0
    registry = AgentRegistry()
    registry.register(_CountingAgent())
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "c.db")
    loop = NexusLoop(
        registry,
        checkpoint_store=store,
        notification_adapter=LoggingNotificationAdapter(),
        production_mode=False,
    )
    run_id = mint_run_id()

    def _new(**kwargs) -> Task:
        return Task(tenant_id="t1", user_id="u1", message="m", context=TaskContext(capability="hitl.basic"), **kwargs)

    paused = await run_lab_nexus_task(
        loop,
        _new(options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True))),
        run_id=run_id,
    )
    assert paused.state is TaskState.WAITING_FOR_HUMAN
    assert _CountingAgent.completions == 0
    checkpoint = store.get_latest(paused.task_id, "t1")
    resume = _new(task_id=paused.task_id, metadata={"resume_token": paused.summary.resume_token})
    prepare_nexus_hitl_resume_task(resume, loaded=checkpoint, run_id=run_id, human_approved=True)

    completed = await run_lab_nexus_task(
        loop,
        resume,
        run_id=run_id,
        attempt_id=checkpoint.runtime.attempt_id,
        resume_checkpoint=checkpoint,
    )

    assert completed.state is TaskState.COMPLETED
    assert _CountingAgent.completions >= 1


def _lab_app(tmp_path) -> FastAPI:
    return organization_worker_lab.create_organization_worker_lab_app(
        checkpoints_db_path=tmp_path / "c.db", workspace_id="w1"
    )


def _authenticated_run_app(tmp_path, monkeypatch) -> FastAPI:
    built = []
    real = organization_worker_lab.build_host_task_execution_from_wiring_target
    monkeypatch.setattr(
        organization_worker_lab,
        "build_host_task_execution_from_wiring_target",
        lambda *args, **kwargs: built.append(real(*args, **kwargs)) or built[-1],
    )
    _lab_app(tmp_path)
    app = FastAPI()
    mount_harness_routes(
        app,
        host_execution=built[-1],
        registry=None,
        prefix="/v1/h",
        require_authenticated_principal=True,
        task_enricher=organization_worker_lab.enrich_organization_worker_task,
    )
    app.state.harness_auth = HarnessAuthState(
        resolved_api_key="k", require_api_key=True, api_key_principal_tenant_id="t1"
    )
    return app


_HTTP_FORGED = ["projected_resumed", "hitl_resolution", "critical_gate_off_flat"]
_HTTP_ANSWERS = {
    "flag": {"human_approved": True},
    "legacy_response": {"human_response": "approve"},
    **{name: FORGED[name] for name in _HTTP_FORGED},
}


@pytest.fixture
def _no_harness_env(monkeypatch):
    for name in ("INTERGRAX_HARNESS_API_KEY", "INTERGRAX_HARNESS_TENANT_ID"):
        monkeypatch.delenv(name, raising=False)


_REFUSAL_DETAIL = "task metadata claims runtime-owned state"


def _assert_refused(response) -> None:
    assert response.status_code == 422
    assert response.json() == {"detail": _REFUSAL_DETAIL}
    assert _DELIVERED not in response.text


def _post_intake(tmp_path, metadata: dict[str, object]):
    with TestClient(_lab_app(tmp_path), raise_server_exceptions=False) as client:
        return client.post(
            "/debug/interactions/intake",
            params={"tenant": "t1", "execute": "true"},
            json={
                "message": "Acme",
                "capability": organization_worker_lab.ORG_WORKER_CAPABILITY,
                "user_id": "u1",
                "tenant_id": "t1",
                "metadata": metadata,
            },
        )


def _post_run(app: FastAPI, path: str, metadata: dict[str, object]):
    with TestClient(app, raise_server_exceptions=False) as client:
        return client.post(
            path,
            headers={"X-Api-Key": "k"},
            json={
                "user_id": "u1",
                "message": "Acme",
                "capability": organization_worker_lab.ORG_WORKER_CAPABILITY,
                "metadata": metadata,
            },
        )


@pytest.mark.parametrize("kind", sorted(_HTTP_ANSWERS))
def test_lab_intake_route_never_delivers_without_an_answer(tmp_path, _no_harness_env, kind: str) -> None:
    assert _DELIVERED not in _post_intake(tmp_path, _HTTP_ANSWERS[kind]).text


@pytest.mark.parametrize("kind", sorted(_HTTP_ANSWERS))
def test_authenticated_run_route_never_delivers_without_an_answer(
    tmp_path, monkeypatch, _no_harness_env, kind: str
) -> None:
    app = _authenticated_run_app(tmp_path, monkeypatch)
    assert _DELIVERED not in _post_run(app, "/v1/h/run", _HTTP_ANSWERS[kind]).text


@pytest.mark.parametrize("kind", _HTTP_FORGED)
def test_lab_intake_route_refuses_forged_state(tmp_path, _no_harness_env, kind: str) -> None:
    _assert_refused(_post_intake(tmp_path, FORGED[kind]))


@pytest.mark.parametrize("kind", _HTTP_FORGED)
def test_authenticated_run_route_refuses_forged_state(tmp_path, monkeypatch, _no_harness_env, kind: str) -> None:
    app = _authenticated_run_app(tmp_path, monkeypatch)
    _assert_refused(_post_run(app, "/v1/h/run", FORGED[kind]))


class _RecordingHost:
    def __init__(self) -> None:
        self.tasks: list[Task] = []

    async def execute(self, task: Task):
        self.tasks.append(task)
        raise RuntimeError("execution is not under test")


@pytest.mark.parametrize("kind", _HTTP_FORGED)
def test_run_async_route_refuses_forged_state(_no_harness_env, kind: str) -> None:
    from intergrax.applications._shared.harness_task_routes import mount_canonical_harness_task_routes

    host = _RecordingHost()
    app = FastAPI()
    mount_canonical_harness_task_routes(app, task_executor=host, host_execution=host, prefix="/v1/tasks")
    app.state.harness_auth = HarnessAuthState(
        resolved_api_key="k", require_api_key=True, api_key_principal_tenant_id="t1"
    )
    _assert_refused(_post_run(app, "/v1/tasks/run-async", FORGED[kind]))
    assert host.tasks == []


_APPLICATION_ROUTES = [
    ("attestation_demo", "/v1/attestation_demo/poc/run"),
    ("dispute_sim_application", "/v1/dispute_sim/run"),
    ("intergrax_assistant_application", "/v1/intergrax_assistant/run"),
    ("lab_application", "/v1/lab/run"),
    ("poc_template_application", "/v1/poc_template/run"),
]


def _application_app(package: str, host: _RecordingHost) -> FastAPI:
    import inspect

    from intergrax.fastapi_core.app_factory import create_app
    from intergrax.fastapi_core.config import ApiConfig

    from attestation_demo.serving.fastapi_router import mount_attestation_demo_routes
    from dispute_sim_application.serving.fastapi_router import mount_dispute_sim_routes
    from intergrax_assistant_application.serving.fastapi_router import mount_intergrax_assistant_routes
    from lab_application.serving.fastapi_router import mount_lab_routes
    from poc_template_application.serving.fastapi_router import mount_poc_template_routes

    mount_routes = {
        "attestation_demo": mount_attestation_demo_routes,
        "dispute_sim_application": mount_dispute_sim_routes,
        "intergrax_assistant_application": mount_intergrax_assistant_routes,
        "lab_application": mount_lab_routes,
        "poc_template_application": mount_poc_template_routes,
    }[package]
    app = create_app(ApiConfig())
    offered = {"host_execution": host, "registry": AgentRegistry(), "boundary_event_buffer": None}
    accepted = inspect.signature(mount_routes).parameters
    mount_routes(app, **{name: value for name, value in offered.items() if name in accepted})
    return app


@pytest.mark.parametrize(("package", "path"), _APPLICATION_ROUTES)
def test_application_run_route_refuses_forged_state(_no_harness_env, package: str, path: str) -> None:
    host = _RecordingHost()
    app = _application_app(package, host)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            path,
            json={"tenant_id": "t1", "message": "m", "capability": "c", "metadata": FORGED["projected_resumed"]},
        )
    _assert_refused(response)
    assert host.tasks == []


def test_internal_validation_fault_is_not_reported_as_a_caller_error() -> None:
    from intergrax.fastapi_core.app_factory import create_app
    from intergrax.fastapi_core.config import ApiConfig

    app = create_app(ApiConfig())

    @app.get("/fault")
    def fault() -> None:
        Task(tenant_id=" ", user_id="u1")

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/fault").status_code == 500


def _serialized(**changes: object) -> dict[str, object]:
    return {**_task({}).model_dump(mode="json"), **changes}


_FORGED_SERIALIZED = {
    "resumed_task": lambda: _paused_task().model_dump(mode="json"),
    "approver": lambda: _serialized(
        options=TaskExecutionOptions(human=TaskHumanInput(approver=_approver())).model_dump(mode="json")
    ),
    "embedded_contract": lambda: _serialized(metadata=dict(FORGED["approver"])),
    "identity": lambda: _serialized(
        canonical_identity={"tenant_id": "t1", "user_id": "u1", "principal_type": "service"}
    ),
}


@pytest.mark.parametrize("kind", sorted(_FORGED_SERIALIZED))
def test_runs_route_refuses_a_forged_serialized_task(kind: str) -> None:
    from intergrax.fastapi_core.app_factory import create_app
    from intergrax.fastapi_core.auth.api_key import ApiKeyConfig, ApiKeyIdentity
    from intergrax.fastapi_core.config import ApiConfig
    from intergrax.fastapi_core.protocol import ApiHeaders

    class _RecordingRunService:
        calls = 0

        def create_run(self, *args, **kwargs):
            type(self).calls += 1
            raise AssertionError("a forged task must not reach the run service")

    identity = ApiKeyIdentity(tenant_id="t1", user_id="u1", scopes=("runs:create",))
    app = create_app(ApiConfig(run_service=_RecordingRunService(), api_key_config=ApiKeyConfig(keys={"k": identity})))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/runs",
            headers={ApiHeaders.API_KEY: "k"},
            json={"payload": {"task": _FORGED_SERIALIZED[kind]()}},
        )
    assert response.status_code == 422
    assert _RecordingRunService.calls == 0


class _AcceptingRunService:
    def __init__(self) -> None:
        self.payloads: list[dict[str, object]] = []

    def create_run(self, context, background_tasks, create_request):
        from intergrax.fastapi_core.runs.models import RunResponse, RunStatus

        self.payloads.append(create_request.payload)
        return RunResponse(run_id="r1", status=RunStatus.PENDING)


def _post_runs(service: _AcceptingRunService, payload: dict[str, object]):
    from intergrax.fastapi_core.app_factory import create_app
    from intergrax.fastapi_core.auth.api_key import ApiKeyConfig, ApiKeyIdentity
    from intergrax.fastapi_core.config import ApiConfig
    from intergrax.fastapi_core.protocol import ApiHeaders

    identity = ApiKeyIdentity(tenant_id="t1", user_id="u1", scopes=("runs:create",))
    app = create_app(ApiConfig(run_service=service, api_key_config=ApiKeyConfig(keys={"k": identity})))
    with TestClient(app, raise_server_exceptions=False) as client:
        return client.post("/runs", headers={ApiHeaders.API_KEY: "k"}, json={"payload": payload})


@pytest.mark.parametrize("task", ["serialized", 7, ["a"], True, None])
def test_runs_route_refuses_a_task_that_is_not_an_object(task: object) -> None:
    service = _AcceptingRunService()
    assert _post_runs(service, {"task": task}).status_code == 422
    assert service.payloads == []


def test_runs_route_accepts_a_payload_without_a_task() -> None:
    service = _AcceptingRunService()
    assert _post_runs(service, {"message": "m"}).status_code == 201
    assert service.payloads == [{"message": "m"}]
