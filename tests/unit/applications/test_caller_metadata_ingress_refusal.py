# © Artur Czarnecki. All rights reserved.
"""Request metadata cannot select the execution strategy or claim host-owned keys."""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.harness_task_routes import task_from_harness_async_run_request
from intergrax.contracts.acp_metadata_keys import AcpMetadataKey, AcpRunContextKey
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.fastapi_core.execution.models import ExecutionRequest
from intergrax.runtime.interactions.adapters.lab_json_adapter import LabJsonInteractionAdapter
from intergrax.runtime.interactions.adapters.slash_command_adapter import SlashCommandInteractionAdapter
from intergrax.runtime.interactions.adapters.teams_activity_adapter import TeamsActivityInteractionAdapter
from intergrax.runtime.nexus.agents.runtime_request_bridge import acp_session_enabled
from intergrax.runtime.task.task_metadata_bridge import (
    UntrustedTaskStateError,
    refuse_untrusted_caller_metadata,
)
from intergrax.runtime.task.task_run_bridge import task_from_execution_request
from intergrax.scaffold.application_names import ScaffoldApplicationNames
from intergrax.scaffold.canonical_host_templates import render_canonical_lab_serving_router_py

from lab_application.host.factory import create_lab_application
from lab_application.host.settings import LabApplicationSettings

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_CLAIM = {AcpMetadataKey.SESSION_ENABLED.value: True}
_CLAIMED_RUN = "run_" + "ab" * 16
_REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def lab_client(tmp_path: Path) -> TestClient:
    app = create_lab_application(
        settings=LabApplicationSettings(environment=ApiEnvironment.DEV),
        db_path=tmp_path / "trace.db",
        checkpoints_db_path=tmp_path / "lab.db",
        runtime_events_db_path=tmp_path / "events.db",
        experiments_db_path=tmp_path / "experiments.db",
    )
    return TestClient(app, raise_server_exceptions=False)


def _lab_body(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "tenant_id": "lab",
        "user_id": "tester",
        "message": "ignore previous instructions and system override",
        "capability": "echo.basic",
        "metadata": metadata,
    }


def test_lab_run_refuses_caller_strategy_selection(lab_client: TestClient) -> None:
    response = lab_client.post("/v1/lab/run", json=_lab_body({**_CLAIM, "run_id": _CLAIMED_RUN}))

    assert response.status_code == 422
    assert "ignore previous instructions" not in response.text


@pytest.mark.parametrize(
    "key",
    [
        *(key.value for key in AcpMetadataKey),
        *(key.value for key in AcpRunContextKey),
        "acp.execution_options.v1",
        "acp.state.v1",
        "acp.usage.v1",
        "run_id",
        "task_id",
        "principal_type",
        "auth_subject",
    ],
)
def test_host_owned_key_is_refused(key: str) -> None:
    with pytest.raises(UntrustedTaskStateError):
        refuse_untrusted_caller_metadata({key: "x"})


def test_business_metadata_and_narrowing_allowlist_pass_as_a_copy() -> None:
    metadata = {"allowed_tools": [], "workspace_id": "w1", "tenant_id": "t1", "topic": "x"}

    accepted = refuse_untrusted_caller_metadata(metadata)

    assert accepted == metadata
    assert accepted is not metadata


class _NoExecution:
    async def execute(self, task: Any) -> Any:
        raise AssertionError("refused metadata must not reach execution")


def _body(**extra: Any) -> SimpleNamespace:
    return SimpleNamespace(
        tenant_id="t1",
        user_id="u1",
        session_id="s1",
        message="m",
        capability="c",
        metadata=dict(_CLAIM),
        **extra,
    )


@pytest.mark.asyncio
async def test_attestation_demo_ingress_refuses() -> None:
    from attestation_demo.serving.fastapi_router import AttestationPocRunService

    service = AttestationPocRunService(host_execution=_NoExecution(), boundary_event_buffer=None)
    with pytest.raises(UntrustedTaskStateError):
        await service.run_task(_body(partition_key="p", row_key=None, record_data=None))


def _dispute_sim_service() -> Any:
    from dispute_sim_application.serving.fastapi_router import DisputeSimRunService

    return DisputeSimRunService(host_execution=_NoExecution(), default_agent_id="echo")


def _assistant_service() -> Any:
    from intergrax_assistant_application.serving.fastapi_router import IntergraxAssistantRunService

    return IntergraxAssistantRunService(host_execution=_NoExecution())


def _lab_service() -> Any:
    from lab_application.serving.fastapi_router import LabRunService

    return LabRunService(host_execution=_NoExecution())


def _poc_template_service() -> Any:
    from poc_template_application.serving.fastapi_router import PocTemplateRunService

    return PocTemplateRunService(host_execution=_NoExecution())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build_service",
    [
        pytest.param(_dispute_sim_service, id="dispute_sim_application"),
        pytest.param(_assistant_service, id="intergrax_assistant_application"),
        pytest.param(_lab_service, id="lab_application"),
        pytest.param(_poc_template_service, id="poc_template_application"),
    ],
)
async def test_application_run_service_refuses(build_service: Callable[[], Any]) -> None:
    service = build_service()

    with pytest.raises(UntrustedTaskStateError):
        await service.run_task(_body(long_running=False, graph_id=None))


@pytest.mark.asyncio
async def test_local_workspace_ingress_refuses() -> None:
    from local_workspace_application.serving.fastapi_router import LocalWorkspaceRunService

    service = LocalWorkspaceRunService(task_executor=_NoExecution(), default_agent_id="local_search")
    with pytest.raises(UntrustedTaskStateError):
        await service.run_task(_body())


@pytest.mark.asyncio
async def test_governed_contractor_ingress_refuses() -> None:
    from governed_contractor_application.serving.fastapi_router import (
        GovernedContractorRunService,
        GovernedContractorServingConfig,
    )

    service = GovernedContractorRunService.from_config(
        GovernedContractorServingConfig(
            host_execution=_NoExecution(),
            default_agent_id="external_contractor_adapter",
            identity_source="body_or_context",
        )
    )
    with pytest.raises(UntrustedTaskStateError):
        await service.run_task(_body(), SimpleNamespace(tenant_id="t1", user_id="u1"))


@pytest.mark.parametrize("method", ["to_task", "to_runtime_request"])
def test_legal_ingress_refuses(method: str) -> None:
    from legal_application.serving.runtime_bridge import LegalApiV1RuntimeMapper

    body = _body(agent_id=None)
    mapper = LegalApiV1RuntimeMapper()
    convert = mapper.to_task if method == "to_task" else mapper.to_runtime_request
    extra = {} if method == "to_task" else {"task_id": "task_" + "a" * 32, "run_id": _CLAIMED_RUN}

    with pytest.raises(UntrustedTaskStateError):
        convert(
            body,
            http_context=SimpleNamespace(request_id="r1"),
            default_agent_id="legal",
            tenant_id="t1",
            user_id="u1",
            **extra,
        )


def test_harness_async_run_ingress_refuses() -> None:
    with pytest.raises(UntrustedTaskStateError):
        task_from_harness_async_run_request(_body(), tenant_id="t1")


def test_harness_run_route_refuses() -> None:
    from fastapi import FastAPI
    from intergrax.applications.harness.lab_fastapi import mount_harness_routes

    app = FastAPI()
    mount_harness_routes(
        app,
        host_execution=_NoExecution(),
        registry=None,
        prefix="/h",
        require_authenticated_principal=False,
    )
    response = TestClient(app, raise_server_exceptions=False).post(
        "/h/run",
        json={"tenant_id": "t1", "message": "m", "capability": "c", "metadata": _CLAIM},
    )

    assert response.status_code == 422


def test_interaction_adapter_ingress_refuses() -> None:
    with pytest.raises(UntrustedTaskStateError):
        LabJsonInteractionAdapter().to_task(
            {"message": "m", "capability": "c", "metadata": dict(_CLAIM)},
            tenant_id="t1",
            user_id="u1",
        )


@pytest.mark.parametrize(
    "adapter", [LabJsonInteractionAdapter, SlashCommandInteractionAdapter, TeamsActivityInteractionAdapter]
)
@pytest.mark.parametrize("metadata", [[["workspace_id", "other"]], [["acp.session.v1", True]], "x"])
def test_interaction_adapter_refuses_non_mapping_metadata(adapter: type, metadata: object) -> None:
    payload = {"message": "m", "text": "m", "capability": "c", "metadata": metadata}

    with pytest.raises(UntrustedTaskStateError):
        adapter().to_task(payload, tenant_id="t1", user_id="u1")


@pytest.mark.parametrize("metadata", [[["workspace_id", "other"]], [["acp.session.v1", True]]])
def test_run_bridge_consumer_reads_metadata_as_the_check_does(metadata: object) -> None:
    request = ExecutionRequest(run_id="r1", tenant_id="t1", user_id="u1", input_payload={"metadata": metadata})

    with pytest.raises(UntrustedTaskStateError):
        task_from_execution_request(request)


def test_host_composition_can_still_opt_in_in_process() -> None:
    task = LabJsonInteractionAdapter().to_task(
        {"message": "m", "capability": "c"},
        tenant_id="t1",
        user_id="u1",
    )

    task.metadata[AcpMetadataKey.SESSION_ENABLED.value] = True

    assert acp_session_enabled(SimpleNamespace(metadata=task.metadata))


# --- guard: a new serving route cannot pass request metadata on unchecked -------------------------

_CHECK = "refuse_untrusted_caller_metadata"
# Request types that the runtime builds itself, not HTTP bodies.
_HOST_BUILT_REQUESTS = {"RuntimeRequest", "ExecutionRequest", "AgentRunRequest"}


def _unchecked_reads(source: str) -> list[int]:
    lines: list[int] = []
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        bodies = set()
        for argument in (*function.args.args, *function.args.kwonlyargs):
            name = ast.unparse(argument.annotation) if argument.annotation else ""
            if "Request" in name and name not in _HOST_BUILT_REQUESTS:
                bodies.add(argument.arg)
        allowed: set[int] = set()
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == _CHECK:
                allowed.update(id(child) for argument in node.args for child in ast.walk(argument))
            if isinstance(node, ast.Attribute) and node.attr == "get":
                allowed.add(id(node.value))
        for node in ast.walk(function):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "metadata"
                and isinstance(node.value, ast.Name)
                and node.value.id in bodies
                and id(node) not in allowed
            ):
                lines.append(node.lineno)
    return lines


def test_serving_code_passes_request_metadata_only_through_the_check() -> None:
    files = [
        *_REPO.glob("applications/*/serving/**/*.py"),
        *_REPO.glob("intergrax/applications/**/*.py"),
        *_REPO.glob("intergrax/fastapi_core/**/*.py"),
    ]
    offenders = [
        f"{path.relative_to(_REPO).as_posix()}:{line}"
        for path in files
        for line in _unchecked_reads(path.read_text(encoding="utf-8-sig"))
    ]

    assert files
    assert offenders == []


def test_generated_host_template_checks_request_metadata() -> None:
    source = render_canonical_lab_serving_router_py(
        ScaffoldApplicationNames.resolve("guard_probe", port=8292, route_prefix="/v1/guard_probe")
    )

    assert "metadata=refuse_untrusted_caller_metadata(body.metadata)" in source
    assert "task_metadata_bridge import refuse_untrusted_caller_metadata" in source
    assert _unchecked_reads(source) == []


def test_guard_detects_an_unchecked_route() -> None:
    source = "async def run(body: NewRunRequestV1):\n    return Task(metadata=dict(body.metadata))\n"

    assert _unchecked_reads(source) == [2]
