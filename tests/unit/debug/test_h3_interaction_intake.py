# © Artur Czarnecki. All rights reserved.

import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient
from intergrax.debug.app import create_debug_app
from intergrax.runtime.interactions.http_intake import parse_inbound_http_body
from intergrax.runtime.interactions.verification.slack_signature import SlackSignatureVerifier
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import TaskState
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

pytestmark = pytest.mark.no_ci


def _signed_slack_body(*, secret: str, payload: dict) -> tuple[bytes, dict[str, str]]:
    body = json.dumps(payload).encode("utf-8")
    timestamp = str(int(time.time()))
    basestring = f"v0:{timestamp}:{body.decode('utf-8')}"
    digest = hmac.new(
        secret.encode("utf-8"),
        basestring.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    headers = {
        "Content-Type": "application/json",
        "X-Slack-Request-Timestamp": timestamp,
        "X-Slack-Signature": f"v0={digest}",
    }
    return body, headers


@pytest.mark.unit
@pytest.mark.gate
def test_parse_inbound_form_body():
    body = b"command=%2Fintergrax&text=echo.basic+hello&user_id=U1&team_id=T1"
    payload = parse_inbound_http_body(
        content_type="application/x-www-form-urlencoded",
        body=body,
    )
    assert payload["command"] == "/intergrax"
    assert payload["text"] == "echo.basic hello"
    assert payload["team_id"] == "T1"


@pytest.mark.unit
@pytest.mark.gate
def test_slack_signature_verifier_disabled_by_default():
    verifier = SlackSignatureVerifier(signing_secret="secret", enabled=False)
    verifier.verify(headers={}, body=b"{}")


@pytest.mark.unit
@pytest.mark.gate
def test_slack_signature_verifier_rejects_invalid_signature():
    verifier = SlackSignatureVerifier(signing_secret="secret", enabled=True)
    with pytest.raises(ValueError, match="invalid Slack signature"):
        verifier.verify(
            headers={
                "X-Slack-Request-Timestamp": str(int(time.time())),
                "X-Slack-Signature": "v0=deadbeef",
            },
            body=b'{"text":"x"}',
        )


@pytest.mark.unit
@pytest.mark.gate
def test_debug_interaction_intake_json_only():
    registry = AgentRegistry()
    registry.register(
        UaepPipelineStubAgent(
            agent_id="echo",
            capability="echo.basic",
            prefix="echo",
            description="echo stub for interaction intake",
        )
    )
    app = create_debug_app(registry=registry, workspace_id="w1")
    with TestClient(app) as client:
        response = client.post(
            "/debug/interactions/intake",
            params={"tenant": "t1", "execute": "false"},
            json={
                "command": "/intergrax",
                "text": "echo.basic hello lab",
                "user_id": "U1",
                "team_id": "T1",
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["capability"] == "echo.basic"
    assert body["message"] == "hello lab"
    assert body["interaction_channel"] == "slack"
    assert body["executed"] is False


@pytest.mark.unit
@pytest.mark.gate
def test_debug_interaction_intake_form_execute():
    registry = AgentRegistry()
    registry.register(
        UaepPipelineStubAgent(
            agent_id="echo",
            capability="echo.basic",
            prefix="echo",
            description="echo stub for interaction intake",
        )
    )
    app = create_debug_app(registry=registry, workspace_id="w1")
    with TestClient(app) as client:
        response = client.post(
            "/debug/interactions/intake",
            params={"tenant": "fallback", "execute": "true"},
            data={
                "command": "/intergrax",
                "text": "echo.basic run via form",
                "user_id": "U9",
                "team_id": "T9",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["executed"] is True
    assert body["state"] == TaskState.COMPLETED.value
    assert "run via form" in (body["answer"] or "")


@pytest.mark.unit
@pytest.mark.gate
def test_debug_interaction_intake_not_configured():
    app = create_debug_app()
    with TestClient(app) as client:
        response = client.post(
            "/debug/interactions/intake",
            json={"message": "x", "capability": "echo.basic"},
        )
    assert response.status_code == 503


@pytest.mark.unit
@pytest.mark.gate
def test_debug_interaction_intake_with_verifier():
    registry = AgentRegistry()
    registry.register(
        UaepPipelineStubAgent(
            agent_id="echo",
            capability="echo.basic",
            prefix="echo",
            description="echo stub for interaction intake",
        )
    )
    secret = "test_signing_secret"
    verifier = SlackSignatureVerifier(signing_secret=secret, enabled=True)
    from intergrax.runtime.interactions.intake_service import InteractionIntakeService
    from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
    from intergrax.runtime.nexus.nexus_loop import NexusLoop
    from testing_support.nexus_host_task_execution import (
        build_certified_internal_test_host_task_execution,
    )

    loop = NexusLoop(registry, production_mode=False)
    service = InteractionIntakeService(
        task_executor=HostTaskExecutionExecutor(build_certified_internal_test_host_task_execution(loop)),
        verifier=verifier,
    )
    app = create_debug_app(registry=registry, interaction_service=service, nexus_loop=loop)

    payload = {
        "command": "/intergrax",
        "text": "echo.basic signed request",
        "user_id": "U1",
        "team_id": "T1",
    }
    body, headers = _signed_slack_body(secret=secret, payload=payload)
    with TestClient(app) as client:
        ok = client.post(
            "/debug/interactions/intake",
            params={"execute": "true", "tenant": "T1"},
            content=body,
            headers=headers,
        )
        bad = client.post(
            "/debug/interactions/intake",
            params={"tenant": "T1"},
            content=body,
            headers={"Content-Type": "application/json", "X-Slack-Signature": "v0=bad"},
        )
    assert ok.status_code == 200
    assert ok.json()["state"] == TaskState.COMPLETED.value
    assert bad.status_code == 401
