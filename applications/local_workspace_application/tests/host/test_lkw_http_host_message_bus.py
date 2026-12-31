# © Artur Czarnecki. All rights reserved.

"""The HTTP host publishes to the task topic its own worker consumes (FIXN)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from local_workspace_application.host import message_bus_wiring
from local_workspace_application.host.continuation_state import main as initialize_continuation_state
from local_workspace_application.host.message_bus_wiring import lkw_kafka_task_names
from local_workspace_application.tests.host.test_lkw_background_foreign_tenant import _DurableKV
from local_workspace_application.tests.host.test_lkw_kafka_tenant_isolation import _BUNDLE, _OPENS, _Producer
from local_workspace_application.tests.host.test_strict_host_boot import _boot, strict_configuration
from local_workspace_application.tests.host.test_strict_tenant_routes import _TENANT, _configure_api_key

__all__ = ["strict_configuration"]

pytestmark = pytest.mark.unit

_PROOF = "/v1/local_workspace/proof/background-task"


def test_http_host_publishes_to_the_topic_of_its_tenant(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = _configure_api_key(monkeypatch)
    for name in ("MESSAGE_BUS", "REDIS"):
        monkeypatch.setenv(f"LOCAL_WORKSPACE_ENABLE_{name}", "true")
    producer, kv = _Producer(), _DurableKV()
    for module in (_OPENS, _BUNDLE):
        monkeypatch.setattr(f"{module}.open_kafka_producer", lambda _config, **_k: producer)
    monkeypatch.setattr(f"{_BUNDLE}.open_kafka_consumer", lambda _config, **_k: object())
    monkeypatch.setattr(message_bus_wiring, "create_redis_kv_store", lambda: kv)
    (strict_configuration / "applications" / "local_workspace_application" / "sample_docs").mkdir(parents=True)
    assert initialize_continuation_state(["api"]) == 0

    with TestClient(_boot(), raise_server_exceptions=False) as client:
        response = client.post(f"{_PROOF}/enqueue", headers={"x-api-key": api_key})

    assert response.status_code == 200, response.text
    topic = lkw_kafka_task_names(_TENANT)[0]
    assert [name for name, raw in producer.published if b'"payload_base64"' in raw] == [topic]
