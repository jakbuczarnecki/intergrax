# © Artur Czarnecki. All rights reserved.

"""The task topic created ahead of the first publish is the one the bus publishes to."""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import Future
from types import ModuleType, SimpleNamespace

import pytest

from local_workspace_application.host.message_bus_wiring import lkw_kafka_task_names

pytestmark = pytest.mark.unit

_TOPIC_MODULE = "intergrax.queueing.providers.kafka.confluent_kafka_topic"
_SETUP_MODULE = "local_workspace_application.host.kafka_topic_setup"


class _KafkaError:
    TOPIC_ALREADY_EXISTS = 36
    TOPIC_AUTHORIZATION_FAILED = 29

    def __init__(self, code: int) -> None:
        self._code = code

    def code(self) -> int:
        return self._code


class _KafkaException(Exception):
    pass


class _NewTopic:
    def __init__(self, topic: str, *, num_partitions: int, replication_factor: int) -> None:
        self.topic = topic
        self.num_partitions = num_partitions
        self.replication_factor = replication_factor


class _Admin:
    def __init__(self, error: int | None) -> None:
        self.created: list[tuple[str, int]] = []
        self.replication: list[int] = []
        self.existing_partitions = 1
        self._error = error

    def list_topics(self, *, topic: str, **_kwargs: object) -> SimpleNamespace:
        partitions = dict.fromkeys(range(self.existing_partitions))
        return SimpleNamespace(topics={topic: SimpleNamespace(partitions=partitions)})

    def create_topics(self, topics: list[_NewTopic], **_kwargs: object) -> dict[str, Future]:
        result: Future = Future()
        if self._error is None:
            result.set_result(None)
        else:
            result.set_exception(_KafkaException(_KafkaError(self._error)))
        self.created.extend((topic.topic, topic.num_partitions) for topic in topics)
        self.replication.extend(topic.replication_factor for topic in topics)
        return {topic.topic: result for topic in topics}


def _setup(monkeypatch: pytest.MonkeyPatch, admin: _Admin) -> ModuleType:
    """Import the setup step over a stand-in Kafka client."""
    client = ModuleType("confluent_kafka")
    client.KafkaError = _KafkaError  # type: ignore[attr-defined]
    client.KafkaException = _KafkaException  # type: ignore[attr-defined]
    admin_client = ModuleType("confluent_kafka.admin")
    admin_client.AdminClient = lambda _config: admin  # type: ignore[attr-defined]
    admin_client.NewTopic = _NewTopic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "confluent_kafka", client)
    monkeypatch.setitem(sys.modules, "confluent_kafka.admin", admin_client)
    for name in (_TOPIC_MODULE, _SETUP_MODULE):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(_SETUP_MODULE)


@pytest.mark.parametrize("error", [None, _KafkaError.TOPIC_ALREADY_EXISTS])
def test_setup_creates_the_single_partition_topic_of_the_host_tenant(
    monkeypatch: pytest.MonkeyPatch, error: int | None
) -> None:
    admin = _Admin(error)
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", "host-tenant")
    monkeypatch.setenv("INTERGRAX_KAFKA_TOPIC", "operator.tasks")

    assert _setup(monkeypatch, admin).main() == 0

    assert admin.created == [(lkw_kafka_task_names("host-tenant")[0], 1)]
    assert admin.created[0][0].startswith("operator.tasks.host-tenant-")


def test_setup_fails_when_the_broker_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", "host-tenant")
    setup = _setup(monkeypatch, _Admin(_KafkaError.TOPIC_AUTHORIZATION_FAILED))

    with pytest.raises(_KafkaException):
        setup.main()


@pytest.mark.parametrize(("configured", "replication"), [(None, -1), ("3", 3)])
def test_setup_takes_the_replication_factor_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, configured: str | None, replication: int
) -> None:
    admin = _Admin(None)
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", "host-tenant")
    if configured is None:
        monkeypatch.delenv("INTERGRAX_KAFKA_TOPIC_REPLICATION_FACTOR", raising=False)
    else:
        monkeypatch.setenv("INTERGRAX_KAFKA_TOPIC_REPLICATION_FACTOR", configured)

    assert _setup(monkeypatch, admin).main() == 0

    assert admin.replication == [replication]


def test_setup_warns_about_an_existing_topic_with_other_partitions(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    admin = _Admin(_KafkaError.TOPIC_ALREADY_EXISTS)
    admin.existing_partitions = 3
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", "host-tenant")

    assert _setup(monkeypatch, admin).main() == 0

    assert "with 3 partition(s), not 1" in caplog.text
