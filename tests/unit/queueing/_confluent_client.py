# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Load the Kafka consumer adapter with or without the optional ``confluent_kafka`` client."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

import pytest

_CONSUMER_MODULE = "intergrax.queueing.providers.kafka.confluent_kafka_message_consumer"


class _FakeKafkaError:
    """The part of ``confluent_kafka.KafkaError`` the consumer adapter uses."""

    UNKNOWN_TOPIC_OR_PART = 3
    LEADER_NOT_AVAILABLE = 5
    REQUEST_TIMED_OUT = 7
    NETWORK_EXCEPTION = 13
    COORDINATOR_LOAD_IN_PROGRESS = 14
    COORDINATOR_NOT_AVAILABLE = 15
    NOT_COORDINATOR = 16
    TOPIC_AUTHORIZATION_FAILED = 29
    GROUP_AUTHORIZATION_FAILED = 30
    SASL_AUTHENTICATION_FAILED = 58
    _TRANSPORT = -195
    _ALL_BROKERS_DOWN = -187
    _TIMED_OUT = -185
    _AUTHENTICATION = -169
    _FATAL = -150

    def __init__(self, code: int, reason: str = "", *, fatal: bool = False) -> None:
        self._code = code
        self._fatal = fatal

    def code(self) -> int:
        return self._code

    def name(self) -> str:
        return next(n for n, v in vars(_FakeKafkaError).items() if n.isupper() and v == self._code)

    def fatal(self) -> bool:
        return self._fatal

    def retriable(self) -> bool:
        return False


class _FakeKafkaException(Exception):
    pass


def _fake_client() -> ModuleType:
    module = ModuleType("confluent_kafka")
    module.KafkaError = _FakeKafkaError
    module.KafkaException = _FakeKafkaException
    module.Consumer = object
    module.Message = object
    return module


try:
    client: ModuleType = importlib.import_module("confluent_kafka")
    _INSTALLED = True
except ImportError:
    client = _fake_client()
    _INSTALLED = False


@contextmanager
def consumer_adapter() -> Iterator[ModuleType]:
    """The consumer adapter module; the fake client never outlives the block."""
    if _INSTALLED:
        yield importlib.import_module(_CONSUMER_MODULE)
        return
    package_name, _, attribute = _CONSUMER_MODULE.rpartition(".")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "confluent_kafka", client)
        try:
            yield importlib.import_module(_CONSUMER_MODULE)
        finally:
            sys.modules.pop(_CONSUMER_MODULE, None)
            package = sys.modules[package_name]
            if hasattr(package, attribute):
                delattr(package, attribute)
