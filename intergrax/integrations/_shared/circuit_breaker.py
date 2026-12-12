# © Artur Czarnecki. All rights reserved.

"""Shared circuit breaker for integration adapter calls (Phase W-OPS.2)."""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import Enum
from typing import TypeVar

from intergrax.integrations.contracts.base import IntegrationDependencyError
from intergrax.integrations.contracts.circuit_breaker import (
    IntegrationCircuitBreakerConfig,
    IntegrationCircuitBreakerPort,
)

T = TypeVar("T")


class CircuitState(str, Enum):  # noqa: UP042 - str() of the value is part of the health output
    CLOSED = "closed"
    OPEN = "open"


class IntegrationCircuitBreaker:
    """
    In-process circuit breaker for a single integration backend.

    Opens after ``failure_threshold`` consecutive failures; half-open after recovery timeout.
    """

    def __init__(self, name: str, config: IntegrationCircuitBreakerConfig | None = None) -> None:
        self._name = name
        self._config = config or IntegrationCircuitBreakerConfig()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at_monotonic: float | None = None

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def name(self) -> str:
        return self._name

    def call(self, operation: Callable[[], T]) -> T:
        self._maybe_transition_to_half_open()
        if self._state == CircuitState.OPEN:
            raise IntegrationDependencyError(
                f"Integration circuit '{self._name}' is open",
                integration_name=self._name,
            )
        try:
            result = operation()
        except IntegrationDependencyError:
            raise
        except Exception as exc:
            self._record_failure()
            raise IntegrationDependencyError(
                f"Integration '{self._name}' call failed: {exc}",
                integration_name=self._name,
            ) from exc
        self._failure_count = 0
        return result

    def _maybe_transition_to_half_open(self) -> None:
        if self._state != CircuitState.OPEN or self._opened_at_monotonic is None:
            return
        elapsed = time.monotonic() - self._opened_at_monotonic
        if elapsed >= self._config.recovery_timeout_seconds:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at_monotonic = None

    def _record_failure(self) -> None:
        self._failure_count += 1
        if self._failure_count >= self._config.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at_monotonic = time.monotonic()


__all__ = [
    "CircuitState",
    "IntegrationCircuitBreaker",
    "IntegrationCircuitBreakerConfig",
]


def create_integration_circuit_breaker(
    name: str,
    config: IntegrationCircuitBreakerConfig | None = None,
) -> IntegrationCircuitBreakerPort:
    """Materialize the canonical integration circuit breaker for cross-domain consumers."""
    return IntegrationCircuitBreaker(name, config)
