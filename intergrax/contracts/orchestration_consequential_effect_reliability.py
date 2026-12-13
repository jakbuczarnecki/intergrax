# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Post-admission reliability for orchestration consequential physical effects (GR-10-R13)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Protocol, TypeVar

T = TypeVar("T")


class OrchestrationConsequentialEffectReliabilityOutcome(StrEnum):
    """Typed reliability classification after Governance admission — not permission."""

    SUCCEEDED = "SUCCEEDED"
    DEFINITIVE_FAILURE = "DEFINITIVE_FAILURE"
    UNKNOWN = "UNKNOWN"


class OrchestrationConsequentialEffectReliabilityPort(Protocol):
    """Canonical boundary between Governance ALLOW and provider/slot physical effect.

    Post-``DISPATCH_ATTEMPTED``, untyped callback failures are uncertain (UNKNOWN) unless the
    adapter raises a typed definitive-failure signal; orchestration does not map exception types
    to provider certainty.
    """

    async def execute_admitted_effect(
        self,
        *,
        slot_id: str,
        operation_id: str,
        idempotency_key: str,
        execute: Callable[[], Awaitable[T]],
        legacy_idempotency_keys: tuple[str, ...] = (),
    ) -> T:
        """Run one admitted consequential effect with durable intent and classified outcome.

        ``legacy_idempotency_keys`` are keys under which the same effect may have been recorded
        before the key changed; an intent or outcome found under one of them counts as already
        recorded (the effect must not run a second time).
        """


__all__ = [
    "OrchestrationConsequentialEffectReliabilityOutcome",
    "OrchestrationConsequentialEffectReliabilityPort",
]
