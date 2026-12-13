# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Narrow port recording applied Skill host lifecycle handoff operations (idempotent replay)."""

from __future__ import annotations

import threading
from typing import Protocol


class SkillHandoffOperationStore(Protocol):
    """Records which handoff operations a host profile already applied.

    Keys are scoped by host profile, so two hosts sharing one store do not collide. A durable
    implementation lets a restarted service recognise a replayed operation; this port adds no backend.
    """

    def contains(self, host_profile_id: str, operation_id: str) -> bool:
        """True when ``operation_id`` was recorded for ``host_profile_id``."""
        ...

    def record(self, host_profile_id: str, operation_id: str) -> None:
        """Record ``operation_id`` for ``host_profile_id`` (idempotent)."""
        ...


class InMemorySkillHandoffOperationStore:
    """Process-local default: one instance per service keeps today's isolation."""

    __slots__ = ("_lock", "_recorded")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recorded: set[tuple[str, str]] = set()

    def contains(self, host_profile_id: str, operation_id: str) -> bool:
        with self._lock:
            return (host_profile_id, operation_id) in self._recorded

    def record(self, host_profile_id: str, operation_id: str) -> None:
        with self._lock:
            self._recorded.add((host_profile_id, operation_id))
