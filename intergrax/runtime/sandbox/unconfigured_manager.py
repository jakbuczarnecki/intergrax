# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Refusing stand-in for a sandbox manager that the strict posture was never given (EDER-F-0141 leg b)."""

from __future__ import annotations

from pathlib import Path

from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.sandbox.session import SandboxSession


class SandboxManagerNotConfiguredError(RuntimeError):
    """A strict-posture run needed sandbox isolation but no explicit sandbox manager was supplied."""


_MESSAGE = "production_mode requires an explicit sandbox_manager; none was supplied"


class UnconfiguredSandboxSessionManager(SandboxSessionManager):
    """Creates nothing on disk and refuses every use: the strict posture never defaults a manager."""

    def __init__(self) -> None:
        self._active = {}

    @property
    def root(self) -> Path:
        raise SandboxManagerNotConfiguredError(_MESSAGE)

    def open_or_create(self, *, tenant_id: str, task_id: str) -> SandboxSession:
        raise SandboxManagerNotConfiguredError(_MESSAGE)

    def get(self, session_id: str) -> SandboxSession | None:
        raise SandboxManagerNotConfiguredError(_MESSAGE)

    def resolve_session(self, *, session_id: str, tenant_id: str, task_id: str) -> SandboxSession | None:
        raise SandboxManagerNotConfiguredError(_MESSAGE)

    def cleanup(self, session_id: str) -> bool:
        raise SandboxManagerNotConfiguredError(_MESSAGE)

    def cleanup_for_task(self, *, tenant_id: str, task_id: str) -> bool:
        raise SandboxManagerNotConfiguredError(_MESSAGE)

    def dispose_all_active(self) -> int:
        return 0
