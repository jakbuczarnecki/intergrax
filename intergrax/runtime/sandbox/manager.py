# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Lifecycle manager for active sandbox sessions."""

from __future__ import annotations

import os
from pathlib import Path

from intergrax.runtime.sandbox.session import SandboxSession, tenant_directory_name

ENV_SANDBOX_ROOT = "INTERGRAX_SANDBOX_ROOT"
DEFAULT_SANDBOX_ROOT = Path("build") / "sandbox_sessions"


def resolve_sandbox_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    env = os.environ.get(ENV_SANDBOX_ROOT, "").strip()
    if env:
        return Path(env)
    return DEFAULT_SANDBOX_ROOT


class SandboxSessionManager:
    """Creates, tracks, and disposes sandbox sessions per tenant/task."""

    def __init__(self, *, root: Path | None = None) -> None:
        self._root = resolve_sandbox_root(root)
        self._root.mkdir(parents=True, exist_ok=True)
        # Keyed by session id and by (tenant_id, task_id); a joined string would be ambiguous.
        self._active: dict[str | tuple[str, str], SandboxSession] = {}

    @property
    def root(self) -> Path:
        return self._root

    def open_or_create(self, *, tenant_id: str, task_id: str) -> SandboxSession:
        key = (tenant_id, task_id)
        existing = self._active.get(key)
        if existing is not None and existing.exists_on_disk():
            return existing

        session = SandboxSession.create(
            self._root,
            tenant_id=tenant_id,
            task_id=task_id,
        )
        self._active[key] = session
        self._active[session.session_id] = session
        return session

    def get(self, session_id: str) -> SandboxSession | None:
        return self._active.get(session_id)

    def resolve_session(
        self,
        *,
        session_id: str,
        tenant_id: str,
        task_id: str,
    ) -> SandboxSession | None:
        """Reattach an on-disk session or return the active handle (fail closed on mismatch)."""
        sid = session_id.strip()
        if not sid:
            return None
        existing = self._active.get(sid)
        if existing is not None:
            if existing.session_id != sid or existing.tenant_id != tenant_id or existing.task_id != task_id:
                return None
            if existing.exists_on_disk():
                return existing
            return None
        root = self._root / tenant_directory_name(tenant_id) / task_id / sid
        if not root.is_dir():
            return None
        session = SandboxSession(
            session_id=sid,
            root=root,
            tenant_id=tenant_id,
            task_id=task_id,
            created_at_utc="reattached",
        )
        self._active[sid] = session
        self._active[(tenant_id, task_id)] = session
        return session

    def cleanup(self, session_id: str) -> bool:
        session = self._active.pop(session_id, None)
        if session is None:
            return False
        self._active.pop((session.tenant_id, session.task_id), None)
        session.cleanup()
        return True

    def cleanup_for_task(self, *, tenant_id: str, task_id: str) -> bool:
        session = self._active.pop((tenant_id, task_id), None)
        if session is None:
            return False
        self._active.pop(session.session_id, None)
        session.cleanup()
        return True

    @property
    def active_count(self) -> int:
        """Number of distinct active sessions (dedupes (tenant, task) and id keys)."""
        return len({id(session) for session in self._active.values()})

    def dispose_all_active(self) -> int:
        """Dispose every tracked session — host shutdown / lifespan teardown."""
        seen: set[int] = set()
        disposed = 0
        for session in list(self._active.values()):
            token = id(session)
            if token in seen:
                continue
            seen.add(token)
            session.cleanup()
            disposed += 1
        self._active.clear()
        return disposed
