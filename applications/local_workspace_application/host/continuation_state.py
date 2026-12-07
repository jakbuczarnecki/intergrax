# © Artur Czarnecki. All rights reserved.

"""Per-process durable execution continuation state for the LKW API host and background worker.

Each process owns one single-writer state file. The files are created only by the explicit
``python -m local_workspace_application.host.continuation_state`` step; a host refuses to start
when its file is not configured or not initialized. Neither process resumes the other's
continuations: both runtimes are composed without a shared task checkpoint store.
"""

from __future__ import annotations

import sys
from enum import StrEnum
from pathlib import Path

from intergrax.applications._shared.production_execution_continuation_store import (
    SerializedSealExecutionContinuationStateStore,
    initialize_production_execution_continuation_state_file,
    open_production_execution_continuation_state_store,
)

from local_workspace_application.host.settings import LocalWorkspaceBackendSettings


class LocalWorkspaceContinuationRole(StrEnum):
    API = "api"
    WORKER = "worker"


class LocalWorkspaceContinuationStateError(RuntimeError):
    """The process continuation state file is not configured unambiguously."""


def resolve_local_workspace_continuation_state_file(
    settings: LocalWorkspaceBackendSettings,
    role: LocalWorkspaceContinuationRole,
) -> Path:
    api = settings.api_continuation_state_file.strip()
    worker = settings.worker_continuation_state_file.strip()
    configured = api if role is LocalWorkspaceContinuationRole.API else worker
    if not configured:
        raise LocalWorkspaceContinuationStateError(f"local_workspace_{role.value}_continuation_state_file_missing")
    if api and worker and Path(api).resolve() == Path(worker).resolve():
        raise LocalWorkspaceContinuationStateError("local_workspace_continuation_state_file_shared")
    return Path(configured)


def open_local_workspace_continuation_state_store(
    settings: LocalWorkspaceBackendSettings,
    role: LocalWorkspaceContinuationRole,
) -> SerializedSealExecutionContinuationStateStore:
    path = resolve_local_workspace_continuation_state_file(settings, role)
    if not path.is_file():
        raise LocalWorkspaceContinuationStateError(
            f"local_workspace_{role.value}_continuation_state_file_not_initialized"
        )
    return open_production_execution_continuation_state_store(path)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1 or arguments[0] not in {role.value for role in LocalWorkspaceContinuationRole}:
        print("usage: python -m local_workspace_application.host.continuation_state api|worker", file=sys.stderr)
        return 2
    path = resolve_local_workspace_continuation_state_file(
        LocalWorkspaceBackendSettings.from_env(),
        LocalWorkspaceContinuationRole(arguments[0]),
    )
    initialize_production_execution_continuation_state_file(path)
    print(f"initialized {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
