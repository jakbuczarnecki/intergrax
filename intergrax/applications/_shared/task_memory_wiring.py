# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""TaskMemory persistence wiring for Tier-3 applications (Phase Q-M.2, H-APP.4.4)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_TASK_MEMORY_DB,
    resolve_task_memory_db_path,
)
from intergrax.runtime.task_memory.persistence_contract import TaskMemoryPersistence
from intergrax.runtime.task_memory.store import (
    TaskMemoryPersistenceNotConfiguredError,
    resolve_task_memory_persistence,
)


@dataclass(frozen=True)
class TaskMemoryWiring:
    store: TaskMemoryPersistence | None
    db_path: Path | None


def wire_task_memory(
    *,
    db_path: Path | None = None,
    enabled: bool | None = None,
    warn_if_disabled: bool = False,
) -> TaskMemoryWiring:
    """
    Resolve TaskMemory for lab/product hosts.

    Enabled when ``db_path`` is set, ``INTERGRAX_TASK_MEMORY_DB`` is set, or
    ``enabled=True``. Pass ``warn_if_disabled=True`` in harness lab to surface hints.
    """
    if enabled is False:
        if warn_if_disabled:
            resolve_task_memory_persistence(warn_if_disabled=True)
        return TaskMemoryWiring(store=None, db_path=None)
    resolved_path = (
        resolve_task_memory_db_path(db_path)
        if (db_path is not None or os.environ.get(ENV_TASK_MEMORY_DB, "").strip())
        else None
    )
    if enabled is True and resolved_path is None:
        resolved_path = resolve_task_memory_db_path(None)
    store = resolve_task_memory_persistence(
        db_path=resolved_path,
        warn_if_disabled=warn_if_disabled,
    )
    return TaskMemoryWiring(store=store, db_path=resolved_path)


STRICT_TASK_MEMORY_DB_FILENAME = "task_memory.db"


def strict_task_memory_db_path(
    env: ApplicationEnvironmentProfile,
    *,
    explicit: Path | None,
    runtime_events_db_path: Path | None,
) -> Path | None:
    """
    Explicit task memory path of a STRICT host.

    The host's own ``task_memory_db_path`` wins; otherwise the file lives beside the explicit
    ``runtime_events_db_path`` (the layout the scenario baseline already uses for collaborative work).
    Outside STRICT the argument is returned unchanged, so non-strict behaviour is not affected.
    """
    if explicit is not None or env.execution_mode is not ExecutionMode.STRICT:
        return explicit
    if runtime_events_db_path is None:
        return None
    return runtime_events_db_path.parent / STRICT_TASK_MEMORY_DB_FILENAME


def wire_task_memory_from_profile(
    env: ApplicationEnvironmentProfile,
    *,
    db_path: Path | None = None,
    warn_if_disabled: bool = False,
) -> TaskMemoryWiring:
    """
    Unify task memory wiring under environment memory profile (H-APP.4.4).

    A STRICT host whose profile disables every memory kind passes ``enabled=False``: the ambient
    ``INTERGRAX_TASK_MEMORY_DB`` variable must not re-enable what the profile turned off. LAB keeps
    ``None`` (environment-controlled).

    A STRICT host that keeps task memory enabled must name its ``db_path``: the ambient
    ``INTERGRAX_TASK_MEMORY_DB`` variable and the default path never select strict persistence
    (:class:`TaskMemoryPersistenceNotConfiguredError` otherwise).
    """
    memory = env.memory_profile
    enabled = (
        memory.enable_task_memory
        or memory.enable_user_memory
        or memory.enable_org_memory
        or memory.enable_long_term_memory
    )
    strict = env.execution_mode is ExecutionMode.STRICT
    if strict and enabled and db_path is None:
        raise TaskMemoryPersistenceNotConfiguredError(
            "STRICT task memory requires an explicit db_path; the ambient environment variable and the "
            "default path are not used.",
        )
    disabled_value = False if strict else None
    return wire_task_memory(
        db_path=db_path,
        enabled=True if enabled else disabled_value,
        warn_if_disabled=warn_if_disabled,
    )
