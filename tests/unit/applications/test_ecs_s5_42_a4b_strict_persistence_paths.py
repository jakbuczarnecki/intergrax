# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-A4B part 2 (EQOA-A4-015 rows 8 and 46, option B, OPD-08).

A STRICT host names its task memory and runtime event paths. The ambient environment variables and
the default paths never select strict persistence; without a path the wiring refuses with the typed
error. Non-strict behaviour is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.observability_wiring import wire_application_observability
from intergrax.applications._shared.task_memory_wiring import (
    strict_task_memory_db_path,
    wire_task_memory_from_profile,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_RUNTIME_EVENTS_DB,
    ENV_TASK_MEMORY_DB,
)
from intergrax.runtime.events.store import RuntimeEventPersistenceNotConfiguredError
from intergrax.runtime.task_memory.store import TaskMemoryPersistenceNotConfiguredError

pytestmark = [pytest.mark.unit]


def _strict_env(*, task_memory: bool = True) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="ecs.s5.42.a4b")
    env.execution_mode = ExecutionMode.STRICT
    memory = env.memory_profile
    memory.enable_task_memory = task_memory
    memory.enable_user_memory = False
    memory.enable_org_memory = False
    memory.enable_long_term_memory = False
    return env


def test_strict_task_memory_without_path_is_refused_even_with_env_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ambient = tmp_path / "ambient_task_memory.db"
    monkeypatch.setenv(ENV_TASK_MEMORY_DB, str(ambient))
    with pytest.raises(TaskMemoryPersistenceNotConfiguredError):
        wire_task_memory_from_profile(_strict_env())
    assert not ambient.exists()


def test_strict_task_memory_without_path_is_refused_without_env_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_TASK_MEMORY_DB, raising=False)
    with pytest.raises(TaskMemoryPersistenceNotConfiguredError):
        wire_task_memory_from_profile(_strict_env())


def test_strict_task_memory_with_explicit_path_uses_it_and_ignores_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ambient = tmp_path / "ambient_task_memory.db"
    monkeypatch.setenv(ENV_TASK_MEMORY_DB, str(ambient))
    explicit = tmp_path / "strict" / "task_memory.db"
    wiring = wire_task_memory_from_profile(_strict_env(), db_path=explicit)
    assert wiring.store is not None
    assert wiring.db_path == explicit
    assert not ambient.exists()


def test_strict_task_memory_disabled_by_profile_needs_no_path() -> None:
    wiring = wire_task_memory_from_profile(_strict_env(task_memory=False))
    assert wiring.store is None


def test_non_strict_task_memory_keeps_environment_behaviour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_TASK_MEMORY_DB, raising=False)
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="ecs.s5.42.a4b.lab")
    assert env.execution_mode is not ExecutionMode.STRICT
    env.memory_profile.enable_task_memory = False
    env.memory_profile.enable_user_memory = False
    env.memory_profile.enable_org_memory = False
    env.memory_profile.enable_long_term_memory = False
    assert wire_task_memory_from_profile(env).store is None
    monkeypatch.setenv(ENV_TASK_MEMORY_DB, str(tmp_path / "lab_task_memory.db"))
    assert wire_task_memory_from_profile(env).store is not None


def test_strict_task_memory_path_derives_beside_explicit_runtime_events_path(tmp_path: Path) -> None:
    events = tmp_path / "runtime_events.db"
    env = _strict_env()
    assert strict_task_memory_db_path(env, explicit=None, runtime_events_db_path=events) == (
        tmp_path / "task_memory.db"
    )
    other = tmp_path / "other.db"
    assert strict_task_memory_db_path(env, explicit=other, runtime_events_db_path=events) == other
    assert strict_task_memory_db_path(env, explicit=None, runtime_events_db_path=None) is None
    lab = ApplicationEnvironmentProfile.lab_defaults(profile_id="ecs.s5.42.a4b.lab")
    assert strict_task_memory_db_path(lab, explicit=None, runtime_events_db_path=events) is None


def test_strict_observability_without_events_path_is_refused_even_with_env_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ambient = tmp_path / "ambient_events.db"
    monkeypatch.setenv(ENV_RUNTIME_EVENTS_DB, str(ambient))
    env = _strict_env()
    env.observability_profile = env.observability_profile.model_copy(update={"trace_sqlite_enabled": True})
    with pytest.raises(RuntimeEventPersistenceNotConfiguredError):
        wire_application_observability(env, trace_db_path=tmp_path / "trace.db")
    assert not ambient.exists()


def test_strict_observability_with_explicit_events_path_composes(tmp_path: Path) -> None:
    env = _strict_env()
    wiring = wire_application_observability(
        env,
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "events.db",
    )
    assert wiring.stores.runtime_events_db_path == tmp_path / "events.db"
