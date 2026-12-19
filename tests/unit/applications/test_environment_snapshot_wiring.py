# © Artur Czarnecki. All rights reserved.

"""APP-EVOL-1 — EnvironmentSnapshot capture on task intake."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.environment_snapshot_wiring import (
    capture_environment_snapshot,
    compute_profile_snapshot_id,
)
from intergrax.applications._shared.harness_host_composition import (
    resolve_harness_host_lifecycle_hook_coordinator,
    resolve_harness_host_middleware_pipeline,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.production_platform_persistence import (
    build_reference_production_platform_persistence,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_snapshot import ENV_SNAPSHOT_RUNTIME_KEY
from intergrax.applications.contracts.environment_state import (
    APP_ENV_STATE_RUNTIME_KEY,
    ApplicationEnvironmentState,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.governance.orchestration_decision_bound_effect_composition import (
    lab_orchestration_decision_requirement_policy,
)
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import canonical_governed_execution_scope
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)
from tests.unit.applications.ac3_projection_helpers import build_test_registry_projection

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


def test_capture_environment_snapshot_is_deterministic() -> None:
    manifest = ApplicationManifest.lab(
        app_id="snapshot_deterministic",
        name="Snapshot Deterministic",
        route_prefix="/v1/snapshot_deterministic",
        env_prefix="SNAPSHOT_DETERMINISTIC_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="snapshot_deterministic.lab")
    first = capture_environment_snapshot(manifest, environment)
    second = capture_environment_snapshot(manifest, environment)
    assert first.snapshot_id == second.snapshot_id
    assert first.profile_snapshot_id == second.profile_snapshot_id
    assert first.profile_snapshot_id.startswith("prof_")
    assert first.snapshot_id.startswith("envsnap_")


def test_profile_snapshot_id_changes_when_profile_changes() -> None:
    base = ApplicationEnvironmentProfile.lab_defaults(profile_id="snapshot_profile_delta.lab")
    mutated = base.model_copy(update={"spec_version": "1.0.1"})
    assert compute_profile_snapshot_id(base) != compute_profile_snapshot_id(mutated)


def test_build_harness_host_runtime_mounts_snapshot_middleware() -> None:
    manifest = ApplicationManifest.lab(
        app_id="snapshot_middleware_wiring",
        name="Snapshot Middleware Wiring",
        route_prefix="/v1/snapshot_middleware_wiring",
        env_prefix="SNAPSHOT_MIDDLEWARE_WIRING_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="snapshot_middleware_wiring.lab")
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        use_in_memory_trace=True,
    )
    pipeline = resolve_harness_host_middleware_pipeline(runtime)
    assert isinstance(pipeline, MiddlewarePipeline)
    names = [mw.name for mw in pipeline._middleware]  # noqa: SLF001
    assert "environment_snapshot" in names
    assert names.index("environment_snapshot") < names.index("application_environment_state")


@pytest.mark.asyncio
async def test_strict_intake_records_profile_snapshot_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    manifest = ApplicationManifest.lab(
        app_id="snapshot_strict_intake",
        name="Snapshot Strict Intake",
        route_prefix="/v1/snapshot_strict_intake",
        env_prefix="SNAPSHOT_STRICT_INTAKE_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(
        profile_id="snapshot_strict_intake.lab",
    )
    # STRICT stays; the intake path under test needs no RAG, websearch or tenant-scoped memory bindings.
    environment = environment.model_copy(
        update={
            "execution_mode": ExecutionMode.STRICT,
            "context_profile": environment.context_profile.model_copy(
                update={"enable_rag": False, "enable_websearch": False},
            ),
            "memory_profile": environment.memory_profile.model_copy(
                update={
                    "enable_user_memory": False,
                    "enable_org_memory": False,
                    "enable_long_term_memory": False,
                },
            ),
        },
    )
    platform = build_reference_production_platform_persistence(db_path=tmp_path / "platform-kv.db")
    environment = resolve_reference_production_strict_host_environment(environment)
    environment = environment.model_copy(
        update={
            "orchestration_profile": environment.orchestration_profile.model_copy(
                update={"max_parallel_nodes": 2, "max_inflight_nodes": 2},
            ),
            "reliability_profile": environment.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(
                        "snapshot-strict-tool",
                    ),
                },
            ),
        },
    )
    continuation_store = open_production_execution_continuation_state_store(
        tmp_path / "continuation.state",
        missing_file_policy="empty",
    )
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        tenant_id=manifest.app_id,
        disable_human_decision_persistence=True,
        execution_continuation_state_store=continuation_store,
        orchestration_decision_requirement_policy=lab_orchestration_decision_requirement_policy(),
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "runtime-events.db",
        registry_projection=build_test_registry_projection(
            manifest,
            environment,
            builders={EchoAgent: lambda _ctx, _binding: EchoAgent()},
            revision_id="snapshot-strict-rev",
        ),
        key_value_cache=platform.kv_store,
        document_store=platform.document_store,
    )
    task = Task(
        task_id="task_" + "1" * 32,
        tenant_id="tenant-test",
        user_id="user-test",
        message="strict intake",
        context=TaskContext(capability="echo.basic"),
    )
    coordinator = resolve_harness_host_lifecycle_hook_coordinator(runtime)  # noqa: SLF001
    with canonical_governed_execution_scope("snapshot_strict_run"):
        await coordinator.before(
            HookPoint.BEFORE_TASK_INTAKE,
            task,
            phase=ExecutionPhase.INTAKE,
        )

    snapshot = task.metadata.get(ENV_SNAPSHOT_RUNTIME_KEY)
    assert isinstance(snapshot, dict)
    assert snapshot["profile_snapshot_id"].startswith("prof_")

    env_state = ApplicationEnvironmentState.model_validate(task.metadata[APP_ENV_STATE_RUNTIME_KEY])
    assert env_state.profile_snapshot_id == snapshot["profile_snapshot_id"]
    assert env_state.profile_snapshot_id != environment.profile_id
