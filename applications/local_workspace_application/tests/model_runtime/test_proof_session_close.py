"""A closed proof session releases the dependency admission thread of its harness runtime (T-IGX-374-A)."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.tools.providers.hitl.bundle import HITL_TOOL_IDS
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)

from echo.echo_agent import EchoAgent
from local_workspace_application.model_runtime_proof.runtime import ProofRuntimeSession

pytestmark = pytest.mark.unit


def _admission_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "dependency-admission-boundary"}


def test_session_close_releases_the_admission_thread() -> None:
    manifest = ApplicationManifest.lab(
        app_id="t_igx_374",
        name="T-IGX-374",
        route_prefix="/v1/t_igx_374",
        env_prefix="T_IGX_374_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="t_igx_374.lab")
    environment = environment.model_copy(
        update={
            "reliability_profile": environment.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(
                        HITL_TOOL_IDS[0],
                    ),
                },
            ),
        },
    )
    before = _admission_threads()
    harness_runtime = build_harness_host_runtime(manifest, environment, use_in_memory_trace=True)
    session = ProofRuntimeSession(
        provider=None,
        settings=MagicMock(),
        app=MagicMock(),
        client=MagicMock(),
        repository=MagicMock(),
        task_executor=MagicMock(),
        ask_service=MagicMock(),
        llm_adapter=None,
        harness_runtime=harness_runtime,
        sync_runtime=MagicMock(),
        wiring_context=MagicMock(),
        embedding_manager=None,
        previous_env={},
    )
    try:
        assert _admission_threads() - before
        session.close()
        assert _admission_threads() == before
    finally:
        # A leak must fail the test, not keep the pytest process alive afterwards.
        harness_runtime.close()
