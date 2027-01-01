# © Artur Czarnecki. All rights reserved.

"""A host opts into the Council through the shared composition; none by default (IIS-W4-05)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.decision_wiring import ApplicationCouncil, compose_application_council
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.runtime.execution.artifact_receipt_composition import artifact_evidence_admission
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.nexus_loop import NexusLoop

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _stub_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    from testing_support.application_environment_test_support import stub_environment_llm_adapter

    stub_environment_llm_adapter(monkeypatch)


def _declared_councils(monkeypatch: pytest.MonkeyPatch, council: ApplicationCouncil | None) -> list[ApplicationCouncil]:
    declared: list[ApplicationCouncil] = []
    monkeypatch.setattr(NexusLoop, "apply_graph_council", lambda self, value: declared.append(value))
    manifest = ApplicationManifest.lab(
        app_id="council_host",
        name="Council Host",
        route_prefix="/v1/council_host",
        env_prefix="COUNCIL_HOST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    runtime = build_harness_host_runtime(
        manifest,
        ApplicationEnvironmentProfile.lab_defaults(profile_id="council_host"),
        tenant_id="tenant-a",
        use_in_memory_trace=True,
        council=council,
    )
    runtime.close()
    return declared


def test_no_council_unless_the_host_configures_one(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _declared_councils(monkeypatch, None) == []


def test_a_configured_council_reaches_the_plan_graph(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    council = compose_application_council(
        strategy=MagicMock(),
        work_port=MagicMock(),
        concurrent_work_policy=MagicMock(),
        disagreement_analyzer=MagicMock(),
        synthesizer=MagicMock(),
        admit_evidence=artifact_evidence_admission(SQLiteArtifactStore(tmp_path / "artifacts.sqlite")),
    )

    assert _declared_councils(monkeypatch, council) == [council]
