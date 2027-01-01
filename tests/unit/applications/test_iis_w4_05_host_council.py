# © Artur Czarnecki. All rights reserved.

"""A host opts into the Council through the shared composition; none by default (IIS-W4-05)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.decision_wiring import ApplicationCouncil, compose_application_council
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.applications._shared.profile_resolution.execution_pinning import (
    pin_effective_profile_revision_for_execution,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.council_strategy import CouncilResolutionDisposition
from intergrax.contracts.execution_identity import require_active_execution_id
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.execution.artifact_receipt_composition import artifact_evidence_admission
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from testing_support.builder import FakeLLMAdapter
from testing_support.graph_execution_context import bound_graph_execution_context
from testing_support.inference_governance_wiring import (
    bind_test_inference_governance_identity,
    reset_test_inference_governance_identity,
)
from tests.unit.runtime.execution.test_council_deliberation import (
    _deliberation_input,
    _two_participant_strategy,
)

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


class _AnsweringAdapter(FakeLLMAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def supports_structured_output(self) -> bool:
        return True

    def generate_structured(self, messages: Sequence[ChatMessage], output_model: type, **kwargs: object) -> object:
        self.calls += 1
        scripted = output_model.model_validate({"answer": "contain", "cited_evidence": []})
        return FakeLLMAdapter(fake_structured_data=scripted).generate_structured(messages, output_model)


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


def _host_with_strategy(tmp_path: Path, **council_options: object) -> HarnessHostRuntime:
    return build_harness_host_runtime(
        ApplicationManifest.lab(
            app_id="council_host",
            name="Council Host",
            route_prefix="/v1/council_host",
            env_prefix="COUNCIL_HOST_",
            agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
        ),
        ApplicationEnvironmentProfile.lab_defaults(profile_id="council_host"),
        tenant_id="tenant-a",
        trace_db_path=tmp_path / "trace.sqlite",
        runtime_events_db_path=tmp_path / "events.sqlite",
        **council_options,
    )


@pytest.mark.asyncio
async def test_a_host_declares_a_working_council_from_a_strategy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    declared: list[ApplicationCouncil] = []
    monkeypatch.setattr(NexusLoop, "apply_graph_council", lambda self, value: declared.append(value))
    adapter = _AnsweringAdapter()

    runtime = _host_with_strategy(tmp_path, council_strategy=_two_participant_strategy(), llm_adapter=adapter)
    token = bind_test_inference_governance_identity()
    try:
        with bound_graph_execution_context():
            # A host run pins its root; a participant inherits that pin.
            assert runtime.effective_profile_revision is not None
            assert runtime.effective_profile_pinning_store is not None
            pin_effective_profile_revision_for_execution(
                revision=runtime.effective_profile_revision,
                tenant_id="tenant-a",
                execution_id=require_active_execution_id(),
                pinning_store=runtime.effective_profile_pinning_store,
            )
            result = await declared[0](
                deliberation_input=replace(_deliberation_input(), output_type=AgentExecutionResult),
            )
    finally:
        reset_test_inference_governance_identity(token)
        runtime.close()

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert adapter.calls == 2


@pytest.mark.parametrize(
    "council_options",
    [
        {"council_strategy": _two_participant_strategy()},
        {"council_escalation_authority": "incident commander"},
        {"council_strategy": _two_participant_strategy(), "llm_adapter": FakeLLMAdapter()},
    ],
    ids=["no_adapter", "option_without_strategy", "no_structured_output"],
)
def test_a_council_the_host_cannot_run_is_refused(tmp_path: Path, council_options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="(?i)council"):
        _host_with_strategy(tmp_path, **council_options).close()
