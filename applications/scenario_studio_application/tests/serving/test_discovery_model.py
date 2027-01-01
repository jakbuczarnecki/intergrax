# © Artur Czarnecki. All rights reserved.

"""Discovery with and without a composed language model, through the API door."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any

import pytest
from agents.scenario_factory.tests.discovery.conftest import ScriptedLLM
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse

from scenario_studio_application.host import language_model
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest
from scenario_studio_application.tests.serving import lifecycle_support as support
from scenario_studio_application.tests.support import FakeIdentityProvider, api_client

pytestmark = pytest.mark.unit

_ONE = '{"assumptions":[{"statement":"Invoices are PDF files.","confidence_bp":6000}]}'


class _UnreachableLLM(ScriptedLLM):
    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        raise ConnectionError("refused")


@pytest.fixture
def studio(tmp_path: Any) -> Iterator[support.Studio]:
    yield support.Studio(tmp_path)


def _compose(studio: support.Studio, llm: ScriptedLLM) -> None:
    studio.client = api_client(replace(studio.ports, discovery_model=llm))


def _answer(studio: support.Studio, shown: dict[str, Any], **changes: Any) -> dict[str, Any]:
    body = {"action": "ANSWER", "question_id": shown["next_question_id"], "answer": "All are matched."} | changes
    return studio.on("sfx.discovery_turn", **body)


def test_a_model_turn_names_the_model_and_its_assumption_waits_for_a_person(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    llm = ScriptedLLM(_ONE)
    _compose(studio, llm)
    shown = studio.on("sfx.discovery_turn", action="START")

    view = _answer(studio, shown)

    assert view["discovery"]["turns"][-1]["model_use"] == {
        "provider": "scripted",
        "model": "scripted",
        "outcome": "PROPOSED",
    }
    interview = studio.on("sfx.read_interview")
    assert [item["statement"] for item in interview["open_assumptions"]] == ["Invoices are PDF files."]
    assert interview["model_assistance"] == {
        "configured": True,
        "provider": "scripted",
        "model": "scripted",
        "configuration_version": None,
    }
    assert len(llm.calls) == 1


@pytest.mark.parametrize(("llm", "outcome"), [(ScriptedLLM("no JSON"), "INVALID_REPLY"), (_UnreachableLLM(), "FAILED")])
def test_the_answer_is_kept_when_the_model_gives_nothing_usable(
    studio: support.Studio, llm: ScriptedLLM, outcome: str
) -> None:
    studio.walk_to("DRAFT")
    _compose(studio, llm)
    shown = studio.on("sfx.discovery_turn", action="START")

    turn = _answer(studio, shown)["discovery"]["turns"][-1]

    assert (turn["answer_text_untrusted"], turn["model_use"]["outcome"]) == ("All are matched.", outcome)


def test_a_skipped_or_refused_answer_asks_no_model(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    llm = ScriptedLLM(_ONE)
    _compose(studio, llm)
    shown = studio.on("sfx.discovery_turn", action="START")

    assert (
        studio.refused(
            "sfx.discovery_turn",
            scenario_id=support.SCENARIO,
            action="ANSWER",
            question_id="q.goals",
            answer="late",
        )
        == "sfx.discovery.stale_question"
    )
    view = _answer(studio, shown, answer=None)

    assert "model_use" not in view["discovery"]["turns"][-1]
    assert llm.calls == []


def test_a_host_without_a_model_says_so_and_records_none(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    shown = studio.on("sfx.discovery_turn", action="START")

    view = _answer(studio, shown)

    assert "model_use" not in view["discovery"]["turns"][-1]
    assert studio.on("sfx.read_interview")["model_assistance"] == {
        "configured": False,
        "provider": None,
        "model": None,
        "configuration_version": None,
    }


def test_the_host_has_no_model_until_the_operator_selects_a_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    monkeypatch.delenv("INTERGRAX_LLM_PROVIDER", raising=False)

    assert language_model.resolve_discovery_model(environment, tenant_id="tenant-a") is None


def test_a_resolved_model_gets_a_call_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    llm = ScriptedLLM()
    monkeypatch.setattr(language_model, "resolve_optional_environment_llm_adapter", lambda *_a, **_k: llm)

    assert language_model.resolve_discovery_model(environment, tenant_id="tenant-a") is llm
    assert llm.call_config.timeout_sec == language_model.CALL_TIMEOUT_SECONDS


def test_the_start_says_that_no_model_is_configured(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("INTERGRAX_LLM_PROVIDER", raising=False)

    create_scenario_studio_application(
        settings=ScenarioStudioApplicationSettings(include_mcp=False, host_tenant_id="tenant-a"),
        identity_provider=FakeIdentityProvider(),
    )

    assert language_model.NOT_CONFIGURED in caplog.text
