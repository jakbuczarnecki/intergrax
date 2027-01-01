# © Artur Czarnecki. All rights reserved.

"""The admin's Studio of the model configuration tests, with test doubles for the adapter factory and secret store."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from agents.scenario_factory.tests.discovery.conftest import ScriptedLLM
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.llm_profile import LLMProfile
from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug
from intergrax.llm_adapters.contracts.provider_error import (
    LLMProviderError,
)

from scenario_studio_application.tests.serving import lifecycle_support as support
from scenario_studio_application.tests.support import api_client

ADMIN = "user-admin"
ONE_ASSUMPTION = '{"assumptions":[{"statement":"Invoices are PDF files.","confidence_bp":6000}]}'
KEY = "probe-value-of-the-key"


class ModelDouble(ScriptedLLM):
    def __init__(self, provider: str, model: str, failure: type[Exception] | None) -> None:
        super().__init__(ONE_ASSUMPTION)
        self.provider, self.model, self.failure = provider, model, failure

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        if self.failure is not None:
            self.calls.append(list(messages))
            if issubclass(self.failure, LLMProviderError):
                raise self.failure(provider=self.provider, model=self.model, retriable=True)
            raise self.failure(f"echo of {KEY}")
        self.calls.append(list(messages))
        return build_adapter_response(content=ONE_ASSUMPTION, provider=self.provider, model=self.model)


class ModelFactoryDouble:
    """Stands for the platform registry: what it was asked to build, and which models fail."""

    def __init__(self) -> None:
        self.failing: dict[str, type[Exception]] = {}
        self.built: list[tuple[LLMProfile, Mapping[str, str] | None]] = []
        self.models: list[ModelDouble] = []

    def __call__(self, profile: LLMProfile, secrets: Mapping[str, str] | None) -> LLMAdapter:
        self.built.append((profile, secrets))
        provider = llm_provider_slug(profile.provider)
        model = ModelDouble(provider, str(profile.model), self.failing.get(str(profile.model)))
        self.models.append(model)
        return model

    def asked(self, model: str) -> int:
        return sum(len(item.calls) for item in self.models if item.model == model)


class SecretStoreDouble:
    def get_secret(self, path: str) -> str:
        return KEY if path == "llm/openai/api_key" else ""


class ConfigurationStudio:
    def __init__(self, root: Any, **ports: Any) -> None:
        self.studio = support.Studio(root)
        self.factory = ModelFactoryDouble()
        self.environment = {"OPENAI_API_KEY": KEY}
        self.ports = replace(self.studio.ports, model_factory=self.factory, model_environment=self.environment, **ports)
        assert self.ports.memberships is not None
        self.ports.memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=support.TENANT,
                workspace_id=support.WORKSPACE,
                membership_id="membership-admin",
                principal_id=ADMIN,
                role=WorkspaceMembershipRole.ADMIN,
                status=MembershipStatus.ACTIVE,
            )
        )
        self.studio.client = api_client(self.ports)

    def read(self, user: str = ADMIN) -> dict[str, Any]:
        return self.studio.ok("sfx.model_configuration", user)

    def post(self, action: str, user: str = ADMIN, **body: Any) -> tuple[int, dict[str, Any]]:
        body.setdefault("expected_version", self.read()["version"])
        return self.studio.post("sfx.model_configure", user, action=action, **body)

    def change(self, action: str, **body: Any) -> dict[str, Any]:
        status, result = self.post(action, **body)
        assert status == 200, result
        return result["record"]

    def refusal(self, action: str, user: str = ADMIN, **body: Any) -> dict[str, str]:
        status, result = self.post(action, user, **body)
        assert status != 200, result
        return result["sfx.error"]

    def add(self, connection_id: str = "local", provider: str = "ollama", **members: Any) -> dict[str, Any]:
        connection = {"connection_id": connection_id, "provider": provider, "data_classes": ["PUBLIC", "INTERNAL"]}
        return self.change("SET_CONNECTION", connection=connection | members)

    def assign(self, *choices: tuple[str, str]) -> dict[str, Any]:
        named = [{"connection_id": item, "model": model} for item, model in choices]
        return self.change("ASSIGN", purpose="DISCOVERY", choices=named)

    def answer(self) -> tuple[int, dict[str, Any]]:
        self.studio.walk_to("DRAFT")
        shown = self.studio.on("sfx.discovery_turn", action="START")
        return self.studio.post(
            "sfx.discovery_turn",
            scenario_id=support.SCENARIO,
            action="ANSWER",
            question_id=shown["next_question_id"],
            answer="All are matched.",
        )

    def last_use(self) -> dict[str, Any]:
        status, result = self.answer()
        assert status == 200, result
        return result["record"]["discovery"]["turns"][-1]["model_use"]
