# © Artur Czarnecki. All rights reserved.

"""REF-1 (invoice validation against a purchase order) scripted interview fixtures.

``ScriptedLLM`` and ``InMemoryRecords`` are test doubles only.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from agents.scenario_factory.contracts import (
    BusinessProblemStatement,
    DiscoveryRecord,
    PrincipalRef,
)
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse

NOW = "2026-01-01T00:00:00.000000Z"
HUMAN = PrincipalRef(principal_id="user-1", actor_kind="HUMAN")

#: Question id to the REF-1 business user's scripted answer.
REF1_ANSWERS = {
    "q.truth/SC-1": "100 percent of labelled mismatched invoices are flagged with a reason",
    "q.actors": "Accounts payable clerk\nPurchasing system",
    "q.inputs": "Invoice document\nPurchase order",
    "q.outputs": "Match decision with reason",
    "q.business_rules": "Quantity, unit price, line total and VAT must match the purchase order\n"
    "A duplicate invoice is rejected",
    "q.decision_points": "A person handles an unknown purchase order",
    "q.integrations_required": "ERP purchase order lookup",
    "q.non_functional": "200 invoices per day, one minute each",
}


class ScriptedLLM(BaseLLMAdapter):
    def __init__(self, reply: str = '{"assumptions":[]}') -> None:
        super().__init__()
        self.provider = "scripted"
        self.model = "scripted"
        self.reply = reply
        self.calls: list[list[ChatMessage]] = []

    @property
    def context_window_tokens(self) -> int:
        return 128_000

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        _ = temperature, max_tokens, run_id
        self.calls.append(list(messages))
        return build_adapter_response(content=self.reply)


class InMemoryRecords:
    def __init__(self, *problems: BusinessProblemStatement) -> None:
        self.problems = {(p.tenant_id, p.workspace_id, p.artifact_id): p for p in problems}
        self.records: dict[tuple[str, str, str], list[DiscoveryRecord]] = {}

    def load_problem(self, *, tenant_id: str, workspace_id: str, artifact_id: str):
        return self.problems.get((tenant_id, workspace_id, artifact_id))

    def load_discovery(self, *, tenant_id: str, workspace_id: str, artifact_id: str):
        versions = self.records.get((tenant_id, workspace_id, artifact_id))
        return versions[-1] if versions else None

    def append_discovery(self, record: DiscoveryRecord) -> None:
        key = (record.tenant_id, record.workspace_id, record.artifact_id)
        self.records.setdefault(key, []).append(record)


def build_problem(**overrides: object) -> BusinessProblemStatement:
    fields: dict[str, object] = {
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "work_item_id": "wi-1",
        "scenario_id": "ref-1",
        "artifact_id": "problem-1",
        "version": 1,
        "created_at": NOW,
        "created_by": HUMAN,
        "problem_text_untrusted": "Invoices are checked against purchase orders by hand.",
        "language": "en",
        "domain": "accounts payable",
        "business_objective": "Validate invoices against existing purchase orders",
        "success_criteria": ({"criterion_id": "SC-1", "statement": "Mismatches are detected"},),
        "data_classification": "CONFIDENTIAL",
        "source_door": "CLI",
    }
    fields.update(overrides)
    return BusinessProblemStatement.sealed(**fields)


@pytest.fixture
def problem() -> BusinessProblemStatement:
    return build_problem()
