# © Artur Czarnecki. All rights reserved.

"""AgentGraph node ids and lab stub adapters match the runtime lookup contracts."""

from __future__ import annotations

import pytest
from intergrax.agents.authoring.stub_llm import PrefixStubLLMAdapter
from intergrax.applications.contracts.graph_builder import AgentGraph
from intergrax.llm_adapters.base.usage_log import require_llm_usage_trackable

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_agent_graph_node_uses_registry_contract_id() -> None:
    spec = AgentGraph().default(EchoAgent).default(EchoAgent).build()

    assert [(node.agent_id, node.contract_id) for node in spec.nodes] == [("echo", "echo")]


def test_agent_graph_explicit_agent_id_wins() -> None:
    spec = AgentGraph().add(EchoAgent, agent_id="primary").build()

    assert spec.nodes[0].agent_id == "primary"


def test_prefix_stub_llm_adapter_is_usage_trackable() -> None:
    adapter = PrefixStubLLMAdapter(prefix="lab")

    assert require_llm_usage_trackable(adapter) is adapter
