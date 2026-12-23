# © Artur Czarnecki. All rights reserved.

import importlib
import sys

import pytest
from intergrax.agents.agent_runtime_context_materializer import AgentRuntimeContextMaterializer
from intergrax.agents.authoring.stub_llm import PrefixStubLLMAdapter
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.scaffold.new_agent import create_agent


@pytest.mark.unit
@pytest.mark.gate
def test_scaffold_default_emits_reflex_typed_agent(tmp_path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "agents").mkdir()

    target = create_agent(
        name="default_probe",
        capabilities=["default.basic"],
        root=root,
    )

    agent_py = (target / "default_probe_agent.py").read_text(encoding="utf-8")
    contract_py = (target / "contract.py").read_text(encoding="utf-8")

    assert "class DefaultProbeAgent(ReflexAgent, OfflineStubHost)" in agent_py
    assert "def get_steps" not in agent_py
    assert "CognitivePattern.REFLEX" in contract_py


@pytest.mark.unit
@pytest.mark.gate
def test_scaffold_react_pattern_emits_typed_agent(tmp_path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "agents").mkdir()

    target = create_agent(
        name="analyst",
        capabilities=["research.deep"],
        root=root,
        pattern="react",
    )

    agent_py = (target / "analyst_agent.py").read_text(encoding="utf-8")
    contract_py = (target / "contract.py").read_text(encoding="utf-8")

    assert "class AnalystAgent(ReActAgent, OfflineStubHost)" in agent_py
    assert "async def perceive" in agent_py
    assert "def get_steps" not in agent_py
    assert "async def run_step" not in agent_py
    assert "CognitivePattern.REACT" in contract_py
    assert "cognitive_pattern=_PATTERN" in contract_py


@pytest.mark.unit
@pytest.mark.gate
def test_scaffolded_agent_carries_the_platform_host_hook(tmp_path, monkeypatch) -> None:
    """A scaffolded agent runs on a host without defining host execution types itself."""
    root = tmp_path / "repo"
    (root / "agents").mkdir(parents=True)

    create_agent(name="host_probe", capabilities=["host.basic"], root=root)

    monkeypatch.syspath_prepend(str(root / "agents"))
    try:
        agent = importlib.import_module("host_probe.host_probe_agent").HostProbeAgent()
        assert isinstance(agent, AgentRuntimeContextMaterializer)
        context = agent.build_context(
            RuntimeRequest(
                agent_id="host_probe",
                tenant_id="t1",
                user_id="u1",
                session_id="s1",
                message="hello",
                run_id="run_" + "0" * 32,
                task_id="task_" + "0" * 32,
            )
        )
        try:
            assert isinstance(context.config.llm_adapter, PrefixStubLLMAdapter)
        finally:
            context.close()
    finally:
        for name in [m for m in sys.modules if m == "host_probe" or m.startswith("host_probe.")]:
            del sys.modules[name]
