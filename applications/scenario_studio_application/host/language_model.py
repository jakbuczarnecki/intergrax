# © Artur Czarnecki. All rights reserved.

"""The model of the discovery interview, resolved by the platform resolver; none is a stated gap."""

from __future__ import annotations

from dataclasses import replace

from agents.scenario_factory.discovery.contract import AGENT_ID
from intergrax.applications._shared.llm_resolver import resolve_optional_environment_llm_adapter
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter

#: A person waits for the turn, so a model that does not answer is given up on.
CALL_TIMEOUT_SECONDS = 120.0
NOT_CONFIGURED = (
    "discovery model: INTERGRAX_LLM_PROVIDER is not set; discovery asks its fixed questions and proposes no assumption"
)


def resolve_discovery_model(environment: ApplicationEnvironmentProfile, *, tenant_id: str) -> LLMAdapter | None:
    """``None`` when no provider is selected. A selected one that cannot be built stops the start.

    The LAB preset of the host environment declares a default model. Nobody selected it, so it is
    left out: only the operator's ``INTERGRAX_LLM_*`` selection gives this host a model.
    """
    unselected = environment.model_copy(
        update={"capabilities": environment.capabilities.model_copy(update={"llm": None})}
    )
    try:
        llm = resolve_optional_environment_llm_adapter(unselected, tenant_id=tenant_id, agent_id=AGENT_ID)
    except Exception as error:
        # The message of a provider can quote its address or key.
        raise RuntimeError(f"the selected language model cannot be used ({type(error).__name__})") from None
    if isinstance(llm, BaseLLMAdapter) and llm.call_config.timeout_sec is None:
        llm.call_config = replace(llm.call_config, timeout_sec=CALL_TIMEOUT_SECONDS)
    return llm
