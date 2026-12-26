# © Artur Czarnecki. All rights reserved.

"""Resolve independent verifier LLM adapter for Decision semantic verification (DS-MIG-05)."""

from __future__ import annotations

from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.registry.profile import LLMProfile, create_adapter
from intergrax.runtime.decision_verification_stages.independence import (
    EvaluatorIdentity,
    IndependenceRefusal,
    adapter_identity,
    assess_independence,
)
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig


def resolve_decision_verifier_llm_adapter(
    env: ApplicationEnvironmentProfile,
    *,
    producer_adapter: LLMAdapter,
    runtime_config: RuntimeConfig | None = None,
) -> LLMAdapter:
    """
    Resolve semantic verifier LLM with producer/verifier separation.

    Precedence:
    1. ``DecisionVerificationProfile.verifier_llm_profile`` when set
    2. Producer adapter when no explicit verifier profile is declared
    """
    verification = env.decision_profile.verification
    separate: LLMProfile | None = verification.verifier_llm_profile
    if separate is not None:
        adapter = create_adapter(separate)
    else:
        adapter = producer_adapter
    if runtime_config is not None:
        from intergrax.applications._shared.llm_routing_runtime_bridge import (
            maybe_wrap_secondary_routing_adapter,
        )

        wrapped = maybe_wrap_secondary_routing_adapter(adapter, env, runtime_config)
        if wrapped is not None:
            adapter = wrapped
    return adapter


class DecisionVerifierNotIndependentError(ValueError):
    """Raised when an independent verifier is required and cannot be shown."""

    def __init__(self, refusals: tuple[IndependenceRefusal, ...]) -> None:
        self.refusals = refusals
        super().__init__("independent verifier not shown: " + ", ".join(item.value for item in refusals))


def resolve_independent_decision_verifier(
    env: ApplicationEnvironmentProfile,
    *,
    producer: EvaluatorIdentity,
    evaluator_id: str,
) -> tuple[LLMAdapter, EvaluatorIdentity]:
    """
    Resolve a verifier that is shown to differ from ``producer``, or refuse.

    There is no producer-adapter fallback and no routing wrapper: a verifier whose model
    may be replaced at call time has no known identity.
    """
    verification = env.decision_profile.verification
    separate: LLMProfile | None = verification.verifier_llm_profile
    if separate is None or separate.fallback_profiles or separate.routing_policy_hint:
        raise DecisionVerifierNotIndependentError((IndependenceRefusal.UNKNOWN_EVALUATOR_IDENTITY,))
    adapter = create_adapter(separate)
    identity = adapter_identity(
        adapter,
        agent_id=evaluator_id,
        profile_id=verification.verifier_llm_profile_ref,
    )
    assessment = assess_independence(producer, identity)
    if not assessment.independent:
        raise DecisionVerifierNotIndependentError(assessment.refusals)
    return adapter, identity
