# © Artur Czarnecki. All rights reserved.

"""Runtime materialization for lab reference agents (Nexus-owned composition)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from intergrax.agents.reference_harness import LabHarnessContext
from intergrax.agents.run_environment import EffectiveAgentRunEnvironment
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionConfiguration,
)
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationPort,
)
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.attestation.buffer import BoundaryEventBuffer
from intergrax.runtime.attestation.settings import ExecutionBoundaryExportRuntimeSettings
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig
from intergrax.runtime.governance.service import GovernanceService
from intergrax.runtime.modality.modality_profile import ModalityProfile, lab_default_modality_profile
from intergrax.runtime.nexus.session.in_memory_session_storage import InMemorySessionStorage
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.runtime.wiring.agent_runtime_governance_factory import (
    build_agent_runtime_governance_boundary,
    default_lab_capability_grants,
)
from intergrax.runtime.wiring.harness_governance import create_lab_allow_governance_service
from intergrax.runtime.wiring.policy_runtime_bridge import apply_policy_bundle_to_runtime_config


def build_lab_agent_runtime_config_from_merged(
    *,
    request: RuntimeRequest,
    llm_adapter: LLMAdapter,
    harness: LabHarnessContext,
    merged: EffectiveAgentRunEnvironment,
) -> RuntimeConfig:
    """ACP-CFG — compose RuntimeConfig from merged environment slices."""
    return build_lab_agent_runtime_config(
        request=request,
        llm_adapter=llm_adapter,
        harness=harness,
        enable_rag=merged.enable_rag,
        enable_websearch=merged.enable_websearch,
    )


def build_lab_agent_runtime_context_from_merged(
    *,
    request: RuntimeRequest,
    llm_adapter: LLMAdapter,
    harness: LabHarnessContext,
    merged: EffectiveAgentRunEnvironment,
) -> RuntimeContext:
    """ACP-CFG — build RuntimeContext using merged profile flags."""
    config = build_lab_agent_runtime_config_from_merged(
        request=request,
        llm_adapter=llm_adapter,
        harness=harness,
        merged=merged,
    )
    governance: GovernanceService | None = None
    if harness.strict_harness:
        governance = cast(
            GovernanceService,
            create_lab_allow_governance_service(),
        )
    return materialize_agent_runtime_context(
        config,
        governance_service=governance,
    )


def build_lab_agent_runtime_config(
    *,
    request: RuntimeRequest,
    llm_adapter: LLMAdapter,
    harness: LabHarnessContext,
    enable_rag: bool = False,
    enable_websearch: bool = False,
) -> RuntimeConfig:
    """Compose ``RuntimeConfig`` with policy bundle and optional strict production mode."""
    trace_path: str | None = None
    if harness.strict_harness and harness.trace_db_path is not None:
        trace_path = str(harness.trace_db_path)

    config = RuntimeConfig(
        llm_adapter=llm_adapter,
        enable_rag=enable_rag,
        enable_websearch=enable_websearch,
        production_mode=harness.strict_harness,
        tenant_id=request.tenant_id,
        trace_db_path=trace_path,
        modality_profile=harness.modality_profile,
        tool_wiring_context=harness.tool_wiring_context,
        tool_registry=harness.tool_registry,
        dependency_concurrency_admission=harness.dependency_concurrency_admission,
        meaningful_side_effect_authorization=harness.meaningful_side_effect_authorization,
    )
    config = apply_policy_bundle_to_runtime_config(config, harness.policy_bundle)
    if harness.strict_harness:
        config.agent_runtime_governance = build_agent_runtime_governance_boundary(
            capability_grants=default_lab_capability_grants(request.tenant_id),
        )
    return config


def materialize_agent_runtime_context(
    config: RuntimeConfig,
    *,
    session_manager: SessionManager | None = None,
    governance_service: GovernanceService | None = None,
) -> RuntimeContext:
    """Nexus-owned ``RuntimeContext`` materialization (Tier-2 agents delegate here)."""
    manager = session_manager or SessionManager(storage=InMemorySessionStorage())
    return RuntimeContext.build(
        config=config,
        session_manager=manager,
        governance_service=governance_service,
    )


def build_stub_agent_runtime_context(
    request: RuntimeRequest,
    llm_adapter: LLMAdapter,
    *,
    enable_rag: bool = False,
    enable_websearch: bool = False,
    production_mode: bool = False,
) -> RuntimeContext:
    """Reference-stub runtime context; ``production_mode`` is the host posture (default: lab/stub)."""
    config = RuntimeConfig(
        llm_adapter=llm_adapter,
        enable_rag=enable_rag,
        enable_websearch=enable_websearch,
        production_mode=production_mode,
        tenant_id=request.tenant_id,
    )
    return materialize_agent_runtime_context(config)


def build_lab_agent_runtime_context(
    *,
    request: RuntimeRequest,
    llm_adapter: LLMAdapter,
    harness: LabHarnessContext,
    enable_rag: bool = False,
    enable_websearch: bool = False,
    execution_boundary_export: ExecutionBoundaryExportRuntimeSettings | None = None,
    boundary_event_buffer: BoundaryEventBuffer | None = None,
) -> RuntimeContext:
    """Build ``RuntimeContext`` for reference agents with policy and strict governance."""
    config = build_lab_agent_runtime_config(
        request=request,
        llm_adapter=llm_adapter,
        harness=harness,
        enable_rag=enable_rag,
        enable_websearch=enable_websearch,
    )
    if execution_boundary_export is not None:
        config.execution_boundary_export = execution_boundary_export
    if boundary_event_buffer is not None:
        config.boundary_event_buffer = boundary_event_buffer
    governance: GovernanceService | None = None
    if harness.strict_harness:
        governance = cast(
            GovernanceService,
            create_lab_allow_governance_service(),
        )
    return materialize_agent_runtime_context(
        config,
        governance_service=governance,
    )


def default_lab_modality_profile() -> ModalityProfile:
    return lab_default_modality_profile()


def lab_harness_context_from_modality_tooling(
    *,
    policy_bundle,
    strict_harness: bool = False,
    trace_db_path: Path | None = None,
    tool_wiring_context=None,
    tool_registry=None,
    dependency_concurrency_admission: DependencyConcurrencyAdmissionConfiguration | None = None,
    meaningful_side_effect_authorization: MeaningfulSideEffectAuthorizationPort | None = None,
) -> LabHarnessContext:
    """Build context for lab builders without importing Tier-3 ``ApplicationBuildContext``."""
    from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle

    if not isinstance(policy_bundle, RuntimePolicyBundle):
        policy_bundle = RuntimePolicyBundle()
    modality_profile = None
    if tool_wiring_context is not None:
        from intergrax.runtime.modality.modality_profile import MODALITY_PROFILE_EXTRA_KEY

        raw_profile = tool_wiring_context.extras.get(MODALITY_PROFILE_EXTRA_KEY)
        if isinstance(raw_profile, ModalityProfile):
            modality_profile = raw_profile
    if modality_profile is None and strict_harness:
        modality_profile = lab_default_modality_profile()
    return LabHarnessContext(
        policy_bundle=policy_bundle,
        strict_harness=strict_harness,
        trace_db_path=trace_db_path,
        modality_profile=modality_profile,
        tool_wiring_context=tool_wiring_context,
        tool_registry=tool_registry,
        dependency_concurrency_admission=dependency_concurrency_admission,
        meaningful_side_effect_authorization=meaningful_side_effect_authorization,
    )
