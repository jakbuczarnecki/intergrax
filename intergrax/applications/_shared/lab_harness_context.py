# © Artur Czarnecki. All rights reserved.

"""Tier-3 lab harness wiring passed into reference agents (Phase U-Pol.1)."""

from __future__ import annotations

from pathlib import Path

from intergrax.agents.reference_harness import LabHarnessContext
from intergrax.applications._shared.policy_wiring import build_runtime_policy_bundle
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationPort,
)
from intergrax.runtime.execution.lab_reference_agent_runtime import (
    lab_harness_context_from_modality_tooling,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.tools.registry.read import ToolRegistryRead
from intergrax.tools.registry.wiring import ToolWiringContext

__all__ = [
    "LabHarnessContext",
    "lab_harness_context_from_build_context",
]


def lab_harness_context_from_build_context(
    ctx: ApplicationBuildContext,
    *,
    policy_bundle: RuntimePolicyBundle | None = None,
    tool_wiring_context: ToolWiringContext | None = None,
    tool_registry: ToolRegistryRead | None = None,
    trace_db_path: Path | None = None,
    meaningful_side_effect_authorization: MeaningfulSideEffectAuthorizationPort | None = None,
) -> LabHarnessContext:
    """Build harness context from public factory context plus explicit host deps."""
    bundle = policy_bundle if policy_bundle is not None else build_runtime_policy_bundle()
    resolved_trace = trace_db_path if trace_db_path is not None else ctx.trace_db_path
    environment = ctx.environment
    return lab_harness_context_from_modality_tooling(
        policy_bundle=bundle,
        strict_harness=ctx.strict_harness,
        trace_db_path=resolved_trace,
        tool_wiring_context=tool_wiring_context,
        tool_registry=tool_registry,
        meaningful_side_effect_authorization=meaningful_side_effect_authorization,
        dependency_concurrency_admission=(
            environment.reliability_profile.dependency_concurrency_admission if environment is not None else None
        ),
    )
