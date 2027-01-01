# © Artur Czarnecki. All rights reserved.

"""Wire NPSC-4 agent runtime governance into production RuntimeConfig (U3 / EP-13)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from intergrax.applications.contracts.application_capability_projection import (
    resolve_binding_contract_id,
)
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_runtime_governance import CapabilityGrant, GovernanceAuditSinkPort
from intergrax.runtime.agent_governance.ports import AgentRuntimeGovernancePort
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.wiring.agent_runtime_governance_factory import (
    build_agent_runtime_governance_boundary,
)


class AgentRuntimeGovernanceMaterializationError(ValueError):
    """Fail-closed when production governance grants cannot be resolved declaratively."""


def _require_non_empty_tenant_id(tenant_id: str) -> str:
    normalized = tenant_id.strip()
    if not normalized:
        raise AgentRuntimeGovernanceMaterializationError(
            "tenant_id is required for agent runtime governance capability grants",
        )
    return normalized


def _capability_frozenset_from_contract(contract: AgentContract) -> frozenset[str]:
    capabilities = tuple(cap.strip() for cap in contract.capabilities if cap and str(cap).strip())
    if not capabilities:
        raise AgentRuntimeGovernanceMaterializationError(
            f"registered AgentContract {contract.id!r} declares no capability ids",
        )
    return frozenset(capabilities)


def validated_capabilities_for_binding(
    binding: AgentBinding,
    agent_registry: AgentRegistryRead,
) -> frozenset[str]:
    """Resolve capability ids from registry contract metadata (no agent instantiation)."""
    agent_id = resolve_binding_contract_id(binding)
    if not agent_registry.has(agent_id):
        raise AgentRuntimeGovernanceMaterializationError(
            f"agent {agent_id!r} is not registered; "
            "capability grants require revision-bound or manifest registry contracts",
        )
    contract = agent_registry.get_contract(agent_id)
    contract_caps = _capability_frozenset_from_contract(contract)
    if binding.capabilities:
        declared = frozenset(binding.capabilities)
        if declared != contract_caps:
            raise AgentRuntimeGovernanceMaterializationError(
                f"manifest capabilities for {agent_id!r} do not match registered AgentContract.capabilities",
            )
    return contract_caps


@runtime_checkable
class _ToolProfileAppliedReader(Protocol):
    """A registry that reports whether a ToolProfile clamped an agent's tools."""

    def tool_profile_applied(self, agent_id: str) -> bool: ...


def _tool_ids_for_binding(agent_id: str, agent_registry: AgentRegistryRead) -> frozenset[str]:
    """Per-tool grant ids: only profile-clamped declared tools (INV-31: a skill need is no host grant)."""
    if not isinstance(agent_registry, _ToolProfileAppliedReader):
        return frozenset()
    if agent_registry.tool_profile_applied(agent_id) is not True:
        return frozenset()
    contract = agent_registry.get_contract(agent_id)
    return frozenset(t.strip() for t in contract.allowed_tools if t and t.strip())


def capability_grants_from_application_manifest(
    manifest: ApplicationManifest,
    *,
    tenant_id: str,
    agent_registry: AgentRegistryRead,
    rostered_agent_ids: frozenset[str] | None = None,
) -> tuple[CapabilityGrant, ...]:
    """Materialize capability grants from enabled roster agents and registry contracts.

    ``rostered_agent_ids`` is the agent set of a revision-bound registry projection. When given,
    an enabled manifest agent outside it receives no grant. When ``None``, every enabled manifest
    agent must be registered.
    """
    normalized_tenant = _require_non_empty_tenant_id(tenant_id)
    grants: list[CapabilityGrant] = []
    for binding in manifest.enabled_agents():
        agent_id = resolve_binding_contract_id(binding)
        if rostered_agent_ids is not None and agent_id not in rostered_agent_ids:
            continue
        allowed = validated_capabilities_for_binding(binding, agent_registry)
        grants.append(
            CapabilityGrant(
                agent_id=agent_id,
                tenant_id=normalized_tenant,
                allowed_capabilities=allowed,
                allowed_tool_ids=_tool_ids_for_binding(agent_id, agent_registry),
            ),
        )
    if not grants:
        raise AgentRuntimeGovernanceMaterializationError(
            f"{manifest.app_id}: no enabled agents to materialize governance grants for",
        )
    return tuple(grants)


def apply_agent_runtime_governance_to_config(
    config: RuntimeConfig,
    *,
    capability_grants: tuple[CapabilityGrant, ...],
    audit_sink: GovernanceAuditSinkPort | None = None,
) -> None:
    """Attach mandatory agent runtime governance for production tool execution."""
    if not config.production_mode:
        return
    boundary = build_agent_runtime_governance_boundary(
        capability_grants=capability_grants,
        audit_sink=audit_sink,
    )
    config.agent_runtime_governance = boundary


def resolve_agent_runtime_governance_port(
    config: RuntimeConfig,
) -> AgentRuntimeGovernancePort | None:
    """Typed accessor for RuntimeContext tool invoker wiring."""
    governance = config.agent_runtime_governance
    if governance is None:
        return None
    return governance
