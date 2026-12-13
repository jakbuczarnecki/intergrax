# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P56: per-tool-id grants from the registered, ToolProfile-clamped contract."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.agent_runtime_governance_wiring import (
    AgentRuntimeGovernanceMaterializationError,
    capability_grants_from_application_manifest,
)
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_runtime_governance import (
    AgentIdentity,
    CapabilityGrant,
    ToolAuthorizationRequest,
    ToolAuthorizationRiskLevel,
)
from intergrax.contracts.execution_identity import AttemptId, RunId, TaskId
from intergrax.runtime.agent_governance.errors import (
    CapabilityNotGrantedError,
    ToolGovernanceApprovalRequiredError,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.registry.agent_registry_read_view import freeze_agent_registry
from intergrax.runtime.wiring.agent_runtime_governance_factory import (
    build_agent_runtime_governance_boundary,
)
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.resolver import SkillResolutionError
from intergrax.tools.contracts.tool_profile import ToolProfile

from local_indexer.capabilities import CAPABILITIES
from local_indexer.contract import build_agent_contract
from local_indexer.local_indexer_agent import LocalIndexerAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TASK = TaskId("task_01234567890123456789012345678901")
_RUN = RunId("run_01234567890123456789012345678901")
_ATT = AttemptId("attempt_01234567890123456789012345678901")
_INGEST = "rag.ingest_document"


def _manifest(*, enabled: bool = True) -> ApplicationManifest:
    return ApplicationManifest.lab(
        app_id="tool_grants",
        name="Tool Grants",
        route_prefix="/v1/tool_grants",
        env_prefix="TOOL_GRANTS_",
        agents=[
            AgentBinding.mount(
                LocalIndexerAgent,
                contract_id="local_indexer",
                capabilities=list(CAPABILITIES),
                enabled=enabled,
            ),
        ],
    )


def _registry(
    *,
    tool_profile: ToolProfile | None,
    skill_profile: SkillProfile | None = None,
):
    registry = AgentRegistry()
    registry.register(
        LocalIndexerAgent(),
        contract=build_agent_contract(),
        skill_profile=skill_profile or SkillProfile(enabled_bundles=["local"]),
        tool_profile=tool_profile,
    )
    return freeze_agent_registry(registry)


def _grants(registry, *, tenant: str = "tenant-a", rostered=None):
    return capability_grants_from_application_manifest(
        _manifest(),
        tenant_id=tenant,
        agent_registry=registry,
        rostered_agent_ids=rostered,
    )


def _request(
    tool_id: str,
    *,
    tenant: str = "tenant-a",
    agent_id: str = "local_indexer",
    capability: str = "retrieval",
    risk: ToolAuthorizationRiskLevel = ToolAuthorizationRiskLevel.LOW,
) -> ToolAuthorizationRequest:
    return ToolAuthorizationRequest(
        agent=AgentIdentity(agent_id=agent_id, tenant_id=tenant),
        task_id=_TASK,
        run_id=_RUN,
        attempt_id=_ATT,
        capability=capability,
        tool_id=tool_id,
        requested_action=f"execute:{tool_id}",
        risk_level=risk,
    )


_PROFILE = ToolProfile(enabled=[_INGEST, "rag.delete_documents"])


def test_declared_clamped_tool_is_allowed() -> None:
    grants = _grants(_registry(tool_profile=_PROFILE))
    assert grants[0].allowed_tool_ids == frozenset({_INGEST})
    boundary = build_agent_runtime_governance_boundary(capability_grants=grants)
    assert boundary.authorize_tool(_request(_INGEST)).decision.value == "allow"


def test_same_category_undeclared_tool_is_denied() -> None:
    grants = _grants(_registry(tool_profile=_PROFILE))
    boundary = build_agent_runtime_governance_boundary(capability_grants=grants)
    with pytest.raises(CapabilityNotGrantedError):
        boundary.authorize_tool(_request("rag.delete_documents"))


def test_declared_tool_outside_tool_profile_fails_registration() -> None:
    with pytest.raises(SkillResolutionError, match="exceed host ToolProfile"):
        _registry(tool_profile=ToolProfile(enabled=["rag.delete_documents"]))


def test_no_tool_profile_grants_no_tool_ids() -> None:
    grants = _grants(_registry(tool_profile=None))
    assert grants[0].allowed_tool_ids == frozenset()
    boundary = build_agent_runtime_governance_boundary(capability_grants=grants)
    with pytest.raises(CapabilityNotGrantedError):
        boundary.authorize_tool(_request(_INGEST))


def test_agent_outside_roster_gets_no_grant() -> None:
    registry = _registry(tool_profile=_PROFILE)
    with pytest.raises(
        AgentRuntimeGovernanceMaterializationError,
        match="no enabled agents to materialize governance grants for",
    ):
        _grants(registry, rostered=frozenset({"someone_else"}))


def test_other_tenant_is_denied() -> None:
    boundary = build_agent_runtime_governance_boundary(
        capability_grants=_grants(_registry(tool_profile=_PROFILE)),
    )
    with pytest.raises(CapabilityNotGrantedError):
        boundary.authorize_tool(_request(_INGEST, tenant="tenant-b"))


def test_denied_capability_wins_over_tool_id_grant() -> None:
    grant = CapabilityGrant(
        agent_id="a",
        tenant_id="t",
        allowed_capabilities=frozenset({"x"}),
        denied_capabilities=frozenset({"retrieval"}),
        allowed_tool_ids=frozenset({_INGEST}),
    )
    assert not grant.is_tool_allowed("retrieval", _INGEST)
    assert grant.is_tool_allowed("other", _INGEST)
    assert not grant.is_tool_allowed("other", "rag.delete_documents")


def test_high_risk_declared_tool_still_requires_approval() -> None:
    grants = (
        CapabilityGrant(
            agent_id="local_indexer",
            tenant_id="tenant-a",
            allowed_capabilities=frozenset({"local.workspace.index"}),
            allowed_tool_ids=frozenset({_INGEST}),
        ),
    )
    boundary = build_agent_runtime_governance_boundary(capability_grants=grants)
    with pytest.raises(ToolGovernanceApprovalRequiredError):
        boundary.authorize_tool(_request(_INGEST, risk=ToolAuthorizationRiskLevel.HIGH))
