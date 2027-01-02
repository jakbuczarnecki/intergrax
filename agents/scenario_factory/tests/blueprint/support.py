# © Artur Czarnecki. All rights reserved.

"""REF-1 blueprint fixtures and an in-memory Collaborative Work harness (tests only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.collaborative_work.decision_binding_composition import (
    build_collaborative_decision_binding_service,
)
from intergrax.collaborative_work.decision_binding_service import (
    TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
)
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAuthorityDelegationRepository,
    InMemoryCollaborativeDecisionBindingRepository,
    InMemoryCollaborativeOperationPolicyProfileRepository,
    InMemoryCollaborativePolicyRepository,
    InMemoryPrincipalAuthorityRepository,
    InMemoryWorkItemRepository,
    InMemoryWorkspaceMembershipRepository,
    open_in_memory_artifact_repositories,
)
from intergrax.collaborative_work.policy_source import CollaborativePolicyEvaluator
from intergrax.collaborative_work.repository import (
    CreateArtifactWithInitialVersionCommand,
    CreateCollaborativeOperationPolicyProfileCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkItemCommand,
    CreateWorkspaceMembershipCommand,
)
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import (
    ArtifactContentRef,
    CollaborativeOperationPolicyProfileStatus,
    CollaborativePrincipal,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyLayerApplicability,
    PrincipalKind,
    WorkArtifactVersionRef,
    WorkspaceMembershipRole,
    work_item_resource_scope,
)
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_record import DecisionProposalRef, decision_lineage_ref
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence
from intergrax.runtime.execution.in_memory_decision_finalization_persistence import (
    InMemoryDecisionFinalizationPersistence,
)
from intergrax.runtime.human.persistence_contract import InMemoryHumanDecisionPersistence

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import (
    SandboxBudgets,
    ScenarioApprovalService,
    compose_blueprint,
)
from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.resolution.support import NOW, resolve, specification

TENANT = "tenant-lab"
WORKSPACE = "ws-1"
WORK_ITEM = "wi-1"
APPROVER = "user-approver"


def budgets() -> SandboxBudgets:
    return SandboxBudgets(
        max_llm_calls=50,
        max_tool_calls=200,
        max_total_tokens=100_000,
        max_wall_time_seconds=600,
        max_cost_minor_units=500,
        currency="PLN",
    )


@dataclass(frozen=True)
class Composed:
    spec: c.BusinessScenarioSpecification
    report: c.CapabilityResolutionReport
    blueprint: c.ScenarioBlueprint


def composed(*, reverse: bool = False, previous: c.ScenarioBlueprint | None = None, **spec: Any) -> Composed:
    specification_record = specification(**spec)
    report = resolve(specification_record).report
    agents = [
        c.BlueprintAgent(agent_id="matcher", role="matches", lifecycle_state="experimental"),
        c.BlueprintAgent(agent_id="reviewer", role="escalates", lifecycle_state="experimental"),
    ]
    tools = [
        c.AllowedTool(tool_id="tool:tools.ref1:erp.read_orders", side_effect="READ"),
        c.AllowedTool(tool_id="tool:tools.ref1:rules.vat_check", side_effect="NONE"),
    ]
    step = -1 if reverse else 1
    blueprint = compose_blueprint(
        specification_record,
        report,
        agents=tuple(agents[::step]),
        tools=tuple(tools[::step]),
        configuration_refs={},
        artifact_id="bp-1",
        created_at=NOW,
        created_by=c.PrincipalRef(principal_id="user-composer", actor_kind="HUMAN"),
        previous=previous,
    )
    return Composed(specification_record, report, blueprint)


def evidence(subject: str = APPROVER, **overrides: Any) -> HumanApproverEvidence:
    return HumanApproverEvidence(
        **{
            "tenant_id": TENANT,
            "user_id": subject,
            "principal_type": PrincipalType.USER,
            "auth_subject": subject,
            "auth_mode": HumanApproverAuthMode.IDENTITY_PROVIDER,
            **overrides,
        }
    )


def principal(
    principal_id: str = APPROVER,
    kind: PrincipalKind = PrincipalKind.HUMAN,
    tenant_id: str = TENANT,
) -> CollaborativePrincipal:
    return CollaborativePrincipal(principal_id=principal_id, principal_kind=kind, tenant_id=tenant_id)


def proposal(tenant_id: str = TENANT) -> DecisionProposalRef:
    identity = DecisionIdentity(
        decision_id=mint_decision_id(),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="sfx", subject="blueprint"),
        tenant_id=tenant_id,
        execution=DecisionExecutionLineage(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
    )
    return DecisionProposalRef(identity=identity, lineage_ref=decision_lineage_ref(identity.version))


class _UnusedRuntimeEvaluator:
    def evaluate_meaningful_side_effect(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("runtime policy is not applicable here")


class Harness:
    """Real Collaborative Work services over its in-memory reference repositories."""

    def __init__(
        self,
        members: tuple[str, ...] = (APPROVER,),
        work_item: str = WORK_ITEM,
        tenant: str = TENANT,
        workspace: str = WORKSPACE,
        status: MembershipStatus = MembershipStatus.ACTIVE,
    ) -> None:
        scope = work_item_resource_scope(work_item_id=work_item)
        memberships = InMemoryWorkspaceMembershipRepository()
        authority = InMemoryPrincipalAuthorityRepository()
        profiles = InMemoryCollaborativeOperationPolicyProfileRepository()
        work_items = InMemoryWorkItemRepository()
        self.artifacts = open_in_memory_artifact_repositories()
        for index, member in enumerate(members):
            memberships.create(
                CreateWorkspaceMembershipCommand(
                    tenant_id=tenant,
                    workspace_id=workspace,
                    membership_id=f"membership-{index}",
                    principal_id=member,
                    role=WorkspaceMembershipRole.MEMBER,
                    status=status,
                )
            )
            authority.create(
                CreatePrincipalAuthorityGrantCommand(
                    tenant_id=tenant,
                    workspace_id=workspace,
                    authority_grant_id=f"grant-{index}",
                    principal_id=member,
                    authority_scopes=(scope,),
                )
            )
        profiles.create(
            CreateCollaborativeOperationPolicyProfileCommand(
                tenant_id=tenant,
                workspace_id=workspace,
                operation_id=TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
                authority_scope=scope,
                workspace_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                resource_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                runtime_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
                resource_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                meaningful_side_effect_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
            )
        )
        work_items.create(
            CreateWorkItemCommand(
                tenant_id=tenant,
                workspace_id=workspace,
                work_item_id=work_item,
                created_by_principal_id="user-author",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        gate = CollaborativeWorkEnforcementGate(
            profile_repository=profiles,
            authority_resolver=CollaborativeWorkAuthorityResolver(
                membership_repository=memberships,
                delegation_repository=InMemoryAuthorityDelegationRepository(),
                principal_authority_repository=authority,
                clock=lambda: NOW,
            ),
            policy_evaluator=CollaborativePolicyEvaluator(InMemoryCollaborativePolicyRepository()),
            runtime_policy_evaluator=_UnusedRuntimeEvaluator(),
        )
        self.human_records = InMemoryHumanDecisionPersistence()
        self.finalizations = InMemoryDecisionFinalizationPersistence()
        self.gate = gate
        self.bindings = InMemoryCollaborativeDecisionBindingRepository()
        self.binding_service = build_collaborative_decision_binding_service(
            work_item_repository=work_items,
            work_artifact_version_repository=self.artifacts.version,
            binding_repository=self.bindings,
            enforcement_gate=gate,
            clock=lambda: NOW,
        )
        self.service = ScenarioApprovalService(
            bindings=self.binding_service,
            artifact_versions=self.artifacts.version,
            authority=gate,
            decisions=PlatformApprovalDecisions(human_records=self.human_records, finalizations=self.finalizations),
        )

    def publish(self, record: c.SfxArtifactRecord) -> WorkArtifactVersionRef:
        body = canonical_json_bytes(record)
        version_id = f"{record.artifact_id}:v1"
        self.artifacts.publication.create_artifact_with_initial_version(
            CreateArtifactWithInitialVersionCommand(
                tenant_id=record.tenant_id,
                workspace_id=record.workspace_id,
                work_item_id=record.work_item_id,
                work_artifact_id=record.artifact_id,
                work_artifact_version_id=version_id,
                created_by_principal_id=record.created_by.principal_id,
                published_by_principal_id=record.created_by.principal_id,
                content_ref=ArtifactContentRef(
                    content_ref=f"test://{version_id}",
                    media_type="application/json",
                    integrity_digest=record.canonical_digest,
                    size_bytes=len(body),
                ),
                artifact_created_at=NOW,
                artifact_updated_at=NOW,
                version_created_at=NOW,
                version_published_at=NOW,
            )
        )
        return WorkArtifactVersionRef(
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
            work_item_id=record.work_item_id,
            work_artifact_id=record.artifact_id,
            work_artifact_version_id=version_id,
        )
