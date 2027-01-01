# © Artur Czarnecki. All rights reserved.

"""A controlled system with read and write, and the governed write path over real services (tests only)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from intergrax.collaborative_work.decision_binding_service import (
    TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
)
from intergrax.contracts.capability_catalog import CapabilityKind
from intergrax.contracts.collaborative_work import (
    CollaborativeWorkEnforcementRequest,
    MembershipResolutionMode,
    work_item_resource_scope,
)
from intergrax.contracts.compensation_side_effect_execution import (
    CompensationSideEffectInput,
    CompensationSideEffectInvokeResult,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id, mint_task_id
from intergrax.contracts.idempotency_store import PreEffectSuspendedWorkRecoveryAuthority
from intergrax.contracts.meaningful_side_effect_authorization import MeaningfulSideEffectAuthorizationResult
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.validation import compute_sha256_content_digest
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

from agents.scenario_factory import contracts as c
from agents.scenario_factory.execution.action_approval import ActionApprovalService
from agents.scenario_factory.execution.action_propose import propose_action
from agents.scenario_factory.execution.action_records import (
    ActionApprovalRef,
    ActionOutcome,
    ActionParameter,
    ActionProposal,
    CompensationPlan,
)
from agents.scenario_factory.execution.write_path import GovernedWritePath, WriteExecutionIdentity
from agents.scenario_factory.execution.write_ports import (
    ConnectorError,
    DryRunResult,
    LookupStatus,
    WriteRequest,
)
from agents.scenario_factory.execution.write_stop import WriteEnd, WriteStop
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.persistence.scope import sfx_artifact_id
from agents.scenario_factory.resolution.inventory import DataSet, SystemInventory, SystemOperation
from agents.scenario_factory.resolution.system_match import CustomerSystem, ProviderClaim, build_system_inventory
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.blueprint.support import (
    APPROVER,
    TENANT,
    WORK_ITEM,
    WORKSPACE,
    Harness,
    evidence,
    principal,
)
from agents.scenario_factory.tests.persistence.support import Platform
from agents.scenario_factory.tests.resolution.support import AUTHOR, NOW, catalog, specification

SCOPE = SfxScope(TENANT, WORKSPACE)


def digest(text: str) -> str:
    return compute_sha256_content_digest(text.encode())


class ControlledSystem:
    """Values per resource, with switchable faults; it records every call."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {"order-1": "open"}
        self.applied: dict[str, str] = {}
        self.calls: list[str] = []
        self.writes = 0
        self.timeout_before_apply = False
        self.timeout_after_apply = False
        self.drop_write = False
        self.blind_lookup = False
        self.dry_run_error: str | None = None

    def dry_run(self, request: WriteRequest) -> DryRunResult:
        self.calls.append("dry_run")
        if self.dry_run_error:
            raise ConnectorError(self.dry_run_error, "dry run failed")
        before = self.values.get(request.resource, "")
        return DryRunResult(digest(before), (f"{request.resource}: {before} -> new",))

    def apply(self, request: WriteRequest, *, idempotency_key: str) -> None:
        self.calls.append("apply")
        if self.timeout_before_apply:
            raise ConnectorError("sfx.connector.timeout", "no answer")
        if not self.drop_write:
            self.writes += 1
            self.applied[idempotency_key] = request.resource
            self.values[request.resource] = str(request.parameters[0].value)
        if self.timeout_after_apply:
            raise ConnectorError("sfx.connector.timeout", "no answer")

    def lookup(self, idempotency_key: str) -> LookupStatus:
        self.calls.append("lookup")
        if self.blind_lookup:
            return LookupStatus.UNKNOWN
        return LookupStatus.APPLIED if idempotency_key in self.applied else LookupStatus.NOT_APPLIED


class ControlledCompensation:
    def __init__(self, system: ControlledSystem) -> None:
        self.system = system
        self.denied = False
        self.inputs: list[CompensationSideEffectInput] = []

    async def execute(self, work: CompensationSideEffectInput) -> CompensationSideEffectInvokeResult:
        self.inputs.append(work)
        if self.denied:
            return CompensationSideEffectInvokeResult("denied", "no")
        self.system.applied[work.idempotency_key] = "compensation"
        self.system.values["order-1"] = "open"
        return CompensationSideEffectInvokeResult("success")


class Authorization:
    def __init__(self, harness: Harness) -> None:
        self.action = PolicyAction.ALLOW
        self.requests: list[CollaborativeWorkEnforcementRequest] = []
        self._enforcement = harness.gate.evaluate(
            CollaborativeWorkEnforcementRequest(
                tenant_id=TENANT,
                workspace_id=WORKSPACE,
                operation_id=TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
                acting_principal_id=APPROVER,
                resource_scope=work_item_resource_scope(work_item_id=WORK_ITEM),
                membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
            )
        )

    def authorize(
        self,
        request: CollaborativeWorkEnforcementRequest,
        *,
        source_agent_id: str = "",
        source_step_id: str | None = None,
    ) -> MeaningfulSideEffectAuthorizationResult:
        self.requests.append(request)
        return MeaningfulSideEffectAuthorizationResult(
            permitted=self.action is PolicyAction.ALLOW,
            decision=PolicyDecision(action=self.action),
            enforcement_result=self._enforcement,
            requires_governed_continuation=False,
        )


class NoStop:
    """No suspension: the write path tests are about approval and repetition, not about the kill switch."""

    def begin_write(self, scope: SfxScope, scenario_id: str, *, key: str) -> str:
        return key

    def end_write(self, scope: SfxScope, scenario_id: str, ticket: str, end: WriteEnd) -> None:
        return None


class Redrive:
    def admit(self, tenant_id: str, idempotency_key: str) -> PreEffectSuspendedWorkRecoveryAuthority:
        return PreEffectSuspendedWorkRecoveryAuthority(owner_id="recovery-owner", fence=1)


class World:
    def __init__(self, root: Path, *, redrive: Redrive | None = None, stop: WriteStop | None = None) -> None:
        self.harness = Harness()
        self.records = Platform("memory", root).open().records
        self.records.open_scenario(SCOPE, work_item_id=WORK_ITEM, principal_id=AUTHOR.principal_id, at=NOW)
        self.system = ControlledSystem()
        self.compensation = ControlledCompensation(self.system)
        self.authorization = Authorization(self.harness)
        self.ledger = InMemoryIdempotencyStore()
        self.approvals = ActionApprovalService(
            bindings=self.harness.service._bindings,
            artifact_versions=self.harness.artifacts.version,
            authority=self.harness.gate,
            decisions=PlatformApprovalDecisions(
                human_records=self.harness.human_records, finalizations=self.harness.finalizations
            ),
        )
        self.path = GovernedWritePath(
            records=self.records,
            approvals=self.approvals,
            authorization=self.authorization,
            ledger=self.ledger,
            connectors={"erp": self.system},
            compensation=self.compensation,
            clock=lambda: NOW,
            stop=stop or NoStop(),
            redrive=redrive,
        )
        self.inventory = self._inventory()
        self.records.append(SCOPE, self.inventory)

    def _inventory(self) -> SystemInventory:
        spec = specification(
            integrations_required=[{"integration_id": "erp", "purpose": "synthetic", "direction": "BIDIRECTIONAL"}]
        )
        spec = c.BusinessScenarioSpecification.sealed(
            **{**dict(spec), "artifact_id": sfx_artifact_id(spec.scenario_id, "specification")}
        )
        self.specification = spec
        self.records.append(SCOPE, spec)
        system = CustomerSystem(
            system_id="erp",
            name="Synthetic ERP",
            product="synthetic-erp",
            integration_ids=("erp",),
            data=(DataSet(data_id="orders", description="orders", classification="CONFIDENTIAL"),),
            operations=(
                SystemOperation(operation_id="read_orders", access="READ", data_id="orders"),
                SystemOperation(operation_id="reopen_order", access="WRITE", data_id="orders"),
                SystemOperation(operation_id="unmatched_write", access="WRITE", data_id="orders"),
                SystemOperation(operation_id="update_order", access="WRITE", data_id="orders"),
            ),
        )
        claim = ProviderClaim(
            system_id="erp",
            operation_ids=("read_orders", "reopen_order", "update_order"),
            kind=CapabilityKind.TOOL,
            logical_id="erp.read_orders",
            evidence_ref="evidence:provider-docs",
        )
        return build_system_inventory(
            spec,
            (system,),
            (claim,),
            catalog(),
            artifact_id=f"sfx:{spec.scenario_id}:system-inventory",
            version=1,
            created_at=NOW,
            created_by=AUTHOR,
        )

    def propose(
        self,
        *,
        request_ref: str = "request-1",
        value: str = "closed",
        operation_id: str = "update_order",
        connection_ref: str = "connection://tenant-lab/erp",
        name: str = "proposal-1",
        version: int = 1,
        store: bool = True,
    ) -> ActionProposal:
        proposal = propose_action(
            self.inventory,
            self.system,
            system_id="erp",
            operation_id=operation_id,
            connection_ref=connection_ref,
            resource="order-1",
            parameters=(ActionParameter(name="status", value=value),),
            request_ref=request_ref,
            compensation=CompensationPlan(
                operation_id="reopen_order", parameters=(ActionParameter(name="status", value="open"),)
            ),
            artifact_id=f"sfx:{self.inventory.scenario_id}:action-proposal:{name}",
            version=version,
            created_at=NOW,
            created_by=AUTHOR,
        )
        if store:
            self.records.append(SCOPE, proposal)
        return proposal

    def approve(self, proposal: ActionProposal, reviewed_digest: str | None = None) -> ActionApprovalRef:
        return self.approve_as(APPROVER, proposal, reviewed_digest)

    def approve_as(
        self, subject: str, proposal: ActionProposal, reviewed_digest: str | None = None
    ) -> ActionApprovalRef:
        version_ref = self.harness.publish(proposal)
        # The platform decision recorder owns an event loop, so it runs beside the test's loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                self.approvals.approve_action,
                proposal=proposal,
                reviewed_digest=reviewed_digest or proposal.canonical_digest,
                version_ref=version_ref,
                approver=evidence(subject),
                principal=principal(subject),
            ).result()

    async def execute(self, proposal: ActionProposal, approval: ActionApprovalRef | None) -> ActionOutcome:
        return await self.path.execute(SCOPE, proposal, approval, actor=AUTHOR, identity=identity())

    async def compensate(self, proposal: ActionProposal, approval: ActionApprovalRef | None) -> ActionOutcome:
        return await self.path.compensate(SCOPE, proposal, approval, actor=AUTHOR, identity=identity())


def identity() -> WriteExecutionIdentity:
    return WriteExecutionIdentity(mint_task_id(), mint_run_id(), mint_attempt_id(), mint_execution_id())
