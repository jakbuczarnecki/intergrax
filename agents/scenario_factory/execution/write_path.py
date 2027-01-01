# © Artur Czarnecki. All rights reserved.

"""The one way the factory writes to a customer system (SFP-S9-05, HP-5, HP-7).

Every attempt needs the stored current proposal, the approval of exactly that proposal and an
ALLOW of the platform side-effect authorization. The suspension state is asked as the last step
before the write (SFP-S11-05). Compensation runs through the platform port.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from intergrax.contracts.collaborative_work import (
    CollaborativeWorkEnforcementRequest,
    MembershipResolutionMode,
    work_item_resource_scope,
)
from intergrax.contracts.compensation_side_effect_execution import (
    CompensationSideEffectExecutionPort,
    CompensationSideEffectInput,
)
from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId, TaskId
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.meaningful_side_effect import MeaningfulSideEffectKind, MeaningfulSideEffectRequest
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationPort,
    assert_consistent_meaningful_side_effect_authorization_result,
)

from ..contracts import BusinessScenarioSpecification, PrincipalRef, ScenarioType
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import ACTION_OUTCOME_KIND, SfxScope, sfx_artifact_id
from ..resolution.inventory import SystemInventory
from .action_approval import ActionApprovalService
from .action_propose import require_writable
from .action_records import ActionApprovalRef, ActionOutcome, ActionProposal, ActionStatus
from .errors import ActionRefused
from .read_only import scenario_authorization
from .write_ledger import Effect, EffectResult, WriteLedger
from .write_ports import ConnectorError, LookupStatus, RedriveAdmission, WriteConnector, WriteRequest
from .write_stop import WriteEnd, WriteStop

_WRITE_OPERATION = "sfx.action.write"
_COMPENSATE_OPERATION = "sfx.action.compensate"


@dataclass(frozen=True, slots=True)
class WriteExecutionIdentity:
    """The platform execution in which the write is asked for."""

    task_id: TaskId
    run_id: RunId
    attempt_id: AttemptId
    execution_id: ExecutionId


class GovernedWritePath:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        approvals: ActionApprovalService,
        authorization: MeaningfulSideEffectAuthorizationPort,
        ledger: IdempotencyStore,
        connectors: Mapping[str, WriteConnector],
        compensation: CompensationSideEffectExecutionPort,
        clock: Callable[[], datetime],
        stop: WriteStop,
        redrive: RedriveAdmission | None = None,
    ) -> None:
        self._records = records
        self._approvals = approvals
        self._authorization = authorization
        self._store = ledger
        self._ledger = WriteLedger(ledger, redrive)
        self._connectors = connectors
        self._compensation = compensation
        self._clock = clock
        self._stop = stop

    async def execute(
        self,
        scope: SfxScope,
        proposal: ActionProposal,
        approval: ActionApprovalRef | None,
        *,
        actor: PrincipalRef,
        identity: WriteExecutionIdentity,
    ) -> ActionOutcome:
        approval, connector = self._admit(scope, proposal, approval, actor, identity, _WRITE_OPERATION)
        key = proposal.idempotency_key
        if self._store.get_status(proposal.tenant_id, f"{key}:compensate") is not None:
            raise ActionRefused("sfx.action.compensated", "this write has a compensation; propose a new request")
        request = WriteRequest(proposal.connection_ref, proposal.operation_id, proposal.resource, proposal.parameters)

        def unchanged() -> None:
            try:
                preview = connector.dry_run(request)
            except ConnectorError as exc:
                raise ActionRefused(exc.code, "the dry run before the write failed; nothing was written") from exc
            if preview.before_digest != proposal.before_digest:
                raise ActionRefused("sfx.action.state_changed", "the resource changed after the dry run; propose again")

        async def apply() -> None:
            connector.apply(request, idempotency_key=key)

        result = await self._run_stoppable(
            scope,
            proposal.scenario_id,
            Effect(
                tenant_id=proposal.tenant_id,
                key=key,
                tool_id=f"sfx.write.{proposal.system_id}.{proposal.operation_id}",
                fingerprint=key,
                proposal_digest=proposal.canonical_digest,
                precondition=unchanged,
                perform=apply,
                lookup=lambda: connector.lookup(key),
            ),
        )
        if result.status is LookupStatus.APPLIED:
            status: ActionStatus = "ALREADY_APPLIED" if result.replayed else "APPLIED"
        elif result.status is LookupStatus.UNKNOWN:
            status = "UNKNOWN"
        else:
            status = "SILENT_LOSS" if result.acknowledged else "NOT_APPLIED"
        return self._record(scope, proposal, approval, actor, key, status, result)

    async def compensate(
        self,
        scope: SfxScope,
        proposal: ActionProposal,
        approval: ActionApprovalRef | None,
        *,
        actor: PrincipalRef,
        identity: WriteExecutionIdentity,
    ) -> ActionOutcome:
        """Run the approved compensation of a write that the system holds."""
        approval, connector = self._admit(scope, proposal, approval, actor, identity, _COMPENSATE_OPERATION)
        key = f"{proposal.idempotency_key}:compensate"
        plan = proposal.compensation

        def was_written() -> None:
            try:
                found = connector.lookup(proposal.idempotency_key)
            except ConnectorError as exc:
                raise ActionRefused(exc.code, "the write could not be checked; nothing was compensated") from exc
            if found is not LookupStatus.APPLIED:
                raise ActionRefused("sfx.action.nothing_to_compensate", f"the write is {found.value}")

        async def undo() -> None:
            outcome = await self._compensation.execute(
                CompensationSideEffectInput(
                    tenant_id=proposal.tenant_id,
                    run_id=identity.run_id,
                    agent_id="sfx.write_path",
                    step_index=0,
                    task_id=identity.task_id,
                    compensation_tool_id=plan.operation_id,
                    args={
                        "connection_ref": proposal.connection_ref,
                        "resource": proposal.resource,
                        "parameters": {item.name: item.value for item in plan.parameters},
                    },
                    idempotency_key=key,
                    original_side_effect_id=proposal.idempotency_key,
                )
            )
            if outcome.status != "success":
                raise ConnectorError(f"sfx.action.compensation_{outcome.status}", "the compensation did not run")

        result = await self._run_stoppable(
            scope,
            proposal.scenario_id,
            Effect(
                tenant_id=proposal.tenant_id,
                key=key,
                tool_id=f"sfx.compensate.{proposal.system_id}.{plan.operation_id}",
                fingerprint=proposal.idempotency_key,
                proposal_digest=proposal.canonical_digest,
                precondition=was_written,
                perform=undo,
                lookup=lambda: connector.lookup(key),
            ),
        )
        if result.status is LookupStatus.APPLIED:
            status: ActionStatus = "ALREADY_COMPENSATED" if result.replayed else "COMPENSATED"
        elif result.status is LookupStatus.UNKNOWN:
            status = "UNKNOWN"
        else:
            status = "SILENT_LOSS" if result.acknowledged else "NOT_APPLIED"
        return self._record(scope, proposal, approval, actor, key, status, result)

    async def _run_stoppable(self, scope: SfxScope, scenario_id: str, effect: Effect) -> EffectResult:
        """The stop is asked after every other check; an attempt that began ends in a known state."""
        ticket: str | None = None

        def open_attempt() -> None:
            nonlocal ticket
            effect.precondition()
            ticket = self._stop.begin_write(scope, scenario_id, key=effect.key)

        end = WriteEnd.OUTCOME_UNKNOWN
        try:
            result = await self._ledger.run(replace(effect, precondition=open_attempt))
            if result.status is LookupStatus.APPLIED:
                end = WriteEnd.DONE
            elif result.status is LookupStatus.NOT_APPLIED and not result.acknowledged:
                end = WriteEnd.REFUSED
            return result
        finally:
            if ticket is not None:
                self._stop.end_write(scope, scenario_id, ticket, end)

    def _admit(
        self,
        scope: SfxScope,
        proposal: ActionProposal,
        approval: ActionApprovalRef | None,
        actor: PrincipalRef,
        identity: WriteExecutionIdentity,
        operation: str,
    ) -> tuple[ActionApprovalRef, WriteConnector]:
        """Every refusal before the ledger is touched."""
        scope.require(tenant_id=proposal.tenant_id, workspace_id=proposal.workspace_id)
        self._approvals.require_action_approval(approval, proposal)
        assert approval is not None
        self._records.require_reference(scope, proposal.scenario_id, proposal.artifact_ref())
        if self._records.current_version_number(scope, proposal.artifact_id) != proposal.version:
            raise ActionRefused("sfx.action.superseded", "a newer version of the proposal exists")
        ref = proposal.inventory_ref
        self._records.require_reference(scope, proposal.scenario_id, ref)
        inventory = self._records.get(scope, ref.artifact_id, ref.version, SystemInventory)
        if inventory is None:
            raise ActionRefused("sfx.action.no_inventory", "the inventory of the proposal is not stored")
        require_writable(inventory, proposal.system_id, proposal.operation_id)
        scenario_type = self._scenario_type(scope, proposal, inventory)
        connector = self._connectors.get(proposal.system_id)
        if connector is None:
            raise ActionRefused("sfx.action.no_connector", f"no connector serves {proposal.system_id}")
        self._authorize(scenario_type, proposal, actor, identity, operation)
        return approval, connector

    def _scenario_type(
        self, scope: SfxScope, proposal: ActionProposal, inventory: SystemInventory
    ) -> ScenarioType | None:
        """The type the current specification states; without that record nothing is written."""
        artifact_id = inventory.specification_ref.artifact_id
        specification = self._records.current(scope, artifact_id, BusinessScenarioSpecification)
        if specification is None or specification.scenario_id != proposal.scenario_id:
            raise ActionRefused(
                "sfx.action.no_specification",
                "the specification of the inventory is not stored for this scenario; store it, then write",
            )
        return specification.scenario_type

    def _authorize(
        self,
        scenario_type: ScenarioType | None,
        proposal: ActionProposal,
        actor: PrincipalRef,
        identity: WriteExecutionIdentity,
        operation: str,
    ) -> None:
        result = scenario_authorization(scenario_type, self._authorization).authorize(
            CollaborativeWorkEnforcementRequest(
                tenant_id=proposal.tenant_id,
                workspace_id=proposal.workspace_id,
                operation_id=operation,
                acting_principal_id=actor.principal_id,
                resource_scope=work_item_resource_scope(work_item_id=proposal.work_item_id),
                membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
                meaningful_side_effect_request=MeaningfulSideEffectRequest(
                    action=operation,
                    kinds=(MeaningfulSideEffectKind.MUTATION,),
                    side_effect_scope_id=proposal.artifact_id,
                    side_effect_scope_digest=proposal.canonical_digest,
                    task_id=identity.task_id,
                    run_id=identity.run_id,
                    attempt_id=identity.attempt_id,
                    execution_id=identity.execution_id,
                    principal_id=actor.principal_id,
                    tenant_id=proposal.tenant_id,
                    resource=proposal.resource,
                    external_target=f"{proposal.system_id}:{proposal.operation_id}",
                ),
            ),
            source_agent_id="sfx.write_path",
        )
        assert_consistent_meaningful_side_effect_authorization_result(result)
        if not result.permitted:
            rule = result.decision.policy_rule_id or "unnamed rule"
            raise ActionRefused("sfx.action.not_authorized", f"policy answered {result.decision.action.value}: {rule}")

    def _record(
        self,
        scope: SfxScope,
        proposal: ActionProposal,
        approval: ActionApprovalRef,
        actor: PrincipalRef,
        key: str,
        status: ActionStatus,
        result: EffectResult,
    ) -> ActionOutcome:
        part = proposal.idempotency_key.removeprefix("sha256:")
        artifact_id = sfx_artifact_id(proposal.scenario_id, ACTION_OUTCOME_KIND, part)
        version = self._records.current_version_number(scope, artifact_id) + 1
        now = self._clock()
        outcome = ActionOutcome.sealed(
            tenant_id=proposal.tenant_id,
            workspace_id=proposal.workspace_id,
            work_item_id=proposal.work_item_id,
            scenario_id=proposal.scenario_id,
            artifact_id=artifact_id,
            version=version,
            created_at=now,
            created_by=actor,
            proposal_ref=proposal.artifact_ref(),
            approval_binding_id=approval.binding_id,
            idempotency_key=proposal.idempotency_key,
            status=status,
            connector_error=result.connector_error,
        )
        self._records.publish(
            scope,
            outcome,
            work_item_id=proposal.work_item_id,
            artifact_id=artifact_id,
            version=version,
            at=now,
            principal_id=actor.principal_id,
        )
        return outcome
