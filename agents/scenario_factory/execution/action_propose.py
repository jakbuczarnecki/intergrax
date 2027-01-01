# © Artur Czarnecki. All rights reserved.

"""Proposing one write: only a matched WRITE operation of the inventory, only after a dry run."""

from __future__ import annotations

from datetime import datetime

from ..contracts import PrincipalRef
from ..resolution.inventory import SystemInventory
from .action_records import ActionParameter, ActionProposal, CompensationPlan, action_idempotency_key
from .errors import ActionRefused
from .write_ports import WriteConnector, WriteRequest


def require_writable(inventory: SystemInventory, system_id: str, operation_id: str) -> None:
    system = inventory.system(system_id)
    operation = None if system is None else system.operation(operation_id)
    if system is None or operation is None:
        raise ActionRefused("sfx.action.unknown_operation", f"{system_id}/{operation_id} is not in the inventory")
    if operation.access != "WRITE":
        raise ActionRefused("sfx.action.not_a_write", f"{operation_id} is declared as a read operation")
    if system.provider_of(operation_id) is None:
        raise ActionRefused("sfx.action.capability_gap", f"close the gap of {system_id}/{operation_id} first")


def propose_action(
    inventory: SystemInventory,
    connector: WriteConnector,
    *,
    system_id: str,
    operation_id: str,
    connection_ref: str,
    resource: str,
    parameters: tuple[ActionParameter, ...],
    request_ref: str,
    compensation: CompensationPlan,
    artifact_id: str,
    version: int,
    created_at: datetime,
    created_by: PrincipalRef,
) -> ActionProposal:
    """The sealed proposal with the dry-run result; nothing is written to the system."""
    inventory.verify_digest()
    require_writable(inventory, system_id, operation_id)
    require_writable(inventory, system_id, compensation.operation_id)
    preview = connector.dry_run(WriteRequest(connection_ref, operation_id, resource, parameters))
    return ActionProposal.sealed(
        tenant_id=inventory.tenant_id,
        workspace_id=inventory.workspace_id,
        work_item_id=inventory.work_item_id,
        scenario_id=inventory.scenario_id,
        artifact_id=artifact_id,
        version=version,
        created_at=created_at,
        created_by=created_by,
        inventory_ref=inventory.artifact_ref(),
        system_id=system_id,
        operation_id=operation_id,
        connection_ref=connection_ref,
        resource=resource,
        parameters=parameters,
        request_ref=request_ref,
        idempotency_key=action_idempotency_key(
            tenant_id=inventory.tenant_id,
            scenario_id=inventory.scenario_id,
            system_id=system_id,
            operation_id=operation_id,
            resource=resource,
            parameters=parameters,
            request_ref=request_ref,
        ),
        before_digest=preview.before_digest,
        planned_changes=preview.planned_changes,
        compensation=compensation,
    )
