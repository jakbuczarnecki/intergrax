# © Artur Czarnecki. All rights reserved.

"""The model configuration operations: read it, change it, test a model (SFP-S13-09).

Reading is for every member. Changing and testing need the workspace role ``admin`` and, as
every L2 operation, a person authenticated by the identity provider.
"""

from __future__ import annotations

from typing import Annotated, Literal

from intergrax.contracts.collaborative_work import WorkspaceMembershipRole
from pydantic import Field

from ..contracts import SfxContractModel
from ..contracts.base import ArrayOf, Identifier, NonNegativeInt
from ..contracts.intent import ModelFailure
from ..model_configuration.contracts import (
    MAX_CHOICES,
    ConnectionId,
    ModelChoice,
    ModelConnection,
    ModelName,
    Purpose,
)
from ..model_configuration.service import Change
from . import commands as c
from .discovery_models import model_service
from .errors import SfxError, SfxPolicyError
from .layer import SfxResult
from .model_views import (
    ModelConfigurationView,
    all_data_classes,
    all_purposes,
    effective_view,
    history_views,
    provider_views,
)
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import actor_of, command_operation, principal_of, record_result, scope_of, view_result


class ModelConfigurationQuery(c.Command):
    pass


class ModelConfigureCommand(c.Command):
    action: Literal["SET_CONNECTION", "REMOVE_CONNECTION", "ASSIGN", "UNASSIGN"]
    #: The version this change was made against; ``0`` when nothing is configured yet.
    expected_version: NonNegativeInt
    connection: ModelConnection | None = None
    connection_id: ConnectionId | None = None
    purpose: Purpose | None = None
    choices: Annotated[ArrayOf[ModelChoice], Field(min_length=1, max_length=MAX_CHOICES)] | None = None


class ModelTestCommand(c.Command):
    connection_id: ConnectionId
    model: ModelName


class ModelTestView(SfxContractModel):
    connection_id: Identifier
    model: str
    passed: bool
    #: ``None``: the model answered.
    cause: ModelFailure | None = None


def _is_admin(ports: SfxPorts, workspace_id: str, context: SfxRequestContext) -> bool:
    membership = bound(ports.memberships, "workspace memberships").get_for_principal(
        tenant_id=context.tenant_id or "", workspace_id=workspace_id, principal_id=principal_of(context)
    )
    return membership is not None and membership.role is WorkspaceMembershipRole.ADMIN


def _require_admin(ports: SfxPorts, workspace_id: str, context: SfxRequestContext) -> None:
    if not _is_admin(ports, workspace_id, context):
        raise SfxPolicyError(
            "sfx.policy.role_required",
            "changing or testing the model configuration needs the workspace role admin; ask an administrator",
        )


def _required[ValueT](value: ValueT | None, member: str) -> ValueT:
    if value is None:
        raise SfxError("sfx.validation.failed", f"this action needs {member}", pointer=f"/{member}")
    return value


def _configuration(ports: SfxPorts, command: ModelConfigurationQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    history = model_service(ports).store.history(scope)
    record = history[-1] if history else None
    view = ModelConfigurationView(
        workspace_id=scope.workspace_id,
        version=0 if record is None else record.version,
        connections=() if record is None else record.connections,
        assignments=() if record is None else record.assignments,
        effective=tuple(effective_view(ports, record, purpose) for purpose in all_purposes()),
        history=history_views(history),
        providers=provider_views(),
        purposes=all_purposes(),
        data_classes=all_data_classes(),
        can_change=_is_admin(ports, scope.workspace_id, context),
    )
    return view_result("sfx.model_configuration", "sfx.model_configuration_view.v1", view)


def _configure(ports: SfxPorts, command: ModelConfigureCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    service = model_service(ports)
    _require_admin(ports, scope.workspace_id, context)
    change = Change(scope, actor_of(context), ports.clock(), command.expected_version)
    if command.action == "SET_CONNECTION":
        record = service.set_connection(change, _required(command.connection, "connection"))
    elif command.action == "REMOVE_CONNECTION":
        record = service.remove_connection(change, _required(command.connection_id, "connection_id"))
    elif command.action == "ASSIGN":
        record = service.assign(change, _required(command.purpose, "purpose"), _required(command.choices, "choices"))
    else:
        record = service.unassign(change, _required(command.purpose, "purpose"))
    return record_result("sfx.model_configure", record)


def _test(ports: SfxPorts, command: ModelTestCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    service = model_service(ports)
    _require_admin(ports, scope.workspace_id, context)
    result = service.test(scope, command.connection_id, command.model)
    view = ModelTestView(
        connection_id=command.connection_id, model=command.model, passed=result.passed, cause=result.cause
    )
    return view_result("sfx.model_test", "sfx.model_test_view.v1", view)


MODEL_OPERATIONS = (
    command_operation("sfx.model_configuration", "L0", ModelConfigurationQuery, _configuration, writes=False),
    command_operation("sfx.model_configure", "L2", ModelConfigureCommand, _configure),
    command_operation("sfx.model_test", "L2", ModelTestCommand, _test),
)
