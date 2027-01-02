# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 (M-5): the proof of an allow decision that every destructive ADAS store operation requires.

The control plane stays the only decider: ``AdasDataOperationAuthorizer`` asks it, audits the
answer and only then issues an ``AdasDataAuthorization``. A store accepts that exact object, for
its action, tenant, workspace and candidate, while the operation that obtained it runs.

This protects against in-process misuse and wiring mistakes: a consumer that only holds a store
cannot remove data or change a legal hold, and a value built by hand or copied is refused. It is
not a boundary against hostile code in the same process, which can reach the private issuing
function and the private store state, or compose its own authorizer over its own control plane.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from enum import StrEnum
from typing import final


class AdasDataLifecycleRefused(PermissionError):  # noqa: N818 - a decision, not a fault
    """The caller has no administrator decision for this operation; nothing was changed."""


class AdasDataAction(StrEnum):
    PLACE_LEGAL_HOLD = "place_legal_hold"
    RELEASE_LEGAL_HOLD = "release_legal_hold"
    COMPACT = "compact"
    PURGE = "purge"
    EXPORT_EVIDENCE = "export_evidence"


@final
@dataclass(frozen=True, slots=True, kw_only=True, eq=False, weakref_slot=True)
class AdasDataAuthorization:
    """One allow decision. Only an issued instance counts; equal fields prove nothing."""

    actor: str
    action: AdasDataAction
    tenant_id: str
    workspace_id: str
    operation_id: str
    #: The candidate of a legal hold decision; None for a decision over the whole scope.
    candidate_id: str | None = None


#: Compared by identity (``eq=False``): a hand-built or copied value is never a member.
_ISSUED: weakref.WeakSet[AdasDataAuthorization] = weakref.WeakSet()


def _issue_data_authorization(
    *,
    actor: str,
    action: AdasDataAction,
    tenant_id: str,
    workspace_id: str,
    operation_id: str,
    candidate_id: str | None,
) -> AdasDataAuthorization:
    """For ``AdasDataOperationAuthorizer`` alone, after an audited allow decision."""
    authorization = AdasDataAuthorization(
        actor=actor,
        action=action,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        operation_id=operation_id,
        candidate_id=candidate_id,
    )
    _ISSUED.add(authorization)
    return authorization


def _revoke_data_authorization(authorization: AdasDataAuthorization) -> None:
    """The operation ended: a repeat needs a new decision."""
    _ISSUED.discard(authorization)


def require_data_authorization(
    authorization: AdasDataAuthorization,
    *actions: AdasDataAction,
    tenant_id: str,
    workspace_id: str,
    candidate_id: str | None = None,
) -> None:
    """Raise unless ``authorization`` is issued and covers this action and target."""
    if type(authorization) is not AdasDataAuthorization or authorization not in _ISSUED:
        raise AdasDataLifecycleRefused("no issued authorization for this operation")
    if authorization.action not in actions:
        raise AdasDataLifecycleRefused(f"the authorization is for {authorization.action.value}")
    if (authorization.tenant_id, authorization.workspace_id) != (tenant_id, workspace_id):
        raise AdasDataLifecycleRefused("the authorization is for another tenant or workspace")
    if authorization.candidate_id != candidate_id:
        raise AdasDataLifecycleRefused("the authorization is for another resource")


def require_run_purge_authorization(
    authorization: AdasDataAuthorization,
    *,
    tenant_id: str,
    workspace_id: str,
    only_search_run_ids: frozenset[str] | None,
) -> None:
    """The stores of run records serve compaction and purge; compaction names the expired runs."""
    require_data_authorization(
        authorization,
        AdasDataAction.PURGE,
        AdasDataAction.COMPACT,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
    )
    if authorization.action is AdasDataAction.COMPACT and only_search_run_ids is None:
        raise AdasDataLifecycleRefused("a compaction authorization does not purge a whole scope")
