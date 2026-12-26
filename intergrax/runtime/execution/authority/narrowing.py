# © Artur Czarnecki. All rights reserved.

"""Platform bound on every child authority resolution (IIS-W2-03)."""

from __future__ import annotations

from intergrax.contracts.delegation_authority import (
    DelegationAuthorityError,
    ParentExecutionAuthority,
    effective_delegation_to_parent_authority,
)
from intergrax.runtime.execution.authority.policy import ChildAuthorityResolution


def require_narrowing_resolution(
    parent: ParentExecutionAuthority,
    resolution: ChildAuthorityResolution,
) -> None:
    """
    Refuse a resolution wider than the immediate parent, whatever policy produced it.

    Also refuses a resolution whose delegation evidence does not describe the authority it
    grants under this parent (forged resolution).
    """
    if not isinstance(resolution, ChildAuthorityResolution):
        raise DelegationAuthorityError("authority policy returned no child authority resolution")
    child = resolution.authority
    if not parent.unrestricted:
        if child.unrestricted:
            raise DelegationAuthorityError("child authority is unrestricted under a restricted parent")
        widened = tuple(scope for scope in child.permission_scopes if scope not in parent.permission_scopes)
        if widened:
            raise DelegationAuthorityError(f"child authority exceeds parent authority: {widened!r}")
    effective = resolution.effective_delegation
    if effective is None:
        return
    if effective.parent_unrestricted != parent.unrestricted or not set(effective.parent_effective_scopes).issubset(
        parent.permission_scopes
    ):
        raise DelegationAuthorityError("delegation evidence does not describe the immediate parent")
    if child != effective_delegation_to_parent_authority(effective):
        raise DelegationAuthorityError("delegation evidence does not describe the granted authority")
