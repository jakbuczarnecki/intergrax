# © Artur Czarnecki. All rights reserved.

"""Restrictive authority policy of the SFX doors (H4, PC-3, OD-SFX-17, REQ-R2-001).

This module grants nothing. It only lowers or refuses: the effective level is the minimum of
the door, credential, actor and mode ceilings, so no mode can raise it. L3 is never available.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

from pydantic import ValidationError

from ..contracts import API_KEY_MAX_AUTHORITY_LEVEL, ActorKind, AuthorityLevel, Door, Identifier, SfxContractModel
from .errors import SfxPolicyError

Mode = Literal["MANUAL", "ASSISTED", "BOUNDED_AUTONOMOUS"]
CredentialKind = Literal["NONE", "API_KEY", "IDP_BEARER"]

#: Authority levels, weakest first.
LEVELS: Final[tuple[AuthorityLevel, ...]] = ("L0", "L1", "L2")
#: The offline CLI is limited to L0/L1 on local files; authenticated doors may carry L2.
DOOR_CEILING: Final[dict[Door, AuthorityLevel]] = {"CLI": "L1", "STUDIO": "L2", "MCP": "L2", "IDE": "L2"}
CREDENTIAL_CEILING: Final[dict[CredentialKind, AuthorityLevel]] = {
    "NONE": "L1",
    "API_KEY": API_KEY_MAX_AUTHORITY_LEVEL,
    "IDP_BEARER": "L2",
}
#: A non-human actor only proposes; a human approves and submits.
NON_HUMAN_CEILING: Final[AuthorityLevel] = "L1"
#: Modes that are available. ``BOUNDED_AUTONOMOUS`` needs a human grant that does not exist yet.
MODE_CEILING: Final[dict[Mode, AuthorityLevel]] = {"MANUAL": "L2", "ASSISTED": "L2"}


class SfxRequestContext(SfxContractModel):
    """Who asks, through which door, in which mode and for which level.

    ``mode`` and ``requested_level`` are free text so that an unknown value is refused with a
    typed ``sfx.error`` rather than a transport error.
    """

    door: Door
    mode: str = "MANUAL"
    requested_level: str | None = None
    credential: CredentialKind = "NONE"
    actor_kind: ActorKind = "HUMAN"
    tenant_id: Identifier | None = None
    #: Verified identity of an authenticated door; never taken from a payload.
    principal_id: Identifier | None = None
    #: The workspace the caller names at the door, for a payload that carries none.
    #: Naming it grants nothing: membership of the caller is checked for it.
    workspace_id: Identifier | None = None


def offline_context(
    *,
    mode: str = "MANUAL",
    requested_level: str | None = None,
    tenant_id: str | None = None,
) -> SfxRequestContext:
    """Context of the offline door: no credential, local files, never above L1."""
    try:
        return SfxRequestContext(door="CLI", mode=mode, requested_level=requested_level, tenant_id=tenant_id)
    except ValidationError as error:
        raise SfxPolicyError("sfx.policy.context_invalid", "the request context is invalid") from error


def _rank(level: AuthorityLevel) -> int:
    return LEVELS.index(level)


def _lowest(ceilings: list[AuthorityLevel]) -> AuthorityLevel:
    return LEVELS[min(_rank(level) for level in ceilings)]


def _known_level(value: str) -> AuthorityLevel:
    for level in LEVELS:
        if value == level:
            return level
    if value == "L3":
        raise SfxPolicyError("sfx.policy.l3_forbidden", "L3 is never granted by SFX")
    raise SfxPolicyError("sfx.policy.level_unknown", "unknown authority level")


def effective_ceiling(context: SfxRequestContext) -> AuthorityLevel:
    """Highest level this context may use; fails closed on an unknown or unavailable mode."""
    if context.mode not in get_args(Mode):
        raise SfxPolicyError("sfx.policy.mode_unknown", "unknown engineering mode")
    mode_ceiling: AuthorityLevel | None = next(
        (level for mode, level in MODE_CEILING.items() if mode == context.mode), None
    )
    if mode_ceiling is None:
        raise SfxPolicyError("sfx.policy.mode_not_available", f"mode {context.mode} is not available")
    ceilings: list[AuthorityLevel] = [DOOR_CEILING[context.door], CREDENTIAL_CEILING[context.credential], mode_ceiling]
    if context.actor_kind != "HUMAN":
        ceilings.append(NON_HUMAN_CEILING)
    return _lowest(ceilings)


def require_principal(context: SfxRequestContext) -> None:
    """Every door but the offline CLI needs an authenticated, tenant-bound caller."""
    if context.door == "CLI":
        return
    if context.credential == "NONE":
        raise SfxPolicyError("sfx.policy.principal_required", "this door needs an authenticated principal")
    if context.tenant_id is None:
        raise SfxPolicyError("sfx.policy.tenant_required", "this door needs a tenant")


def authorize(context: SfxRequestContext, *, operation_level: AuthorityLevel) -> AuthorityLevel:
    """Return the level the call runs at, or refuse. The result never exceeds the ceiling."""
    require_principal(context)
    ceiling = effective_ceiling(context)
    requested = operation_level if context.requested_level is None else _known_level(context.requested_level)
    if _rank(operation_level) > _rank(requested):
        raise SfxPolicyError("sfx.policy.level_insufficient", "the requested level is below the operation level")
    if _rank(requested) > _rank(ceiling):
        hint = "; use the API or MCP door" if context.door == "CLI" else ""
        raise SfxPolicyError("sfx.policy.authority_exceeded", f"level {requested} exceeds {ceiling}{hint}")
    return requested
