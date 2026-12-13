# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Posture contract of Nexus collaborators (ECS-X-PRODV-R2, POS-3).

The posture of a Nexus composition is the ``production_mode`` the owner (``NexusLoop`` or the router of a
``GraphExecutor``) was built with. A collaborator the caller supplies instead of the posture-aware default must
carry the same posture; a production owner refuses one that does not, so a lab collaborator never runs inside a
production loop silently. This module reads the posture of the collaborator; it does not define a second one.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

_MISSING = object()


@runtime_checkable
class PostureDeclaring(Protocol):
    """A collaborator that declares the posture it was built with."""

    @property
    def production_mode(self) -> object: ...


@runtime_checkable
class PostureGapsReporting(Protocol):
    """A collaborator that reports the roles that keep it from being production."""

    @property
    def posture_gaps(self) -> object: ...


@runtime_checkable
class UaepExecutorHolder(Protocol):
    """An engine that exposes the UAEP executor it executes with."""

    @property
    def uaep_executor(self) -> object: ...


def uaep_executor_of(engine: object) -> object | None:
    """The UAEP executor of ``engine``, or ``None`` when the engine exposes none."""
    if isinstance(engine, UaepExecutorHolder):
        return engine.uaep_executor
    return None


def declared_production_mode(collaborator: object, default: object = None) -> object:
    """The ``production_mode`` the collaborator declares, or ``default`` when it declares none."""
    if isinstance(collaborator, PostureDeclaring):
        return collaborator.production_mode
    return default


def require_production_collaborator(owner: str, role: str, collaborator: object) -> None:
    """Raise ``ValueError`` unless ``collaborator`` declares ``production_mode is True``.

    Call it only when the owner itself is a production composition; a non-production owner accepts any
    collaborator as before.
    """
    declared = declared_production_mode(collaborator, _MISSING)
    if declared is True:
        return
    shown = "declares no production_mode" if declared is _MISSING else f"has production_mode={declared!r}"
    gaps = collaborator.posture_gaps if isinstance(collaborator, PostureGapsReporting) else ()
    named = f" Roles that are not production: {', '.join(gaps)}." if gaps and isinstance(gaps, tuple) else ""
    raise ValueError(
        f"{owner} with production_mode=True refuses {role} {type(collaborator).__name__} that {shown}; "
        f"build it with production_mode=True.{named}",
    )


def effective_posture(router: object, *followers: object) -> bool:
    """Posture of a composite: the router's, and ``True`` only when every follower declares ``True`` as well."""
    return not posture_gaps(router, {str(index): follower for index, follower in enumerate(followers)})


def posture_gaps(router: object, roles: dict[str, object]) -> tuple[str, ...]:
    """Names of the roles that keep a composite from being production: the router first, then each role in
    ``roles`` whose collaborator does not declare ``production_mode is True``."""
    gaps = [] if declared_production_mode(router, False) is True else ["router"]
    gaps.extend(role for role, member in roles.items() if declared_production_mode(member, False) is not True)
    return tuple(gaps)
