# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Posture contract of Nexus collaborators (ECS-X-PRODV-R2, POS-3).

The posture of a Nexus composition is the ``production_mode`` the owner (``NexusLoop`` or the router of a
``GraphExecutor``) was built with. A collaborator the caller supplies instead of the posture-aware default must
carry the same posture; a production owner refuses one that does not, so a lab collaborator never runs inside a
production loop silently. This module reads the posture of the collaborator; it does not define a second one.
"""

from __future__ import annotations

_MISSING = object()


def require_production_collaborator(owner: str, role: str, collaborator: object) -> None:
    """Raise ``ValueError`` unless ``collaborator`` declares ``production_mode is True``.

    Call it only when the owner itself is a production composition; a non-production owner accepts any
    collaborator as before.
    """
    declared = getattr(collaborator, "production_mode", _MISSING)
    if declared is True:
        return
    shown = "declares no production_mode" if declared is _MISSING else f"has production_mode={declared!r}"
    raise ValueError(
        f"{owner} with production_mode=True refuses {role} {type(collaborator).__name__} that {shown}; "
        "build it with production_mode=True.",
    )


def effective_posture(router: object, *followers: object) -> bool:
    """Posture of a composite: the router's, and ``True`` only when every follower declares ``True`` as well."""
    if getattr(router, "production_mode", False) is not True:
        return False
    return all(getattr(follower, "production_mode", False) is True for follower in followers)
