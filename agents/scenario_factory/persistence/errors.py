# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the SFX persistence adapters; every one fails closed."""

from __future__ import annotations


class SfxPersistenceError(Exception):
    """Base of all refusals of the SFX persistence adapters."""

    code: str = "sfx.persistence.error"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.code}: {message}")


class SfxScopeViolation(SfxPersistenceError):
    """A record, reference or identifier does not belong to the caller's scope."""

    code = "sfx.persistence.scope_violation"


class SfxNotFound(SfxPersistenceError):
    """The requested record does not exist in the caller's scope."""

    code = "sfx.persistence.not_found"


class SfxConflict(SfxPersistenceError):
    """Compare-and-swap lost or the version already exists; re-read before retrying."""

    code = "sfx.persistence.conflict"


class SfxIntegrityError(SfxPersistenceError):
    """Stored data does not match its digest, media type, identity or chain."""

    code = "sfx.persistence.integrity"


class SfxTransitionRejected(SfxPersistenceError):
    """A lifecycle event does not follow the current state or lacks its approval."""

    code = "sfx.lifecycle.transition_rejected"
