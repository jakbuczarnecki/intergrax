# © Artur Czarnecki. All rights reserved.

"""Typed refusals of a delegated submit; every one of them means nothing was sent."""

from __future__ import annotations

from ..agentic.errors import DelegatedSubmitRefused


class DelegationDisabled(DelegatedSubmitRefused):
    """Delegated submit is off (the default)."""

    code = "sfx.engineering.delegation_disabled"


class SefGrantValidationMissing(DelegatedSubmitRefused):
    """SEF-X did not prove that it validates this grant for this intent."""

    code = "sfx.engineering.sef_grant_validation_missing"


class GrantRefused(DelegatedSubmitRefused):
    """The grant is missing, expired, revoked, exhausted, foreign or unverifiable."""

    code = "sfx.engineering.grant_refused"

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        #: ``AutonomyRefused.reason`` when the grant owner itself refused; else ``None``.
        self.reason = reason


class DelegationScopeRefused(DelegatedSubmitRefused):
    """The intent would leave the scope of the grant or of the mission."""

    code = "sfx.engineering.delegation_scope_refused"
