# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the engineering handoff."""

from __future__ import annotations

from typing import ClassVar


class EngineeringHandoffError(RuntimeError):
    """The handoff was refused or failed; ``code`` is a stable ``sfx.engineering.*`` code."""

    code: ClassVar[str] = "sfx.engineering.refused"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.code}: {message}")


class TenantMismatch(EngineeringHandoffError):
    code = "sfx.engineering.tenant_mismatch"


class EngineeringModeNotSupported(EngineeringHandoffError):
    code = "sfx.engineering.mode_not_supported"


class BlueprintRefused(EngineeringHandoffError):
    """The blueprint or request does not match its digest, references or scaffold limits."""

    code = "sfx.engineering.blueprint_refused"


class ApprovalRefused(EngineeringHandoffError):
    code = "sfx.engineering.not_approved"


class WorkspaceRefused(EngineeringHandoffError):
    code = "sfx.engineering.workspace_refused"


class WorkspacePathTooLong(WorkspaceRefused):
    """A generated file would exceed the Windows path limit; a shorter workspace root is needed."""

    code = "sfx.engineering.workspace_path_too_long"


class ScaffoldFailed(EngineeringHandoffError):
    """The platform scaffold or the architecture conformance check did not succeed."""

    code = "sfx.engineering.scaffold_failed"
