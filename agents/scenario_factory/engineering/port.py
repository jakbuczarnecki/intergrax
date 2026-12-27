# © Artur Czarnecki. All rights reserved.

"""The single ``EngineeringHandoffPort`` (H8, HO-1..HO-7) shared by both engineering modes."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from agents.scenario_factory.contracts import (
    ArtifactVersionRef,
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    SefJobRef,
)
from agents.scenario_factory.contracts.base import EngineeringMode


class EngineeringHandoffResult(Protocol):
    """What an adapter returns; job state and retries belong to the job owner (CON-15).

    ``output`` is the generated package of a finished build; ``sef_job_ref`` points to a
    build that runs elsewhere. Neither states a business result.
    """

    @property
    def handoff_request_ref(self) -> ArtifactVersionRef: ...

    @property
    def mode(self) -> EngineeringMode: ...

    @property
    def output(self) -> EngineeringJobOutput | None: ...

    @property
    def sef_job_ref(self) -> SefJobRef | None: ...


class BlueprintApprovalSource(Protocol):
    """Authoritative read of a recorded approval decision; a caller-supplied view is not trusted.

    An implementation returns only an approval that ``ScenarioApprovalService.require_valid``
    accepts, so a view without a backing decision binding never reaches the adapter.
    """

    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> ScenarioApprovalRef | None:
        """Return the approval bound to ``approval_ref`` in this tenant and workspace, else ``None``."""
        ...


@runtime_checkable
class EngineeringHandoffPort(Protocol):
    def hand_off(
        self,
        *,
        tenant_id: str,
        request: EngineeringHandoffRequest,
        blueprint: ScenarioBlueprint,
        workspace_root: Path,
    ) -> EngineeringHandoffResult:
        """Build the approved blueprint in ``request.mode``; refuse with ``EngineeringHandoffError``."""
        ...
