# © Artur Czarnecki. All rights reserved.

"""The capabilities the operations act through. An unbound port refuses; nothing is stubbed."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..blueprint import ScenarioApprovalService
from ..engineering.agentic import AgenticEngineeringAdapter
from ..evaluation import ScenarioEvaluationService
from ..execution import SandboxRuntime, SandboxScenarioRunner
from ..jobs import EngineeringJobService
from ..persistence import ScenarioSessionStore, SfxArtifactStore
from ..safety import RecordedSafetyGates, SafetyGateService
from .discovery_records import StoredDiscoveryRecords
from .errors import SfxError


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class SfxPorts:
    records: SfxArtifactStore | None = None
    sessions: ScenarioSessionStore | None = None
    approvals: ScenarioApprovalService | None = None
    jobs: EngineeringJobService | None = None
    #: The worker principal that engineering jobs are assigned to and run as.
    job_worker_principal_id: str | None = None
    #: Server-configured directory of generated trees; a caller never names a path.
    workspace_root: Path | None = None
    safety: SafetyGateService | None = None
    recorded_safety: RecordedSafetyGates | None = None
    sandbox: SandboxScenarioRunner | None = None
    #: The sandbox runtime of one tenant.
    sandbox_runtime: Callable[[str], SandboxRuntime] | None = None
    evaluation: ScenarioEvaluationService | None = None
    agentic: AgenticEngineeringAdapter | None = None
    discovery_records: StoredDiscoveryRecords | None = None
    clock: Callable[[], datetime] = field(default=_now)


def bound[PortT](port: PortT | None, name: str) -> PortT:
    if port is None:
        raise SfxError("sfx.port.unbound", f"no implementation of {name} is composed into this host")
    return port
