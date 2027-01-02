# © Artur Czarnecki. All rights reserved.

"""Deployment record, composition, starts and their worker (SFP-S11-02); kill switch, rollback, incidents (S11-05)."""

from __future__ import annotations

from .admission import AdmissionDecisionSource, AdmissionGate
from .composition import ComposedScenario, PackageRoots, ScenarioComposer, ScenarioRuntime, ScenarioRuntimeBuilder
from .contracts import (
    AdmissionDecisionView,
    AdmissionUse,
    DeploymentEnvironment,
    DeploymentRecord,
    RollbackTarget,
    ScheduleSpec,
    StartPlan,
)
from .errors import DeploymentRefused
from .follow_up import RunFollowUp
from .incident import IncidentService
from .incident_contracts import IncidentEvidence, IncidentRecord
from .journal import RunRef, RunState
from .ledger import StartLedger
from .service import DeploymentOrder, DeploymentService
from .starter import (
    DeploymentStarter,
    ReconcileResult,
    StartGuard,
    StartOutcome,
    TickResult,
    event_key,
    person_key,
)
from .suspension import SUSPENSION_LIMIT_SECONDS, SuspensionBoard
from .worker import RunResult, ScenarioRunner, StartJob, StartJobHandler, build_start_worker

__all__ = [
    "AdmissionDecisionSource",
    "AdmissionDecisionView",
    "AdmissionGate",
    "AdmissionUse",
    "ComposedScenario",
    "DeploymentEnvironment",
    "DeploymentOrder",
    "DeploymentRecord",
    "DeploymentRefused",
    "DeploymentService",
    "DeploymentStarter",
    "IncidentEvidence",
    "IncidentRecord",
    "IncidentService",
    "RunRef",
    "RunFollowUp",
    "RunResult",
    "RunState",
    "SUSPENSION_LIMIT_SECONDS",
    "ScenarioRunner",
    "StartJob",
    "StartJobHandler",
    "SuspensionBoard",
    "build_start_worker",
    "ScenarioRuntime",
    "PackageRoots",
    "ReconcileResult",
    "RollbackTarget",
    "ScenarioComposer",
    "ScenarioRuntimeBuilder",
    "ScheduleSpec",
    "StartGuard",
    "StartLedger",
    "StartOutcome",
    "StartPlan",
    "TickResult",
    "event_key",
    "person_key",
]
