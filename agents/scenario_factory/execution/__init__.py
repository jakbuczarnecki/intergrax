# © Artur Czarnecki. All rights reserved.

"""L2 sandbox execution of approved scenario packages through the canonical runtime (SFS-W2-06)."""

from __future__ import annotations

from .admission import ApprovedPackageRun, PackageProof
from .errors import (
    CodedSandboxFailure,
    DigestRefused,
    ExecutionRefused,
    IsolationRefused,
    PackageRefused,
    RunApprovalRefused,
    RunInProgress,
    RunRecordRefused,
    SafetyGateRefused,
    SandboxProfileRefused,
    TenantScopeRefused,
)
from .models import BlockedReason, CaseObservation, CaseStatus, CodeVerdict, RunIsolation, SandboxRunResult
from .ports import (
    BlueprintApprovalCheck,
    DeliveredPackage,
    IsolatedSandboxRuntime,
    PreparedCase,
    PreparingSandboxRuntime,
    ReadOnlySandboxRuntime,
    RuntimeExecution,
    SafetyGateSource,
    SafetyVerdict,
    SandboxRuntime,
)
from .read_only import READ_ONLY_RULE_ID, ReadOnlyScenarioPolicy, scenario_authorization
from .recorded import (
    MeasurementShaSource,
    RecordedSandboxRuns,
    RunRecordCheck,
    SandboxRunRecord,
    SandboxRunRecorder,
)
from .runner import PREPARATION_LIMIT_SECONDS, SandboxScenarioRunner

__all__ = [
    "ApprovedPackageRun",
    "BlockedReason",
    "BlueprintApprovalCheck",
    "CaseObservation",
    "CaseStatus",
    "CodeVerdict",
    "CodedSandboxFailure",
    "DeliveredPackage",
    "DigestRefused",
    "ExecutionRefused",
    "IsolatedSandboxRuntime",
    "IsolationRefused",
    "PackageProof",
    "MeasurementShaSource",
    "PREPARATION_LIMIT_SECONDS",
    "PackageRefused",
    "PreparedCase",
    "PreparingSandboxRuntime",
    "READ_ONLY_RULE_ID",
    "ReadOnlySandboxRuntime",
    "ReadOnlyScenarioPolicy",
    "RecordedSandboxRuns",
    "RunApprovalRefused",
    "RunIsolation",
    "RunRecordCheck",
    "RunInProgress",
    "RunRecordRefused",
    "RuntimeExecution",
    "SafetyGateRefused",
    "SafetyGateSource",
    "SafetyVerdict",
    "SandboxProfileRefused",
    "SandboxRunRecord",
    "SandboxRunRecorder",
    "SandboxRuntime",
    "SandboxRunResult",
    "SandboxScenarioRunner",
    "TenantScopeRefused",
    "scenario_authorization",
]
