# © Artur Czarnecki. All rights reserved.

"""What the runner reads from the runtime host, approval (CON-13) and safety gates (SFS-W2-05)."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager, AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from intergrax.contracts.execution_identity import TaskId
from intergrax.contracts.meaningful_side_effect_authorization import MeaningfulSideEffectAuthorizationPort
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.task.task import TaskState

from agents.scenario_factory.blueprint import SandboxBudgets
from agents.scenario_factory.contracts import (
    ApprovalKind,
    EngineeringMode,
    PrincipalRef,
    ScenarioApprovalRef,
    SfxArtifactRecord,
)
from agents.scenario_factory.persistence import SfxScope

from .models import RunIsolation


class BlueprintApprovalCheck(Protocol):
    """Satisfied by ``blueprint.ScenarioApprovalService``; raises ``ValueError`` when invalid."""

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None: ...


class SafetyVerdict(Protocol):
    """Recorded verdict of all safety gates for one exact package tree."""

    @property
    def tenant_id(self) -> str: ...

    @property
    def package_tree_digest(self) -> str: ...

    @property
    def passed(self) -> bool: ...


class SafetyGateSource(Protocol):
    """Authoritative read of the gate verdict; ``None`` means the gates did not run."""

    def verdict(
        self, *, tenant_id: str, workspace_id: str, scenario_id: str, package_tree_digest: str
    ) -> SafetyVerdict | None: ...


class ExclusiveRuns(Protocol):
    """Satisfied by ``jobs.SandboxRunClaims``: at most one run of a package at a time."""

    def exclusive(
        self, scope: SfxScope, *, scenario_id: str, package_tree_digest: str, run_id: str
    ) -> AbstractContextManager[None]:
        """Raise ``RunInProgress`` while another run of the package goes on."""
        ...


class TaskOutcome(Protocol):
    """What a run reads of a ``TaskResult``."""

    @property
    def state(self) -> TaskState: ...

    @property
    def answer(self) -> str: ...


class RuntimeExecution(Protocol):
    """Satisfied by the platform ``ScenarioRuntimeExecutionResult``."""

    @property
    def task_result(self) -> TaskOutcome: ...

    @property
    def task_id(self) -> TaskId: ...

    @property
    def run_id(self) -> str: ...


@dataclass(frozen=True, slots=True)
class DeliveredPackage:
    """What the host's own engineering job record states about the package of one run."""

    package_id: str
    package_root: Path
    mode: EngineeringMode
    generated_tree_digest: str
    budgets: SandboxBudgets


class SandboxRuntime(Protocol):
    """The composed scenario runtime of one tenant.

    Tier-2 cannot import ``intergrax.applications``, so the Tier-3 composition root implements
    this over one ``ScenarioRuntimeComposition``, and only so: ``execute`` is
    ``execute_scenario_task``, the other members state what that composition and its cost wiring
    enforce. The composition may live in another process. No other implementation is a run path.
    """

    @property
    def tenant_id(self) -> str: ...

    @property
    def runtime_mode(self) -> str | None:
        """Value of the composition's ``ScenarioRuntimeMode``."""
        ...

    @property
    def enforced_budget(self) -> RunBudget | None:
        """The run budget the runtime enforces."""
        ...

    @property
    def aborts_on_budget(self) -> bool: ...

    async def execute(self, *, message: str, user_id: str, task_id: TaskId) -> RuntimeExecution: ...


@runtime_checkable
class ReadOnlySandboxRuntime(SandboxRuntime, Protocol):
    """A runtime that states the authorization port it composed its write channels with."""

    @property
    def write_authorization(self) -> MeaningfulSideEffectAuthorizationPort:
        """``scenario_authorization`` of the scenario type, not a port of the runtime's choice."""
        ...


class PreparedCase(Protocol):
    """One case whose runtime is ready: no package code has run yet."""

    async def execute(self) -> RuntimeExecution: ...


@runtime_checkable
class PreparingSandboxRuntime(SandboxRuntime, Protocol):
    """A runtime that must be started before the scenario can work, e.g. in another process.

    Entering ``prepare`` returns when the runtime is ready and before any package code is
    loaded; leaving it ends everything it started. The runner starts the approved wall time
    at ``PreparedCase.execute`` and bounds the preparation separately.
    """

    def prepare(self, *, message: str, user_id: str, task_id: TaskId) -> AbstractAsyncContextManager[PreparedCase]: ...


@runtime_checkable
class IsolatedSandboxRuntime(SandboxRuntime, Protocol):
    """A runtime whose package code runs only inside an attested platform sandbox."""

    async def require_isolation(self) -> RunIsolation:
        """Attest the isolation before a run starts; ``IsolationRefused`` otherwise, nothing uploaded."""
        ...
