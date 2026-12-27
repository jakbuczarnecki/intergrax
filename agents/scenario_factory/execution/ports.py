# © Artur Czarnecki. All rights reserved.

"""What the runner reads from the runtime host, approval (CON-13) and safety gates (SFS-W2-05)."""

from __future__ import annotations

from typing import Protocol

from intergrax.contracts.execution_identity import TaskId
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.task.task import TaskResult

from agents.scenario_factory.contracts import (
    ApprovalKind,
    PrincipalRef,
    ScenarioApprovalRef,
    SfxArtifactRecord,
)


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


class RuntimeExecution(Protocol):
    """Satisfied by the platform ``ScenarioRuntimeExecutionResult``."""

    @property
    def task_result(self) -> TaskResult: ...

    @property
    def task_id(self) -> TaskId: ...

    @property
    def run_id(self) -> str: ...


class SandboxRuntime(Protocol):
    """The composed scenario runtime of one tenant.

    Tier-2 cannot import ``intergrax.applications``, so the Tier-3 composition root implements
    this over one ``ScenarioRuntimeComposition``, and only so: ``execute`` is
    ``execute_scenario_task``, the other members are read from that composition and its cost
    wiring. No other implementation is a run path.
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
