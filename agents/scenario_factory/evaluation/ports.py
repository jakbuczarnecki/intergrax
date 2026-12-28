# © Artur Czarnecki. All rights reserved.

"""Read-only view of one finished run; provided by the sandbox execution (SFS-W2-06)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol

from agents.scenario_factory.contracts import ArtifactVersionRef
from agents.scenario_factory.testplan import CaseInputRef

CodeVerdict = Literal["PASSED", "FAILED", "BLOCKED", "ERROR"]
BlockedReason = Literal["POLICY", "ENVIRONMENT"]
ObservationStatus = Literal["COMPLETED", "FAILED", "BLOCKED", "NOT_RUN"]


class RunObservation(Protocol):
    @property
    def case_id(self) -> str: ...

    @property
    def status(self) -> ObservationStatus: ...

    @property
    def output(self) -> object | None: ...

    @property
    def evidence_refs(self) -> Sequence[str]: ...

    @property
    def inputs(self) -> Sequence[CaseInputRef]:
        """The sources the case received."""
        ...

    @property
    def failure_cause(self) -> str | None:
        """The stable code of why the sandbox failed the case, where it stated one."""
        ...


class RunUnderEvaluation(Protocol):
    @property
    def run_id(self) -> str: ...

    @property
    def tenant_id(self) -> str: ...

    @property
    def workspace_id(self) -> str: ...

    @property
    def scenario_id(self) -> str: ...

    @property
    def test_plan_ref(self) -> ArtifactVersionRef: ...

    @property
    def test_plan_digest(self) -> str: ...

    @property
    def package_tree_digest(self) -> str: ...

    @property
    def code_verdict(self) -> CodeVerdict: ...

    @property
    def blocked_reason(self) -> BlockedReason | None: ...

    @property
    def observations(self) -> Sequence[RunObservation]: ...
