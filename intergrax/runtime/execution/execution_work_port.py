# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Neutral child execution work submission seam (DS-NEXUS-01)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from intergrax.agent_distribution.delegated_subtasks import (
    DelegatedChildExecutionOptions,
    DelegatedSubtaskDelegate,
)
from intergrax.contracts.child_execution_context_inheritance import (
    ChildExecutionContextInheritancePort,
)
from intergrax.runtime.execution.authority.policy import (
    DefaultStrictAuthorityPolicy,
    ExecutionAuthorityPolicy,
)
from intergrax.runtime.execution.boundary import (
    ExecutionAdmissionHook,
    ExecutionDelegate,
)
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedger
from intergrax.runtime.execution.budget.policy import (
    DefaultSharedPoolBudgetPolicy,
    ExecutionBudgetAllocationPolicy,
)
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.nexus.budget.budget_models import RunBudget

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")
ResultT = TypeVar("ResultT", covariant=True)
DelegatedRequestT = TypeVar("DelegatedRequestT")
DelegatedResultT = TypeVar("DelegatedResultT")


@dataclass(frozen=True, slots=True)
class DelegatedSpecialistChildWorkEnvelope(Generic[DelegatedRequestT, DelegatedResultT]):  # noqa: UP046
    """Typed child-work payload for delegated specialist execution (AC-4 / U4)."""

    domain_request: DelegatedRequestT
    specialist: DelegatedSubtaskDelegate[DelegatedRequestT, DelegatedResultT]
    options: DelegatedChildExecutionOptions | None = None


class ExecutionWorkPort(Protocol[InputT, OutputT, ResultT]):
    """Typed neutral port for submitting canonical Execution work from active Execution."""

    async def execute(
        self,
        request: ExecutionRequest[InputT, OutputT],
    ) -> ResultT: ...


class ChildExecutionWorkPort(Generic[InputT, OutputT, ResultT]):  # noqa: UP046
    """
    Submit canonical Execution work as a child Execution under the active parent.

    Physical strategy routing is supplied by the wired Execution delegate at
    composition root — typically :class:`StrategyExecutionRouter`.
    """

    __slots__ = ("_child_runner", "_delegate")

    def __init__(
        self,
        delegate: ExecutionDelegate[ExecutionRequest[InputT, OutputT], ResultT],
        *,
        ledger: ExecutionBudgetLedger | None = None,
        child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
        authority_policy: ExecutionAuthorityPolicy | None = None,
    ) -> None:
        self._child_runner = ChildExecutionRunner[
            ExecutionRequest[InputT, OutputT],
            ResultT,
        ](
            authority_policy=authority_policy,
            ledger=ledger,
            child_context_inheritance=child_context_inheritance,
        )
        self._delegate = delegate

    async def execute(
        self,
        request: ExecutionRequest[InputT, OutputT],
    ) -> ResultT:
        return await self._child_runner.execute(
            request=request,
            delegate=self._delegate,
        )


def child_execution_work_port(  # noqa: UP047
    delegate: ExecutionDelegate[ExecutionRequest[InputT, OutputT], ResultT],
    *,
    ledger: ExecutionBudgetLedger | None = None,
    child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
    authority_policy: ExecutionAuthorityPolicy | None = None,
) -> ChildExecutionWorkPort[InputT, OutputT, ResultT]:
    """Build a child-work port backed by canonical child execution lineage."""
    return ChildExecutionWorkPort(
        delegate,
        ledger=ledger,
        child_context_inheritance=child_context_inheritance,
        authority_policy=authority_policy,
    )


class _DelegatedSpecialistEnvelopeDelegate(Generic[DelegatedRequestT, DelegatedResultT]):  # noqa: UP046
    """Routes envelope-bearing execution requests to the per-invocation specialist."""

    async def execute(
        self,
        request: ExecutionRequest[
            DelegatedSpecialistChildWorkEnvelope[DelegatedRequestT, DelegatedResultT],
            DelegatedResultT,
        ],
    ) -> DelegatedResultT:
        envelope = request.input
        return await envelope.specialist.execute(envelope.domain_request)


class DelegatedSubtaskChildExecutionWorkPort(Generic[DelegatedRequestT, DelegatedResultT]):  # noqa: UP046
    """
    Canonical child work owner for delegated specialist invocations (U4 / EP-15).

    Implements :class:`ExecutionWorkPort` with envelope-shaped requests so
    :class:`ChildExecutionRunner` remains an internal runtime detail.
    """

    __slots__ = ("_child_runner", "_delegate")

    def __init__(
        self,
        *,
        ledger: ExecutionBudgetLedger | None = None,
        child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
        authority_policy: ExecutionAuthorityPolicy | None = None,
    ) -> None:
        self._delegate = _DelegatedSpecialistEnvelopeDelegate[
            DelegatedRequestT,
            DelegatedResultT,
        ]()
        self._child_runner = ChildExecutionRunner[
            ExecutionRequest[
                DelegatedSpecialistChildWorkEnvelope[DelegatedRequestT, DelegatedResultT],
                DelegatedResultT,
            ],
            DelegatedResultT,
        ](
            authority_policy=authority_policy,
            fallback_ledger=ledger,
            child_context_inheritance=child_context_inheritance,
        )

    async def execute(
        self,
        request: ExecutionRequest[
            DelegatedSpecialistChildWorkEnvelope[DelegatedRequestT, DelegatedResultT],
            DelegatedResultT,
        ],
    ) -> DelegatedResultT:
        envelope = request.input
        options = envelope.options
        requested_permission_scopes = None if options is None else options.requested_permission_scopes
        requested_budget: RunBudget | None = None
        if options is not None and options.requested_budget is not None:
            budget = options.requested_budget
            if type(budget) is not RunBudget:
                raise TypeError(
                    "requested_budget must be RunBudget for DelegatedSubtaskChildExecutionWorkPort",
                )
            requested_budget = budget
        return await self._child_runner.execute(
            request=request,
            delegate=self._delegate,
            requested_permission_scopes=requested_permission_scopes,
            requested_budget=requested_budget,
        )


def delegated_subtask_child_execution_work_port(
    *,
    ledger: ExecutionBudgetLedger | None = None,
    child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
    authority_policy: ExecutionAuthorityPolicy | None = None,
) -> DelegatedSubtaskChildExecutionWorkPort[DelegatedRequestT, DelegatedResultT]:
    """Build canonical delegated-subtask child work port at composition root."""
    return DelegatedSubtaskChildExecutionWorkPort(
        ledger=ledger,
        child_context_inheritance=child_context_inheritance,
        authority_policy=authority_policy,
    )


WorkT = TypeVar("WorkT")
ChildResultT = TypeVar("ChildResultT")


class DelegatedProviderChildExecutionEngine(Generic[WorkT, ChildResultT]):  # noqa: UP046
    """
    Canonical child execution owner for delegated provider adoption (P2.1 / U5).

    Keeps :class:`ChildExecutionRunner` construction on the frozen adapter surface.
    """

    __slots__ = ("_child_runner",)

    def __init__(
        self,
        *,
        ledger: ExecutionBudgetLedger | None = None,
        authority_policy: ExecutionAuthorityPolicy | None = None,
        budget_policy: ExecutionBudgetAllocationPolicy | None = None,
        child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
    ) -> None:
        self._child_runner = ChildExecutionRunner[WorkT, ChildResultT](
            authority_policy=(authority_policy if authority_policy is not None else DefaultStrictAuthorityPolicy()),
            budget_policy=(budget_policy if budget_policy is not None else DefaultSharedPoolBudgetPolicy()),
            ledger=ledger,
            child_context_inheritance=child_context_inheritance,
        )

    async def execute(
        self,
        *,
        request: WorkT,
        delegate: ExecutionDelegate[WorkT, ChildResultT],
        admission_hooks: tuple[ExecutionAdmissionHook[WorkT], ...] = (),
        requested_permission_scopes: tuple[str, ...] | None = None,
        requested_budget: RunBudget | None = None,
    ) -> ChildResultT:
        return await self._child_runner.execute(
            request=request,
            delegate=delegate,
            admission_hooks=admission_hooks,
            requested_permission_scopes=requested_permission_scopes,
            requested_budget=requested_budget,
        )
