# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Execution-owned root execution composition port (AHS-XP-01).

Runs one task through the canonical ``UnifiedTaskRunner`` with admission, an optional
sandbox requirement and a per-run budget. The effective configuration digest is part of
the run identity: ``run_id`` is derived from the digest and a per-execution nonce, so a
verifier can recompute the binding without reading metadata. Consumers (for example the
ADAS adapter) depend on this module; this module depends on no consumer.
"""

from __future__ import annotations

import hashlib
import json
import sys
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    TaskId,
    mint_task_id,
    validate_execution_id,
    validate_run_id,
)
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.runtime_cost import tokens_to_cost_units
from intergrax.runtime.execution.identity_authority import default_execution_identity_authority
from intergrax.runtime.governance.active_execution_governance_identity import (
    peek_active_execution_governance_identity,
)
from intergrax.runtime.task.task import Task, TaskContext, TaskResult
from intergrax.runtime.task.task_state import TaskState

CONFIGURATION_DIGEST_METADATA_KEY = "root_execution.configuration_digest"
LAB_METADATA_KEY = "root_execution.lab"
CONFIGURATION_METADATA_KEY = "root_execution.configuration"

STAGE_ADMISSION = "admission"
STAGE_SANDBOX = "sandbox"
STAGE_EXECUTION = "execution"


class RootExecutionSandboxError(Exception):
    """Raised by a sandbox provider when the sandbox could not be established or used."""


def effective_configuration_digest(configuration: Mapping[str, Any]) -> str:
    """Stable sha256 hex of a JSON-serializable effective configuration."""
    try:
        canonical = json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("effective configuration must be JSON-serializable") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_id_bound_to_configuration(configuration_digest: str, nonce: str) -> RunId:
    """Derive the run id from the configuration digest and a per-execution nonce."""
    suffix = hashlib.sha256(f"{configuration_digest}:{nonce}".encode()).hexdigest()[:32]
    return validate_run_id(f"run_{suffix}")


def execution_id_for_run(run_id: RunId) -> ExecutionId:
    """Arm-level execution reference derived from the bound run id."""
    suffix = hashlib.sha256(f"root-execution:{run_id}".encode()).hexdigest()[:32]
    return validate_execution_id(f"exec_{suffix}")


@dataclass(frozen=True, slots=True)
class RootExecutionIdentity:
    task_id: TaskId
    run_id: RunId
    attempt_id: AttemptId
    execution_id: ExecutionId
    configuration_digest: str
    nonce: str

    def binding_holds(self) -> bool:
        """True when ``run_id`` is the derivation of the digest and nonce (identity binding)."""
        return self.run_id == run_id_bound_to_configuration(self.configuration_digest, self.nonce)


@dataclass(frozen=True, slots=True)
class RootExecutionRequest:
    tenant_id: str
    user_id: str
    agent_id: str
    message: str
    effective_configuration: Mapping[str, Any]
    run_budget: RunBudget
    workspace_id: str | None = None
    label: str = ""
    require_sandbox: bool = True
    # Optional hard per-call token bound (AHS-W5-01). Both unset: behaviour is unchanged. Neither
    # enters ``effective_configuration``, so the configuration digest and run identity are not
    # affected. When set, the execution is bound under ABORT: a model call is refused before
    # dispatch when its worst case (the ceiling) no longer fits in the remaining token grant.
    per_call_token_ceiling: int | None = None
    budget_enforcement: str | None = None
    # (provider slug, model id) routes the execution may use under the bound; None leaves it open.
    priced_routes: tuple[tuple[str, str], ...] | None = None
    # Model calls the execution may run at the same time; sizes each call's fair share under the bound.
    call_parallelism: int | None = None


BUDGET_ENFORCEMENT_ABORT = "abort"


@dataclass(frozen=True, slots=True)
class RootExecutionOutcome:
    identity: RootExecutionIdentity
    succeeded: bool
    state: str
    answer: str
    tokens: int | None
    cost: float | None
    dispatched: bool
    failure_stage: str | None = None
    failure_reason: str | None = None
    evidence_refs: tuple[str, ...] = field(default_factory=tuple)
    # What the runner attested it applied; empty when nothing ran or the runner attested nothing.
    applied_configuration: Mapping[str, Any] = field(default_factory=dict)


class RootExecutionAdmission(Protocol):
    def refusal(self, request: RootExecutionRequest) -> str | None:
        """Return a refusal reason, or None when the execution is admitted."""
        ...


class DefaultRootExecutionAdmission:
    """Fail-closed default: tenant, agent and a finite token budget are required."""

    def refusal(self, request: RootExecutionRequest) -> str | None:
        if not request.tenant_id.strip():
            return "tenant_missing"
        if not request.agent_id.strip():
            return "agent_missing"
        try:
            request.run_budget.validate()
        except ValueError:
            return "run_budget_invalid"
        if request.run_budget.max_total_tokens is None:
            return "run_budget_unbounded"
        if (
            request.per_call_token_ceiling is not None
            or request.budget_enforcement is not None
            or request.priced_routes is not None
            or request.call_parallelism is not None
        ):
            # A ceiling needs ABORT; ABORT alone bounds each call by the grant left at the call.
            if request.budget_enforcement != BUDGET_ENFORCEMENT_ABORT:
                return "call_bound_requires_abort"
            ceiling = request.per_call_token_ceiling
            if ceiling is not None and (ceiling <= 0 or ceiling > request.run_budget.max_total_tokens):
                return "call_ceiling_invalid"
            if request.call_parallelism is not None and request.call_parallelism < 1:
                return "call_parallelism_invalid"
        return None


@runtime_checkable
class _DeclaresSupportedFields(Protocol):
    """A runner factory that declares the configuration fields its runner can apply."""

    @property
    def supported_configuration_fields(self) -> object: ...


@runtime_checkable
class _AttestsAppliedConfiguration(Protocol):
    """A runner that attests the configuration it applied."""

    @property
    def applied_configuration(self) -> object: ...


class RootTaskRunner(Protocol):
    """The canonical runner as the port consumes it; the factory supplies the one engine."""

    async def run_task(self, task: Task, *, run_id: RunId, attempt_id: AttemptId) -> TaskResult: ...

    @property
    def applied_configuration(self) -> Mapping[str, Any]:
        """The configuration fields this runner really applied to the execution it ran."""
        ...


# The factory receives the admitted budget and the effective configuration, and builds the one
# engine with that configuration. It declares the fields it can apply through the attribute
# ``supported_configuration_fields``; a factory without it supports no configuration field.
RunnerFactory = Callable[[RunBudget, Mapping[str, Any]], RootTaskRunner]

SUPPORTED_FIELDS_ATTRIBUTE = "supported_configuration_fields"

# Owner-side registries: only objects registered here count as production composition.
_PRODUCTION_RUNNER_FACTORIES: weakref.WeakSet[Any] = weakref.WeakSet()
_PRODUCTION_PORTS: weakref.WeakSet[Any] = weakref.WeakSet()


# Only this module may register a production factory (the Execution-owned production composition).
PRODUCTION_REGISTRATION_OWNER_MODULE = "intergrax.runtime.execution.root_execution_production_composition"


def register_production_runner_factory(factory: Any) -> Any:
    """Owner-side marker: declare a runner factory as the owner's production factory.

    Closed registration: the caller must be the Execution-owned production composition; any
    other caller is refused. Tests build a plain ``CanonicalRootExecutionPort`` (never production).
    """
    caller = sys._getframe(1).f_globals.get("__name__")
    if caller != PRODUCTION_REGISTRATION_OWNER_MODULE:
        raise PermissionError("only the Execution-owned production composition may register a production factory")
    if not callable(factory):
        raise TypeError("a runner factory must be callable")
    _PRODUCTION_RUNNER_FACTORIES.add(factory)
    return factory


def create_production_root_execution_port(
    runner_factory: RunnerFactory,
    *,
    admission: RootExecutionAdmission | None = None,
) -> CanonicalRootExecutionPort:
    """The only constructor of a port the production path accepts; the factory must be registered."""
    if not _is_registered(_PRODUCTION_RUNNER_FACTORIES, runner_factory):
        raise TypeError("production port requires a runner factory registered by the Execution owner")
    port = CanonicalRootExecutionPort(runner_factory, admission=admission)
    _PRODUCTION_PORTS.add(port)
    return port


def is_production_root_execution_port(port: object) -> bool:
    """True only for a port minted by ``create_production_root_execution_port``."""
    return _is_registered(_PRODUCTION_PORTS, port)


def _is_registered(registry: weakref.WeakSet[Any], item: object) -> bool:
    try:
        return item in registry
    except TypeError:  # unhashable objects are never registered
        return False


class CanonicalRootExecutionPort:
    """Runs one root execution on the canonical runner; there is no second engine."""

    def __init__(
        self,
        runner_factory: RunnerFactory,
        *,
        admission: RootExecutionAdmission | None = None,
    ) -> None:
        self._runner_factory = runner_factory
        self._admission = admission or DefaultRootExecutionAdmission()

    @property
    def observes_external_effects(self) -> bool:
        """True only when the runner factory declares that its runs' external effects are observable."""
        return getattr(self._runner_factory, "observes_external_effects", False) is True

    @property
    def runs_production_mode(self) -> bool:
        """True unless the runner factory declares that it builds non-production engines."""
        return getattr(self._runner_factory, "production_mode", True) is not False

    async def execute(self, request: RootExecutionRequest) -> RootExecutionOutcome:
        digest = effective_configuration_digest(request.effective_configuration)
        nonce = uuid4().hex
        run_id = run_id_bound_to_configuration(digest, nonce)
        identity = RootExecutionIdentity(
            task_id=mint_task_id(),
            run_id=run_id,
            attempt_id=default_execution_identity_authority.mint_attempt_identity(),
            execution_id=execution_id_for_run(run_id),
            configuration_digest=digest,
            nonce=nonce,
        )
        bound = peek_active_execution_governance_identity()
        refusal = self._admission.refusal(request)
        if refusal is None and bound is not None and bound.tenant_id != request.tenant_id:
            # An active governance identity owns the model calls: never run another tenant under it.
            refusal = "tenant_mismatch"
        if refusal is not None:
            # Refused before any run: no model call was made, so the tokens are a measured zero.
            return _failed(identity, STAGE_ADMISSION, refusal, dispatched=False, tokens=0)
        supported: Any = (
            self._runner_factory.supported_configuration_fields
            if isinstance(self._runner_factory, _DeclaresSupportedFields)
            else frozenset()
        )
        unsupported = sorted(set(request.effective_configuration) - set(supported))
        if unsupported:
            # Fail closed: a field the canonical runner cannot apply is refused, never pretended.
            return _failed(
                identity,
                STAGE_ADMISSION,
                "configuration_unsupported:" + ",".join(unsupported),
                dispatched=False,
                tokens=0,
            )

        configuration = dict(request.effective_configuration)
        metadata: dict[str, Any] = {
            CONFIGURATION_DIGEST_METADATA_KEY: digest,
            CONFIGURATION_METADATA_KEY: configuration,
            LAB_METADATA_KEY: True,
            "_hydrate_legacy": False,
        }
        if request.workspace_id:
            metadata["workspace_id"] = request.workspace_id
        task = Task(
            task_id=identity.task_id,
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            agent_id=request.agent_id,
            message=request.message,
            context=TaskContext(metadata={"label": request.label}),
            metadata=metadata,
        )
        if request.require_sandbox:
            task.options.isolation.sandbox = True
            task.options.isolation.sandbox_cleanup = True
        bound = self._call_bound(request, identity)
        try:
            runner = self._runner_factory(request.run_budget, dict(configuration))
            if bound is None:
                result = await runner.run_task(task, run_id=identity.run_id, attempt_id=identity.attempt_id)
            else:
                result = await self._run_bounded(runner, task, identity, bound)
        except RootExecutionSandboxError as exc:
            return _failed(identity, STAGE_SANDBOX, type(exc).__name__, dispatched=True, tokens=_consumed(bound))
        except Exception as exc:  # cancellation (BaseException) still propagates
            # Only the exception type is evidence; messages may carry sensitive data. Under a bound the
            # tokens the canonical ledger already charged are known and are reported, never None.
            return _failed(identity, STAGE_EXECUTION, type(exc).__name__, dispatched=True, tokens=_consumed(bound))
        return _from_result(identity, request, result, runner, _consumed(bound))

    @staticmethod
    def _call_bound(request: RootExecutionRequest, identity: RootExecutionIdentity) -> Any:
        if request.budget_enforcement != BUDGET_ENFORCEMENT_ABORT:
            return None
        from intergrax.runtime.execution.budget.call_bound import CallTokenBound

        return CallTokenBound(
            grant=request.run_budget,
            ceiling=request.per_call_token_ceiling,
            run_id=str(identity.run_id),
            routes=request.priced_routes,
            call_parallelism=request.call_parallelism or 1,
        )

    @staticmethod
    async def _run_bounded(
        runner: RootTaskRunner,
        task: Task,
        identity: RootExecutionIdentity,
        bound: Any,
    ) -> TaskResult:
        from intergrax.runtime.execution.budget.call_bound import bind_call_token_bound, reset_call_token_bound

        token = bind_call_token_bound(bound)
        try:
            return await runner.run_task(task, run_id=identity.run_id, attempt_id=identity.attempt_id)
        finally:
            reset_call_token_bound(token)


def _consumed(bound: Any) -> int | None:
    return None if bound is None else bound.consumed_tokens()


def _failed(
    identity: RootExecutionIdentity,
    stage: str,
    reason: str,
    *,
    dispatched: bool,
    tokens: int | None = None,
) -> RootExecutionOutcome:
    return RootExecutionOutcome(
        identity=identity,
        succeeded=False,
        state=TaskState.FAILED.value,
        answer="",
        tokens=tokens,
        cost=None,
        dispatched=dispatched,
        failure_stage=stage,
        failure_reason=reason,
        evidence_refs=(f"task:{identity.task_id}", f"run:{identity.run_id}") if dispatched else (),
    )


def _from_result(
    identity: RootExecutionIdentity,
    request: RootExecutionRequest,
    result: TaskResult,
    runner: RootTaskRunner,
    charged: int | None,
) -> RootExecutionOutcome:
    refs = [f"task:{identity.task_id}", f"run:{identity.run_id}"]
    attested = runner.applied_configuration if isinstance(runner, _AttestsAppliedConfiguration) else None
    applied: Mapping[str, Any] = dict(attested) if isinstance(attested, Mapping) else {}
    sandbox_session = result.summary.isolation.sandbox_session_id
    if sandbox_session:
        refs.append(f"sandbox:{sandbox_session}")
    if result.run_id != identity.run_id:
        return _outcome(identity, result, refs, False, STAGE_EXECUTION, "run_identity_mismatch", applied, charged)
    if result.state is not TaskState.COMPLETED:
        return _outcome(identity, result, refs, False, STAGE_EXECUTION, f"state_{result.state.value}", applied, charged)
    if request.require_sandbox and not sandbox_session:
        return _outcome(identity, result, refs, False, STAGE_SANDBOX, "sandbox_evidence_missing", applied, charged)
    if dict(applied) != dict(request.effective_configuration):
        return _outcome(identity, result, refs, False, STAGE_EXECUTION, "configuration_not_applied", applied, charged)
    return _outcome(identity, result, refs, True, None, None, applied, charged)


def _outcome(
    identity: RootExecutionIdentity,
    result: TaskResult,
    refs: list[str],
    succeeded: bool,
    stage: str | None,
    reason: str | None,
    applied: Mapping[str, Any],
    charged: int | None,
) -> RootExecutionOutcome:
    metrics = result.summary.metrics
    # A bounded run reports what the canonical ledger charged, as the failure path does: the run's
    # own metrics are a per-agent run-wide total. An unbounded run keeps the metrics.
    return RootExecutionOutcome(
        identity=identity,
        succeeded=succeeded,
        state=result.state.value,
        answer=result.answer if succeeded else "",
        tokens=metrics.total_tokens if charged is None else charged,
        cost=metrics.cost if charged is None else tokens_to_cost_units(charged),
        dispatched=True,
        failure_stage=stage,
        failure_reason=reason,
        evidence_refs=tuple(refs),
        applied_configuration=dict(applied),
    )
