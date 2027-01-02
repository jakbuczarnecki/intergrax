# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import threading
import time
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import wait as wait_for_futures
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from pydantic import BaseModel

if TYPE_CHECKING:
    from intergrax.contracts.canonical_inner_governance import (
        CanonicalInnerExecutionGuardPort,
    )
    from intergrax.contracts.execution.crash_injection import (
        ToolRuntimeEffectCrashInjectionPort,
    )
    from intergrax.contracts.meaningful_side_effect_authorization import (
        MeaningfulSideEffectAuthorizationPort,
    )
    from intergrax.runtime.agent_governance.ports import AgentRuntimeGovernancePort
    from intergrax.runtime.governance.governance_evidence_recorder import (
        GovernanceEvidenceRecorder,
    )
    from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
    from intergrax.runtime.sandbox.isolation_gate import SandboxAvailabilityProvider
    from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
        IdempotencyPreEffectCoordinator,
        PreEffectClaimContext,
    )

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.autonomy_human_requirement import AutonomyHumanRequirement
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyAdmissionTimeoutError,
    DependencyConcurrencyExceededError,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyPolicyMissingError,
)
from intergrax.contracts.execution.crash_injection import (
    SimulatedHostProcessLostError,
    ToolRuntimeEffectCrashCheckpoint,
)
from intergrax.contracts.execution_deadline.admission import (
    ExecutionProtectedWorkAdmissionResult,
)
from intergrax.contracts.external_operation_cancellation import (
    ExternalOperationCancellationPort,
)
from intergrax.contracts.idempotency_store import ClaimOutcome, IdempotencyStore
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.runtime.cancellation.coordinator import (
    CancellationCoordinator,
    CooperativeCancellationAbort,
    cooperative_delay_seconds,
)
from intergrax.runtime.execution.deadline_provider_guard import (
    resolve_active_provider_timeout_seconds,
)
from intergrax.runtime.execution.deadline_scope import (
    peek_active_execution_deadline_projection,
    peek_active_execution_monotonic_clock,
    peek_active_execution_protected_work_admission,
)
from intergrax.runtime.execution.external_effect_scope import active_external_effect_recorder
from intergrax.runtime.execution.live_deadline_evaluator import (
    execution_live_remaining_seconds,
)
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    ExternalOperationStateStore,
)
from intergrax.runtime.external_operations.tool_external_operation_attempt import (
    ExternalOperationStartSuppressedError,
    ToolExternalOperationAttempt,
    tool_external_operation_identity,
)
from intergrax.runtime.nexus.errors.declarative_policy_violation_error import (
    DeclarativePolicyHitlRequiredError,
    DeclarativePolicyViolationError,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.tools.tool_runtime_effect_crash_injection import (
    NoOpToolRuntimeEffectCrashInjection,
)
from intergrax.runtime.nexus.tracing.tools.tool_invocation import (
    ToolInvocationEndDiagV1,
    ToolInvocationErrorDiagV1,
    ToolInvocationStartDiagV1,
)
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent, TraceLevel
from intergrax.runtime.observability.modality_tool_trace import (
    consume_modality_metrics_for_tool,
    modality_metrics_dict,
)
from intergrax.runtime.policy.declarative_enforcer import (
    DeclarativePolicyEnforcer,
    resolve_declarative_policy_enforcer,
)
from intergrax.runtime.policy.declarative_tool_authorization_gate import (
    require_meaningful_side_effect_authorization,
)
from intergrax.runtime.policy.policy_trace_diagnostics import (
    DeclarativePolicyEvaluationDiagV1,
    MeaningfulSideEffectAuthorizationRequiredDiagV1,
)
from intergrax.runtime.policy.rules.evaluation import PolicyEvaluationContext
from intergrax.runtime.policy.rules.schema import PolicyRuleAction
from intergrax.runtime.policy.side_effect_authorization_errors import (
    MeaningfulSideEffectAuthorizationRequiredError,
    SideEffectAuthorizationFailureReason,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
    DependencyAttemptHandle,
)
from intergrax.runtime.sandbox.isolation_gate import (
    SandboxIsolationAvailability,
    overlay_invocation_sandbox_availability,
    require_sandbox_isolation,
)
from intergrax.runtime.tools.http_side_effect_physical_outcome import (
    http_side_effect_outcome_uncertain_after_submit,
)
from intergrax.runtime.tools.scope_policy import ToolScopePolicy
from intergrax.runtime.tools.tool_operation_recovery import (
    ToolInvocationTerminalDisposition,
    disposition_message,
    must_abandon_after_retry_exhaustion,
    must_abandon_uncertain_outcome,
    runtime_error_for_disposition,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import (
    ToolEffectCertainty,
    ToolExecutionRequest,
    ToolExecutionResult,
)
from intergrax.tools.invocation_wiring import (
    DelegatingToolInvocationWiringResolver,
    ToolInvocationWiringResolver,
    ToolWiringResolutionError,
    compose_effective_invocation_wiring,
    ensure_tool_invocation_wiring,
    validate_invocation_wiring,
)
from intergrax.tools.invocation_wiring_adapter import (
    effective_wiring_for_request,
    merge_invocation_into_handler_context,
    registration_wiring_for_handler,
    registration_wiring_view_for_handler,
)
from intergrax.tools.registry.read import ToolRegistryRead
from intergrax.tools.tool_executor import ToolExecutor


@runtime_checkable
class TraceEmitter(Protocol):
    def trace_event(
        self,
        *,
        component: TraceComponent,
        step: str,
        message: str,
        level: TraceLevel,
        payload: object | None = None,
        artifact_refs: list | None = None,
    ) -> None: ...


class _ExternalEffectBoundary:
    """Tracks whether ToolExecutor may have been entered for post-claim safety."""

    __slots__ = ("admitted_or_submitted", "failed_on_error", "interrupted", "may_have_started", "refused")

    def __init__(self) -> None:
        self.may_have_started = False
        # Set before the durable admission write and before each worker submit, so a failed or partial one counts.
        self.admitted_or_submitted = False
        # Set where the attempt loop ends on an error or an overload refusal, never on a deliberate refusal.
        self.failed_on_error = False
        # Set where attempt authorization refuses: a deliberate refusal keeps its claim.
        self.refused = False
        # Set where the attempt loop ends on cancellation or on the parent deadline.
        self.interrupted = False

    def effect_possible(self) -> bool:
        return self.admitted_or_submitted or self.may_have_started

    def releases_claim(self) -> bool:
        """True when nothing was admitted or submitted and no refusal was deliberate."""
        return not (self.effect_possible() or self.refused)

    def releases_claim_of_result(self) -> bool:
        """A returned failure releases the claim only after an error, overload, cancellation or deadline end.

        A suppressed start or a refused authorization keeps it: a suppressed start can come from an
        operation of this step that is still in doubt.
        """
        return (self.failed_on_error or self.interrupted) and self.releases_claim()

    def certainty_without_effect(self) -> ToolEffectCertainty:
        """NOT_STARTED only when no attempt of this invocation was durably admitted or submitted to a worker."""
        return ToolEffectCertainty.UNCERTAIN if self.admitted_or_submitted else ToolEffectCertainty.NOT_STARTED


class _ToolPhysicalAttemptParentDeadlineExceeded(Exception):
    """Parent execution budget exhausted before or immediately after dependency admission."""


class RuntimeToolInvokerShutdownTimeoutError(RuntimeError):
    """``close()`` could not drain running tool workers within its bound; the invoker is not closed."""


class _RuntimeToolInvokerNotAcceptingAttemptsError(RuntimeError):
    """The invoker stopped admission (closing, closed or swapped); nothing was submitted."""


# Carries the invocation's boundary to the submit of one physical attempt.
_submitting_boundary_var: ContextVar[_ExternalEffectBoundary | None] = ContextVar(
    "intergrax_tool_submitting_boundary",
    default=None,
)
_autonomy_grant_receipts_var: ContextVar[set[tuple[str, str, str, str]] | None] = ContextVar(
    "intergrax_autonomy_grant_receipts", default=None
)


def _run_tenant_id(state: RuntimeState) -> str | None:
    """Tenant of the run, or ``None``: tenant-bound tools (sandbox) then refuse."""
    try:
        return state.tenant_id
    except RuntimeError:
        return None


def _run_identity(state: RuntimeState) -> RequestIdentity | None:
    """Canonical identity of the run's request, or ``None``: never derived from metadata."""
    identity = getattr(state.request, "canonical_identity", None)
    return identity if isinstance(identity, RequestIdentity) else None


class RuntimeToolInvoker:
    """
    Nexus-owned enforcement wrapper for tool invocation.

    Enforces:
    - tool registry presence
    - input schema type
    - output schema validation
    - error mapping -> RuntimeErrorCode
    - trace start/end/error
    - optional idempotency coordination before external effects
    """

    _CLOSE_DRAIN_TIMEOUT_SECONDS = 30.0

    def __init__(
        self,
        *,
        registry: ToolRegistryRead,
        executor: ToolExecutor,
        scope_policy: ToolScopePolicy | None = None,
        pre_effect_coordinator: IdempotencyPreEffectCoordinator | None = None,
        sandbox_availability: SandboxAvailabilityProvider | None = None,
        agent_runtime_governance: AgentRuntimeGovernancePort | None = None,
        inner_execution_guard: CanonicalInnerExecutionGuardPort | None = None,
        meaningful_side_effect_authorization: MeaningfulSideEffectAuthorizationPort | None = None,
        dependency_attempt_boundary: DependencyAttemptExecutionBoundary | None = None,
        external_operation_store: ExternalOperationStateStore | None = None,
        external_operation_owner: ProcessLocalExternalOperationOwner | None = None,
        external_operation_cancellation_port: ExternalOperationCancellationPort | None = None,
        invocation_wiring_resolver: ToolInvocationWiringResolver | None = None,
        effect_crash_injection: ToolRuntimeEffectCrashInjectionPort | None = None,
        governance_evidence_recorder: GovernanceEvidenceRecorder | None = None,
    ) -> None:
        from intergrax.runtime.nexus.tools.tool_operation_termination import (
            ToolExecutorTerminationPort,
        )

        self._registry = registry
        self._executor = executor
        self._scope_policy = scope_policy
        self._pre_effect_coordinator = pre_effect_coordinator
        self._sandbox_availability = sandbox_availability
        self._agent_runtime_governance = agent_runtime_governance
        self._inner_execution_guard = inner_execution_guard
        self._meaningful_side_effect_authorization = meaningful_side_effect_authorization
        self._dependency_attempt_boundary = dependency_attempt_boundary
        self._external_operation_store = external_operation_store
        if external_operation_store is not None and external_operation_owner is None:
            external_operation_owner = ProcessLocalExternalOperationOwner.mint()
        self._external_operation_owner = external_operation_owner
        self._external_operation_cancellation_port = external_operation_cancellation_port
        self._tool_termination_port = ToolExecutorTerminationPort() if external_operation_store is not None else None
        # Shared pool for timeout-isolated tool execution; default worker count
        # preserves concurrent independent invocations (not max_workers=1).
        self._execution_pool = ThreadPoolExecutor()
        self._execution_pool_closed = False
        self._admission_stopped = False
        self._inflight_lock = threading.Lock()
        self._inflight_attempts: set[ConcurrentFuture[BaseModel]] = set()
        self._close_drain_timeout_seconds = self._CLOSE_DRAIN_TIMEOUT_SECONDS
        self._invocation_wiring_resolver = invocation_wiring_resolver or DelegatingToolInvocationWiringResolver()
        self._governance_evidence_recorder = governance_evidence_recorder
        if effect_crash_injection is None:
            self._effect_crash_injection = NoOpToolRuntimeEffectCrashInjection()
        else:
            self._effect_crash_injection = effect_crash_injection

    def close(self) -> None:
        """Shut down admission boundary (when configured) and the execution pool.

        Running tool workers are drained within a bound. On expiry queued attempts are
        cancelled and ``RuntimeToolInvokerShutdownTimeoutError`` is raised; the invoker
        stays not closed, so a later ``close()`` completes once the workers have returned.
        """
        if self._execution_pool_closed:
            return
        if self._dependency_attempt_boundary is not None:
            self._dependency_attempt_boundary.begin_shutdown()
        with self._inflight_lock:
            self._admission_stopped = True
            self._execution_pool.shutdown(wait=False)
            inflight = set(self._inflight_attempts)
        _done, running = wait_for_futures(inflight, timeout=self._close_drain_timeout_seconds)
        if running:
            self._execution_pool.shutdown(wait=False, cancel_futures=True)
            raise RuntimeToolInvokerShutdownTimeoutError(
                f"{len(running)} tool attempt(s) still running after "
                f"{self._close_drain_timeout_seconds}s shutdown drain",
            )
        self._execution_pool.shutdown(wait=True)
        if self._dependency_attempt_boundary is not None:
            self._dependency_attempt_boundary.drain_and_close()
        self._dependency_attempt_boundary = None
        self._execution_pool_closed = True

    def _release_dependency_attempt_boundary_ownership(
        self,
    ) -> DependencyAttemptExecutionBoundary | None:
        """Relinquish boundary ownership so a replacement invoker becomes sole closer."""
        boundary = self._dependency_attempt_boundary
        self._dependency_attempt_boundary = None
        return boundary

    def with_idempotency_store(
        self,
        idempotency_store: IdempotencyStore,
        *,
        production_mode: bool = False,
    ) -> RuntimeToolInvoker:
        """Return an invoker with pre-effect idempotency; idempotent when already configured."""
        if self._pre_effect_coordinator is not None:
            return self
        self._refuse_swap_if_retired()
        from intergrax.runtime.nexus.tools.runtime_tool_invoker_composition import (
            build_production_runtime_tool_invoker,
        )

        replacement = build_production_runtime_tool_invoker(
            registry=self._registry,
            executor=self._executor,
            scope_policy=self._scope_policy,
            idempotency_store=idempotency_store,
            production_mode=production_mode,
            meaningful_side_effect_authorization=self._meaningful_side_effect_authorization,
            agent_runtime_governance=self._agent_runtime_governance,
            inner_execution_guard=self._inner_execution_guard,
            sandbox_availability=self._sandbox_availability,
            dependency_attempt_boundary=self._dependency_attempt_boundary,
            external_operation_store=self._external_operation_store,
            external_operation_owner=self._external_operation_owner,
            external_operation_cancellation_port=self._external_operation_cancellation_port,
            invocation_wiring_resolver=self._invocation_wiring_resolver,
            effect_crash_injection=self._effect_crash_injection,
        )
        try:
            self._drain_and_retire_for_swap()
        except BaseException:
            # The drain bound expired: the swap failed and this invoker stays installed with its
            # pool, boundary and accepted attempts untouched. Discard the unused replacement
            # without closing the boundary this invoker still owns.
            replacement._release_dependency_attempt_boundary_ownership()
            replacement.close()
            raise
        return replacement

    def _refuse_swap_if_retired(self) -> None:
        if self._admission_stopped:
            raise _RuntimeToolInvokerNotAcceptingAttemptsError("tool invoker is closed or retired; store swap refused")

    def _drain_and_retire_for_swap(self) -> None:
        """Wait (bounded) until no attempt is in flight, then atomically retire this invoker.

        Nothing is closed or cancelled before the set is empty: on expiry the typed timeout
        error is raised with pool, boundary and admission untouched.
        """
        deadline = time.monotonic() + self._close_drain_timeout_seconds
        while True:
            with self._inflight_lock:
                self._refuse_swap_if_retired()
                pending = {f for f in self._inflight_attempts if not f.done()}
                if not pending:
                    self._admission_stopped = True
                    self._dependency_attempt_boundary = None
                    self._execution_pool.shutdown(wait=False)
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeToolInvokerShutdownTimeoutError(
                    f"{len(pending)} tool attempt(s) still running after "
                    f"{self._close_drain_timeout_seconds}s shutdown drain",
                )
            wait_for_futures(pending, timeout=remaining)
        self._execution_pool.shutdown(wait=True)
        self._execution_pool_closed = True

    @property
    def registry(self) -> ToolRegistryRead:
        """Read-only access to the runtime tool catalog (Phase O.5)."""
        return self._registry

    def invoke(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        request: ToolExecutionRequest[BaseModel],
    ) -> ToolExecutionResult[BaseModel]:
        # The grant receipt belongs to this call only: a fresh set in this call's context, never state on
        # the (thread-shared) invoker, so a concurrent call can neither reuse nor drop it.
        receipts_token = _autonomy_grant_receipts_var.set(set())
        try:
            return self._invoke_prepared(state=state, agent_id=agent_id, request=request)
        finally:
            _autonomy_grant_receipts_var.reset(receipts_token)

    def _invoke_prepared(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        request: ToolExecutionRequest[BaseModel],
    ) -> ToolExecutionResult[BaseModel]:
        preparation = self._prepare_invocation(
            state=state,
            agent_id=agent_id,
            request=request,
        )
        if isinstance(preparation, ToolExecutionResult):
            return preparation

        contract = preparation
        claim_context: PreEffectClaimContext | None = None

        admission_denied = self._protected_work_admission_tool_denial(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )
        if admission_denied is not None:
            return admission_denied

        if self._requires_idempotency_coordination(contract, request):
            coordinator = self._pre_effect_coordinator
            self.assert_side_effect_tool_requires_pre_effect_coordinator(
                contract=contract,
                request=request,
                coordinator=coordinator,
            )
            coordination = coordinator.before_external_effect(
                state=state,
                contract=contract,
                request=request,
            )
            if coordination.outcome == ClaimOutcome.REPLAY_COMPLETED:
                replay = coordination.replay_result
                if replay is None:
                    raise RuntimeError(
                        "Ledger inconsistency: REPLAY_COMPLETED without stored result.",
                    )
                return replay
            claim_context = coordination.claim_context
            if claim_context is None:
                raise RuntimeError("Ledger inconsistency: ACQUIRED without claim context.")

        if claim_context is not None:
            coordinator = self._pre_effect_coordinator
            if coordinator is None:
                raise RuntimeError(
                    "Pre-effect claim context present without coordinator.",
                )
            boundary = _ExternalEffectBoundary()
            renewal = coordinator.start_claim_renewal(claim_context=claim_context)
            try:
                self._effect_crash_injection.raise_if_scheduled(
                    ToolRuntimeEffectCrashCheckpoint.AFTER_TOOL_RUNTIME_ADMISSION_BEFORE_BACKEND,
                )
                result = self._execute_external_effect(
                    state=state,
                    agent_id=agent_id,
                    contract=contract,
                    request=request,
                    boundary=boundary,
                    pre_effect_claim=claim_context,
                )
            except SimulatedHostProcessLostError:
                claim_context = renewal.stop()
                if boundary.may_have_started:
                    coordinator.on_post_claim_exception(
                        claim_context=claim_context,
                        contract=contract,
                        effect_may_have_started=True,
                    )
                raise
            except Exception:
                claim_context = renewal.stop()
                # A failing settlement propagates with the original error as its context.
                if boundary.releases_claim():
                    coordinator.abandon_pre_effect_with_claim(claim_context=claim_context)
                else:
                    coordinator.on_post_claim_exception(
                        claim_context=claim_context,
                        contract=contract,
                        effect_may_have_started=boundary.effect_possible(),
                    )
                raise
            except BaseException:
                renewal.stop()
                raise
            claim_context = renewal.stop()
            try:
                self._effect_crash_injection.raise_if_scheduled(
                    ToolRuntimeEffectCrashCheckpoint.AFTER_BACKEND_BEFORE_EFFECT_COMMIT,
                )
            except SimulatedHostProcessLostError:
                coordinator.on_post_claim_exception(
                    claim_context=claim_context,
                    contract=contract,
                    effect_may_have_started=True,
                )
                raise
            if boundary.releases_claim_of_result():
                try:
                    coordinator.abandon_pre_effect_with_claim(claim_context=claim_context)
                except Exception as release_error:
                    if result.error is not None:
                        release_error.add_note(f"Claim not released after: {result.error.error_message}")
                    raise
                return result
            coordinator.after_external_effect(
                claim_context=claim_context,
                contract=contract,
                result=result,
            )
            return result

        return self._execute_external_effect(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )

    def _prepare_invocation(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        request: ToolExecutionRequest[BaseModel],
    ) -> ToolContract | ToolExecutionResult[BaseModel]:
        # 1) registry check + contract bind
        try:
            reg = self._registry.get(request.tool_id)
        except KeyError as exc:
            msg = str(exc)
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="tool_invocation_error",
                message="Tool not registered.",
                level=TraceLevel.ERROR,
                payload=ToolInvocationErrorDiagV1(
                    tool_id=request.tool_id,
                    step_id=str(request.step_id),
                    error_code=RuntimeErrorCode.TOOL_ERROR,
                    error_message=msg,
                ),
            )
            return ToolExecutionResult.fail(
                RuntimeErrorCode.TOOL_ERROR,
                msg,
                effect_certainty=ToolEffectCertainty.NOT_STARTED,
            )

        contract = reg.contract

        recorder = active_external_effect_recorder()
        if recorder is not None and contract.side_effects:
            # Shadow execution (AHS-W6-03): the effect is recorded and never reaches the executor.
            recorder.record_refused(contract.tool_id)
            return ToolExecutionResult.fail(
                RuntimeErrorCode.PERMISSION_ERROR,
                "external_effect_refused_in_shadow",
                effect_certainty=ToolEffectCertainty.NOT_STARTED,
            )

        self._require_canonical_inner_execution_guard(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )
        self._require_current_attempt_authorization(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )

        # 2) input type enforcement
        if not isinstance(request.input, contract.input_schema):
            msg = f"Tool input must be {contract.input_schema.__name__} (got {type(request.input).__name__})."
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="tool_invocation_error",
                message="Tool input validation failed.",
                level=TraceLevel.ERROR,
                payload=ToolInvocationErrorDiagV1(
                    tool_id=request.tool_id,
                    step_id=str(request.step_id),
                    error_code=RuntimeErrorCode.VALIDATION_ERROR,
                    error_message=msg,
                ),
            )
            result = ToolExecutionResult.fail(
                RuntimeErrorCode.VALIDATION_ERROR,
                msg,
                effect_certainty=ToolEffectCertainty.NOT_STARTED,
            )
            self._emit_boundary_event(
                state=state,
                agent_id=agent_id,
                contract=contract,
                request=request,
                result=result,
            )
            return result

        return contract

    def _require_canonical_inner_execution_guard(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> None:
        """Canonical inner governance boundary before tool-specific authorization gates."""
        guard = self._inner_execution_guard
        if guard is None:
            if state.context.config.production_mode:
                from intergrax.runtime.agent_governance.errors import (
                    ToolGovernanceDeniedError,
                )

                capability = contract.category.strip() or contract.tool_id
                raise ToolGovernanceDeniedError(
                    run_id=state.run_id,
                    agent_id=agent_id,
                    tool_id=request.tool_id,
                    capability=capability,
                    reason="canonical_inner_execution_guard_not_configured",
                    policy_results=(),
                )
            return

        from intergrax.contracts.canonical_inner_governance import (
            CanonicalInnerGovernanceViolation,
        )
        from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
        from intergrax.runtime.nexus.tools.tool_invocation_inner_governance import (
            build_tool_invocation_inner_governance_request,
        )
        from intergrax.runtime.nexus.tracing.tools.tool_invocation import (
            ToolInvocationErrorDiagV1,
        )
        from intergrax.runtime.nexus.tracing.trace_models import (
            TraceComponent,
            TraceLevel,
        )

        inner_request = build_tool_invocation_inner_governance_request(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )
        try:
            guard.assert_meaningful_side_effect_bound(inner_request)
        except CanonicalInnerGovernanceViolation as exc:
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="canonical_inner_execution_guard_denied",
                message="Canonical inner execution guard denied tool invocation.",
                level=TraceLevel.ERROR,
                payload=ToolInvocationErrorDiagV1(
                    tool_id=request.tool_id,
                    step_id=str(request.step_id),
                    error_code=RuntimeErrorCode.PERMISSION_ERROR,
                    error_message=exc.reason,
                ),
            )
            from intergrax.runtime.agent_governance.errors import (
                ToolGovernanceDeniedError,
            )

            capability = contract.category.strip() or contract.tool_id
            raise ToolGovernanceDeniedError(
                run_id=state.run_id,
                agent_id=agent_id,
                tool_id=request.tool_id,
                capability=capability,
                reason=exc.reason,
                policy_results=(),
            )

    def _authorize_attempt(
        self,
        effect_boundary: _ExternalEffectBoundary | None,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> None:
        """Authorize one attempt and record a deliberate refusal where it is raised."""
        from intergrax.runtime.agent_governance.errors import (
            ToolGovernanceApprovalRequiredError,
            ToolGovernanceDeniedError,
        )
        from intergrax.runtime.nexus.errors.tool_scope_violation_error import (
            ToolScopeViolationError,
        )
        from intergrax.runtime.sandbox.isolation_errors import (
            SandboxIsolationRequiredError,
        )

        try:
            self._require_current_attempt_authorization(
                state=state,
                agent_id=agent_id,
                contract=contract,
                request=request,
            )
        except (
            DeclarativePolicyHitlRequiredError,
            DeclarativePolicyViolationError,
            MeaningfulSideEffectAuthorizationRequiredError,
            SandboxIsolationRequiredError,
            ToolGovernanceApprovalRequiredError,
            ToolGovernanceDeniedError,
            ToolScopeViolationError,
        ):
            if effect_boundary is not None:
                effect_boundary.refused = True
            raise

    def _require_run_tenant_matches_wiring(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        request: ToolExecutionRequest[BaseModel],
    ) -> None:
        """Refuse a run of a tenant other than the one the tool wiring is bound to."""
        registered = self._registry.get(request.tool_id)
        wiring = effective_wiring_for_request(request, registration_wiring_for_handler(registered.handler))
        wired = (wiring.tenant_id or registered.wiring_tenant_id or "").strip()
        if not wired:
            return
        active = (_run_tenant_id(state) or "").strip()
        if active == wired:
            return
        from intergrax.runtime.nexus.errors.tool_scope_violation_error import (
            TOOL_HOST_TENANT_MISMATCH,
            TOOL_HOST_TENANT_RUN_MISSING,
            ToolHostTenantViolationError,
        )

        reason = TOOL_HOST_TENANT_MISMATCH if active else TOOL_HOST_TENANT_RUN_MISSING
        msg = f"Tool execution denied by host tenant boundary: {reason}."
        state.trace_event(
            component=TraceComponent.TOOLS,
            step="tool_invocation_denied",
            message=msg,
            level=TraceLevel.ERROR,
            payload=ToolInvocationErrorDiagV1(
                tool_id=request.tool_id,
                step_id=str(request.step_id),
                error_code=RuntimeErrorCode.TOOL_ERROR,
                error_message=msg,
            ),
        )
        raise ToolHostTenantViolationError(
            run_id=state.run_id,
            agent_id=agent_id,
            tool_id=request.tool_id,
            reason=reason,
        )

    def _require_current_attempt_authorization(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> None:
        """Attempt-scoped authorization before each physical tool execution."""
        # Tenant boundary first: governance grants cannot reopen it.
        self._require_run_tenant_matches_wiring(state=state, agent_id=agent_id, request=request)
        self._require_agent_runtime_governance(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )

        invocation_context = request.invocation_context
        if invocation_context is not None and invocation_context.tenant_id is not None:
            projected = invocation_context.tenant_id.strip()
            active = state.tenant_id.strip()
            if projected and active and projected != active:
                from intergrax.runtime.nexus.errors.tool_scope_violation_error import (
                    ToolScopeViolationError,
                )

                msg = "Tool invocation tenant_id mismatch."
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_denied",
                    message=msg,
                    level=TraceLevel.ERROR,
                    payload=ToolInvocationErrorDiagV1(
                        tool_id=request.tool_id,
                        step_id=str(request.step_id),
                        error_code=RuntimeErrorCode.TOOL_ERROR,
                        error_message=msg,
                    ),
                )
                raise ToolScopeViolationError(
                    run_id=state.run_id,
                    agent_id=agent_id,
                    tool_id=request.tool_id,
                )

        if self._scope_policy is not None:
            allowed = self._scope_policy.is_allowed(
                agent_id=agent_id,
                tool_id=request.tool_id,
            )
            if not allowed:
                msg = "Tool execution denied by scope policy."
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_denied",
                    message=msg,
                    level=TraceLevel.ERROR,
                    payload=ToolInvocationErrorDiagV1(
                        tool_id=request.tool_id,
                        step_id=str(request.step_id),
                        error_code=RuntimeErrorCode.TOOL_ERROR,
                        error_message=msg,
                    ),
                )
                from intergrax.runtime.nexus.errors.tool_scope_violation_error import (
                    ToolScopeViolationError,
                )

                raise ToolScopeViolationError(
                    run_id=state.run_id,
                    agent_id=agent_id,
                    tool_id=request.tool_id,
                )

        if contract.requires_sandbox_isolation:
            if self._sandbox_availability is None:
                availability = SandboxIsolationAvailability(
                    session_configured=False,
                    host_configured=False,
                    healthy=True,
                )
            else:
                availability = self._sandbox_availability()
            invocation_context = request.invocation_context
            if invocation_context is not None and invocation_context.wiring_resolver is not None:
                registered = self._registry.get(request.tool_id)
                registration_view = registration_wiring_view_for_handler(registered.handler)
                raw_invocation = invocation_context.wiring_resolver.resolve(
                    tool_id=request.tool_id,
                    invocation_context=invocation_context,
                    registration_wiring=registration_view,
                )
                invocation = ensure_tool_invocation_wiring(raw_invocation)
                availability = overlay_invocation_sandbox_availability(
                    availability,
                    sandbox_session=invocation.sandbox_session,
                )
            try:
                require_sandbox_isolation(
                    contract=contract,
                    availability=availability,
                    run_id=state.run_id,
                    agent_id=agent_id,
                )
            except Exception as exc:
                from intergrax.runtime.sandbox.isolation_errors import (
                    SandboxIsolationRequiredError,
                )

                if isinstance(exc, SandboxIsolationRequiredError):
                    try:
                        state.trace_event(
                            component=TraceComponent.TOOLS,
                            step="sandbox_isolation_required",
                            message="Sandbox isolation is required but unavailable.",
                            level=TraceLevel.ERROR,
                            payload=ToolInvocationErrorDiagV1(
                                tool_id=exc.tool_id,
                                step_id=str(request.step_id),
                                error_code=RuntimeErrorCode.PERMISSION_ERROR,
                                error_message=str(exc),
                            ),
                        )
                    except Exception:
                        pass
                raise

        declarative_enforcer = resolve_declarative_policy_enforcer(state)
        try:
            require_meaningful_side_effect_authorization(
                contract=contract,
                enforcer=declarative_enforcer,
                run_id=state.run_id,
                agent_id=agent_id,
            )
        except MeaningfulSideEffectAuthorizationRequiredError as exc:
            try:
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="meaningful_side_effect_authorization_required",
                    message="Meaningful side-effect authorization is required.",
                    level=TraceLevel.ERROR,
                    payload=MeaningfulSideEffectAuthorizationRequiredDiagV1(
                        tool_id=exc.tool_id,
                        agent_id=exc.agent_id,
                        run_id=exc.run_id,
                        reason=exc.reason.value,
                    ),
                )
            except Exception:
                pass
            raise

        if declarative_enforcer is not None:
            task_id = state.task_id
            policy_context = PolicyEvaluationContext(
                tool_id=request.tool_id,
                tenant_id=state.tenant_id,
                agent_id=agent_id,
                task_id=task_id,
                run_id=request.run_id,
                step_id=str(request.step_id),
                idempotency_key=request.idempotency_key,
                invocation_scope_id=request.declarative_hitl_invocation_scope_id,
                approval_grant=state.declarative_hitl_grant,
            )
            decision = declarative_enforcer.evaluate_tool_invocation(context=policy_context)
            from intergrax.contracts.governed_execution_governance_evidence import (
                GovernedExecutionEvaluationPoint,
            )
            from intergrax.runtime.governance.governance_policy_decision_evidence_recording import (
                record_governance_policy_decision_evidence_for_active_identity,
                runtime_policy_decision_from_declarative_enforcement,
            )

            runtime_policy_decision = runtime_policy_decision_from_declarative_enforcement(
                decision,
            )
            record_governance_policy_decision_evidence_for_active_identity(
                self._governance_evidence_recorder,
                evaluation_point=GovernedExecutionEvaluationPoint.TOOL_INVOCATION_POLICY,
                decision=runtime_policy_decision,
                action=f"tool_invoke:{request.tool_id}",
                resource_type="tool",
                resource_scope=request.tool_id,
                digest_payload={
                    "tool_id": request.tool_id,
                    "agent_id": agent_id,
                    "task_id": task_id or "",
                    "run_id": request.run_id or "",
                    "declarative_action": decision.action.value,
                },
                idempotency_prefix="tool_invocation_policy",
            )
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="declarative_policy_evaluation",
                message="Declarative policy evaluated for tool invocation.",
                level=TraceLevel.INFO,
                payload=DeclarativePolicyEvaluationDiagV1(
                    tool_id=request.tool_id,
                    action=decision.action.value,
                    matched_rule_ids=decision.matched_rule_ids,
                    enforcement_mode=decision.enforcement_mode.value,
                    enforced=decision.enforced,
                    would_deny=decision.would_deny,
                    reasons=decision.reasons,
                    unknown_handler_ids=decision.unknown_handler_ids,
                    provenance_digest=decision.provenance_digest,
                ),
            )
            if decision.should_block_execution:
                if decision.action is PolicyRuleAction.REQUIRE_HITL:
                    raise DeclarativePolicyHitlRequiredError(
                        run_id=state.run_id,
                        agent_id=agent_id,
                        tool_id=request.tool_id,
                        matched_rule_ids=decision.matched_rule_ids,
                        reasons=decision.reasons,
                    )
                raise DeclarativePolicyViolationError(
                    run_id=state.run_id,
                    agent_id=agent_id,
                    tool_id=request.tool_id,
                    matched_rule_ids=decision.matched_rule_ids,
                    reasons=decision.reasons,
                )

        self._require_canonical_meaningful_side_effect_authorization(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
            declarative_enforcer=declarative_enforcer,
        )

    def _require_canonical_meaningful_side_effect_authorization(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        declarative_enforcer: DeclarativePolicyEnforcer | None = None,
    ) -> None:
        """Canonical MSE boundary before idempotency claim / ToolExecutor (GR-10-R9)."""
        autonomy_required = request.autonomy_human_required
        if not contract.side_effects:
            if autonomy_required is not None:
                # Autonomy asked for a human decision but the canonical gate does not cover this
                # tool: refuse as before, never run it (AFS-W3-22-P23).
                raise self._autonomy_refusal(state, agent_id, contract, autonomy_required)
            return

        boundary = self._meaningful_side_effect_authorization
        if boundary is None:
            if autonomy_required is not None:
                raise self._autonomy_refusal(state, agent_id, contract, autonomy_required)
            reason = None
            if state.context.config.production_mode:
                reason = SideEffectAuthorizationFailureReason.NOT_CONFIGURED
            # OPD-16a: with no authorization port a side-effecting tool needs a rule that applies to it.
            elif declarative_enforcer is None or not declarative_enforcer.has_applicable_rule(contract.tool_id):
                reason = SideEffectAuthorizationFailureReason.NO_APPLICABLE_RULE
            if reason is None:
                return
            refusal = MeaningfulSideEffectAuthorizationRequiredError(
                run_id=state.run_id,
                agent_id=agent_id,
                tool_id=contract.tool_id,
                reason=reason,
            )
            try:
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="meaningful_side_effect_authorization_required",
                    message="Meaningful side-effect authorization is required.",
                    level=TraceLevel.ERROR,
                    payload=MeaningfulSideEffectAuthorizationRequiredDiagV1(
                        tool_id=refusal.tool_id,
                        agent_id=refusal.agent_id,
                        run_id=refusal.run_id,
                        reason=refusal.reason.value,
                    ),
                )
            except Exception:
                pass
            raise refusal

        from intergrax.runtime.agent_governance.errors import (
            ToolGovernanceApprovalRequiredError,
            ToolGovernanceDeniedError,
        )
        from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
        from intergrax.runtime.nexus.tools.tool_invocation_meaningful_side_effect import (
            build_tool_invocation_meaningful_side_effect_enforcement_request,
        )
        from intergrax.runtime.nexus.tracing.tools.tool_invocation import (
            ToolInvocationErrorDiagV1,
        )

        enforcement_request = build_tool_invocation_meaningful_side_effect_enforcement_request(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
            bind_argument_digest=autonomy_required is not None,
        )
        from intergrax.contracts.meaningful_side_effect_authorization import (
            MeaningfulSideEffectAuthorizationResult,
            assert_consistent_meaningful_side_effect_authorization_result,
        )

        authorization = boundary.authorize(
            enforcement_request,
            source_agent_id=agent_id,
            source_step_id=str(request.step_id),
        )
        if not isinstance(authorization, MeaningfulSideEffectAuthorizationResult):
            raise MeaningfulSideEffectAuthorizationRequiredError(
                run_id=state.run_id,
                agent_id=agent_id,
                tool_id=contract.tool_id,
                reason=SideEffectAuthorizationFailureReason.NOT_CONFIGURED,
            )
        try:
            assert_consistent_meaningful_side_effect_authorization_result(authorization)
        except ValueError:
            raise MeaningfulSideEffectAuthorizationRequiredError(
                run_id=state.run_id,
                agent_id=agent_id,
                tool_id=contract.tool_id,
                reason=SideEffectAuthorizationFailureReason.NOT_CONFIGURED,
            ) from None
        from intergrax.contracts.runtime_policy import PolicyAction
        from intergrax.runtime.governance.active_governed_execution_task import (
            peek_governed_execution_task,
        )
        from intergrax.runtime.policy.mse_hitl_effect_gate import (
            MseHitlEffectGateDisposition,
            evaluate_mse_hitl_effect_gate,
            resolve_continuation_port_for_mse_hitl_gate,
        )

        capability = contract.category.strip() or contract.tool_id
        receipt_key = None
        if autonomy_required is not None and enforcement_request.meaningful_side_effect_request is not None:
            receipt_key = (
                request.run_id,
                request.step_id,
                request.tool_id,
                str(enforcement_request.meaningful_side_effect_request.side_effect_scope_digest),
            )
        receipts = _autonomy_grant_receipts_var.get()
        if (
            receipt_key is not None
            and receipts is not None
            and receipt_key in receipts
            and authorization.decision.action is PolicyAction.ALLOW
            and authorization.permitted
        ):
            # Same invocation, fresh policy still ALLOW, same argument digest: the single-use grant
            # was already consumed for exactly this call (preparation check, then physical attempt).
            return
        gate = evaluate_mse_hitl_effect_gate(
            authorization,
            enforcement_request=enforcement_request,
            task=peek_governed_execution_task(),
            continuation_port=resolve_continuation_port_for_mse_hitl_gate(),
            autonomy_human_required=autonomy_required,
            source_agent_id=agent_id,
            source_step_id=str(request.step_id),
        )
        decision = gate.authorization.decision
        if gate.disposition is MseHitlEffectGateDisposition.PROCEED:
            if receipt_key is not None and receipts is not None:
                receipts.add(receipt_key)
            return
        if gate.disposition is MseHitlEffectGateDisposition.REQUIRE_HITL:
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="meaningful_side_effect_authorization_human_required",
                message="Meaningful side-effect authorization requires human judgment.",
                level=TraceLevel.ERROR,
                payload=ToolInvocationErrorDiagV1(
                    tool_id=request.tool_id,
                    step_id=str(request.step_id),
                    error_code=RuntimeErrorCode.PERMISSION_ERROR,
                    error_message=decision.reason,
                ),
            )
            raise ToolGovernanceApprovalRequiredError(
                run_id=state.run_id,
                agent_id=agent_id,
                tool_id=request.tool_id,
                capability=capability,
                approval_id=decision.policy_rule_id or "meaningful_side_effect.require_human",
                reason=decision.reason,
                policy_results=(),
                governed_continuation_request=gate.governed_continuation_request,
            )
        state.trace_event(
            component=TraceComponent.TOOLS,
            step="meaningful_side_effect_authorization_denied",
            message="Meaningful side-effect authorization denied tool invocation.",
            level=TraceLevel.ERROR,
            payload=ToolInvocationErrorDiagV1(
                tool_id=request.tool_id,
                step_id=str(request.step_id),
                error_code=RuntimeErrorCode.PERMISSION_ERROR,
                error_message=decision.reason,
            ),
        )
        raise ToolGovernanceDeniedError(
            run_id=state.run_id,
            agent_id=agent_id,
            tool_id=request.tool_id,
            capability=capability,
            reason=decision.reason,
            policy_results=(),
        )

    @staticmethod
    def _autonomy_refusal(
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        requirement: AutonomyHumanRequirement,
    ) -> Exception:
        from intergrax.runtime.agent_governance.errors import ToolGovernanceDeniedError

        return ToolGovernanceDeniedError(
            run_id=state.run_id,
            agent_id=agent_id,
            tool_id=contract.tool_id,
            capability=contract.category.strip() or contract.tool_id,
            reason=requirement.reason,
            policy_results=(),
        )

    def can_honor_autonomy_human_required(self, *, tool_id: str) -> bool:
        """True only when the canonical MSE HITL pause can carry an autonomy ASK for ``tool_id``.

        Needs the side-effect authorization boundary, a side-effecting contract, a composed
        continuation port and an active governed task. Anything less keeps today's refusal.
        """
        if self._meaningful_side_effect_authorization is None:
            return False
        try:
            contract = self._registry.get(tool_id).contract
        except KeyError:
            return False
        if not contract.side_effects:
            return False
        from intergrax.runtime.governance.active_governed_execution_task import (
            peek_governed_execution_task,
        )
        from intergrax.runtime.policy.mse_hitl_effect_gate import (
            resolve_continuation_port_for_mse_hitl_gate,
        )

        return peek_governed_execution_task() is not None and resolve_continuation_port_for_mse_hitl_gate() is not None

    @staticmethod
    def _require_agent_governance_approval_consumption_pair(
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> None:
        """Fail closed unless verified approval and consumption port match (both or neither)."""
        verified = state.verified_agent_governance_human_approval
        consumption = state.agent_governance_approval_consumption
        if verified is None and consumption is None:
            return
        if verified is not None and consumption is not None:
            return

        from intergrax.runtime.agent_governance.errors import ToolGovernanceDeniedError
        from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
        from intergrax.runtime.nexus.tracing.tools.tool_invocation import (
            ToolInvocationErrorDiagV1,
        )
        from intergrax.runtime.nexus.tracing.trace_models import (
            TraceComponent,
            TraceLevel,
        )

        capability = contract.category.strip() or contract.tool_id
        reason = (
            "agent_governance_approval_consumption_missing"
            if verified is not None
            else "agent_governance_verified_approval_missing"
        )
        state.trace_event(
            component=TraceComponent.TOOLS,
            step="agent_governance_approval_consumption_pair_invalid",
            message=("Agent governance resume context has mismatched verified approval and consumption port."),
            level=TraceLevel.ERROR,
            payload=ToolInvocationErrorDiagV1(
                tool_id=request.tool_id,
                step_id=str(request.step_id),
                error_code=RuntimeErrorCode.PERMISSION_ERROR,
                error_message=reason,
            ),
        )
        raise ToolGovernanceDeniedError(
            run_id=state.run_id,
            agent_id=agent_id,
            tool_id=request.tool_id,
            capability=capability,
            reason=reason,
            policy_results=(),
        )

    def _require_agent_runtime_governance(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> None:
        """NPSC-4 governance boundary — mandatory on production tool execution."""
        governance = self._agent_runtime_governance
        if governance is None:
            if state.context.config.production_mode:
                from intergrax.runtime.agent_governance.errors import (
                    ToolGovernanceDeniedError,
                )

                capability = contract.category.strip() or contract.tool_id
                raise ToolGovernanceDeniedError(
                    run_id=state.run_id,
                    agent_id=agent_id,
                    tool_id=request.tool_id,
                    capability=capability,
                    reason="agent_runtime_governance_not_configured",
                    policy_results=(),
                )
            return

        from intergrax.runtime.agent_governance.errors import (
            CapabilityNotGrantedError,
            ToolGovernanceApprovalRequiredError,
            ToolGovernanceDeniedError,
        )
        from intergrax.runtime.agent_governance.ports import AgentRuntimeGovernancePort
        from intergrax.runtime.agent_governance.request_builder import (
            build_tool_authorization_request,
        )
        from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
        from intergrax.runtime.nexus.tracing.tools.tool_invocation import (
            ToolInvocationErrorDiagV1,
        )
        from intergrax.runtime.nexus.tracing.trace_models import (
            TraceComponent,
            TraceLevel,
        )

        if not isinstance(governance, AgentRuntimeGovernancePort):
            raise RuntimeError("agent_runtime_governance_invalid_type")

        auth_request = build_tool_authorization_request(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )
        from intergrax.contracts.agent_runtime_policy_evaluation_context import (
            AgentRuntimePolicyEvaluationContext,
        )

        policy_context = AgentRuntimePolicyEvaluationContext(
            verified_agent_governance_human_approval=(state.verified_agent_governance_human_approval),
        )
        self._require_agent_governance_approval_consumption_pair(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )
        try:
            governance.authorize_tool(
                auth_request,
                policy_context=policy_context,
            )
        except CapabilityNotGrantedError as exc:
            capability = contract.category.strip() or contract.tool_id
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="agent_runtime_governance_capability_not_granted",
                message="Agent runtime governance denied tool invocation (capability).",
                level=TraceLevel.ERROR,
                payload=ToolInvocationErrorDiagV1(
                    tool_id=exc.tool_id,
                    step_id=str(request.step_id),
                    error_code=RuntimeErrorCode.PERMISSION_ERROR,
                    error_message=str(exc),
                ),
            )
            raise ToolGovernanceDeniedError(
                run_id=state.run_id,
                agent_id=agent_id,
                tool_id=request.tool_id,
                capability=capability,
                reason="capability_not_granted",
                policy_results=(),
            ) from None
        except ToolGovernanceDeniedError as exc:
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="agent_runtime_governance_denied",
                message="Agent runtime governance denied tool invocation.",
                level=TraceLevel.ERROR,
                payload=ToolInvocationErrorDiagV1(
                    tool_id=exc.tool_id,
                    step_id=str(request.step_id),
                    error_code=RuntimeErrorCode.PERMISSION_ERROR,
                    error_message=str(exc),
                ),
            )
            raise
        except ToolGovernanceApprovalRequiredError as exc:
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="agent_runtime_governance_approval_required",
                message="Agent runtime governance requires human approval.",
                level=TraceLevel.ERROR,
                payload=ToolInvocationErrorDiagV1(
                    tool_id=exc.tool_id,
                    step_id=str(request.step_id),
                    error_code=RuntimeErrorCode.PERMISSION_ERROR,
                    error_message=str(exc),
                ),
            )
            raise

        verified = state.verified_agent_governance_human_approval
        consumption = state.agent_governance_approval_consumption
        if verified is not None and consumption is not None:
            from intergrax.contracts.agent_governance_approval_consumption_port import (
                AgentGovernanceApprovalConsumptionError,
            )

            try:
                consumption.mark_applied_after_governance_allow(verified)
            except AgentGovernanceApprovalConsumptionError as exc:
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="agent_governance_grant_mark_applied_failed",
                    message="Agent governance grant could not be marked APPLIED after ALLOW.",
                    level=TraceLevel.ERROR,
                    payload=ToolInvocationErrorDiagV1(
                        tool_id=request.tool_id,
                        step_id=str(request.step_id),
                        error_code=RuntimeErrorCode.PERMISSION_ERROR,
                        error_message=str(exc),
                    ),
                )
                capability = contract.category.strip() or contract.tool_id
                raise ToolGovernanceDeniedError(
                    run_id=state.run_id,
                    agent_id=agent_id,
                    tool_id=request.tool_id,
                    capability=capability,
                    reason="agent_governance_grant_mark_applied_failed",
                    policy_results=(),
                ) from exc

    @staticmethod
    def assert_side_effect_tool_requires_pre_effect_coordinator(
        *,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        coordinator: IdempotencyPreEffectCoordinator | None,
    ) -> None:
        if RuntimeToolInvoker._requires_idempotency_coordination(contract, request):
            if coordinator is None:
                raise RuntimeError(
                    "Side-effect tool with idempotency key requires a pre-effect coordinator.",
                )

    @staticmethod
    def _requires_idempotency_coordination(
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> bool:
        return contract.side_effects and request.idempotency_key is not None

    @staticmethod
    def _emit_tool_invocation_start_non_blocking(
        *,
        state: RuntimeState,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> None:
        """Emit tool_invocation_start; observability failures must not block execution."""
        try:
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="tool_invocation_start",
                message="Tool invocation started.",
                level=TraceLevel.INFO,
                payload=ToolInvocationStartDiagV1(
                    tool_id=contract.tool_id,
                    step_id=str(request.step_id),
                    side_effects=contract.side_effects,
                    input_payload=request.input.model_dump(),
                    risk_level=contract.risk_level.value,
                    injects_context=contract.injects_context,
                    category=contract.category,
                    timeout_ms=contract.timeout_ms,
                ),
            )
        except Exception:
            # Observability-only: execution and idempotency path continue.
            try:
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_start_trace_error",
                    message="Tool invocation start trace failed (non-blocking).",
                    level=TraceLevel.WARNING,
                )
            except Exception:
                # Best-effort warning; do not mask ToolExecutor failures.
                pass

    def _execute_external_effect(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        boundary: _ExternalEffectBoundary | None = None,
        pre_effect_claim: PreEffectClaimContext | None = None,
    ) -> ToolExecutionResult[BaseModel]:
        # 3) trace start (non-blocking after idempotency claim / replay resolution)
        self._emit_tool_invocation_start_non_blocking(
            state=state,
            contract=contract,
            request=request,
        )

        # 4) execute + normalize (timeout + runtime-managed retries)
        return self._execute_with_policy(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
            boundary=boundary,
            pre_effect_claim=pre_effect_claim,
        )

    def _execute_with_policy(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        boundary: _ExternalEffectBoundary | None = None,
        pre_effect_claim: PreEffectClaimContext | None = None,
    ) -> ToolExecutionResult[BaseModel]:
        policy = contract.retry_policy
        attempts = self._effective_max_attempts(contract, request)
        last_exc: Exception | None = None
        # Without an idempotency claim the submit still has to be tracked (retry exhaustion).
        effect_boundary = boundary if boundary is not None else _ExternalEffectBoundary()

        for attempt in range(1, attempts + 1):
            if self._cooperative_cancellation_requested(state):
                effect_boundary.interrupted = True
                return self._tool_result_task_cancelled(
                    state=state,
                    contract=contract,
                    request=request,
                    agent_id=agent_id,
                    effect_certainty=effect_boundary.certainty_without_effect(),
                )
            admission_denied = self._protected_work_admission_tool_denial(
                state=state,
                agent_id=agent_id,
                contract=contract,
                request=request,
                effect_certainty=effect_boundary.certainty_without_effect(),
            )
            if admission_denied is not None:
                effect_boundary.interrupted = True
                return admission_denied
            if attempt > 1:
                remaining_parent = self._remaining_parent_execution_seconds()
                if remaining_parent is not None and remaining_parent <= 0:
                    effect_boundary.interrupted = True
                    return self._tool_result_deadline_exceeded(
                        state=state,
                        contract=contract,
                        request=request,
                        agent_id=agent_id,
                        effect_certainty=effect_boundary.certainty_without_effect(),
                    )
                if policy.backoff_ms > 0:
                    backoff_s = policy.backoff_ms / 1000.0
                    if remaining_parent is not None:
                        backoff_s = min(backoff_s, remaining_parent)
                    if backoff_s <= 0:
                        effect_boundary.interrupted = True
                        return self._tool_result_deadline_exceeded(
                            state=state,
                            contract=contract,
                            request=request,
                            agent_id=agent_id,
                            effect_certainty=effect_boundary.certainty_without_effect(),
                        )
                    try:
                        cooperative_delay_seconds(
                            backoff_s,
                            should_abort=lambda: self._cooperative_cancellation_requested(state),
                        )
                    except CooperativeCancellationAbort:
                        effect_boundary.interrupted = True
                        return self._tool_result_task_cancelled(
                            state=state,
                            contract=contract,
                            request=request,
                            agent_id=agent_id,
                            effect_certainty=effect_boundary.certainty_without_effect(),
                        )
                self._authorize_attempt(
                    effect_boundary,
                    state=state,
                    agent_id=agent_id,
                    contract=contract,
                    request=request,
                )

            start_perf = time.perf_counter()
            try:
                submitting = _submitting_boundary_var.set(effect_boundary)
                try:
                    raw_out = self._execute_once(
                        state,
                        agent_id,
                        contract,
                        request,
                        effect_boundary=effect_boundary,
                        physical_attempt_sequence=attempt,
                        pre_effect_claim=pre_effect_claim,
                    )
                finally:
                    _submitting_boundary_var.reset(submitting)
                out = self._validate_output(contract.output_schema, raw_out)
                duration_ms = max(0, int((time.perf_counter() - start_perf) * 1000))

                modality_metrics = modality_metrics_dict(
                    consume_modality_metrics_for_tool(self._registry, contract.tool_id)
                )
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_end",
                    message="Tool invocation finished.",
                    level=TraceLevel.INFO,
                    payload=ToolInvocationEndDiagV1(
                        tool_id=contract.tool_id,
                        step_id=str(request.step_id),
                        success=True,
                        output_preview=self._preview_output(out),
                        duration_ms=duration_ms,
                        modality_metrics=modality_metrics,
                    ),
                )
                result = ToolExecutionResult.ok(out)
                self._emit_boundary_event(
                    state=state,
                    agent_id=agent_id,
                    contract=contract,
                    request=request,
                    result=result,
                )
                return result

            except ExternalOperationStartSuppressedError:
                return self._tool_result_task_cancelled(
                    state=state,
                    contract=contract,
                    request=request,
                    agent_id=agent_id,
                    effect_certainty=effect_boundary.certainty_without_effect(),
                )

            except _ToolPhysicalAttemptParentDeadlineExceeded:
                effect_boundary.interrupted = True
                return self._tool_result_deadline_exceeded(
                    state=state,
                    contract=contract,
                    request=request,
                    agent_id=agent_id,
                    effect_certainty=effect_boundary.certainty_without_effect(),
                )

            except ToolWiringResolutionError as exc:
                effect_boundary.failed_on_error = True
                msg = exc.message
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_error",
                    message="Tool invocation wiring unavailable.",
                    level=TraceLevel.ERROR,
                    payload=ToolInvocationErrorDiagV1(
                        tool_id=contract.tool_id,
                        step_id=str(request.step_id),
                        error_code=RuntimeErrorCode.VALIDATION_ERROR,
                        error_message=msg,
                    ),
                )
                result = ToolExecutionResult.fail(
                    RuntimeErrorCode.VALIDATION_ERROR,
                    msg,
                    effect_certainty=effect_boundary.certainty_without_effect(),
                )
                self._emit_boundary_event(
                    state=state,
                    agent_id=agent_id,
                    contract=contract,
                    request=request,
                    result=result,
                )
                return result

            except DependencyConcurrencyPolicyMissingError:
                raise

            except (
                DependencyConcurrencyExceededError,
                DependencyConcurrencyAdmissionTimeoutError,
            ) as exc:
                effect_boundary.failed_on_error = True
                if must_abandon_after_retry_exhaustion(
                    effect_may_have_started=effect_boundary.may_have_started,
                    contract=contract,
                    request=request,
                ):
                    return self._tool_result_terminal_disposition(
                        state=state,
                        contract=contract,
                        request=request,
                        agent_id=agent_id,
                        disposition=ToolInvocationTerminalDisposition.ABANDONED,
                        effect_certainty=ToolEffectCertainty.UNCERTAIN,
                        trace_step="tool_invocation_abandoned",
                        trace_message="Tool invocation abandoned on dependency refusal with possible external effect.",
                    )
                duration_ms = max(0, int((time.perf_counter() - start_perf) * 1000))
                msg = f"{type(exc).__name__}: {exc}"
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_error",
                    message="Tool dependency admission rejected.",
                    level=TraceLevel.ERROR,
                    payload=ToolInvocationErrorDiagV1(
                        tool_id=contract.tool_id,
                        step_id=str(request.step_id),
                        error_code=RuntimeErrorCode.DEPENDENCY_ERROR,
                        error_message=msg,
                    ),
                )
                result = ToolExecutionResult.fail(
                    RuntimeErrorCode.DEPENDENCY_ERROR,
                    msg,
                    effect_certainty=effect_boundary.certainty_without_effect(),
                )
                self._emit_boundary_event(
                    state=state,
                    agent_id=agent_id,
                    contract=contract,
                    request=request,
                    result=result,
                )
                return result

            except FuturesTimeoutError:
                effect_boundary.failed_on_error = True
                duration_ms = max(0, int((time.perf_counter() - start_perf) * 1000))
                effective_timeout_s = self._physical_attempt_timeout_seconds(contract)
                effective_timeout_ms = max(1, int(round(effective_timeout_s * 1000)))
                msg = f"Tool execution timed out after {effective_timeout_ms}ms"
                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_error",
                    message="Tool invocation timed out.",
                    level=TraceLevel.ERROR,
                    payload=ToolInvocationErrorDiagV1(
                        tool_id=contract.tool_id,
                        step_id=str(request.step_id),
                        error_code=RuntimeErrorCode.TIMEOUT,
                        error_message=msg,
                    ),
                )
                timeout_certainty = effect_boundary.certainty_without_effect()
                if must_abandon_uncertain_outcome(
                    effect_certainty=timeout_certainty,
                    contract=contract,
                    request=request,
                ):
                    return self._tool_result_terminal_disposition(
                        state=state,
                        contract=contract,
                        request=request,
                        agent_id=agent_id,
                        disposition=ToolInvocationTerminalDisposition.ABANDONED,
                        effect_certainty=timeout_certainty,
                        trace_step="tool_invocation_abandoned",
                        trace_message="Tool invocation abandoned after uncertain timeout.",
                    )
                result = ToolExecutionResult.fail(
                    RuntimeErrorCode.TIMEOUT,
                    msg,
                    effect_certainty=timeout_certainty,
                )
                self._emit_boundary_event(
                    state=state,
                    agent_id=agent_id,
                    contract=contract,
                    request=request,
                    result=result,
                )
                return result

            except Exception as exc:
                last_exc = exc
                if attempt < attempts and not isinstance(exc, StaleClaimError):
                    state.trace_event(
                        component=TraceComponent.TOOLS,
                        step="tool_invocation_retry",
                        message=f"Tool invocation failed (attempt {attempt}/{attempts}); retrying.",
                        level=TraceLevel.WARNING,
                        payload=ToolInvocationErrorDiagV1(
                            tool_id=contract.tool_id,
                            step_id=str(request.step_id),
                            error_code=self._map_error(contract, exc),
                            error_message=f"{type(exc).__name__}: {exc}",
                        ),
                    )
                    continue

                effect_boundary.failed_on_error = True
                code = self._map_error(contract, exc)
                msg = f"{type(exc).__name__}: {exc}"
                duration_ms = max(0, int((time.perf_counter() - start_perf) * 1000))
                failure_certainty = effect_boundary.certainty_without_effect()
                if must_abandon_after_retry_exhaustion(
                    effect_may_have_started=effect_boundary.may_have_started,
                    contract=contract,
                    request=request,
                ):
                    return self._tool_result_terminal_disposition(
                        state=state,
                        contract=contract,
                        request=request,
                        agent_id=agent_id,
                        disposition=ToolInvocationTerminalDisposition.ABANDONED,
                        effect_certainty=ToolEffectCertainty.UNCERTAIN,
                        trace_step="tool_invocation_abandoned",
                        trace_message=(
                            "Tool invocation abandoned after retry exhaustion with possible external effect."
                        ),
                    )

                state.trace_event(
                    component=TraceComponent.TOOLS,
                    step="tool_invocation_error",
                    message="Tool invocation failed.",
                    level=TraceLevel.ERROR,
                    payload=ToolInvocationErrorDiagV1(
                        tool_id=contract.tool_id,
                        step_id=str(request.step_id),
                        error_code=code,
                        error_message=msg,
                    ),
                )
                result = ToolExecutionResult.fail(code, msg, effect_certainty=failure_certainty)
                self._emit_boundary_event(
                    state=state,
                    agent_id=agent_id,
                    contract=contract,
                    request=request,
                    result=result,
                )
                return result

        # Unreachable if attempts >= 1; satisfies type checker.
        if last_exc is not None:
            code = self._map_error(contract, last_exc)
            result = ToolExecutionResult.fail(code, str(last_exc))
            self._emit_boundary_event(
                state=state,
                agent_id=agent_id,
                contract=contract,
                request=request,
                result=result,
            )
            return result
        result = ToolExecutionResult.fail(RuntimeErrorCode.TOOL_ERROR, "Tool execution failed.")
        self._emit_boundary_event(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
            result=result,
        )
        return result

    @staticmethod
    def _cooperative_cancellation_requested(state: RuntimeState) -> bool:
        return CancellationCoordinator.is_requested(state.request.metadata)

    def _protected_work_admission_tool_denial(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        effect_certainty: ToolEffectCertainty = ToolEffectCertainty.NOT_STARTED,
    ) -> ToolExecutionResult[BaseModel] | None:
        port = peek_active_execution_protected_work_admission()
        if port is None:
            return None
        decision = port.assert_can_start_protected_work()
        if decision is ExecutionProtectedWorkAdmissionResult.CANCELLED:
            return self._tool_result_task_cancelled(
                state=state,
                contract=contract,
                request=request,
                agent_id=agent_id,
                effect_certainty=effect_certainty,
            )
        if decision is ExecutionProtectedWorkAdmissionResult.EXPIRED:
            return self._tool_result_deadline_exceeded(
                state=state,
                contract=contract,
                request=request,
                agent_id=agent_id,
                effect_certainty=effect_certainty,
            )
        return None

    def _tool_result_deadline_exceeded(
        self,
        *,
        state: RuntimeState,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        agent_id: str,
        effect_certainty: ToolEffectCertainty = ToolEffectCertainty.NOT_STARTED,
    ) -> ToolExecutionResult[BaseModel]:
        state.trace_event(
            component=TraceComponent.TOOLS,
            step="tool_invocation_deadline_exceeded",
            message="Tool invocation blocked after global execution deadline.",
            level=TraceLevel.INFO,
            payload=ToolInvocationErrorDiagV1(
                tool_id=contract.tool_id,
                step_id=str(request.step_id),
                error_code=RuntimeErrorCode.RUNTIME_ERROR,
                error_message="deadline_exceeded",
            ),
        )
        result = ToolExecutionResult.fail(
            RuntimeErrorCode.RUNTIME_ERROR,
            "deadline_exceeded",
            effect_certainty=effect_certainty,
        )
        self._emit_boundary_event(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
            result=result,
        )
        return result

    def _tool_result_terminal_disposition(
        self,
        *,
        state: RuntimeState,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        agent_id: str,
        disposition: ToolInvocationTerminalDisposition,
        effect_certainty: ToolEffectCertainty,
        trace_step: str,
        trace_message: str,
    ) -> ToolExecutionResult[BaseModel]:
        error_code = runtime_error_for_disposition(disposition)
        message = disposition_message(disposition)
        state.trace_event(
            component=TraceComponent.TOOLS,
            step=trace_step,
            message=trace_message,
            level=TraceLevel.ERROR,
            payload=ToolInvocationErrorDiagV1(
                tool_id=contract.tool_id,
                step_id=str(request.step_id),
                error_code=error_code,
                error_message=message,
            ),
        )
        result = ToolExecutionResult.fail(
            error_code,
            message,
            effect_certainty=effect_certainty,
        )
        self._emit_boundary_event(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
            result=result,
        )
        return result

    def _tool_result_task_cancelled(
        self,
        *,
        state: RuntimeState,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        agent_id: str,
        effect_certainty: ToolEffectCertainty = ToolEffectCertainty.NOT_STARTED,
    ) -> ToolExecutionResult[BaseModel]:
        state.trace_event(
            component=TraceComponent.TOOLS,
            step="tool_invocation_cancelled",
            message="Tool invocation aborted after cooperative cancellation.",
            level=TraceLevel.INFO,
            payload=ToolInvocationErrorDiagV1(
                tool_id=contract.tool_id,
                step_id=str(request.step_id),
                error_code=RuntimeErrorCode.RUNTIME_ERROR,
                error_message="task_cancelled",
            ),
        )
        result = ToolExecutionResult.fail(
            RuntimeErrorCode.RUNTIME_ERROR,
            "task_cancelled",
            effect_certainty=effect_certainty,
        )
        self._emit_boundary_event(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
            result=result,
        )
        return result

    @staticmethod
    def _effective_max_attempts(
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> int:
        from intergrax.runtime.tools.tool_operation_retry_classification import (
            effective_max_retry_attempts,
        )

        return effective_max_retry_attempts(contract, request)

    @staticmethod
    def _remaining_parent_execution_seconds() -> float | None:
        projection = peek_active_execution_deadline_projection()
        if projection is None or projection.global_deadline_monotonic is None:
            return None
        monotonic_clock = peek_active_execution_monotonic_clock()
        if monotonic_clock is None:
            raise RuntimeError(
                "active execution monotonic clock required for bounded tool attempt",
            )
        return execution_live_remaining_seconds(projection, monotonic_clock)

    @staticmethod
    def _physical_attempt_timeout_seconds(contract: ToolContract) -> float:
        configured_s = contract.timeout_ms / 1000.0
        effective = resolve_active_provider_timeout_seconds(configured_s)
        if effective is None:
            return configured_s
        return effective

    @staticmethod
    def _physical_attempt_timeout_after_admission_seconds(
        contract: ToolContract,
    ) -> float:
        """Remaining parent budget and contract cap after queue admission (BA-F01)."""
        timeout_s = RuntimeToolInvoker._physical_attempt_timeout_seconds(contract)
        remaining = RuntimeToolInvoker._remaining_parent_execution_seconds()
        if remaining is None:
            return timeout_s
        if remaining <= 0:
            return 0.0
        return min(timeout_s, remaining)

    @staticmethod
    def _emit_boundary_event(
        *,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        result: ToolExecutionResult[BaseModel],
    ) -> None:
        from intergrax.runtime.attestation.boundary_emitter import (
            ExecutionBoundaryEmitter,
        )

        try:
            ExecutionBoundaryEmitter.maybe_emit(
                state=state,
                agent_id=agent_id,
                contract=contract,
                request=request,
                result=result,
            )
        except Exception:
            state.trace_event(
                component=TraceComponent.TOOLS,
                step="execution_boundary_export_error",
                message="Execution boundary export failed (non-blocking).",
                level=TraceLevel.WARNING,
            )

    def _build_tool_external_operation_attempt(
        self,
        state: RuntimeState,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        *,
        physical_attempt_sequence: int,
        durable_operation_id: str | None = None,
    ) -> ToolExternalOperationAttempt:
        store = self._external_operation_store
        if store is None:
            return ToolExternalOperationAttempt(
                store=None,
                owner=None,
                identity=None,
            )
        identity = tool_external_operation_identity(
            tenant_id=state.tenant_id,
            tool_id=contract.tool_id,
            step_id=str(request.step_id),
            physical_attempt_sequence=physical_attempt_sequence,
        )
        if durable_operation_id is not None:
            from intergrax.contracts.external_operation_identity import (
                ExternalOperationIdentity,
            )

            identity = ExternalOperationIdentity(
                execution_id=identity.execution_id,
                attempt_id=identity.attempt_id,
                dependency_kind=identity.dependency_kind,
                dependency_identity=identity.dependency_identity,
                operation_id=durable_operation_id,
                tenant_id=identity.tenant_id,
                physical_attempt_sequence=physical_attempt_sequence,
            )
        from intergrax.runtime.nexus.tools.tool_operation_termination import (
            TOOL_EXTERNAL_OPERATION_CAPABILITIES,
        )

        return ToolExternalOperationAttempt(
            store=store,
            owner=self._external_operation_owner,
            identity=identity,
            cancellation_port=self._external_operation_cancellation_port,
            termination_port=self._tool_termination_port,
            capabilities=TOOL_EXTERNAL_OPERATION_CAPABILITIES,
        )

    def _apply_invocation_wiring(
        self,
        *,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
    ) -> ToolExecutionRequest[BaseModel]:
        if request.effective_wiring is not None:
            return request
        invocation_context = request.invocation_context
        if invocation_context is None or invocation_context.wiring_resolver is None:
            return request
        registered = self._registry.get(request.tool_id)
        registration_wiring = registration_wiring_for_handler(registered.handler)
        registration_view = registration_wiring_view_for_handler(registered.handler)
        try:
            raw_invocation = self._invocation_wiring_resolver.resolve(
                tool_id=request.tool_id,
                invocation_context=invocation_context,
                registration_wiring=registration_view,
            )
            invocation = ensure_tool_invocation_wiring(raw_invocation)
        except ToolWiringResolutionError:
            raise
        except Exception as exc:
            raise ToolWiringResolutionError(
                "wiring_resolution_failed",
                "tool invocation wiring resolution failed",
            ) from exc
        effective_invocation = compose_effective_invocation_wiring(
            registration_view,
            invocation,
        )
        validate_invocation_wiring(
            contract.invocation_wiring_requirements,
            effective_invocation,
        )
        effective = merge_invocation_into_handler_context(registration_wiring, invocation)
        return replace(request, effective_wiring=effective)

    def _record_durable_effect_admission_before_submit(
        self,
        *,
        pre_effect_claim: PreEffectClaimContext | None,
        effect_boundary: _ExternalEffectBoundary | None,
        physical_attempt_sequence: int,
    ) -> None:
        # Every physical submit is admitted (stores accept a repeated admission by the same owner and fence), so a
        # failed admission write of an earlier attempt can never leave a later attempt submitting unadmitted.
        del physical_attempt_sequence
        if pre_effect_claim is None:
            return
        coordinator = self._pre_effect_coordinator
        if coordinator is None:
            raise RuntimeError(
                "Pre-effect claim requires coordinator for durable effect admission.",
            )
        if effect_boundary is not None:
            # A write that raises may still have been persisted.
            effect_boundary.admitted_or_submitted = True
        coordinator.admit_external_effect_may_have_started(
            claim_context=pre_effect_claim,
        )
        if effect_boundary is not None:
            effect_boundary.may_have_started = True

    @staticmethod
    def _record_uncertain_physical_terminal(
        ext_op: ToolExternalOperationAttempt,
        *,
        exc: BaseException,
        effect_boundary: _ExternalEffectBoundary | None,
    ) -> bool:
        may_have_started = (
            effect_boundary is not None and effect_boundary.may_have_started
        ) or ext_op.physical_execution_admitted()
        if not may_have_started:
            return False
        if http_side_effect_outcome_uncertain_after_submit(exc):
            ext_op.mark_unknown()
            return True
        return False

    def _record_physical_failure_terminal(
        self,
        state: RuntimeState,
        ext_op: ToolExternalOperationAttempt,
        *,
        exc: BaseException,
        effect_boundary: _ExternalEffectBoundary | None,
    ) -> None:
        """Single terminal classification for a failed physical attempt (all paths)."""
        if self._cooperative_cancellation_requested(state):
            ext_op.request_cancel()
            ext_op.complete_cancellation_after_termination()
        elif not self._record_uncertain_physical_terminal(
            ext_op,
            exc=exc,
            effect_boundary=effect_boundary,
        ):
            ext_op.mark_failed()

    def _record_broken_wait_terminal(
        self,
        state: RuntimeState,
        ext_op: ToolExternalOperationAttempt,
        future: ConcurrentFuture[BaseModel],
        *,
        exc: BaseException,
        effect_boundary: _ExternalEffectBoundary | None,
        dep_boundary: DependencyAttemptExecutionBoundary | None = None,
        attempt_handle: DependencyAttemptHandle | None = None,
    ) -> None:
        """Terminal record when the caller's wait raised something other than a timeout.

        Whether the worker future has settled decides, not the exception type. A settled future gives the tool's own
        outcome (its exception keeps its classification; a result is SUCCEEDED). An unsettled one gives an unknown
        outcome, recorded as on a timeout: a still queued call is cancelled so that it never starts, a running worker
        keeps its dependency permit until it returns. The caller re-raises ``exc`` unchanged.
        """
        if not future.done():
            if future.cancel():
                ext_op.mark_unknown()
                if dep_boundary is not None and attempt_handle is not None:
                    dep_boundary.complete_attached(attempt_handle)
                return
            if dep_boundary is not None and attempt_handle is not None:
                still_running = dep_boundary.detach_if_still_running(attempt_handle)
            else:
                still_running = not future.done()
            if still_running:
                ext_op.mark_unknown()
                return
        outcome: BaseException | None = exc if future.cancelled() else future.exception()
        if outcome is None:
            ext_op.mark_succeeded()
        else:
            self._record_physical_failure_terminal(
                state,
                ext_op,
                exc=outcome,
                effect_boundary=effect_boundary,
            )
        if dep_boundary is not None and attempt_handle is not None:
            dep_boundary.complete_attached(attempt_handle)

    def _discard_inflight_attempt(self, future: ConcurrentFuture[BaseModel]) -> None:
        """Done-callback: drop a settled attempt from the in-flight set under its lock.

        Deadlock-free: the lock is only ever held around non-blocking code (set operations,
        ``pool.submit``, ``pool.shutdown(wait=False)``), none of which runs a future's done
        callbacks. ``add_done_callback`` and ``cancel`` (which may run this callback inline) are
        called outside the lock.
        """
        with self._inflight_lock:
            self._inflight_attempts.discard(future)

    def _submit_physical_attempt(
        self,
        request: ToolExecutionRequest[BaseModel],
        *,
        timeout_s: float,
    ) -> ConcurrentFuture[BaseModel]:
        """Submit one attempt that must not start once its caller's wait has expired."""
        start_before = time.monotonic() + timeout_s
        execute = self._executor.execute
        boundary = _submitting_boundary_var.get()

        def _start_within_deadline() -> BaseModel:
            if time.monotonic() >= start_before:
                raise FuturesTimeoutError("tool attempt expired before execution started")
            return execute(request)

        with self._inflight_lock:
            # A stopped pool refuses before it queues anything; any other submit may have queued the work.
            if boundary is not None and not self._admission_stopped:
                boundary.admitted_or_submitted = True
            try:
                future = self._execution_pool.submit(_start_within_deadline)
            except RuntimeError as exc:
                if not self._admission_stopped:
                    raise
                raise _RuntimeToolInvokerNotAcceptingAttemptsError(
                    "tool invoker is closed or retired; attempt refused before submit",
                ) from exc
            self._inflight_attempts.add(future)
        future.add_done_callback(self._discard_inflight_attempt)
        return future

    def _execute_once(
        self,
        state: RuntimeState,
        agent_id: str,
        contract: ToolContract,
        request: ToolExecutionRequest[BaseModel],
        *,
        effect_boundary: _ExternalEffectBoundary | None = None,
        physical_attempt_sequence: int = 1,
        pre_effect_claim: PreEffectClaimContext | None = None,
        durable_operation_id: str | None = None,
    ) -> BaseModel:
        request = self._apply_invocation_wiring(contract=contract, request=request)
        request = replace(request, run_tenant_id=_run_tenant_id(state), run_identity=_run_identity(state))
        # Again on the resolved wiring before submit; redrive also ran it in _prepare_invocation.
        self._require_run_tenant_matches_wiring(state=state, agent_id=agent_id, request=request)
        dep_boundary = self._dependency_attempt_boundary
        ext_op = self._build_tool_external_operation_attempt(
            state,
            contract,
            request,
            physical_attempt_sequence=physical_attempt_sequence,
            durable_operation_id=durable_operation_id,
        )
        registered_tool = self._registry.get(contract.tool_id)
        ext_op.before_physical_submit(
            catalog_tool_id=contract.tool_id,
            catalog_tool=contract,
            registered_tool=registered_tool,
            physical_idempotency_key=request.idempotency_key,
            tool_input=request.input,
        )

        if dep_boundary is None:
            timeout_s = self._physical_attempt_timeout_after_admission_seconds(contract)
            if timeout_s <= 0:
                raise _ToolPhysicalAttemptParentDeadlineExceeded()
            self._record_durable_effect_admission_before_submit(
                pre_effect_claim=pre_effect_claim,
                effect_boundary=effect_boundary,
                physical_attempt_sequence=physical_attempt_sequence,
            )
            ext_op.mark_running()
            try:
                future = self._submit_physical_attempt(request, timeout_s=timeout_s)
            except BaseException:
                ext_op.mark_failed()
                raise
            if effect_boundary is not None:
                effect_boundary.may_have_started = True
            if self._tool_termination_port is not None and ext_op.operation_id is not None:
                try:
                    self._tool_termination_port.bind_future(ext_op.operation_id, future)
                except BaseException:
                    future.cancel()
                    ext_op.mark_unknown()
                    raise
            result: BaseModel | None = None
            try:
                result = future.result(timeout=timeout_s)
            except FuturesTimeoutError:
                # A still queued call must never run after it was reported as timed out.
                future.cancel()
                ext_op.mark_unknown()
                raise
            except BaseException as exc:
                self._record_broken_wait_terminal(
                    state,
                    ext_op,
                    future,
                    exc=exc,
                    effect_boundary=effect_boundary,
                )
                raise
            else:
                ext_op.mark_succeeded()
            finally:
                if self._tool_termination_port is not None and ext_op.operation_id is not None:
                    self._tool_termination_port.unbind_future(ext_op.operation_id)
            return result

        admission_request = DependencyConcurrencyAdmissionRequest(
            dependency=DependencyConcurrencyIdentity(
                kind=DependencyConcurrencyKind.TOOL,
                value=contract.tool_id,
            ),
            tenant_id=state.tenant_id,
        )
        acquire_timeout_s = self._remaining_parent_execution_seconds()
        attempt_handle = dep_boundary.acquire(
            admission_request,
            acquire_timeout_seconds=acquire_timeout_s,
        )
        timeout_s = self._physical_attempt_timeout_after_admission_seconds(contract)
        if timeout_s <= 0:
            dep_boundary.release_after_submit_failure(attempt_handle)
            raise _ToolPhysicalAttemptParentDeadlineExceeded()
        try:
            self._authorize_attempt(
                effect_boundary,
                state=state,
                agent_id=agent_id,
                contract=contract,
                request=request,
            )
            self._record_durable_effect_admission_before_submit(
                pre_effect_claim=pre_effect_claim,
                effect_boundary=effect_boundary,
                physical_attempt_sequence=physical_attempt_sequence,
            )
            ext_op.mark_running()
            future = self._submit_physical_attempt(request, timeout_s=timeout_s)
        except BaseException:
            ext_op.mark_failed()
            dep_boundary.release_after_submit_failure(attempt_handle)
            raise

        if effect_boundary is not None:
            effect_boundary.may_have_started = True
        dep_boundary.bind_worker(
            attempt_handle,
            cast(ConcurrentFuture[object], future),
        )
        if self._tool_termination_port is not None and ext_op.operation_id is not None:
            try:
                self._tool_termination_port.bind_future(ext_op.operation_id, future)
            except BaseException:
                future.cancel()
                ext_op.mark_unknown()
                # A running worker keeps its permit until it returns.
                if not dep_boundary.detach_if_still_running(attempt_handle):
                    dep_boundary.complete_attached(attempt_handle)
                raise

        try:
            result = future.result(timeout=timeout_s)
        except FuturesTimeoutError:
            if future.cancel():
                # Never started: it must not run after it was reported as timed out.
                ext_op.mark_unknown()
                dep_boundary.complete_attached(attempt_handle)
                raise
            if dep_boundary.detach_if_still_running(attempt_handle):
                ext_op.mark_unknown()
                raise
            dep_boundary.complete_attached(attempt_handle)
            if future.done():
                try:
                    completed = future.result()
                except BaseException as exc:
                    self._record_physical_failure_terminal(
                        state,
                        ext_op,
                        exc=exc,
                        effect_boundary=effect_boundary,
                    )
                    raise
                ext_op.mark_succeeded()
                return completed
            ext_op.mark_unknown()
            raise
        except BaseException as exc:
            self._record_broken_wait_terminal(
                state,
                ext_op,
                future,
                exc=exc,
                effect_boundary=effect_boundary,
                dep_boundary=dep_boundary,
                attempt_handle=attempt_handle,
            )
            raise
        else:
            ext_op.mark_succeeded()
            dep_boundary.complete_attached(attempt_handle)
            return result
        finally:
            if self._tool_termination_port is not None and ext_op.operation_id is not None:
                self._tool_termination_port.unbind_future(ext_op.operation_id)

    def invoke_sanctioned_physical_redrive(
        self,
        *,
        state: RuntimeState,
        agent_id: str,
        request: ToolExecutionRequest[BaseModel],
        physical_attempt_sequence: int,
        durable_operation_id: str,
    ) -> ToolExecutionResult[BaseModel]:
        """Re-dispatch one bound Class B effect after sanctioned redrive authority transfer."""
        from intergrax.contracts.idempotency_store import (
            ClaimOutcome,
            PreEffectSuspendedWorkRecoveryAuthority,
        )
        from intergrax.runtime.external_operations.sanctioned_physical_redrive_dispatch_admission import (
            assert_sanctioned_physical_redrive_dispatch_admitted,
        )

        if physical_attempt_sequence < 2:
            raise ValueError("physical_attempt_sequence must be >= 2 for sanctioned redrive")
        store = self._external_operation_store
        if store is None:
            raise RuntimeError("external_operation_store required for sanctioned redrive")
        operation_id = durable_operation_id.strip()
        if not operation_id:
            raise ValueError("durable_operation_id is required for sanctioned redrive")

        preparation = self._prepare_invocation(
            state=state,
            agent_id=agent_id,
            request=request,
        )
        if isinstance(preparation, ToolExecutionResult):
            return preparation

        contract = preparation
        registered = self._registry.get(request.tool_id)
        redrive_record = assert_sanctioned_physical_redrive_dispatch_admitted(
            store,
            tenant_id=state.tenant_id,
            durable_operation_id=operation_id,
            catalog_tool_id=request.tool_id,
            registered_tool=registered,
            physical_idempotency_key=request.idempotency_key,
            tool_input=request.input,
            physical_attempt_sequence=physical_attempt_sequence,
        )

        admission_denied = self._protected_work_admission_tool_denial(
            state=state,
            agent_id=agent_id,
            contract=contract,
            request=request,
        )
        if admission_denied is not None:
            return admission_denied

        claim_context: PreEffectClaimContext | None = None
        if self._requires_idempotency_coordination(contract, request):
            coordinator = self._pre_effect_coordinator
            if coordinator is None:
                raise RuntimeError(
                    "Side-effect tool with idempotency key requires a pre-effect coordinator.",
                )
            worker_id = redrive_record.worker_instance_id
            fence = redrive_record.ownership_epoch_fence
            if not worker_id or fence is None or fence < 1:
                raise RuntimeError(
                    "sanctioned physical redrive requires bound worker execution fence",
                )
            coordination = coordinator.before_external_effect_sanctioned_physical_redrive(
                state=state,
                contract=contract,
                request=request,
                recovery_authority=PreEffectSuspendedWorkRecoveryAuthority(
                    owner_id=worker_id,
                    fence=fence,
                ),
            )
            if coordination.outcome == ClaimOutcome.REPLAY_COMPLETED:
                replay = coordination.replay_result
                if replay is None:
                    raise RuntimeError(
                        "Ledger inconsistency: REPLAY_COMPLETED without stored result.",
                    )
                return replay
            claim_context = coordination.claim_context
            if claim_context is None:
                raise RuntimeError(
                    "Ledger inconsistency: ACQUIRED without claim context.",
                )

        if claim_context is not None:
            coordinator = self._pre_effect_coordinator
            if coordinator is None:
                raise RuntimeError(
                    "Pre-effect claim context present without coordinator.",
                )
            boundary = _ExternalEffectBoundary()
            renewal = coordinator.start_claim_renewal(claim_context=claim_context)
            try:
                self._effect_crash_injection.raise_if_scheduled(
                    ToolRuntimeEffectCrashCheckpoint.AFTER_TOOL_RUNTIME_ADMISSION_BEFORE_BACKEND,
                )
                raw_out = self._execute_once(
                    state,
                    agent_id,
                    contract,
                    request,
                    physical_attempt_sequence=physical_attempt_sequence,
                    durable_operation_id=operation_id,
                    pre_effect_claim=claim_context,
                    effect_boundary=boundary,
                )
            except SimulatedHostProcessLostError:
                claim_context = renewal.stop()
                if boundary.may_have_started:
                    coordinator.on_post_claim_exception(
                        claim_context=claim_context,
                        contract=contract,
                        effect_may_have_started=True,
                    )
                raise
            except Exception:
                claim_context = renewal.stop()
                # UNCERTAIN whatever this attempt reached: an earlier physical attempt preceded the redrive.
                coordinator.on_post_claim_exception(
                    claim_context=claim_context,
                    contract=contract,
                    effect_may_have_started=True,
                )
                raise
            except BaseException:
                renewal.stop()
                raise
            claim_context = renewal.stop()
            try:
                self._effect_crash_injection.raise_if_scheduled(
                    ToolRuntimeEffectCrashCheckpoint.AFTER_BACKEND_BEFORE_EFFECT_COMMIT,
                )
            except SimulatedHostProcessLostError:
                coordinator.on_post_claim_exception(
                    claim_context=claim_context,
                    contract=contract,
                    effect_may_have_started=True,
                )
                raise
            try:
                out = self._validate_output(contract.output_schema, raw_out)
            except Exception:
                coordinator.on_post_claim_exception(
                    claim_context=claim_context,
                    contract=contract,
                    effect_may_have_started=True,
                )
                raise
            result = ToolExecutionResult.ok(out)
            coordinator.after_external_effect(
                claim_context=claim_context,
                contract=contract,
                result=result,
            )
            return result

        raw_out = self._execute_once(
            state,
            agent_id,
            contract,
            request,
            physical_attempt_sequence=physical_attempt_sequence,
            durable_operation_id=operation_id,
        )
        out = self._validate_output(contract.output_schema, raw_out)
        return ToolExecutionResult.ok(out)

    @staticmethod
    def _map_error(contract: ToolContract, exc: Exception) -> RuntimeErrorCode:
        # contract.error_mapping: Mapping[type[Exception], RuntimeErrorCode]
        for exc_type, code in contract.error_mapping.items():
            if isinstance(exc, exc_type):
                return cast(RuntimeErrorCode, code)
        return RuntimeErrorCode.TOOL_ERROR

    @staticmethod
    def _validate_output(schema: type[BaseModel], raw_out: BaseModel) -> BaseModel:
        """
        Strict runtime boundary check.

        Tool handler MUST return exactly the declared output_schema type.
        """
        if not isinstance(raw_out, schema):
            raise TypeError(
                f"Tool returned invalid output type. Expected {schema.__name__}, got {type(raw_out).__name__}."
            )
        return raw_out

    @staticmethod
    def _preview_output(out: BaseModel, *, limit: int = 300) -> str:
        s = out.model_dump_json()
        if len(s) <= limit:
            return s
        return s[:limit] + "…"
