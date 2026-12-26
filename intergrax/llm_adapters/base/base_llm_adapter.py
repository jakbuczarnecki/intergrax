# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import functools
import json
import re
import uuid
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC
from typing import TYPE_CHECKING, Any, TypeVar

import tiktoken

from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.call_config import LLMCallConfig, parse_call_config
from intergrax.llm_adapters._shared.resilience import execute_with_resilience
from intergrax.llm_adapters._shared.retry import (
    call_with_retry,
    extract_retry_after_seconds,
    is_retriable_provider_error,
)
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog, LLMRunStatsReader
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.capabilities import (
    LLMCapabilityMismatchError,
    LLMFeature,
)
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider, llm_provider_slug
from intergrax.llm_adapters.contracts.native_tool_choice import NativeToolChoice
from intergrax.llm_adapters.contracts.provider_error import (
    LLMCallBudgetNotForwardableError,
    LLMProviderError,
    LLMProviderErrorCategory,
    LLMProviderErrorSignal,
    category_from_class_name,
    category_from_status,
    provider_error_class_for,
)
from intergrax.llm_adapters.contracts.stream_event import LLMStreamEvent
from intergrax.llm_adapters.contracts.strict_tool_arguments import CanonicalFunctionToolDefinition
from intergrax.llm_adapters.contracts.structured_result import LLMStructuredResult, TStructured

if TYPE_CHECKING:
    from intergrax.contracts.dependency_concurrency_admission import (
        DependencyConcurrencyAdmissionRequest,
    )
    from intergrax.contracts.external_operation_cancellation import (
        ExternalOperationCancellationPort,
        ExternalOperationStatusPort,
    )
    from intergrax.contracts.external_operation_termination import (
        ExternalOperationCapabilities,
        ExternalOperationTerminationPort,
    )
    from intergrax.contracts.external_operations.attempt import ExternalOperationAttempt
    from intergrax.llm_adapters._shared.provider_stream_transport_registry import (
        ProviderStreamTransportRegistry,
    )
    from intergrax.llm_adapters.base.usage_log import LLMCallStats
    from intergrax.runtime.external_operations.admission.execution_gate import (
        ExternalOperationExecutionGate,
    )
    from intergrax.runtime.external_operations.external_operation_ownership import (
        ProcessLocalExternalOperationOwner,
    )
    from intergrax.runtime.external_operations.external_operation_state_store import (
        ExternalOperationStateStore,
    )
    from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
        DependencyAttemptExecutionBoundary,
    )

T = TypeVar("T")

#: Effective call timeout of the physical attempt that is running (EX-D3-01). Set by ``_execute`` /
#: ``_execute_streaming`` around one attempt and read by provider call sites through
#: ``BaseLLMAdapter._effective_call_timeout_sec``.
_EFFECTIVE_CALL_TIMEOUT_SEC: ContextVar[float | None] = ContextVar(
    "intergrax_llm_effective_call_timeout_sec",
    default=None,
)

#: Top-level packages whose exceptions are provider SDK or transport errors. An exception from one of
#: them that carries no status code and no transient class-name word is typed ``UNKNOWN``; an exception
#: from elsewhere that carries no provider signal (a local error) passes through unchanged.
_PROVIDER_SDK_ROOTS: frozenset[str] = frozenset(
    {
        "aiohttp",
        "anthropic",
        "boto3",
        "botocore",
        "cohere",
        "google",
        "httpcore",
        "httpx",
        "langchain_core",
        "langchain_ollama",
        "mistralai",
        "ollama",
        "openai",
        "requests",
        "urllib3",
    }
)


def _exception_root_package(exc: BaseException) -> str:
    module = type(exc).__module__ or ""
    return module.split(".", 1)[0]


def _provider_status_code(exc: BaseException) -> int | None:
    from intergrax.utils import attribute_access

    status = attribute_access.optional(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    response = attribute_access.optional(exc, "response", None)
    if response is not None and not isinstance(response, Mapping):
        nested = attribute_access.optional(response, "status_code", None)
        if isinstance(nested, int) and not isinstance(nested, bool):
            return nested
    return None


# ============================================================
# Universal interface (ABC)
# ============================================================


_BOUNDED_CALL_METHODS = (
    "generate_messages",
    "stream_messages",
    "generate_with_tools",
    "stream_with_tools",
    "generate_structured",
)


# Wrappers made by ``_with_call_token_bound``: a method already in this set is never wrapped a second time.
_CALL_BOUNDED_METHODS: weakref.WeakSet[Callable[..., Any]] = weakref.WeakSet()


def _is_call_bounded(method: Callable[..., Any]) -> bool:
    try:
        return method in _CALL_BOUNDED_METHODS
    except TypeError:
        # An unhashable callable is never one of our wrappers (they are plain functions): wrap it.
        return False


def _with_call_token_bound(method: Callable[..., Any], *, streaming: bool) -> Callable[..., Any]:
    """Admit the call under an active per-call token bound (AHS-W5-01) or cost limit, before any dispatch.

    Neither active: the call is passed through unchanged. A cost limit without a token bound admits the
    call for its cost only (``admit_cost_only_call``). Bound active: the worst case of the call
    (conservative input estimate plus the output cap) is reserved against the canonical ledger, the
    call is refused when it does not fit or its route is not a declared one, ``max_tokens`` is capped
    to what was reserved, and the reservation is released when the call settles, also on error and
    at the end of a stream. A call that failed, was cut short or reported no usage is charged at its
    reserved worst case. An adapter that only delegates (``igx_delegates_model_calls``) is not admitted;
    its inner adapter is, with its own route. One adapter instance is admitted once.
    """

    @functools.wraps(method)
    def bounded(self: Any, *args: Any, **kwargs: Any) -> Any:
        from intergrax.runtime.execution.budget.call_bound import (
            GuardedStream,
            activate_admission,
            adapter_already_admitted,
            admit_call,
            admit_cost_only_call,
            cost_limit_active,
            deactivate_admission,
            mark_adapter_admitted,
            peek_call_token_bound,
            reset_adapter_admitted,
        )

        token_bounded = peek_call_token_bound() is not None
        if (
            self.igx_delegates_model_calls
            or adapter_already_admitted(id(self))
            or not (token_bounded or cost_limit_active())
        ):
            return method(self, *args, **kwargs)
        route = (llm_provider_slug(self.provider), str(self.model or ""))
        admit = admit_call if token_bounded else admit_cost_only_call
        admission = admit(kwargs.get("max_tokens"), args=args, kwargs=kwargs, route=route)
        if admission is None:
            return method(self, *args, **kwargs)
        if admission.max_tokens is not None:
            kwargs["max_tokens"] = admission.max_tokens
        marker = mark_adapter_admitted(id(self))
        active = activate_admission(admission)
        try:
            result = method(self, *args, **kwargs)
        except BaseException:
            admission.settle(completed=False)
            raise
        finally:
            deactivate_admission(active)
            reset_adapter_admitted(marker)
        if streaming:
            return GuardedStream(result, admission)
        admission.settle(completed=True)
        return result

    _CALL_BOUNDED_METHODS.add(bounded)
    return bounded


class BaseLLMAdapter(ABC):
    """
    Shared framework/runtime base for shipped and internal LLM adapter implementations.

    Platform consumers depend on ``LLMAdapter`` (execution contract) only.
    Providers may subclass this base for retry, resilience, token counting, and
    external-operation lifecycle helpers without making inheritance mandatory.
    """

    provider: LLMProvider | str
    model: str
    usage: LLMRunStatsReader
    # True for an adapter that only forwards to inner adapters (failover, routing, capability wrappers);
    # the inner adapter makes the model call and is the one admitted under a call token bound.
    igx_delegates_model_calls: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in _BOUNDED_CALL_METHODS:
            method = cls.__dict__.get(name)
            if callable(method) and not _is_call_bounded(method):
                type.__setattr__(cls, name, _with_call_token_bound(method, streaming=name.startswith("stream_")))

    # Hint used by the generic token estimator (e.g. OpenAI model name).
    model_name_for_token_estimation: str | None = None

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.usage = LLMAdapterUsageLog()
        self.call_config = LLMCallConfig()
        self._provider_dependency_boundary: DependencyAttemptExecutionBoundary | None = None
        self._external_operation_store: ExternalOperationStateStore | None = None
        self._external_operation_owner: ProcessLocalExternalOperationOwner | None = None
        self._external_operation_cancellation_port: ExternalOperationCancellationPort | None = None
        self._external_operation_status_port: ExternalOperationStatusPort | None = None
        self._external_operation_termination_port: ExternalOperationTerminationPort | None = None
        self._external_operation_stream_registry: ProviderStreamTransportRegistry | None = None
        self._external_operation_capabilities: ExternalOperationCapabilities | None = None
        self._external_operation_execution_gate: ExternalOperationExecutionGate | None = None

    def bind_external_operation_admission_gate(
        self,
        gate: ExternalOperationExecutionGate | None,
    ) -> None:
        """Inject R1 admission gate — when set, provider calls require ALLOW."""
        from intergrax.runtime.external_operations.admission.execution_gate import (
            ExternalOperationExecutionGate as _Gate,
        )

        if gate is not None and not isinstance(gate, _Gate):
            raise TypeError("gate must be ExternalOperationExecutionGate or None")
        self._external_operation_execution_gate = gate

    def bind_external_operation_ports(
        self,
        *,
        store: ExternalOperationStateStore | None,
        owner: ProcessLocalExternalOperationOwner | None = None,
        cancellation_port: ExternalOperationCancellationPort | None = None,
        status_port: ExternalOperationStatusPort | None = None,
        termination_port: ExternalOperationTerminationPort | None = None,
        stream_registry: ProviderStreamTransportRegistry | None = None,
    ) -> None:
        """Inject W4-C durable external operation tracking for provider calls."""
        from intergrax.runtime.external_operations.external_operation_ownership import (
            ProcessLocalExternalOperationOwner,
        )

        self._external_operation_store = store
        if store is not None and owner is None:
            owner = ProcessLocalExternalOperationOwner.mint()
        self._external_operation_owner = owner
        self._external_operation_cancellation_port = cancellation_port
        self._external_operation_status_port = status_port
        self._external_operation_termination_port = termination_port
        self._external_operation_stream_registry = stream_registry
        if store is not None:
            from intergrax.llm_adapters._shared.provider_external_operation_capabilities import (
                external_operation_capabilities_for_provider,
            )

            self._external_operation_capabilities = external_operation_capabilities_for_provider(self._provider_slug())

    def bind_provider_dependency_boundary(
        self,
        boundary: DependencyAttemptExecutionBoundary | None,
    ) -> None:
        """Inject shared process-local provider dependency boundary (W2-B3)."""
        from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
            DependencyAttemptExecutionBoundary,
        )

        if boundary is not None and not isinstance(boundary, DependencyAttemptExecutionBoundary):
            raise TypeError("boundary must be DependencyAttemptExecutionBoundary or None")
        self._provider_dependency_boundary = boundary

    def _apply_defaults_call_config(self, defaults: dict[str, Any]) -> None:
        """Merge ``LLMCallConfig`` fields from adapter constructor kwargs."""
        self.call_config = parse_call_config(defaults)

    def _provider_slug(self) -> str:
        return llm_provider_slug(self.provider)

    def _adapter_identity(self) -> tuple[str, str]:
        return self._provider_slug(), str(self.model or "")

    def _provider_dependency_admission_request(
        self,
    ) -> DependencyConcurrencyAdmissionRequest:
        from intergrax.contracts.dependency_concurrency_admission import (
            DependencyConcurrencyAdmissionRequest,
            DependencyConcurrencyIdentity,
            DependencyConcurrencyKind,
        )
        from intergrax.llm_adapters.tracking.context import get_llm_tenant_id

        return DependencyConcurrencyAdmissionRequest(
            dependency=DependencyConcurrencyIdentity(
                kind=DependencyConcurrencyKind.LLM_PROVIDER,
                value=self._provider_slug(),
            ),
            tenant_id=get_llm_tenant_id(),
        )

    def _admit_llm_provider_intent(self, *, call_scope: str) -> ExternalOperationAttempt | None:
        gate = self._external_operation_execution_gate
        if gate is None:
            return None
        from datetime import datetime

        from intergrax.contracts.execution_identity import mint_task_id
        from intergrax.contracts.external_operations.admission import (
            ExternalOperationAdmissionContext,
        )
        from intergrax.contracts.external_operations.intent import (
            ExternalOperationIntent,
            ExternalOperationType,
            mint_external_operation_intent_id,
        )
        from intergrax.llm_adapters.tracking.context import get_llm_tenant_id

        tenant = (get_llm_tenant_id() or "").strip() or "tenant_platform"
        intent = ExternalOperationIntent(
            intent_id=mint_external_operation_intent_id(),
            tenant_id=tenant,
            task_id=mint_task_id(),
            operation_type=ExternalOperationType.LLM_PROVIDER_CALL,
            target_resource=f"{self._provider_slug()}:{self.model}:{call_scope}",
            requested_by="llm_adapter",
            justification="llm provider inference call",
            created_at=datetime.now(UTC),
        )
        return gate.admit_intent(
            intent,
            context=ExternalOperationAdmissionContext(
                tenant_id=tenant,
                provider_id=self._provider_slug(),
            ),
            provider_id=self._provider_slug(),
        )

    def _run_physical_provider_attempt(self, fn: Callable[[], T]) -> T:
        from intergrax.runtime.external_operations.llm_external_operation_attempt import (
            LlmExternalOperationAttempt,
            llm_external_operation_identity,
        )

        admission_attempt = self._admit_llm_provider_intent(call_scope="sync")
        ext_op = LlmExternalOperationAttempt(
            store=self._external_operation_store,
            owner=self._external_operation_owner,
            identity=(
                llm_external_operation_identity(
                    tenant_id=admission_attempt.intent.tenant_id,
                    provider_slug=self._provider_slug(),
                    model=str(self.model or ""),
                    call_scope="sync",
                )
                if self._external_operation_store is not None
                else None
            ),
            cancellation_port=self._external_operation_cancellation_port,
            status_port=self._external_operation_status_port,
            termination_port=self._external_operation_termination_port,
            capabilities=self._external_operation_capabilities,
            admission_attempt=admission_attempt,
        )
        ext_op.before_physical_call()
        boundary = self._provider_dependency_boundary
        if boundary is None:
            ext_op.mark_running()
            try:
                return fn()
            except BaseException:
                ext_op.mark_failed()
                raise
            else:
                ext_op.mark_succeeded()
        handle = boundary.acquire(self._provider_dependency_admission_request())
        try:
            ext_op.mark_running()
            result = fn()
        except BaseException:
            ext_op.mark_failed()
            boundary.complete_direct(handle)
            raise
        ext_op.mark_succeeded()
        boundary.complete_direct(handle)
        return result

    def _execute(self, fn: Callable[[], T]) -> T:
        """Run a provider SDK call with rate limit, circuit breaker, and optional retry."""
        from intergrax.contracts.execution_deadline.admission import (
            ExecutionProtectedWorkAdmissionResult,
        )
        from intergrax.llm_adapters.governance.quota import check_llm_tenant_quota
        from intergrax.llm_adapters.tracking.context import get_llm_tenant_id
        from intergrax.runtime.execution.deadline_provider_guard import (
            ExecutionProtectedWorkDeniedError,
            assert_protected_provider_call_allowed,
            resolve_active_provider_timeout_seconds,
        )

        assert_protected_provider_call_allowed()
        effective_timeout = resolve_active_provider_timeout_seconds(self.call_config.timeout_sec)
        if effective_timeout is not None and effective_timeout <= 0:
            raise ExecutionProtectedWorkDeniedError(
                ExecutionProtectedWorkAdmissionResult.EXPIRED,
            )
        self._require_call_timeout_forwarding(effective_timeout)
        check_llm_tenant_quota(get_llm_tenant_id())
        effective_config = self.call_config
        if effective_timeout is not None:
            effective_config = replace(self.call_config, timeout_sec=effective_timeout)

        def physical_attempt() -> T:
            token = _EFFECTIVE_CALL_TIMEOUT_SEC.set(effective_timeout)
            try:
                return self._run_physical_provider_attempt(fn)
            finally:
                _EFFECTIVE_CALL_TIMEOUT_SEC.reset(token)

        return self._with_typed_provider_errors(
            lambda: execute_with_resilience(
                physical_attempt,
                provider=self._provider_slug(),
                config=effective_config,
                retry_fn=lambda f: call_with_retry(f, config=effective_config),
                tenant_id=get_llm_tenant_id(),
            ),
            effective_config,
        )

    def _execute_streaming(self, factory: Callable[[], Iterable[T]]) -> Iterable[T]:
        """Acquire permit per creation attempt; hold through stream consumption."""
        from intergrax.contracts.execution_deadline.admission import (
            ExecutionProtectedWorkAdmissionResult,
        )
        from intergrax.llm_adapters._shared.provider_stream_admission import (
            open_primed_stream,
            stream_factory_with_admission,
            stream_with_external_operation_lifecycle,
        )
        from intergrax.llm_adapters.governance.quota import check_llm_tenant_quota
        from intergrax.llm_adapters.tracking.context import get_llm_tenant_id
        from intergrax.runtime.execution.deadline_provider_guard import (
            ExecutionProtectedWorkDeniedError,
            assert_protected_provider_call_allowed,
            resolve_active_provider_timeout_seconds,
        )
        from intergrax.runtime.external_operations.llm_external_operation_attempt import (
            LlmExternalOperationAttempt,
            llm_external_operation_identity,
        )

        assert_protected_provider_call_allowed()
        effective_timeout = resolve_active_provider_timeout_seconds(self.call_config.timeout_sec)
        if effective_timeout is not None and effective_timeout <= 0:
            raise ExecutionProtectedWorkDeniedError(
                ExecutionProtectedWorkAdmissionResult.EXPIRED,
            )
        self._require_call_timeout_forwarding(effective_timeout)
        check_llm_tenant_quota(get_llm_tenant_id())
        effective_config = self.call_config
        if effective_timeout is not None:
            effective_config = replace(self.call_config, timeout_sec=effective_timeout)

        def map_mid_stream_error(exc: Exception) -> BaseException | None:
            return self._typed_provider_error(exc, effective_config)

        def physical_attempt() -> Iterable[T]:
            # EX-L-08: the stream is opened and its first event pulled inside this attempt, so an open
            # error fails the attempt (breaker and retry) instead of surfacing after the loop returned.
            token = _EFFECTIVE_CALL_TIMEOUT_SEC.set(effective_timeout)
            try:
                return open_primed_stream(lifecycle_stream())
            finally:
                _EFFECTIVE_CALL_TIMEOUT_SEC.reset(token)

        def lifecycle_stream() -> Iterable[T]:
            admission_attempt = self._admit_llm_provider_intent(call_scope="stream")
            ext_op = LlmExternalOperationAttempt(
                store=self._external_operation_store,
                owner=self._external_operation_owner,
                identity=(
                    llm_external_operation_identity(
                        tenant_id=admission_attempt.intent.tenant_id,
                        provider_slug=self._provider_slug(),
                        model=str(self.model or ""),
                        call_scope="stream",
                    )
                    if self._external_operation_store is not None
                    else None
                ),
                cancellation_port=self._external_operation_cancellation_port,
                status_port=self._external_operation_status_port,
                termination_port=self._external_operation_termination_port,
                capabilities=self._external_operation_capabilities,
                admission_attempt=admission_attempt,
            )
            ext_op.before_physical_call()
            boundary = self._provider_dependency_boundary
            if boundary is None:
                ext_op.mark_running()
                return stream_with_external_operation_lifecycle(
                    ext_op=ext_op,
                    factory=factory,
                    stream_registry=self._external_operation_stream_registry,
                    map_error=map_mid_stream_error,
                )
            handle = boundary.acquire(self._provider_dependency_admission_request())
            ext_op.mark_running()
            return stream_with_external_operation_lifecycle(
                ext_op=ext_op,
                factory=lambda: stream_factory_with_admission(
                    boundary=boundary,
                    handle=handle,
                    factory=factory,
                ),
                stream_registry=self._external_operation_stream_registry,
                map_error=map_mid_stream_error,
            )

        return self._with_typed_provider_errors(
            lambda: execute_with_resilience(
                physical_attempt,
                provider=self._provider_slug(),
                config=effective_config,
                retry_fn=lambda f: call_with_retry(f, config=effective_config),
                tenant_id=get_llm_tenant_id(),
            ),
            effective_config,
        )

    # ---- Call timeout forwarding (EX-D3-01) ----
    def supports_call_timeout(self) -> bool:
        """Whether the adapter passes ``_effective_call_timeout_sec()`` to its SDK call.

        A subclass that cannot forward the timeout returns ``False``; a call that carries an effective
        timeout (``timeout_sec`` or an active execution deadline) is then refused before the provider is
        touched (fail closed, Operator ruling Q-RUN-02).
        """
        return True

    def _effective_call_timeout_sec(self) -> float | None:
        """Effective timeout of the physical attempt that is running, or ``None`` when no budget is set."""
        return _EFFECTIVE_CALL_TIMEOUT_SEC.get()

    def _call_timeout_kwargs(self, key: str = "timeout", *, milliseconds: bool = False) -> dict[str, Any]:
        """``{key: timeout}`` for the SDK call of this attempt, or ``{}`` when no budget is set."""
        timeout = self._effective_call_timeout_sec()
        if timeout is None:
            return {}
        if milliseconds:
            return {key: float(max(1, round(timeout * 1000.0)))}
        return {key: float(timeout)}

    def _require_call_timeout_forwarding(self, effective_timeout: float | None) -> None:
        if effective_timeout is None or self.supports_call_timeout():
            return
        provider, model = self._adapter_identity()
        raise LLMCallBudgetNotForwardableError(provider=provider, model=model)

    # ---- Typed provider-error contract v1 (EX-D3-03) ----
    def _with_typed_provider_errors(self, dispatch: Callable[[], T], config: LLMCallConfig) -> T:
        """Run ``dispatch`` (the resilience loop) and convert an escaping SDK error to its typed error.

        The conversion happens outside the resilience loop, so the circuit breaker and the retry loop
        keep classifying the SDK exception itself.
        """
        try:
            return dispatch()
        except Exception as exc:
            typed = self._typed_provider_error(exc, config)
            if typed is None:
                raise
            raise typed from exc

    def _classify_provider_error(self, exc: Exception) -> LLMProviderErrorSignal | None:
        """Provider hook: read an SDK error the generic classifier cannot (default: none)."""
        del exc
        return None

    def _typed_provider_error(self, exc: Exception, config: LLMCallConfig) -> LLMProviderError | None:
        """Typed error for ``exc``, or ``None`` when ``exc`` passes through unchanged.

        Pass through: typed errors of this contract, every error defined by the platform itself (the v1
        members by reference), and a local error that carries no provider signal. Classification: the
        provider hook, then the transient words of the SDK class name, then the HTTP status; an SDK or
        transport error without any of them is ``UNKNOWN``.
        """
        if isinstance(exc, LLMProviderError):
            return None
        root = _exception_root_package(exc)
        if root == "intergrax":
            return None
        signal = self._classify_provider_error(exc)
        status = _provider_status_code(exc)
        category: LLMProviderErrorCategory | None = None
        if signal is not None:
            category = signal.category
            if signal.status_code is not None:
                status = signal.status_code
        if category is None:
            category = category_from_class_name(type(exc).__name__)
        if category is None and status is not None:
            category = category_from_status(status)
        if category is None:
            if status is None and root not in _PROVIDER_SDK_ROOTS:
                return None
            category = LLMProviderErrorCategory.UNKNOWN
        provider, model = self._adapter_identity()
        typed = provider_error_class_for(category)(
            provider=provider,
            model=model,
            status_code=status,
            retry_after_seconds=extract_retry_after_seconds(exc),
        )
        typed.retriable = is_retriable_provider_error(typed, config)
        return typed

    # ---- Served-model attribution (PDC-D3-R005) ----
    @staticmethod
    def _with_served_model(response: LLMAdapterResponse, served_model: object) -> LLMAdapterResponse:
        """``response`` with ``served_model`` set when the SDK reported a non-empty model name."""
        if isinstance(served_model, str) and served_model.strip():
            return replace(response, served_model=served_model.strip())
        return response

    @staticmethod
    def _attribute_served_model(call: LLMCallStats, response: LLMAdapterResponse | None) -> None:
        """Record the served model in the call accounting (``call.model``) when the response has one."""
        if response is not None and response.served_model:
            call.model = response.served_model

    def _served_response(
        self,
        call: LLMCallStats,
        response: LLMAdapterResponse,
        served_model: object = None,
    ) -> LLMAdapterResponse:
        """Attach the reported served model (if any) and attribute it to the call accounting."""
        attributed = self._with_served_model(response, served_model)
        self._attribute_served_model(call, attributed)
        return attributed

    @contextmanager
    def _provider_dependency_attempt(self) -> Iterator[None]:
        """Hold one provider permit for a multi-step physical attempt (e.g. context-managed stream)."""
        boundary = self._provider_dependency_boundary
        if boundary is None:
            yield
            return
        handle = boundary.acquire(self._provider_dependency_admission_request())
        try:
            yield
        except BaseException:
            boundary.complete_direct(handle)
            raise
        boundary.complete_direct(handle)

    def validate(self) -> None:
        provider = self.provider
        if isinstance(provider, LLMProvider):
            provider = provider.value
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError(f"{self.__class__.__name__}.provider must be a non-empty string")

    def _capability_mismatch(self, feature: LLMFeature, detail: str) -> LLMCapabilityMismatchError:
        try:
            provider = self._provider_slug()
        except (AttributeError, TypeError, ValueError):
            provider = ""
        try:
            model = str(self.model or "")
        except AttributeError:
            model = ""
        return LLMCapabilityMismatchError(
            feature,
            provider=provider,
            model=model,
            detail=detail,
        )

    def supports_streaming(self) -> bool:
        """Whether stream_messages is implemented for this adapter."""
        return False

    def supports_tool_streaming(self) -> bool:
        """Whether stream_with_tools is implemented (declared, never inferred; ADR-PDC-03)."""
        return False

    def supports_structured_output(self) -> bool:
        """Whether generate_structured is natively supported (not prompt-only)."""
        return False

    def supports_vision(self) -> bool:
        """Whether the adapter can consume image attachments in user messages."""
        return False

    def supports_audio_input(self) -> bool:
        """Whether the adapter can consume audio attachments in user messages."""
        return False

    def supports_audio_output(self) -> bool:
        """Whether the adapter can emit audio responses."""
        return False

    @abstractmethod
    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        raise NotImplementedError

    def stream_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> Iterable[LLMStreamEvent]:
        raise self._capability_mismatch(LLMFeature.STREAMING, "Streaming is not supported by this adapter.")

    # ---- Tools (optional) ----
    def supports_tools(self) -> bool:
        return False

    def supports_strict_tool_argument_conformance(self) -> bool:
        """Whether provider-enforced strict tool argument schemas are supported."""
        return False

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[CanonicalFunctionToolDefinition],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: NativeToolChoice | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        raise self._capability_mismatch(LLMFeature.TOOLS, "Tools are not supported by this adapter.")

    def stream_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[CanonicalFunctionToolDefinition],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: NativeToolChoice | None = None,
        run_id: str | None = None,
    ) -> Iterable[LLMStreamEvent]:
        raise self._capability_mismatch(LLMFeature.TOOL_STREAMING, "Tools streaming is not supported by this adapter.")

    # ---- Structured output (optional) ----
    def generate_structured(
        self,
        messages: Sequence[ChatMessage],
        output_model: type[TStructured],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMStructuredResult[TStructured]:
        raise self._capability_mismatch(
            LLMFeature.STRUCTURED_OUTPUT, "Structured output is not supported by this adapter."
        )

    # ---- Token counting (base impl; moved from the removed LLMAdapter) ----
    def count_messages_tokens(self, messages: Sequence[ChatMessage]) -> int:
        return self.estimate_tokens_for_messages(
            messages,
            model_hint=self.model_name_for_token_estimation,
        )

    @property
    @abstractmethod
    def context_window_tokens(self) -> int:
        raise NotImplementedError

    def _strip_code_fences(self, text: str) -> str:
        """
        Remove wrappers like ```json ... ``` or ``` ... ``` if present.
        Useful when the model wraps a JSON object in Markdown fences.
        """
        if not text:
            return text
        fence_re = r"^\s*```(?:json|JSON)?\s*(.*?)\s*```\s*$"
        m = re.match(fence_re, text, flags=re.DOTALL)
        return m.group(1) if m else text

    def _extract_json_object(self, text: str) -> str:
        """
        Extract the first balanced top-level {...} JSON object.

        Uses brace depth (not rfind), so concatenated objects like ``{...}{...}``
        do not produce invalid slices that trigger JSON "Extra data" errors.
        """
        if not text:
            return ""
        text = self._strip_code_fences(text).strip()
        start = text.find("{")
        if start == -1:
            return ""
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        return ""

    def _model_json_schema(self, model_cls: type) -> dict[str, Any]:
        """
        Return JSON Schema for the model class (Pydantic v2/v1).
        If unavailable, return a minimal object schema.
        """
        # pydantic v2
        if hasattr(model_cls, "model_json_schema"):
            try:
                return model_cls.model_json_schema()  # type: ignore[attr-defined]
            except Exception:
                pass

        # pydantic v1
        if hasattr(model_cls, "schema"):
            try:
                return model_cls.schema()  # type: ignore[attr-defined]
            except Exception:
                pass

        # fallback
        return {"type": "object"}

    def _validate_with_model(self, model_cls: type, json_str: str):
        """
        Validate and create a model instance from JSON string.

        Supports:
        - Pydantic v2 (model_validate_json/model_validate)
        - Pydantic v1 (parse_raw/parse_obj)
        - Plain dataclasses/classes via **data
        """
        if not json_str or not json_str.strip():
            raise ValueError("Empty JSON content for structured output.")

        data = json.loads(json_str)

        # pydantic v2
        if hasattr(model_cls, "model_validate_json"):
            try:
                return model_cls.model_validate_json(json_str)  # type: ignore[attr-defined]
            except Exception:
                pass

        if hasattr(model_cls, "model_validate"):
            try:
                return model_cls.model_validate(data)  # type: ignore[attr-defined]
            except Exception:
                pass

        # pydantic v1
        if hasattr(model_cls, "parse_raw"):
            try:
                return model_cls.parse_raw(json_str)  # type: ignore[attr-defined]
            except Exception:
                pass

        if hasattr(model_cls, "parse_obj"):
            try:
                return model_cls.parse_obj(data)  # type: ignore[attr-defined]
            except Exception:
                pass

        # fallback (plain class/dataclass with compatible __init__)
        try:
            return model_cls(**data)
        except Exception as e:
            raise ValueError(f"Cannot validate structured output with {model_cls}: {e}")

    def estimate_tokens_for_messages(
        self,
        messages: Sequence[ChatMessage],
        model_hint: str | None = None,
    ) -> int:
        """
        Estimate token count for a list of ChatMessage objects.

        Strategy:
        - If tiktoken is available:
            * use encoding_for_model(model_hint) when model_hint is provided,
            * otherwise fall back to a generic encoding (e.g. cl100k_base).
        - If tiktoken is not available:
            * use a simple character-based heuristic (approx. 4 chars/token).

        This is a generic, model-agnostic estimator designed to be "good enough"
        for budgeting and trimming, not for billing accuracy.
        """
        # Aggregate all message contents into a single string. Assistant ``tool_calls`` (id, function
        # name, arguments), ``name`` and ``tool_call_id`` occupy the context window too and are counted;
        # a message without them contributes exactly its content, as before.
        parts: list[str] = []
        for m in messages:
            content = m.content
            if not isinstance(content, str):
                content = str(content)
            parts.append(content)
            if m.tool_calls:
                try:
                    parts.append(json.dumps(m.tool_calls, sort_keys=True, default=str))
                except (TypeError, ValueError):
                    parts.append(str(m.tool_calls))
            if m.name:
                parts.append(m.name)
            if m.tool_call_id:
                parts.append(m.tool_call_id)
        joined = "\n".join(parts)
        if not joined:
            return 0

        try:
            if model_hint:
                enc = tiktoken.encoding_for_model(model_hint)
            else:
                enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(joined))
        except Exception:
            return max(1, len(joined) // 4)

    def estimate_tokens_for_text(
        self,
        text: str,
        model_hint: str | None = None,
    ) -> int:
        """
        Estimate token count for a plain text string.

        Uses the same strategy as estimate_tokens_for_messages:
        - tiktoken encoding_for_model(model_hint) if available
        - else cl100k_base
        - fallback heuristic if needed
        """
        if not text:
            return 0

        mh = model_hint or self.model_name_for_token_estimation
        try:
            if mh:
                enc = tiktoken.encoding_for_model(mh)
            else:
                enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            return max(1, len(text) // 4)
