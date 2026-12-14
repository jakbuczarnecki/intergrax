# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P23 - autonomy ASK enters the canonical MSE HITL gate as an additional condition.

Execution needs fresh policy ALLOW and a RESUMED continuation whose single-use grant matches the
full correlation including the argument digest. A grant never turns a policy outcome into ALLOW.
"""

from __future__ import annotations

import json
import threading

import pytest
from intergrax.contracts.autonomy_human_requirement import AutonomyHumanRequirement
from intergrax.contracts.autonomy_level import AutonomyLevel
from intergrax.contracts.collaborative_work import (
    CollaborativeWorkEnforcementRequest,
    CollaborativeWorkEnforcementResult,
    PolicyCompositionResult,
)
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationIdentity,
    ExecutionContinuationLifecycleState,
    PendingExecutionContinuation,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    reset_active_execution_identity,
    validate_run_id,
)
from intergrax.contracts.governed_continuation_correlation import (
    ContinuationReason,
    GovernedContinuationCorrelation,
)
from intergrax.contracts.governed_continuation_grant import GovernedContinuationApprovalGrant
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationResult,
)
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.validation import compute_sha256_content_digest
from intergrax.runtime.agent_governance.errors import (
    ToolGovernanceApprovalRequiredError,
    ToolGovernanceDeniedError,
)
from intergrax.runtime.execution.active_execution_continuation_store import (
    bind_active_execution_continuation_state_store,
    reset_active_execution_continuation_state_store,
)
from intergrax.runtime.execution.continuation.persistence import (
    InMemoryExecutionContinuationStateStore,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.governance.active_governed_execution_task import (
    ActiveGovernedExecutionTask,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.tool_invocation_meaningful_side_effect import (
    ORCHESTRATION_TOOL_MSE_OPERATION_ID,
)
from intergrax.runtime.task.task import Task
from intergrax.tools.core.contracts import ToolContract, ToolRiskLevel
from intergrax.tools.execution_models import ToolExecutionRequest
from pydantic import BaseModel
from testing_support.builder import (
    build_runtime_state_for_tests,
    canonical_run_id_for_tests,
    canonical_task_id_for_tests,
)
from tests.unit.runtime.nexus.tools.conftest import FakeRegistry
from tests.unit.runtime.nexus.tools.test_gr10_r8_orchestration_inner_guard import (
    _RecordingGuard,
)
from tests.unit.runtime.nexus.tools.test_gr10_r11_r2_runtime_tool_invoker_post_hitl import (
    _allow_all_governance,
    _CountingExecutor,
    _enforce_allow_policy_bundle,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TOOL = "probe.side_effect"
_OPERATION = f"{ORCHESTRATION_TOOL_MSE_OPERATION_ID}:{_TOOL}"
_SCOPE_ID = f"{_TOOL}:s1"
_BUNDLE = ("bundle-p23", "1.0.0", "sha256:" + ("77" * 32))
_NO_BUNDLE = ("", "", "")


class _In(BaseModel):
    value: int


def _digest(value: int) -> str:
    payload = json.dumps({"value": value}, sort_keys=True, separators=(",", ":"))
    return compute_sha256_content_digest(payload.encode("utf-8"))


class _Boundary:
    """Fresh policy outcome under test; the grant never influences it."""

    def __init__(self, action: PolicyAction = PolicyAction.ALLOW, bundle=_BUNDLE) -> None:
        self.action = action
        self.bundle = bundle
        self.calls = 0

    def authorize(
        self,
        request: CollaborativeWorkEnforcementRequest,
        *,
        source_agent_id: str = "platform.orchestration.tool_invocation",
        source_step_id: str | None = None,
    ) -> MeaningfulSideEffectAuthorizationResult:
        self.calls += 1
        decision = PolicyDecision(
            action=self.action,
            reason="p23-fresh-policy",
            policy_rule_id="test.mse.p23",
            policy_bundle_id=self.bundle[0],
            policy_bundle_version=self.bundle[1],
            policy_bundle_digest=self.bundle[2],
        )
        result = CollaborativeWorkEnforcementResult(
            operation_id=request.operation_id,
            authority_scope=request.resource_scope,
            composition=PolicyCompositionResult(decision=decision, collaborative_authority=decision),
        )
        return MeaningfulSideEffectAuthorizationResult(
            permitted=self.action is PolicyAction.ALLOW,
            decision=decision,
            enforcement_result=result,
            requires_governed_continuation=False,
        )


def _contract(side_effects: bool = True) -> ToolContract:
    return ToolContract(
        tool_id=_TOOL,
        name="probe",
        description="probe",
        input_schema=_In,
        output_schema=_In,
        side_effects=side_effects,
        error_mapping={},
        risk_level=ToolRiskLevel.MEDIUM,
    )


def _requirement() -> AutonomyHumanRequirement:
    return AutonomyHumanRequirement(
        tool_id=_TOOL,
        effective_autonomy=AutonomyLevel.ASK,
        reason="ask_requires_human_approval",
    )


class _Case:
    def __init__(
        self,
        *,
        boundary: _Boundary | None = None,
        side_effects: bool = True,
        seed: str = "p23",
    ) -> None:
        self.executor = _CountingExecutor()
        self.boundary = boundary or _Boundary()
        self.invoker = RuntimeToolInvoker(
            registry=FakeRegistry(_contract(side_effects)),
            executor=self.executor,
            agent_runtime_governance=_allow_all_governance(),
            inner_execution_guard=_RecordingGuard(allow=True),
            meaningful_side_effect_authorization=self.boundary,
        )
        self.seed = seed
        self.run_id = validate_run_id(canonical_run_id_for_tests(seed))
        self.task_id = str(canonical_task_id_for_tests(seed))
        self.attempt_id = mint_attempt_id()
        self.execution_id = mint_execution_id()
        self.store = InMemoryExecutionContinuationStateStore()
        self.task = Task(tenant_id="test-tenant", user_id="u1", message="x", task_id=self.task_id)

    def add_continuation(
        self,
        *,
        state: ExecutionContinuationLifecycleState,
        digest: str | None,
        continuation_id: str = "gcr_p23",
        bundle=_BUNDLE,
    ) -> None:
        identity = ExecutionContinuationIdentity(
            task_id=self.task_id,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            execution_id=self.execution_id,
        )
        correlation = GovernedContinuationCorrelation(
            continuation_request_id=continuation_id,
            reason=ContinuationReason.COMPLIANCE,
            task_id=self.task_id,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            execution_id=self.execution_id,
            side_effect_scope_id=_SCOPE_ID,
            side_effect_scope_digest=digest,
            operation_id=_OPERATION,
            resource_scope=_TOOL,
            policy_bundle_id=bundle[0],
            policy_bundle_version=bundle[1],
            policy_bundle_digest=bundle[2],
        )
        self.store.insert_if_absent(
            PendingExecutionContinuation(
                continuation_id=continuation_id,
                identity=identity,
                lifecycle_state=state,
                revision=3,
                reason=ContinuationReason.COMPLIANCE,
                governed_correlation=correlation,
                pause_id="pause-p23",
                human_request_id="hr-p23",
                requested_at="2026-12-14T00:00:00+00:00",
            )
        )

    def add_grant(
        self,
        *,
        digest: str | None,
        continuation_id: str = "gcr_p23",
        task_id: str | None = None,
        bundle=_BUNDLE,
    ) -> None:
        self.task.runtime.governance.governed_continuation_grant = GovernedContinuationApprovalGrant.model_validate(
            {
                "grant_id": "gcg_p23",
                "continuation_request_id": continuation_id,
                "side_effect_scope_id": _SCOPE_ID,
                "side_effect_scope_digest": digest,
                "task_id": task_id or self.task_id,
                "run_id": self.run_id,
                "attempt_id": self.attempt_id,
                "execution_id": self.execution_id,
                "operation_id": _OPERATION,
                "resource_scope": _TOOL,
                "policy_rule_id": "test.mse.p23",
                "policy_bundle_id": bundle[0],
                "policy_bundle_version": bundle[1],
                "policy_bundle_digest": bundle[2],
                "pause_id": "pause-p23",
                "human_request_id": "hr-p23",
                "approved_at": "2026-12-14T00:00:00+00:00",
            }
        )

    def invoke(
        self,
        *,
        value: int = 1,
        requirement: AutonomyHumanRequirement | None = None,
        with_store: bool = True,
        with_task: bool = True,
    ) -> None:
        state = build_runtime_state_for_tests(run_id=self.seed)
        state.context.config.production_mode = True
        state.context.config.policy_bundle = _enforce_allow_policy_bundle()
        request = ToolExecutionRequest(
            run_id=self.run_id,
            tool_id=_TOOL,
            step_id="s1",
            input=_In(value=value),
            autonomy_human_required=requirement,
        )
        identity_token = bind_active_execution_identity(
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            execution_id=self.execution_id,
        )
        gov_token = bind_active_execution_governance_identity(
            ActiveExecutionGovernanceIdentity(
                tenant_id="test-tenant",
                workspace_id="test-workspace",
                principal_id="principal-A",
            ),
        )
        cont_token = bind_active_execution_continuation_state_store(self.store) if with_store else None
        governed = ActiveGovernedExecutionTask()
        task_token = governed.bind(self.task) if with_task else None
        try:
            self.invoker.invoke(state=state, agent_id="agent-1", request=request)
        finally:
            if task_token is not None:
                governed.reset(task_token)
            if cont_token is not None:
                reset_active_execution_continuation_state_store(cont_token)
            reset_active_execution_governance_identity(gov_token)
            reset_active_execution_identity(identity_token)


_RESUMED = ExecutionContinuationLifecycleState.RESUMED


def test_requirement_contract_accepts_only_ask() -> None:
    for level in (AutonomyLevel.MANUAL, AutonomyLevel.AUTONOMOUS):
        with pytest.raises(ValueError):
            AutonomyHumanRequirement(tool_id=_TOOL, effective_autonomy=level, reason="r")


def test_ask_fresh_allow_pauses_with_argument_digest_and_never_executes() -> None:
    case = _Case()
    with pytest.raises(ToolGovernanceApprovalRequiredError) as caught:
        case.invoke(requirement=_requirement())
    request = caught.value.governed_continuation_request
    assert request is not None
    assert request.side_effect_scope_digest == _digest(1)
    assert request.operation_id == _OPERATION
    assert case.executor.calls == 0


def test_no_requirement_keeps_ordinary_allow() -> None:
    case = _Case()
    case.invoke(requirement=None)
    assert case.executor.calls == 1


def test_resumed_with_matching_grant_runs_exactly_once_and_grant_is_single_use() -> None:
    case = _Case()
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(1))
    case.invoke(requirement=_requirement())
    assert case.executor.calls == 1
    assert case.task.runtime.governance.governed_continuation_grant is None
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 1


def test_resumed_with_matching_grant_and_absent_bundle_refs_runs_once() -> None:
    case = _Case(boundary=_Boundary(bundle=_NO_BUNDLE))
    case.add_continuation(state=_RESUMED, digest=_digest(1), bundle=_NO_BUNDLE)
    case.add_grant(digest=_digest(1), bundle=_NO_BUNDLE)
    case.invoke(requirement=_requirement())
    assert case.executor.calls == 1


def test_changed_arguments_after_approval_never_run() -> None:
    case = _Case()
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(1))
    with pytest.raises((ToolGovernanceApprovalRequiredError, ToolGovernanceDeniedError)):
        case.invoke(value=2, requirement=_requirement())
    assert case.executor.calls == 0


def test_grant_for_other_digest_never_runs() -> None:
    case = _Case()
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(2))
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


def test_resumed_without_grant_never_runs() -> None:
    case = _Case()
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


def test_grant_of_another_task_never_runs() -> None:
    case = _Case()
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(1), task_id=str(canonical_task_id_for_tests("p23-other")))
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


@pytest.mark.parametrize("field", ["run_id", "attempt_id", "execution_id"])
def test_grant_for_another_run_attempt_or_execution_never_runs(field: str) -> None:
    case = _Case()
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(1))
    grant = case.task.runtime.governance.governed_continuation_grant
    other = {
        "run_id": validate_run_id(canonical_run_id_for_tests("p23-other-run")),
        "attempt_id": mint_attempt_id(),
        "execution_id": mint_execution_id(),
    }[field]
    case.task.runtime.governance.governed_continuation_grant = grant.model_copy(update={field: other})
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


@pytest.mark.parametrize(
    "state",
    [
        ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN,
        ExecutionContinuationLifecycleState.RESUME_AUTHORIZED,
        ExecutionContinuationLifecycleState.REJECTED,
        ExecutionContinuationLifecycleState.ESCALATED,
        ExecutionContinuationLifecycleState.CANCELLED,
    ],
)
def test_not_resumed_continuation_never_runs(state: ExecutionContinuationLifecycleState) -> None:
    case = _Case()
    case.add_continuation(state=state, digest=_digest(1))
    case.add_grant(digest=_digest(1))
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (PolicyAction.DENY, ToolGovernanceDeniedError),
        (PolicyAction.MODIFY, ToolGovernanceDeniedError),
        (PolicyAction.REQUIRE_HUMAN, ToolGovernanceApprovalRequiredError),
        (PolicyAction.ESCALATE, ToolGovernanceApprovalRequiredError),
    ],
)
def test_fresh_non_allow_policy_after_approval_never_runs(action: PolicyAction, expected: type[Exception]) -> None:
    case = _Case(boundary=_Boundary(action=action))
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(1))
    with pytest.raises(expected):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


def test_no_continuation_port_keeps_refusal() -> None:
    case = _Case()
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement(), with_store=False)
    assert case.executor.calls == 0


def test_no_governed_task_keeps_refusal() -> None:
    case = _Case()
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement(), with_task=False)
    assert case.executor.calls == 0


def test_tool_without_side_effects_keeps_refusal_for_a_requirement() -> None:
    case = _Case(side_effects=False)
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


def test_invoker_without_boundary_keeps_refusal() -> None:
    case = _Case()
    case.invoker = RuntimeToolInvoker(
        registry=FakeRegistry(_contract()),
        executor=case.executor,
        agent_runtime_governance=_allow_all_governance(),
        inner_execution_guard=_RecordingGuard(allow=True),
    )
    with pytest.raises(ToolGovernanceDeniedError):
        case.invoke(requirement=_requirement())
    assert case.executor.calls == 0


def test_invoker_capability_needs_boundary_side_effects_port_and_task() -> None:
    case = _Case()
    assert case.invoker.can_honor_autonomy_human_required(tool_id="unknown.tool") is False
    # Capability is false without an active port/task (no pause could be composed).
    assert case.invoker.can_honor_autonomy_human_required(tool_id=_TOOL) is False


class _BlockingExecutor:
    """Counts calls; the first call parks inside the tool until released."""

    def __init__(self) -> None:
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()

    def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
        with self._lock:
            self.calls += 1
        self.entered.set()
        assert self.release.wait(timeout=20)
        return _In(value=request.input.value)


def _run_in_thread(case: _Case, errors: list[BaseException], **kwargs) -> threading.Thread:
    def target() -> None:
        try:
            case.invoke(requirement=_requirement(), **kwargs)
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    thread = threading.Thread(target=target)
    thread.start()
    return thread


def test_two_concurrent_identical_invocations_with_one_grant_call_the_executor_once() -> None:
    case = _Case()
    executor = _BlockingExecutor()
    case.invoker._executor = executor
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(1))
    errors_a: list[BaseException] = []
    errors_b: list[BaseException] = []
    first = _run_in_thread(case, errors_a)
    assert executor.entered.wait(timeout=20)
    # The first call holds its receipt inside the tool; an identical concurrent call must not reuse it.
    second = _run_in_thread(case, errors_b)
    second.join(timeout=20)
    executor.release.set()
    first.join(timeout=20)
    assert errors_a == []
    assert len(errors_b) == 1 and isinstance(errors_b[0], ToolGovernanceDeniedError)
    assert executor.calls == 1


def test_a_parallel_unrelated_invocation_does_not_drop_the_receipt() -> None:
    case = _Case()
    case.add_continuation(state=_RESUMED, digest=_digest(1))
    case.add_grant(digest=_digest(1))
    park = threading.Event()
    resume = threading.Event()
    invoker = case.invoker
    original = invoker._execute_once
    first_thread: list[threading.Thread] = []

    def second_check_after_the_other_call(state, agent_id, contract, request, **kwargs):  # type: ignore[no-untyped-def]
        if threading.current_thread() is first_thread[0]:
            park.set()
            assert resume.wait(timeout=20)
            # The physical-attempt check of the first call: its receipt must still be there, so the
            # already consumed single-use grant is not asked for again.
            invoker._require_canonical_meaningful_side_effect_authorization(
                state=state, agent_id=agent_id, contract=contract, request=request
            )
        return original(state, agent_id, contract, request, **kwargs)

    invoker._execute_once = second_check_after_the_other_call  # type: ignore[method-assign]
    errors: list[BaseException] = []

    def first_call() -> None:
        try:
            case.invoke(requirement=_requirement())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=first_call)
    first_thread.append(thread)
    thread.start()
    assert park.wait(timeout=20)
    # Same run, step and tool (the old prefix-keyed cleanup matched it), another task and digest.
    other = _Case(seed="p23")
    other.invoker = invoker
    other.add_continuation(state=_RESUMED, digest=_digest(5))
    other.add_grant(digest=_digest(5))
    with pytest.raises((ToolGovernanceApprovalRequiredError, ToolGovernanceDeniedError)):
        other.invoke(value=7, requirement=_requirement())
    resume.set()
    thread.join(timeout=20)
    assert errors == []
    assert case.executor.calls == 1
