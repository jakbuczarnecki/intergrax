# © Artur Czarnecki. All rights reserved.

"""IIS-W8-07: one neutral consumer contract for the six reference workload families.

The adopters are test-side stand-ins for product consumers: each owns its criteria and oracle.
They run the real host path (``NexusLoop``); only the agent's model port is the echo adapter.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.applications._shared import goal_consumer_adapter
from intergrax.applications._shared.application_decision_composition import GoalCriterionVerificationRecipe
from intergrax.applications._shared.goal_consumer_adapter import GoalConsumer, GoalConsumerAdapter
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts import goal_consumption
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_record import CandidateDecision, candidate_decision_ref
from intergrax.contracts.decision_verification import (
    VerificationFindingCode,
    VerificationRequirementCode,
    VerificationStageKind,
    VerificationStageOutcome,
    VerificationStageRecord,
    verification_challenge,
    verification_finding,
    verification_stage_record,
)
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
)
from intergrax.contracts.goal_consumption import (
    GoalConsumptionRequest,
    GoalConsumptionStatus,
    GoalSubmissionRefusalReason,
    GoalSubmissionRefusedError,
    goal_consumption_request_from_wire,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit]

_TENANT = "tenant-consumer"
_STAGE = VerificationStageKind("deterministic.domain_oracle")


@dataclass(frozen=True)
class _Adopter:
    family: str
    message: str
    requires_human: bool

    @property
    def criterion_id(self) -> GoalCriterionId:
        return GoalCriterionId(f"{self.family}-answered")

    @property
    def verification_ref(self) -> str:
        return f"check:{self.family}"


_ADOPTERS = (
    _Adopter("REF-II-01", "review change 17", True),
    _Adopter("REF-II-02", "compare two sources", False),
    _Adopter("REF-II-03", "summarize the quarter", False),
    _Adopter("REF-II-04", "resume the failed step", False),
    _Adopter("REF-II-05", "merge two reviews", False),
    _Adopter("REF-II-06", "continue the long goal", False),
)


@dataclass(frozen=True)
class _Oracle:
    expected: str

    @property
    def kind(self) -> VerificationStageKind:
        return _STAGE

    @property
    def execution_class(self) -> VerificationStageExecutionClass:
        return VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate: CandidateDecision[AgentExecutionResult]) -> VerificationStageRecord:
        passed = self.expected in candidate.artifact.content.summary
        proposal_ref = candidate_decision_ref(candidate)
        challenge = (
            None
            if passed
            else verification_challenge(
                proposal_ref=proposal_ref,
                stage=_STAGE,
                requirement_code=VerificationRequirementCode("consumer.expected_answer"),
                finding=verification_finding(
                    code=VerificationFindingCode("consumer.answer_mismatch"),
                    message="the answer lacks the expected text",
                ),
            )
        )
        return verification_stage_record(
            proposal_ref=proposal_ref,
            stage=_STAGE,
            outcome=VerificationStageOutcome.PASSED if passed else VerificationStageOutcome.CHALLENGED,
            challenge=challenge,
        )


@dataclass
class _Goals:
    goal: AcceptedGoal

    def load_current_accepted_goal(self, *, tenant_id: str, goal_id: AcceptedGoalId) -> AcceptedGoal | None:
        if tenant_id != self.goal.tenant_id or goal_id != self.goal.goal_id:
            return None
        return self.goal


def _goal(adopter: _Adopter) -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=_TENANT,
        revision=1,
        parent=None,
        objective=adopter.message,
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=adopter.criterion_id,
                statement=f"{adopter.family}: the request is answered",
                mandatory=True,
                verification_stage_kind=_STAGE,
                verification_ref=adopter.verification_ref,
                evidence_expectation="answer text",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 12, 26, tzinfo=UTC),
    )


def _request(adopter: _Adopter, goal: AcceptedGoal) -> GoalConsumptionRequest:
    return GoalConsumptionRequest(
        goal=goal,
        message=adopter.message,
        user_id="user-1",
        workspace_id="ws-1",
        human_submission_ref="submission:1" if adopter.requires_human else None,
    )


def _actor(kind: ActorKind = ActorKind.USER, *, tenant_id: str = _TENANT) -> ActorIdentity:
    return ActorIdentity(kind=kind, actor_id="user-1", tenant_id=tenant_id)


def _host(tmp_path: Path, adopter: _Adopter, goal: AcceptedGoal, *, expected: str) -> HarnessHostRuntime:
    manifest = ApplicationManifest.lab(
        app_id="goal_consumer_test",
        name="Goal Consumer Test",
        route_prefix="/v1/goal_consumer_test",
        env_prefix="GOAL_CONSUMER_TEST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    recipe = GoalCriterionVerificationRecipe(
        verification_ref=adopter.verification_ref,
        contract=EchoAgent().get_contract(),
        deterministic_stages=(VerificationStageRegistration(kind=_STAGE, stage=_Oracle(expected), required=True),),
    )
    return build_harness_host_runtime(
        manifest,
        ApplicationEnvironmentProfile.lab_defaults(profile_id="goal_consumer_test.lab"),
        tenant_id=_TENANT,
        use_in_memory_trace=True,
        checkpoints_db_path=tmp_path / "checkpoints.db",
        accepted_goal_source=_Goals(goal),
        goal_criterion_recipes=(recipe,),
    )


class _UnreachableExecution:
    async def execute(self, task):
        raise AssertionError("a refused submission must not run")


def _boundary(*, requires_human: bool = True) -> GoalConsumerAdapter:
    return GoalConsumerAdapter(
        consumer=GoalConsumer("reference", requires_human_submission=requires_human),
        execution=_UnreachableExecution(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("adopter", _ADOPTERS, ids=lambda item: item.family)
async def test_each_family_reaches_its_own_verified_criterion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adopter: _Adopter,
) -> None:
    applied: list[NexusLoop] = []
    real = NexusLoop.apply_goal_runtime

    def spy(loop: NexusLoop, **kwargs) -> None:
        applied.append(loop)
        real(loop, **kwargs)

    monkeypatch.setattr(NexusLoop, "apply_goal_runtime", spy)
    goal = _goal(adopter)
    runtime = _host(tmp_path, adopter, goal, expected=adopter.message)
    try:
        adapter = GoalConsumerAdapter(
            consumer=GoalConsumer(adopter.family, requires_human_submission=adopter.requires_human),
            execution=runtime.execution,
        )
        result = await adapter.submit_payload(_request(adopter, goal).to_wire(), actor=_actor())
    finally:
        runtime.close()

    assert applied
    assert result.status is GoalConsumptionStatus.VERIFIED
    assert result.goal_ref == goal.revision_ref
    assert result.verified_criteria == (adopter.criterion_id,)
    assert result.plan_id


@pytest.mark.asyncio
async def test_a_failed_consumer_oracle_is_read_as_incomplete(tmp_path: Path) -> None:
    adopter = _ADOPTERS[1]
    goal = _goal(adopter)
    runtime = _host(tmp_path, adopter, goal, expected="something the agent never says")
    try:
        adapter = GoalConsumerAdapter(GoalConsumer(adopter.family, False), runtime.execution)
        result = await adapter.submit(_request(adopter, goal), actor=_actor(ActorKind.SERVICE))
    finally:
        runtime.close()

    assert result.status is not GoalConsumptionStatus.VERIFIED
    assert result.unmet_criteria == (adopter.criterion_id,)


@pytest.mark.asyncio
async def test_previous_revision_payload_replays_on_the_host_path(tmp_path: Path) -> None:
    adopter = _ADOPTERS[1]
    goal = _goal(adopter)
    wire = _request(adopter, goal).to_wire()
    previous = {name: wire[name] for name in ("goal", "message", "user_id", "workspace_id")}
    runtime = _host(tmp_path, adopter, goal, expected=adopter.message)
    try:
        adapter = GoalConsumerAdapter(GoalConsumer(adopter.family, False), runtime.execution)
        result = await adapter.submit_payload(previous, actor=_actor())
    finally:
        runtime.close()

    assert result.status is GoalConsumptionStatus.VERIFIED


@pytest.mark.parametrize("requires_human", [True, False])
def test_previous_revision_payload_still_decodes(requires_human: bool) -> None:
    adopter = replace(_ADOPTERS[1], requires_human=requires_human)
    request = _request(adopter, _goal(adopter))
    wire = request.to_wire()
    previous = {name: wire[name] for name in ("goal", "message", "user_id", "workspace_id")}

    decoded = goal_consumption_request_from_wire(previous)

    assert decoded.goal_ref == request.goal_ref
    assert decoded.human_submission_ref is None


@pytest.mark.asyncio
async def test_previous_revision_cannot_bypass_human_submission() -> None:
    adopter = _ADOPTERS[0]
    wire = _request(adopter, _goal(adopter)).to_wire()
    previous = {name: wire[name] for name in ("goal", "message", "user_id", "workspace_id")}

    with pytest.raises(GoalSubmissionRefusedError) as refused:
        await _boundary().submit_payload(previous, actor=_actor())

    assert refused.value.reason is GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"contract_revision": 3}, GoalSubmissionRefusalReason.UNKNOWN_CONTRACT_REVISION),
        ({"contract_revision": 1}, GoalSubmissionRefusalReason.UNKNOWN_CONTRACT_REVISION),
        ({"contract_revision": "2"}, GoalSubmissionRefusalReason.UNKNOWN_CONTRACT_REVISION),
        ({"priority": "high"}, GoalSubmissionRefusalReason.INCOMPATIBLE_PAYLOAD),
        ({"message": 7}, GoalSubmissionRefusalReason.INCOMPATIBLE_PAYLOAD),
    ],
)
def test_unknown_or_incompatible_payload_is_refused(
    change: dict[str, object],
    reason: GoalSubmissionRefusalReason,
) -> None:
    adopter = _ADOPTERS[0]
    payload = {**_request(adopter, _goal(adopter)).to_wire(), **change}

    with pytest.raises(GoalSubmissionRefusedError) as refused:
        goal_consumption_request_from_wire(payload)

    assert refused.value.reason is reason


def test_silently_changed_criterion_is_refused() -> None:
    adopter = _ADOPTERS[0]
    payload = _request(adopter, _goal(adopter)).to_wire()
    payload["goal"]["success_criteria"][0]["statement"] = "anything is accepted"

    with pytest.raises(GoalSubmissionRefusedError) as refused:
        goal_consumption_request_from_wire(payload)

    assert refused.value.reason is GoalSubmissionRefusalReason.INCOMPATIBLE_PAYLOAD


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("actor", "change", "reason"),
    [
        (_actor(ActorKind.SERVICE), {}, GoalSubmissionRefusalReason.AUTOMATED_SUBMISSION),
        (_actor(ActorKind.AGENT), {}, GoalSubmissionRefusalReason.AUTOMATED_SUBMISSION),
        (_actor(), {"human_submission_ref": None}, GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED),
        (_actor(), {"user_id": "user-2"}, GoalSubmissionRefusalReason.ACTOR_MISMATCH),
        (_actor(tenant_id="tenant-other"), {}, GoalSubmissionRefusalReason.TENANT_MISMATCH),
    ],
)
async def test_human_only_submission_cannot_be_bypassed(
    actor: ActorIdentity,
    change: dict[str, object],
    reason: GoalSubmissionRefusalReason,
) -> None:
    adopter = _ADOPTERS[0]
    request = replace(_request(adopter, _goal(adopter)), **change)

    with pytest.raises(GoalSubmissionRefusedError) as refused:
        await _boundary().submit(request, actor=actor)

    assert refused.value.reason is reason


def test_a_consumer_is_human_only_unless_the_host_says_otherwise() -> None:
    assert GoalConsumer("reference").requires_human_submission is True


@pytest.mark.parametrize("module", [goal_consumption, goal_consumer_adapter], ids=lambda item: item.__name__)
def test_the_boundary_imports_no_product_or_domain(module) -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    allowed = (
        "__future__",
        "collections.abc",
        "dataclasses",
        "enum",
        "intergrax.contracts.",
        "intergrax.applications._shared.harness_host_runtime",
    )

    assert [name for name in imported if not name.startswith(allowed)] == []
    assert "REF-II" not in ast.unparse(tree)
