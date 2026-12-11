# © Artur Czarnecki. All rights reserved.

"""ECS-S1-11: governance inputs the strict composition cannot supply fail closed.

Threshold values used here are test-only; no production value is chosen (decision D-1).
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_identity import RunId, mint_run_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.contracts.sanctioned_external_work_operation import META_SANCTIONED_MUTATION_OPERATION
from intergrax.runtime.execution.active_execution_budget import require_active_execution_budget
from intergrax.runtime.execution.budget.models import ExecutionBudgetError
from intergrax.runtime.execution.harness_task_execution_port import build_harness_root_task_execution_port
from intergrax.runtime.governance.history_policy_config import HistoryPolicyConfig
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunFollowOnRefusal,
    PostRunGovernanceBinding,
    PostRunGovernanceBindingError,
)
from intergrax.runtime.governance.production_governance_composition import BundleBoundGovernanceService
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.tracing.sqlite_run_trace_store import SQLiteRunTraceStore
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.sqlite_replay_store import SQLiteRunRecordStore
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from testing_support.admitted_root_governance_identity import lab_admitted_root_governance_identity_for_task
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent

from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_post_run_governance_composition import (
    StrictPostRunGovernancePaths,
    compose_strict_post_run_governance_binding,
    compose_strict_post_run_governance_from_settings,
)

pytestmark = pytest.mark.integration

_TENANT = "t1"
_TEST_ONLY_STEP_LIMIT = 1  # test-only value, not a production threshold


class _TwoStepAgent(NexusBasicHitlTestAgent):
    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        return [AgentStep(step_id=name, step_name=name, step_index=i) for i, name in enumerate(("draft", "check"))]

    def decide_after_step(
        self, step: AgentStep, output: StepOutput | None, ctx: RuntimeExecutionContext
    ) -> AgentDecision:
        kind = AgentDecisionType.COMPLETE if step.step_id == "check" else AgentDecisionType.CONTINUE
        return AgentDecision(type=kind, reason=step.step_id)


def _settings() -> GovernedContractorBackendSettings:
    return GovernedContractorBackendSettings(
        runtime_policy_bundle=ImmutableRuntimePolicyBundle(
            bundle_id="ecs-s1-11", version="1", issued_at=datetime.now(UTC)
        )
    )


def _paths(root: Path) -> StrictPostRunGovernancePaths:
    return StrictPostRunGovernancePaths(
        trace_db_path=root / "trace.db",
        run_record_db_path=root / "records.db",
        metrics_db_path=root / "metrics.db",
    )


def _binding(root: Path, replay: ExecutionPolicyConfig) -> PostRunGovernanceBinding:
    return compose_strict_post_run_governance_binding(
        _settings(),
        tenant_id=_TENANT,
        paths=_paths(root),
        replay_policy_config=replay,
        history_policy_config=HistoryPolicyConfig(),
    )


def _runner(
    root: Path,
    binding: PostRunGovernanceBinding,
    agent: NexusBasicHitlTestAgent,
    *,
    admitted: bool = True,
    run_budget: RunBudget | None = None,
):
    registry = AgentRegistry()
    registry.register(agent)
    loop = NexusLoop(
        registry,
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=root / "ckpt.db"),
        notification_adapter=LoggingNotificationAdapter(),
        trace_store=SQLiteRunTraceStore(root / "trace.db"),
        post_run_governance=binding,
        run_budget=run_budget,
        production_mode=False,
    )
    return UnifiedTaskRunner(
        build_harness_root_task_execution_port(loop),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task if admitted else None,
    )


def _task(agent: NexusBasicHitlTestAgent) -> Task:
    return Task(
        tenant_id=_TENANT,
        user_id="u1",
        message="m",
        agent_id=agent.get_contract().id,
        context=TaskContext(capability="hitl.basic"),
    )


def _failure(binding: PostRunGovernanceBinding, run_id: str, *, steps: int) -> str | None:
    return binding.failure_reason(
        tenant_id=_TENANT,
        run_id=run_id,
        agent_id="agent-1",
        started_at=1.0,
        status="completed",
        final_answer="ok",
        record_run_trace=lambda: steps,
    )


# Limit 1: persisted traces without replay steps.
def test_rule_needing_replay_steps_is_blocked_when_the_trace_has_none(tmp_path: Path) -> None:
    binding = _binding(tmp_path, ExecutionPolicyConfig(max_steps=_TEST_ONLY_STEP_LIMIT, block_on_breach=True))

    assert _failure(binding, "run-none", steps=0) == "post-run governance: no step evidence for max_steps"
    with pytest.raises(LookupError):
        binding.run_record_store.get(_TENANT, "run-none")


@pytest.mark.parametrize("rule", ["max_total_tokens", "max_llm_call_delta", "min_tool_calls"])
def test_rule_needing_unpersisted_counts_is_rejected_at_composition(tmp_path: Path, rule: str) -> None:
    with pytest.raises(PostRunGovernanceBindingError, match=rule):
        _binding(tmp_path, ExecutionPolicyConfig(block_on_breach=True, **{rule: 1}))


# Limit 2: no default thresholds.
def test_no_threshold_has_a_default_value() -> None:
    for config in (ExecutionPolicyConfig(), HistoryPolicyConfig()):
        for field in dataclasses.fields(config):
            assert field.default in (None, False), f"{type(config).__name__}.{field.name} has a default"


def test_settings_without_configured_policies_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="post_run_replay_policy_config"):
        compose_strict_post_run_governance_from_settings(
            dataclasses.replace(
                _settings(),
                post_run_governance_run_record_db_path=tmp_path / "records.db",
                post_run_governance_metrics_db_path=tmp_path / "metrics.db",
            ),
            tenant_id=_TENANT,
            trace_db_path=tmp_path / "trace.db",
        )


@pytest.mark.asyncio
async def test_configured_threshold_breach_blocks_the_real_run(tmp_path: Path) -> None:
    agent = _TwoStepAgent()
    binding = _binding(tmp_path, ExecutionPolicyConfig(max_steps=_TEST_ONLY_STEP_LIMIT, block_on_breach=True))
    run_id: RunId = mint_run_id()

    result = await _runner(tmp_path, binding, agent).run_task(_task(agent), run_id=run_id)

    assert result.state is TaskState.FAILED
    assert result.answer == ""
    assert result.execution_result is not None
    assert result.execution_result.errors == ["post-run governance: blocked: ['Too many steps']"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("replay", "expected"), [(ExecutionPolicyConfig(), []), (None, ["max_steps"])])
async def test_run_record_persists_the_configured_thresholds_or_their_absence(
    tmp_path: Path, replay: ExecutionPolicyConfig | None, expected: list[str]
) -> None:
    agent = _TwoStepAgent()
    config = replay or ExecutionPolicyConfig(max_steps=5, block_on_breach=True)  # test-only value
    binding = _binding(tmp_path, config)
    run_id: RunId = mint_run_id()

    result = await _runner(tmp_path, binding, agent).run_task(_task(agent), run_id=run_id)

    assert result.state is TaskState.COMPLETED, result
    # Read back through a fresh store on the database file, keyed by tenant and run.
    stored = SQLiteRunRecordStore(str(tmp_path / "records.db"), tenant_id=_TENANT).get(_TENANT, run_id)
    service = binding.governance_service
    assert isinstance(service, BundleBoundGovernanceService)
    assert stored.metadata == {
        "configured_thresholds": expected,
        "policy_bundle_id": "ecs-s1-11",
        "policy_bundle_version": "1",
        "policy_bundle_digest": service.policy_bundle.canonical_digest,
    }


# Limit 3: absent artifact metadata.
def test_rule_needing_artifact_metadata_is_rejected_at_composition(tmp_path: Path) -> None:
    @dataclasses.dataclass(slots=True)
    class _ArtifactRuleConfig(ExecutionPolicyConfig):
        min_artifacts: int | None = None

    with pytest.raises(PostRunGovernanceBindingError, match="ExecutionPolicyConfig"):
        _binding(tmp_path, _ArtifactRuleConfig(min_artifacts=1, block_on_breach=True))


# Regression: the pre-execution refusal of a recorded accept follow-on stays in force.
def test_recorded_run_still_refuses_accept_follow_on_before_execution(tmp_path: Path) -> None:
    binding = _binding(tmp_path, ExecutionPolicyConfig())
    binding.run_record_store.save(
        _TENANT,
        RunRecordDTO(run_id="run-recorded", started_at=1.0, finished_at=2.0, status="completed", final_answer="ok"),
    )

    def _refusal(operation: str) -> PostRunFollowOnRefusal | None:
        task = Task(
            tenant_id=_TENANT, user_id="u", message="m", metadata={META_SANCTIONED_MUTATION_OPERATION: operation}
        )
        return binding.follow_on_refusal(task, run_id="run-recorded")

    assert _refusal("accept_quote") is PostRunFollowOnRefusal.RUN_ALREADY_RECORDED
    assert _refusal("cancel") is None


class _BudgetSpendingAgent(_TwoStepAgent):
    """Spends two LLM calls from the active run ledger while the run executes."""

    def __init__(self) -> None:
        super().__init__()
        self.refusal: Exception | None = None

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        active = require_active_execution_budget()
        try:
            active.ledger.consume_budget(active.execution_id, BudgetUsageTotals(llm_calls=2))
        except ExecutionBudgetError as exc:
            self.refusal = exc
            raise
        return super().get_steps(context)


@pytest.mark.asyncio
async def test_run_budget_limit_still_blocks_with_the_binding_armed(tmp_path: Path) -> None:
    agent = _BudgetSpendingAgent()
    binding = _binding(tmp_path, ExecutionPolicyConfig())
    run_id: RunId = mint_run_id()
    runner = _runner(tmp_path, binding, agent, run_budget=RunBudget(max_llm_calls=1))  # test-only limit

    with pytest.raises(ExecutionBudgetError):
        await runner.run_task(_task(agent), run_id=run_id)

    assert isinstance(agent.refusal, ExecutionBudgetError)
    with pytest.raises(LookupError):
        binding.run_record_store.get(_TENANT, run_id)
