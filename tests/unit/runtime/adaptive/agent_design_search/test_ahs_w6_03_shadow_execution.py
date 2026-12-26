# © Artur Czarnecki. All rights reserved.

"""AHS-W6-03 (B-3): an approved candidate really executes in shadow through the Execution-owned port.

LAB evidence only: the engine is the real root execution port, the agent is a local stand-in.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.execution_identity import validate_run_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEventType
from intergrax.runtime.adaptive.agent_design_search.promotion_composition import (
    AdasPromotionComposition,
    AdasPromotionCompositionError,
    compose_lab_adas_promotion,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionApprovalError,
    PromotionConflictError,
    PromotionEvidenceError,
    PromotionOperation,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_owner_adapters import OwnerPromotionEvidence
from intergrax.runtime.adaptive.agent_design_search.promotion_rollback_monitor import (
    ActivationHealthSignal,
    AdasRollbackMonitor,
    RollbackThresholds,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_shadow import (
    AdasShadowRefused,
    AdasShadowSettings,
)
from intergrax.runtime.execution.root_execution_production_composition import (
    NexusRootRunnerFactory,
    build_production_root_execution_port,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.tools.core.contracts import ToolContract, ToolRiskLevel
from intergrax.tools.execution_models import ToolExecutionRequest
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_run_id_for_tests
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import (
    accept_seam_ports,
    seam_root_execution_port,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_05_promotion_composition import (
    _approvals_path,
    _stores,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _PRINCIPAL, _SCOPE, _World, _world
from tests.unit.runtime.nexus.tools.conftest import FakeRegistry
from tests.unit.runtime.nexus.tools.test_gr10_r11_r2_runtime_tool_invoker_post_hitl import _CountingExecutor

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit

_TOOL = "probe.side_effect"


class _In(BaseModel):
    value: int


class _MarkerAgent(EchoAgent):
    """Stand-in agent whose answer satisfies the lab rule; optionally it tries an external effect."""

    def __init__(self, executor: _CountingExecutor | None = None) -> None:
        super().__init__()
        self.executor = executor

    async def act(self, step_ctx: AgentStepContext, reasoning: Any) -> dict[str, object]:
        if self.executor is not None:
            contract = ToolContract(
                tool_id=_TOOL,
                name="probe",
                description="probe",
                input_schema=_In,
                output_schema=_In,
                side_effects=True,
                error_mapping={},
                risk_level=ToolRiskLevel.MEDIUM,
            )
            invoker = RuntimeToolInvoker(registry=FakeRegistry(contract), executor=self.executor)
            invoker.invoke(
                state=build_runtime_state_for_tests(run_id="shadow-effect"),
                agent_id="echo",
                request=ToolExecutionRequest(
                    run_id=validate_run_id(canonical_run_id_for_tests("shadow-effect")),
                    tool_id=_TOOL,
                    step_id="s1",
                    input=_In(value=1),
                ),
            )
        answer = "ADAS_MARKER_A ADAS_MARKER_B"
        return {"summary": answer, "answer": answer, "run_id": step_ctx.run_id}


class _BlindFactory(NexusRootRunnerFactory):
    """An engine that cannot say which external effects its runs attempted."""

    observes_external_effects = False


def _registry(agent: EchoAgent) -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(agent)
    return registry


def _lab() -> ExperienceEnvironment:
    return ExperienceEnvironment.LAB


def _settings(port: Any, **changes: Any) -> AdasShadowSettings:
    values: dict[str, Any] = {
        "port": port,
        "agent_id": "echo",
        "user_id": "operator-a",
        "evaluator": lab_evaluator(),
        "arm_budget": RunBudget(max_total_tokens=5_000),
        "lab_tenants": frozenset({"tenant-a"}),
    }
    return AdasShadowSettings(**{**values, **changes})


def _compose(world: _World, tmp_path: Path, settings: AdasShadowSettings, **changes: Any) -> AdasPromotionComposition:
    arguments: dict[str, Any] = {
        "stores": _stores(tmp_path, _approvals_path(world)),
        "control_plane": world.bridge.control_plane,
        "tenant_resolver": world.bridge.tenant_resolver,
        "events": world.events,
        "shadow": settings,
        "rollback_window": timedelta(hours=1),
        "environment": _lab,
    }
    return compose_lab_adas_promotion(**{**arguments, **changes})


def _request(composition: AdasPromotionComposition, world: _World, stage: PromotionStage) -> Any:
    return composition.bridge.prepare(
        stage=stage,
        candidate_id=world.candidate_id,
        requested_by="operator-a",
        canary_traffic_percent=50.0 if stage is PromotionStage.CANARY else 0.0,
        canary_tenant_allowlist=("tenant-a",) if stage is PromotionStage.CANARY else (),
        change_ticket_ref="CHG-1",
        **_SCOPE,
    )


def _approve(composition: AdasPromotionComposition, request: Any, prior: dict[PromotionStage, str]) -> str:
    scope = composition.bridge.approval_scope(request, prior_operations=prior)
    return composition.stage_approvals.grant(
        scope, approver_id="approver-a", requested_by=request.requested_by, timeout=timedelta(hours=1)
    ).reference


def _promote(
    composition: AdasPromotionComposition,
    world: _World,
    stage: PromotionStage,
    prior: dict[PromotionStage, str],
) -> PromotionOperation:
    request = _request(composition, world, stage)
    return composition.bridge.promote(
        _PRINCIPAL, request, approval_reference=_approve(composition, request, prior), prior_operations=prior
    )


async def _shadow(composition: AdasPromotionComposition, operation: PromotionOperation) -> Any:
    assert composition.shadow is not None
    return await composition.shadow.run(_PRINCIPAL, shadow_operation_id=operation.operation_id, **_SCOPE)


class _Health:
    def __init__(self, operation_id: str) -> None:
        self.operation_id = operation_id

    def signal_for(self, *, tenant_id: str, workspace_id: str, activation_operation_id: str) -> ActivationHealthSignal:
        return ActivationHealthSignal(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            activation_operation_id=activation_operation_id,
            evidence_ref="guardrail-1",
            adversarial_failure=True,
        )


async def test_approval_shadow_run_canary_abort_without_a_hand_made_attestation(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    port = build_production_root_execution_port(_registry(_MarkerAgent()))
    composition = _compose(world, tmp_path, _settings(port))

    shadow = _promote(composition, world, PromotionStage.SHADOW, {})
    prior = {PromotionStage.SHADOW: shadow.operation_id}
    # No shadow run yet: there is nothing to approve a canary on.
    with pytest.raises(PromotionEvidenceError, match="shadow_evaluation:missing"):
        _approve(composition, _request(composition, world, PromotionStage.CANARY), prior)

    record = await _shadow(composition, shadow)

    assert record.passed and record.external_effects_observed == 0
    assert record.stage_operation_id == shadow.operation_id
    assert record.evidence_bundle_digest == shadow.request.evidence_bundle_digest
    assert record.candidate_execution_id != record.baseline_execution_id
    assert world.active() == "baseline-v1"
    assert await _shadow(composition, shadow) == record  # one shadow run per stage operation
    assert [
        event.reason_code
        for event in world.events.emitted
        if event.event_type is AgentDesignEventType.CANDIDATE_EVALUATION_COMPLETED
    ] == ["shadow_passed"]

    # The canary needs its own approval; the shadow approval does not carry over.
    canary_request = _request(composition, world, PromotionStage.CANARY)
    committed = composition.bridge.journal.get(shadow.operation_id, **_SCOPE)
    assert committed is not None
    with pytest.raises(PromotionApprovalError):
        composition.bridge.promote(
            _PRINCIPAL, canary_request, approval_reference=committed.approval_reference, prior_operations=prior
        )
    canary = _promote(composition, world, PromotionStage.CANARY, prior)

    monitor = AdasRollbackMonitor(
        bridge=composition.bridge,
        health=_Health(canary.operation_id),
        thresholds=RollbackThresholds(min_utility=0.5, max_regression_rate=0.1, max_cost=10.0),
    )
    aborted = monitor.check(_PRINCIPAL, activation_operation_id=canary.operation_id, **_SCOPE)

    assert aborted is not None and aborted.rollback_of == canary.operation_id
    assert world.active() == "baseline-v1"
    routed = composition.bridge.route_canary(canary_operation_id=canary.operation_id, routing_key="r-1", **_SCOPE)
    assert routed == "baseline-v1"


async def test_an_effect_attempted_in_shadow_is_refused_and_blocks_the_canary(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    executor = _CountingExecutor()
    port = build_production_root_execution_port(_registry(_MarkerAgent(executor)))
    composition = _compose(world, tmp_path, _settings(port))
    shadow = _promote(composition, world, PromotionStage.SHADOW, {})

    record = await _shadow(composition, shadow)

    assert executor.calls == 0
    assert record.external_effects_observed == 1
    assert record.refused_tool_ids == (_TOOL,)
    with pytest.raises(PromotionEvidenceError, match="shadow_evaluation:external_effects"):
        _approve(
            composition,
            _request(composition, world, PromotionStage.CANARY),
            {PromotionStage.SHADOW: shadow.operation_id},
        )


async def test_unobservable_effects_stay_unknown_and_block_the_canary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_seam_ports(monkeypatch)
    world = await _world(tmp_path)
    port = seam_root_execution_port(_BlindFactory(_registry(_MarkerAgent())))
    composition = _compose(world, tmp_path, _settings(port))
    shadow = _promote(composition, world, PromotionStage.SHADOW, {})

    record = await _shadow(composition, shadow)

    assert record.passed and record.external_effects_observed is None
    with pytest.raises(PromotionEvidenceError, match="shadow_evaluation:external_effects"):
        _approve(
            composition,
            _request(composition, world, PromotionStage.CANARY),
            {PromotionStage.SHADOW: shadow.operation_id},
        )


async def test_foreign_and_replayed_observations_are_refused(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    port = build_production_root_execution_port(_registry(_MarkerAgent()))
    composition = _compose(world, tmp_path, _settings(port))
    shadow = _promote(composition, world, PromotionStage.SHADOW, {})
    record = await _shadow(composition, shadow)
    evidence = composition.bridge.evidence
    assert isinstance(evidence, OwnerPromotionEvidence)
    request = shadow.request.model_copy(update={"stage": PromotionStage.CANARY})
    observed = evidence.execution.effects_for(request, stage_operation_id=shadow.operation_id)
    assert observed is not None and observed.external_effects_observed == 0

    for foreign in (
        {"candidate_id": "other-candidate"},
        {"workspace_id": "ws-b"},
        {"tenant_id": "tenant-b"},
        {"evidence_bundle_digest": "sha256:" + "0" * 64},
    ):
        other = request.model_copy(update=foreign)
        assert evidence.execution.effects_for(other, stage_operation_id=shadow.operation_id) is None
    assert evidence.execution.effects_for(request, stage_operation_id="adas_promotion_other") is None
    # A second, different result for the same stage operation is never recorded over the first.
    with pytest.raises(PromotionConflictError):
        composition.bridge.journal.record_shadow_run(record.model_copy(update={"external_effects_observed": 7}))
    assert composition.shadow is not None
    with pytest.raises(AdasShadowRefused):
        await composition.shadow.run(_PRINCIPAL, shadow_operation_id="adas_promotion_other", **_SCOPE)


async def test_production_tenant_mode_and_environment_are_refused(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    registry = _registry(_MarkerAgent())
    port = build_production_root_execution_port(registry)
    composition = _compose(world, tmp_path, _settings(port))
    shadow = _promote(composition, world, PromotionStage.SHADOW, {})

    environment = [ExperienceEnvironment.LAB]
    for settings, changes in (
        (_settings(port, lab_tenants=frozenset({"tenant-b"})), {}),
        (_settings(build_production_root_execution_port(registry, production_mode=True)), {}),
        (_settings(port), {"environment": lambda: environment[0]}),
    ):
        refused = _compose(world, tmp_path, settings, **changes)
        if changes:
            environment[0] = ExperienceEnvironment.PRODUCTION
        with pytest.raises(AdasShadowRefused):
            await _shadow(refused, shadow)
    assert composition.bridge.journal.shadow_run(shadow.operation_id, **_SCOPE) is None


async def test_the_composition_takes_exactly_one_evidence_source(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    settings = _settings(build_production_root_execution_port(_registry(_MarkerAgent())))
    with pytest.raises(AdasPromotionCompositionError):
        _compose(world, tmp_path, settings, evidence=world.evidence)
    with pytest.raises(AdasPromotionCompositionError):
        _compose(world, tmp_path, settings, shadow=None)
