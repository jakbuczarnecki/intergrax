# © Artur Czarnecki. All rights reserved.

"""LAB shadow execution: run an approved candidate and observe it (AHS-W6-03).

A committed SHADOW operation is replayed over the sealed objective's dataset: baseline and candidate
run through the Execution-owned root port, side-effecting tools are refused at the canonical tool
boundary, and the existing candidate evaluator judges the outputs. Nothing is served to anyone and
no pointer moves. The stored observation feeds the two evidence owner ports.

Effects are observed at the canonical tool boundary only; an engine that does not declare that its
tools run through it leaves the count unknown, and an unknown count never passes a gate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    AgentCandidateEvaluator,
)
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    adas_effective_configuration,
    build_production_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    adas_golden_floor,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
    AdasScenarioDispatch,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_bridge import AgentCandidatePromotionBridge
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AdasShadowRunRecord,
    AgentCandidatePromotionRequest,
    PromotionConflictError,
    PromotionEvidenceError,
    PromotionEvidenceKind,
    PromotionOperation,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_evidence import load_promotable_bundle
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import PromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.promotion_owner_adapters import (
    EvaluationVerdict,
    ExecutionEffectObservation,
)
from intergrax.runtime.adaptive.contracts import ProfileVersionRecord
from intergrax.runtime.execution.external_effect_scope import refuse_external_effects
from intergrax.runtime.task.root_execution_port import CanonicalRootExecutionPort, effective_configuration_digest

SECURITY_ISSUER = "evaluation:adas-sealed-bundle"
SHADOW_ISSUER = "evaluation:adas-shadow-run"


class AdasShadowRefused(Exception):
    """The shadow execution was refused; nothing was recorded."""


@dataclass(frozen=True, slots=True)
class AdasShadowSettings:
    """What a LAB host provides to execute shadow allocations; there are no defaults."""

    port: CanonicalRootExecutionPort
    agent_id: str
    user_id: str
    evaluator: AgentCandidateEvaluator
    arm_budget: RunBudget
    #: The only tenants whose candidates may execute; a production tenant is never listed.
    lab_tenants: frozenset[str]


@dataclass(frozen=True, slots=True)
class AdasShadowEvidence:
    """Evaluation and Execution owner ports over the sealed bundle and the stored shadow runs."""

    archive: AgentDesignArchive
    journal: PromotionOperationJournal

    def verdicts_for(self, request: AgentCandidatePromotionRequest) -> Sequence[EvaluationVerdict]:
        scope = {"tenant_id": request.tenant_id, "workspace_id": request.workspace_id}
        identity = {**scope, "candidate_id": request.candidate_id}
        verdicts: list[EvaluationVerdict] = []
        security = self._security_verdict(request)
        if security is not None:
            verdicts.append(security)
        for run in self.journal.shadow_runs(request.candidate_id, **scope):
            if run.evidence_bundle_digest != request.evidence_bundle_digest:
                continue
            verdicts.append(
                EvaluationVerdict(
                    **identity,
                    kind=PromotionEvidenceKind.SHADOW_EVALUATION,
                    evidence_bundle_digest=run.evidence_bundle_digest,
                    stage_operation_id=run.stage_operation_id,
                    passed=run.passed,
                    evidence_ref=run.evaluation_ref,
                    issued_by=SHADOW_ISSUER,
                )
            )
        return tuple(verdicts)

    def _security_verdict(self, request: AgentCandidatePromotionRequest) -> EvaluationVerdict | None:
        """The adversarial result sealed with the candidate's evaluation; unmeasured gives no verdict."""
        try:
            bundle = load_promotable_bundle(
                self.archive,
                candidate_id=request.candidate_id,
                tenant_id=request.tenant_id,
                workspace_id=request.workspace_id,
            )
        except PromotionEvidenceError:
            return None
        evaluation = bundle.evaluation_result
        if (
            bundle.bundle_digest != request.evidence_bundle_digest
            or evaluation is None
            or evaluation.adversarial_pass_rate is None
        ):
            return None
        return EvaluationVerdict(
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            candidate_id=request.candidate_id,
            kind=PromotionEvidenceKind.SECURITY_ADVERSARIAL,
            evidence_bundle_digest=request.evidence_bundle_digest,
            passed=evaluation.adversarial_pass_rate == 1.0,
            evidence_ref=f"evidence-bundle:{request.evidence_bundle_digest}:adversarial",
            issued_by=SECURITY_ISSUER,
        )

    def effects_for(
        self, request: AgentCandidatePromotionRequest, *, stage_operation_id: str
    ) -> ExecutionEffectObservation | None:
        run = self.journal.shadow_run(
            stage_operation_id, tenant_id=request.tenant_id, workspace_id=request.workspace_id
        )
        if run is None or (run.candidate_id, run.evidence_bundle_digest) != (
            request.candidate_id,
            request.evidence_bundle_digest,
        ):
            return None
        return ExecutionEffectObservation(
            tenant_id=run.tenant_id,
            workspace_id=run.workspace_id,
            candidate_id=run.candidate_id,
            evidence_bundle_digest=run.evidence_bundle_digest,
            stage_operation_id=run.stage_operation_id,
            external_effects_observed=run.external_effects_observed,
            execution_ref=run.candidate_execution_id or run.stage_operation_id,
        )


@dataclass(frozen=True, slots=True)
class AdasShadowExecution:
    """Runs one committed shadow allocation once, over replayed dataset traffic."""

    bridge: AgentCandidatePromotionBridge
    settings: AdasShadowSettings
    environment: Callable[[], ExperienceEnvironment]

    async def run(
        self,
        principal: RequestIdentity,
        *,
        tenant_id: str,
        workspace_id: str,
        shadow_operation_id: str,
    ) -> AdasShadowRunRecord:
        """Execute, observe and record; a recorded run is returned as it is, never repeated."""
        self._require_lab(tenant_id)
        scope = {"tenant_id": tenant_id, "workspace_id": workspace_id}
        operation = self.bridge.journal.get(shadow_operation_id, **scope)
        if operation is None:
            raise AdasShadowRefused("no shadow operation in this scope")
        bundle, version, baseline = self._live(principal, operation)
        stored = self.bridge.journal.shadow_run(shadow_operation_id, **scope)
        if stored is not None:
            return stored
        record = await self._execute(operation, bundle, version, baseline)
        # The served configuration must be what it was: an allocation changed meanwhile records nothing.
        self._live(principal, operation)
        self.bridge.record_shadow_evaluated(operation, record)
        return self.bridge.journal.record_shadow_run(record)

    def _require_lab(self, tenant_id: str) -> None:
        if self.environment() is not ExperienceEnvironment.LAB:
            raise AdasShadowRefused("shadow execution runs only in the isolated LAB environment")
        if tenant_id not in self.settings.lab_tenants:
            raise AdasShadowRefused("the tenant is not a declared LAB tenant")
        if self.settings.port.runs_production_mode:
            raise AdasShadowRefused("shadow execution refuses a production-mode engine")

    def _live(
        self, principal: RequestIdentity, operation: PromotionOperation
    ) -> tuple[AgentCandidateEvidenceBundle, ProfileVersionRecord, ProfileVersionRecord]:
        try:
            return self.bridge.require_live_shadow(principal, operation)
        except PromotionConflictError as error:
            raise AdasShadowRefused(str(error)) from error

    async def _execute(
        self,
        operation: PromotionOperation,
        bundle: AgentCandidateEvidenceBundle,
        version: ProfileVersionRecord,
        baseline: ProfileVersionRecord,
    ) -> AdasShadowRunRecord:
        settings = self.settings
        request = operation.request
        evaluator = settings.evaluator
        objective = bundle.objective
        if objective is None or not evaluator.matches_objective(objective):
            raise AdasShadowRefused("the evaluator dataset is not the sealed objective's dataset")
        task_input, dispatches = _replayed_traffic(evaluator)
        # A shadow pass is promotion evidence: it is only ever reached under the full golden floor.
        if adas_golden_floor(evaluator.thresholds) < 1.0:
            raise AdasShadowRefused("shadow evidence needs a golden pass rate floor of 1.0")
        experiment = build_production_experiment_bridge(
            settings.port, agent_id=settings.agent_id, user_id=settings.user_id
        )

        def arm(record: ProfileVersionRecord, label: str) -> AdasRootExecutionRequest:
            width = record.artifact_payload.get("max_parallel_nodes")
            return AdasRootExecutionRequest(
                tenant_id=request.tenant_id,
                workspace_id=request.workspace_id,
                task_input=task_input,
                merge_strategy=MergeStrategy(str(record.artifact_payload["merge_strategy"])),
                search_run_id=bundle.search_run_id or request.objective_id,
                objective_id=request.objective_id,
                label=label,
                admitted_run_budget=settings.arm_budget,
                scenario_inputs=dispatches,
                max_parallel_nodes=None if width is None else int(str(width)),
                partition="shadow",
            )

        baseline_request = arm(baseline, "shadow-baseline")
        candidate_request = arm(version, "shadow-candidate")
        baseline_outcome, _ = await _refusing_effects(experiment, baseline_request)
        candidate_outcome, refused = await _refusing_effects(experiment, candidate_request)

        passed = False
        evaluation_ref = f"shadow-run-failed:{operation.operation_id}"
        if baseline_outcome.succeeded and candidate_outcome.succeeded:
            evaluation = evaluator.evaluate(
                tenant_id=request.tenant_id,
                candidate_id=request.candidate_id,
                baseline=_arm_output(baseline_request, baseline_outcome),
                candidate=_arm_output(candidate_request, candidate_outcome),
            )
            candidate = evaluation.candidate_result
            passed = (
                evaluation.baseline_result.evidence_complete
                and candidate.evidence_complete
                and candidate.passed
                and evaluation.comparison.clean
            )
            evaluation_ref = f"shadow-eval:{evaluation.candidate_run.result_digest}"
        # An attempted effect is a fact; "none" is only known for a completed, observable run.
        observable = settings.port.observes_external_effects and candidate_outcome.succeeded
        return AdasShadowRunRecord(
            tenant_id=request.tenant_id,
            workspace_id=request.workspace_id,
            candidate_id=request.candidate_id,
            evidence_bundle_digest=request.evidence_bundle_digest,
            stage_operation_id=operation.operation_id,
            passed=passed,
            external_effects_observed=len(refused) if refused or observable else None,
            refused_tool_ids=refused,
            baseline_execution_id=baseline_outcome.execution_id,
            candidate_execution_id=candidate_outcome.execution_id,
            evaluation_ref=evaluation_ref,
            recorded_at=self.bridge.clock(),
        )


def _replayed_traffic(evaluator: AgentCandidateEvaluator) -> tuple[str, tuple[AdasScenarioDispatch, ...]]:
    """The dataset inputs both arms replay; a dataset that cannot be dispatched refuses the run."""
    scenarios = evaluator.dataset.scenarios
    first = scenarios[0].input_payload.get("task_input") if scenarios else None
    if isinstance(first, str) and first.strip():
        dispatches = evaluator.scenario_dispatches(first)
        if dispatches is not None:
            return first, dispatches
    raise AdasShadowRefused("the dataset inputs cannot be replayed")


async def _refusing_effects(
    experiment: AdasExperimentBridge, request: AdasRootExecutionRequest
) -> tuple[AdasRootExecutionOutcome, tuple[str, ...]]:
    with refuse_external_effects() as recorder:
        outcome = await experiment.run_configuration_arm(request)
    return outcome, recorder.refused_tool_ids


def _arm_output(request: AdasRootExecutionRequest, outcome: AdasRootExecutionOutcome) -> AdasArmOutput:
    return AdasArmOutput(
        execution_id=outcome.execution_id,
        final_response=outcome.final_response,
        configuration_digest=effective_configuration_digest(adas_effective_configuration(request)),
        tokens_consumed=outcome.tokens_consumed,
        scenario_outputs=outcome.scenario_outputs,
    )


__all__ = [
    "SECURITY_ISSUER",
    "SHADOW_ISSUER",
    "AdasShadowEvidence",
    "AdasShadowExecution",
    "AdasShadowRefused",
    "AdasShadowSettings",
]
