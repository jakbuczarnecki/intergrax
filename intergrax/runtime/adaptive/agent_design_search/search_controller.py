# © Artur Czarnecki. All rights reserved.

"""W1 AgentDesignSearchController — canonical 17-step bounded search."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchive,
    freeze_candidate_record,
    validate_evidence_bundle_against_archive,
)
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasExecutionReference,
    AdasJsonValue,
    AdasW1BaselineRetentionProvenance,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentCandidateStatus,
    AgentDesignObjective,
    AgentDesignSearchRun,
    ResourceAccountingEvidence,
    SearchSelectionOutcome,
    StructuredSearchStopReason,
    compute_evidence_bundle_digest,
    infer_w1_terminal_evidence_outcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.search_policy import (
    AgentDesignSearchPolicy,
    SearchAdmissionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import AgentDesignStrategy


class AgentDesignSearchController:
    """Coordinates ADAS W1 search without direct agent or provider invocation."""

    def __init__(
        self,
        *,
        archive: AgentDesignArchive,
        static_gate: AgentStaticGate,
        strategy: AgentDesignStrategy,
        experiment_bridge: AdasExperimentBridge,
        evaluator: AgentCandidateEvaluator,
        policy: AgentDesignSearchPolicy,
        task_input: str,
        baseline_merge_strategy: MergeStrategy,
    ) -> None:
        self._archive = archive
        self._static_gate = static_gate
        self._strategy = strategy
        self._bridge = experiment_bridge
        self._evaluator = evaluator
        self._policy = policy
        self._task_input = task_input
        self._baseline_merge = baseline_merge_strategy

    async def run(self, objective: AgentDesignObjective) -> AgentDesignSearchRun:
        started = datetime.now(UTC)
        search_run_id = f"run_{uuid.uuid4().hex[:24]}"
        tenant_id = objective.tenant_id
        workspace_id = objective.workspace_id

        baseline_check = self._static_gate.validate_baseline_binding(
            objective.baseline,
            objective=objective,
            authoritative_tenant_id=tenant_id,
            authoritative_workspace_id=workspace_id,
            task_class=objective.task_class,
        )
        if not baseline_check.passed:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="baseline binding rejected",
                detail=baseline_check.reason,
            )

        search_run = AgentDesignSearchRun(
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="running",
            baseline=objective.baseline,
            resource_accounting=ResourceAccountingEvidence(),
            started_at=started,
        )

        admission, stop = self._policy.admit_root_execution(search_run_id=search_run_id)
        if admission is not SearchAdmissionOutcome.ADMITTED:
            detail = stop.detail if stop and stop.detail else str(admission.value)
            return self._cancelled_run(objective, search_run, started, detail)

        admitted_run_budget = self._policy.admitted_run_budget
        self._policy.mark_dispatched()
        baseline_exec = await self._bridge.run_configuration_arm(
            AdasRootExecutionRequest(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                task_input=self._task_input,
                merge_strategy=self._baseline_merge,
                search_run_id=search_run_id,
                objective_id=objective.objective_id,
                label="baseline",
                admitted_run_budget=admitted_run_budget,
            )
        )
        if not baseline_exec.succeeded:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="baseline execution failed",
                detail=baseline_exec.failure_reason or "unknown",
            )
        accounting = self._policy.reconcile_execution(
            tokens=baseline_exec.tokens_consumed,
            monetary=baseline_exec.monetary_consumed,
            execution_id=baseline_exec.execution_id,
        )
        if not self._policy.accounting_reconciled:
            return self._accounting_failed_run(
                objective,
                search_run_id,
                started,
                accounting,
                baseline_exec.execution_id,
                None,
                generated=(),
                detail="baseline execution accounting incomplete",
            )

        draft = self._strategy.propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline=objective.baseline,
            baseline_merge_strategy=self._baseline_merge,
        )
        if draft is None:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="candidate proposal failed",
                detail="strategy returned no candidate",
            )

        draft_record = self._record_from_draft(draft, objective, sequence=0, status=AgentCandidateStatus.DRAFT)
        self._archive.append_candidate_snapshot(draft_record, tenant_id=tenant_id, workspace_id=workspace_id)

        gate = self._static_gate.validate_candidate(
            draft,
            objective=objective,
            search_run=search_run,
            authoritative_tenant_id=tenant_id,
            authoritative_workspace_id=workspace_id,
        )
        if not gate.passed:
            rejected = self._record_from_draft(
                draft,
                objective,
                sequence=1,
                status=AgentCandidateStatus.STATIC_GATE_FAILED,
                static_gate=gate.as_record_payload(),
                rejection_reason=gate.reason,
            )
            self._archive.append_candidate_snapshot(rejected, tenant_id=tenant_id, workspace_id=workspace_id)
            return self._completed_run(
                objective,
                search_run_id,
                started,
                SearchSelectionOutcome.ABSTAIN,
                accounting,
                baseline_exec.execution_id,
                None,
                generated=(draft.candidate_id,),
                stop_reason=gate.reason,
            )

        passed_record = self._record_from_draft(
            draft,
            objective,
            sequence=1,
            status=AgentCandidateStatus.STATIC_GATE_PASSED,
            static_gate=gate.as_record_payload(),
        )
        self._archive.append_candidate_snapshot(passed_record, tenant_id=tenant_id, workspace_id=workspace_id)

        admission, stop = self._policy.admit_root_execution(
            search_run_id=search_run_id,
            candidate_id=draft.candidate_id,
        )
        if admission is not SearchAdmissionOutcome.ADMITTED:
            detail = stop.detail if stop and stop.detail else str(admission.value)
            return self._cancelled_run(objective, search_run, started, detail)

        candidate_admitted = self._policy.admitted_run_budget
        self._policy.mark_dispatched()
        candidate_exec = await self._bridge.run_configuration_arm(
            AdasRootExecutionRequest(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                task_input=self._task_input,
                merge_strategy=draft.configuration_delta.replacement_value,
                search_run_id=search_run_id,
                objective_id=objective.objective_id,
                label="candidate",
                admitted_run_budget=candidate_admitted,
            )
        )
        if not candidate_exec.succeeded:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="candidate execution failed",
                detail=candidate_exec.failure_reason or "unknown",
            )
        accounting = self._policy.reconcile_execution(
            tokens=candidate_exec.tokens_consumed,
            monetary=candidate_exec.monetary_consumed,
            execution_id=candidate_exec.execution_id,
        )
        if not self._policy.accounting_reconciled:
            return self._accounting_failed_run(
                objective,
                search_run_id,
                started,
                accounting,
                baseline_exec.execution_id,
                candidate_exec.execution_id,
                generated=(draft.candidate_id,),
                detail="candidate execution accounting incomplete",
            )

        baseline_eval = self._evaluator.build_eval_result(
            candidate_id=draft.candidate_id,
            execution_id=baseline_exec.execution_id,
            final_response=baseline_exec.final_response,
            baseline=True,
        )
        candidate_eval = self._evaluator.build_eval_result(
            candidate_id=draft.candidate_id,
            execution_id=candidate_exec.execution_id,
            final_response=candidate_exec.final_response,
            baseline=False,
            baseline_execution_id=baseline_exec.execution_id,
        )
        selection = self._evaluator.select(objective=objective, baseline=baseline_eval, candidate=candidate_eval)

        evaluated = self._record_from_draft(
            draft,
            objective,
            sequence=2,
            status=AgentCandidateStatus.EVALUATED,
            static_gate=gate.as_record_payload(),
            evaluation=candidate_eval.model_dump(mode="json"),
        )
        self._archive.append_candidate_snapshot(evaluated, tenant_id=tenant_id, workspace_id=workspace_id)

        now = datetime.now(UTC)
        cost_report: dict[str, AdasJsonValue] | None = None
        retention: AdasW1BaselineRetentionProvenance | None = None
        if (
            selection.outcome is SearchSelectionOutcome.SELECT_CANDIDATE
            and accounting.tokens_consumed is not None
            and accounting.monetary_consumed is not None
            and accounting.root_executions_consumed is not None
        ):
            cost_report = {
                "accounting_evidence_ref": f"acct_{search_run_id}",
                "completeness": "complete",
                "tokens_consumed": accounting.tokens_consumed,
                "monetary_consumed": accounting.monetary_consumed,
                "root_executions_consumed": accounting.root_executions_consumed,
                "candidate_id": draft.candidate_id,
                "objective_id": objective.objective_id,
                "search_run_id": search_run_id,
                "tenant_id": tenant_id,
                "workspace_id": workspace_id,
                "baseline_execution_ref": {"execution_id": baseline_exec.execution_id},
                "candidate_execution_ref": {"execution_id": candidate_exec.execution_id},
                "aggregate_limits": objective.aggregate_limits.model_dump(mode="json"),
                "accepted_scope_ref": objective.envelope.accepted_scope_ref,
            }
        elif selection.outcome is SearchSelectionOutcome.RETAIN_BASELINE:
            retention = AdasW1BaselineRetentionProvenance(
                baseline_version_id=objective.baseline.baseline_version_id,
                baseline_configuration_digest=objective.baseline.baseline_configuration_digest,
                candidate_id=draft.candidate_id,
                objective_id=objective.objective_id,
                search_run_id=search_run_id,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                baseline_execution_ref=AdasExecutionReference(execution_id=baseline_exec.execution_id),
                evaluation_ref=baseline_eval.evaluation_ref or f"eval_{baseline_exec.execution_id}",
            )
        bundle = AgentCandidateEvidenceBundle(
            bundle_id=f"bundle_{uuid.uuid4().hex[:24]}",
            candidate_id=draft.candidate_id,
            objective_id=objective.objective_id,
            search_run_id=search_run_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            created_by=objective.created_by,
            created_at=now,
            assembled_at=now,
            candidate_record=evaluated,
            baseline_configuration_digest=objective.baseline.baseline_configuration_digest,
            candidate_configuration_digest=draft.candidate_configuration_digest,
            selection_outcome=selection.outcome,
            baseline_evaluation_result=baseline_eval,
            evaluation_result=candidate_eval,
            cost_report=cost_report,
            w1_baseline_retention_provenance=retention,
            terminal_evidence_outcome=infer_w1_terminal_evidence_outcome(
                evaluated,
                has_evaluation=True,
                gate_passed=True,
            ),
            sealed=True,
            static_gate_result=dict(gate.as_record_payload()),
        )
        bundle = bundle.model_copy(update={"bundle_digest": compute_evidence_bundle_digest(bundle)})
        validate_evidence_bundle_against_archive(bundle, evaluated)
        self._archive.append_sealed_evidence_bundle(bundle, tenant_id=tenant_id, workspace_id=workspace_id)

        return self._completed_run(
            objective,
            search_run_id,
            started,
            selection.outcome,
            accounting,
            baseline_exec.execution_id,
            candidate_exec.execution_id,
            generated=(draft.candidate_id,),
            stop_reason="w1_search_complete",
        )

    def _record_from_draft(
        self,
        draft,
        objective: AgentDesignObjective,
        *,
        sequence: int,
        status: AgentCandidateStatus,
        static_gate: dict | None = None,
        evaluation: dict | None = None,
        rejection_reason: str | None = None,
    ) -> AgentCandidateRecord:
        record = AgentCandidateRecord(
            snapshot_id=f"snap_{draft.candidate_id}_{sequence}",
            sequence=sequence,
            candidate_id=draft.candidate_id,
            objective_id=objective.objective_id,
            search_run_id=draft.search_run_id,
            tenant_id=draft.tenant_id,
            workspace_id=draft.workspace_id,
            lineage_id=draft.lineage_id,
            status=status,
            envelope=objective.envelope,
            baseline=draft.baseline,
            candidate_configuration_digest=draft.candidate_configuration_digest,
            configuration_delta=draft.configuration_delta,
            created_by=objective.created_by,
            created_at=draft.created_at,
            static_gate_result=static_gate,
            evaluation_result=evaluation,
            rejection_reason=rejection_reason,
        )
        return freeze_candidate_record(record)

    def _completed_run(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        started: datetime,
        outcome: SearchSelectionOutcome,
        accounting: ResourceAccountingEvidence,
        baseline_ref: str | None,
        candidate_ref: str | None,
        *,
        generated: tuple[str, ...],
        stop_reason: str,
    ) -> AgentDesignSearchRun:
        completed = datetime.now(UTC)
        return AgentDesignSearchRun(
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="completed",
            baseline=objective.baseline,
            resource_accounting=accounting,
            selection_outcome=outcome,
            started_at=started,
            completed_at=completed,
            generated_candidate_ids=generated,
            baseline_execution_ref=baseline_ref,
            candidate_execution_ref=candidate_ref,
            structured_stop_reason=StructuredSearchStopReason(reason_code="completed", detail=stop_reason),
            stop_reason=stop_reason,
        )

    def _accounting_failed_run(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        started: datetime,
        accounting: ResourceAccountingEvidence,
        baseline_ref: str,
        candidate_ref: str | None,
        *,
        generated: tuple[str, ...],
        detail: str,
    ) -> AgentDesignSearchRun:
        completed = datetime.now(UTC)
        return AgentDesignSearchRun(
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="failed",
            baseline=objective.baseline,
            resource_accounting=accounting,
            selection_outcome=SearchSelectionOutcome.ABSTAIN,
            started_at=started,
            completed_at=completed,
            generated_candidate_ids=generated,
            baseline_execution_ref=baseline_ref,
            candidate_execution_ref=candidate_ref,
            structured_stop_reason=StructuredSearchStopReason(reason_code="accounting_incomplete", detail=detail),
            stop_reason=detail,
        )

    def _failed_run(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        started: datetime,
        reason: str,
        detail: str,
    ) -> AgentDesignSearchRun:
        completed = datetime.now(UTC)
        return AgentDesignSearchRun(
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="failed",
            baseline=objective.baseline,
            resource_accounting=ResourceAccountingEvidence(),
            selection_outcome=SearchSelectionOutcome.ABSTAIN,
            started_at=started,
            completed_at=completed,
            structured_stop_reason=StructuredSearchStopReason(reason_code=reason, detail=detail),
            stop_reason=detail,
        )

    def _cancelled_run(
        self,
        objective: AgentDesignObjective,
        _search_run: AgentDesignSearchRun,
        started: datetime,
        detail: str,
        accounting: ResourceAccountingEvidence | None = None,
    ) -> AgentDesignSearchRun:
        completed = datetime.now(UTC)
        return AgentDesignSearchRun(
            search_run_id=_search_run.search_run_id,
            objective_id=objective.objective_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="cancelled",
            baseline=objective.baseline,
            resource_accounting=accounting or ResourceAccountingEvidence(),
            selection_outcome=SearchSelectionOutcome.ABSTAIN,
            started_at=started,
            completed_at=completed,
            structured_stop_reason=StructuredSearchStopReason(reason_code="cancelled", detail=detail),
            stop_reason=detail,
        )
