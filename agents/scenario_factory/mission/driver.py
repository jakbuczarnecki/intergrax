# © Artur Czarnecki. All rights reserved.

"""Bounded autonomous mission driver: one resumable step at a time (SFS-W3-04).

It coordinates the existing owners and keeps no state of its own: the next step is derived
from the mission record, the candidate revisions, the run receipt and the grant record.

* Before every effect the grant, its activation, the delegation acceptance and the mission
  state are read again; every paid effect is reserved with ``authorize`` and closed with
  ``settle``. The engineering job is reserved by its owner inside the send, as delegated
  submit (SFS-W3-03) does; a job without a reservation stops the mission. The grant admits
  one use of each effect class per iteration, so the later record writes of an iteration are
  covered by the grant check, not by a second use.
* A step may be repeated after a crash. Engineering is idempotent on its use; a sandbox run
  that was started (``EVAL_PENDING``) and left no receipt may have happened, so it is never
  repeated; a run admitted and not started waits through a pause.
* The champion is written only by the comparison owner.

One scheduler drives one mission; a second concurrent driver stops the mission.

A lost connection or a timeout is retried a bounded number of times, then the mission is
escalated. Every attempt reads the grant and the stop rules again, and nothing is retried
once a paid effect has been closed without a measured cost.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, Literal

from intergrax.runtime.nexus.policies.policy_enforcer import TransientOperationError

from ..autonomy import AutonomyGrantService, AutonomyRefused, EffectClass, GrantUse, SfxGrantRecord, UseRequest
from ..autonomy.enforcement import charged_cost
from ..candidates import (
    CandidateComparisonService,
    ComparisonOutcome,
    ComparisonRequest,
    MissionEvidence,
    project_candidates,
    read_mission_evidence,
)
from ..candidates.selection import POLICY_REGRESSION, SAFETY_REJECTED, SECURITY_REGRESSION
from ..canonical import canonical_digest
from ..contracts import EngineeringJobOutput
from ..evaluation import EvaluationRequest, ScenarioEvaluationService
from ..execution.ports import SafetyGateSource
from ..persistence import (
    CandidateIteration,
    MissionRecord,
    MissionStore,
    SfxArtifactStore,
    SfxConflict,
    SfxScope,
    version_id,
)
from .errors import MissionRefused
from .ports import (
    BASELINE_HYPOTHESIS,
    CandidateEngineering,
    CandidateGates,
    CandidateRunner,
    CandidateWork,
    DelegationAcceptance,
    EngineeringOutcome,
    MissionOrder,
    UnsignedDelegation,
)
from .receipts import MissionRunReceipt, run_receipt_id
from .state import MissionStatus, change_status, decode_status
from .stops import (
    MissionState,
    StopCode,
    StopDecision,
    stagnant_rounds,
    stop_consumption,
    stop_cost,
    stop_deadline,
    stop_exhausted,
    stop_iterations,
    stop_ok,
    stop_refusal,
    stop_revoke,
    stop_safe,
    stop_scope,
    stop_stagnate,
    unreadable,
)

StepAction = Literal[
    "PLANNED",
    "ENGINEERED",
    "BUILD_FAILED",
    "WAITING",
    "GATED",
    "RAN",
    "ARCHIVED",
    "EVALUATED",
    "COMPARED",
    "STOPPED",
    "IDLE",
    "CONFLICT",
]

_STARTABLE: Final = frozenset({"ENVELOPE_APPROVED", "ITERATING"})
_FINISHED_PHASES: Final = frozenset({"CHAMPION_FROZEN", "CLOSED"})
_FINISHED_REVISIONS: Final = frozenset({"EVALUATED", "ARCHIVED"})
_VIOLATIONS: Final = frozenset({SECURITY_REGRESSION, POLICY_REGRESSION, SAFETY_REJECTED})
#: A comparison whose champion write was lost is repeated under the next id, this often.
_COMPARE_ATTEMPTS: Final = 3
#: Infrastructure failures that may pass on their own; every other failure stops at once.
_TRANSIENT: Final = (ConnectionError, TimeoutError, TransientOperationError)
TRANSIENT_ATTEMPTS: Final = 3
_PAUSE_SECONDS: Final = 0.5


@dataclass(frozen=True, slots=True)
class StepResult:
    action: StepAction
    state: MissionState | None
    candidate_id: str | None = None
    decision: StopDecision | None = None


def use_id_of(candidate_id: str, effect: EffectClass) -> str:
    return f"{candidate_id}.{effect.lower()}"


class MissionDriver:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        grants: AutonomyGrantService,
        engineering: CandidateEngineering,
        gates: CandidateGates,
        safety: SafetyGateSource,
        runner: CandidateRunner,
        delegation: DelegationAcceptance | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._records = records
        self._missions = MissionStore(records)
        self._grants = grants
        self._engineering = engineering
        self._gates = gates
        self._safety = safety
        self._runner = runner
        self._evaluations = ScenarioEvaluationService(records)
        self._comparisons = CandidateComparisonService(records)
        self._delegation: DelegationAcceptance = delegation or UnsignedDelegation()
        self._clock = clock
        self._pause = pause

    def step(self, scope: SfxScope, order: MissionOrder) -> StepResult:
        """Advance the mission by at most one step; a refusal to start writes nothing."""
        failure: Exception | None = None
        attempt = 1
        while True:
            try:
                blocked = self._gate(scope, order)
                if blocked is not None:
                    return blocked
                return self._advance(scope, order)
            except MissionRefused:
                if failure is None:
                    raise
                return self._stop(scope, order, unreadable(type(failure).__name__))
            except SfxConflict:
                return StepResult("CONFLICT", None)
            except AutonomyRefused as refusal:
                if refusal.reason in ("use_replayed", "contended"):
                    return StepResult("CONFLICT", None)
                return self._stop(scope, order, stop_refusal(refusal.reason))
            except _TRANSIENT as error:
                if attempt >= TRANSIENT_ATTEMPTS or not self._consumption_known(scope, order):
                    return self._stop(scope, order, unreadable(type(error).__name__))
                failure = error
                self._pause(_PAUSE_SECONDS * attempt)
                attempt += 1
            except Exception as error:  # noqa: BLE001 - an unknown failure stops the mission
                return self._stop(scope, order, unreadable(type(error).__name__))

    def _consumption_known(self, scope: SfxScope, order: MissionOrder) -> bool:
        """False once a use was closed unmeasured; unreadable is left to the next gate."""
        try:
            return self._grants.status(scope, order.scenario_id, order.mission_id).consumption_known
        except _TRANSIENT:
            return True

    # The gate read before the step and before every effect.

    def _gate(self, scope: SfxScope, order: MissionOrder) -> StepResult | None:
        mission = self._mission(scope, order)
        if mission.execution_mode != "BOUNDED_AUTONOMOUS":
            raise MissionRefused("mode", "only a BOUNDED_AUTONOMOUS mission is driven")
        status = decode_status(mission.state_projection)
        if status is None:
            return self._stop(scope, order, unreadable("mission_state"))
        if status.state != "ACTIVE" or mission.lifecycle_phase in _FINISHED_PHASES:
            self._reconcile(scope, order)
            return StepResult("IDLE", status.state)
        if mission.lifecycle_phase not in _STARTABLE:
            raise MissionRefused("not_approved", "the mission has no approved envelope")
        try:
            grant = self._grants.read(scope, order.scenario_id, order.mission_id)
        except AutonomyRefused as refusal:
            if refusal.reason == "no_grant":
                raise MissionRefused("no_grant", "the mission has no grant") from refusal
            raise
        view = self._grants.status(scope, order.scenario_id, order.mission_id)
        if not view.activated:
            raise MissionRefused("not_activated", "BOUNDED_AUTONOMOUS is not activated")
        missing = self._delegation.missing(scope, grant.envelope.delegation_grant_ref)
        if missing:
            raise MissionRefused("delegation_not_accepted", "missing: " + ", ".join(missing))
        self._reconcile(scope, order)
        envelope = grant.envelope
        view = self._grants.status(scope, order.scenario_id, order.mission_id)
        decision = (
            stop_revoke(view.state)
            or stop_scope(
                goal=mission.goal_digest,
                granted_goal=envelope.goal_digest,
                blueprint=order.blueprint_ref.canonical_digest,
                granted_blueprint=envelope.blueprint_digest_pin,
                assets=order.asset_refs,
                granted_assets=envelope.allowed_asset_refs,
                granted_effects=envelope.allowed_effect_classes,
            )
            or stop_deadline(self._clock(), datetime.fromisoformat(envelope.mission_deadline))
            or stop_consumption(view.consumption_known)
        )
        return None if decision is None else self._stop(scope, order, decision)

    def _after_effect(self, scope: SfxScope, order: MissionOrder, done: StepResult) -> StepResult:
        """A revocation, pause or bound that arrived during the effect wins over its result."""
        blocked = self._gate(scope, order)
        return done if blocked is None else blocked

    # Phases.

    def _advance(self, scope: SfxScope, order: MissionOrder) -> StepResult:
        grant = self._grants.read(scope, order.scenario_id, order.mission_id)
        evidence = read_mission_evidence(
            self._records, scope, order.scenario_id, order.mission_id, work_item_id=order.work_item_id
        )
        open_ones = [item for item in evidence.candidates if item.view.latest.phase not in _FINISHED_REVISIONS]
        if len(open_ones) > 1:
            return self._stop(scope, order, unreadable("several_candidates_in_progress"))
        if not open_ones:
            return self._between_rounds(scope, order, grant, evidence)
        candidate = open_ones[0]
        latest = candidate.view.latest
        work = self._work(order, candidate.candidate_id, latest.improvement_hypothesis, "SEF_JOB_SANDBOX")
        if latest.phase in ("PLAN", "HANDOFF_PENDING"):
            return self._engineer(scope, order, grant, work, latest)
        return self._build_bound(scope, order, grant, work, latest)

    def _between_rounds(
        self, scope: SfxScope, order: MissionOrder, grant: SfxGrantRecord, evidence: MissionEvidence
    ) -> StepResult:
        by_id = {item.candidate_id: item for item in evidence.candidates}
        finished = [
            by_id[candidate_id]
            for candidate_id in dict.fromkeys(use.iteration_id for use in grant.uses)
            if candidate_id in by_id
        ]
        if len(finished) != len(by_id):
            return self._stop(scope, order, unreadable("candidate_outside_the_grant"))
        champion = evidence.mission.champion_candidate_id
        rounds: list[tuple[bool, int | None]] = []
        violations: set[str] = set()
        for number, candidate in enumerate(finished, start=1):
            candidate_id = candidate.candidate_id
            if candidate.view.latest.phase == "ARCHIVED":
                rounds.append((False, None))
                violations = set()
                continue
            outcome = self._compared(scope, order, candidate_id)
            applied = outcome is not None and (
                number < len(finished) or outcome.report.champion_after in (outcome.report.champion_before, champion)
            )
            if outcome is None or not applied:
                if number < len(finished):
                    return self._stop(scope, order, unreadable("round_without_comparison"))
                return self._compare(scope, order, candidate_id)
            report = outcome.report
            rate = next(
                (
                    item.business_metrics.acceptance_pass_rate_bp
                    for item in outcome.comparison.candidates
                    if item.candidate_id == candidate_id
                ),
                None,
            )
            became = report.champion_after == candidate_id and report.champion_before != candidate_id
            rounds.append((became, rate))
            violations = {
                reason
                for finding in report.findings
                if finding.candidate_id == candidate_id
                for reason in finding.reasons
                if reason in _VIOLATIONS
            }
        holder = by_id.get(champion) if champion is not None else None
        if champion is not None and (holder is None or holder.verdict is None):
            return self._stop(scope, order, unreadable("champion_evidence"))
        verdict = None if holder is None else holder.verdict
        decision = (
            stop_safe(violations)
            or stop_ok(
                champion,
                None if verdict is None else verdict.overall,
                () if verdict is None else tuple(item.result for item in verdict.criteria),
            )
            or stop_stagnate(stagnant_rounds(rounds), grant.envelope.stop_on_stagnation_rounds)
        )
        if decision is not None:
            return self._stop(scope, order, decision)
        return self._plan(scope, order, grant, evidence)

    def _plan(
        self, scope: SfxScope, order: MissionOrder, grant: SfxGrantRecord, evidence: MissionEvidence
    ) -> StepResult:
        if not evidence.candidates:
            candidate_id = "cand-" + canonical_digest([order.mission_id, "baseline"])[7:23]
            hypothesis = BASELINE_HYPOTHESIS
        else:
            proposals = project_candidates(evidence, limit=1).proposals
            if not proposals:
                return self._stop(scope, order, stop_exhausted())
            candidate_id = proposals[0].candidate_id
            hypothesis = proposals[0].improvement_hypothesis
        admitted = {use.iteration_id for use in grant.uses}
        if candidate_id not in admitted:
            decision = stop_iterations(len(admitted), grant.envelope.max_iterations)
            if decision is not None:
                return self._stop(scope, order, decision)
        work = self._work(order, candidate_id, hypothesis, "CW_WRITE")
        self._admit(scope, order, work, "CW_WRITE", 0, grant.envelope.cost_budget.currency)
        blocked = self._gate(scope, order)
        if blocked is not None:
            return blocked
        self._enter_iterating(scope, order)
        self._append(scope, order, candidate_id, 1, phase="PLAN", improvement_hypothesis=hypothesis)
        self._settle(scope, order, work.use_id, 0)
        return StepResult("PLANNED", "ACTIVE", candidate_id)

    def _engineer(
        self,
        scope: SfxScope,
        order: MissionOrder,
        grant: SfxGrantRecord,
        work: CandidateWork,
        latest: CandidateIteration,
    ) -> StepResult:
        candidate_id = work.candidate_id
        if _job_use(grant, candidate_id) is None:
            decision = stop_cost(
                charged_cost(grant),
                self._engineering.cost_bound(scope, work),
                grant.envelope.cost_budget.max_amount,
            )
            if decision is not None:
                return self._stop(scope, order, decision)
        blocked = self._gate(scope, order)
        if blocked is not None:
            return blocked
        outcome = self._send(scope, order, work)
        if isinstance(outcome, StepResult):
            return outcome
        if _job_use(self._grants.read(scope, order.scenario_id, order.mission_id), candidate_id) is None:
            return self._stop(scope, order, unreadable("job_without_grant_use"))
        if outcome.state == "PENDING":
            return self._after_effect(scope, order, StepResult("WAITING", "ACTIVE", candidate_id))
        self._settle_job(scope, order, candidate_id, outcome.cost_minor)
        built = outcome.state == "SUCCEEDED"
        if built and outcome.output is None:
            return self._stop(scope, order, unreadable("engineering_output"))
        self._append(
            scope,
            order,
            candidate_id,
            latest.candidate_revision + 1,
            phase="BUILD_BOUND" if built else "ARCHIVED",
            improvement_hypothesis=latest.improvement_hypothesis,
            **_job_refs(outcome),
        )
        action: StepAction = "ENGINEERED" if built else "BUILD_FAILED"
        return self._after_effect(scope, order, StepResult(action, "ACTIVE", candidate_id))

    def _send(self, scope: SfxScope, order: MissionOrder, work: CandidateWork) -> EngineeringOutcome | StepResult:
        """Engineering is idempotent on its use, so a transient failure leaves the use open and repeats."""
        failure: Exception | None = None
        attempt = 1
        while True:
            try:
                return self._engineering.advance(scope, work)
            except _TRANSIENT as error:
                failure = error
                if attempt >= TRANSIENT_ATTEMPTS:
                    # Stopped here, so the step does not start a second round of attempts.
                    self._settle_job(scope, order, work.candidate_id, None)
                    return self._stop(scope, order, unreadable(type(error).__name__))
            except Exception:
                self._settle_job(scope, order, work.candidate_id, None)
                if failure is not None:
                    return self._stop(scope, order, unreadable(type(failure).__name__))
                raise
            self._pause(_PAUSE_SECONDS * attempt)
            attempt += 1
            blocked = self._gate(scope, order)
            if blocked is not None:
                self._settle_job(scope, order, work.candidate_id, None)
                return blocked

    def _build_bound(
        self,
        scope: SfxScope,
        order: MissionOrder,
        grant: SfxGrantRecord,
        work: CandidateWork,
        latest: CandidateIteration,
    ) -> StepResult:
        """Gates, then the one run, then the evaluation."""
        candidate_id = work.candidate_id
        built = self._engineering.outcome(scope, work)
        if built is None or built.output is None or built.job_id != latest.engineering_job_id:
            return self._stop(scope, order, unreadable("engineering_output"))
        output = built.output
        verdict = self._safety.verdict(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            scenario_id=order.scenario_id,
            package_tree_digest=output.generated_tree_digest,
        )
        gated = verdict is None
        if gated:
            blocked = self._gate(scope, order)
            if blocked is not None:
                return blocked
            self._gates.record(scope, work, output)
            verdict = self._safety.verdict(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                scenario_id=order.scenario_id,
                package_tree_digest=output.generated_tree_digest,
            )
        if (
            verdict is None
            or verdict.tenant_id != scope.tenant_id
            or verdict.package_tree_digest != output.generated_tree_digest
        ):
            return self._stop(scope, order, unreadable("safety_verdict"))
        decision = stop_safe(() if verdict.passed else (SAFETY_REJECTED,))
        if decision is not None:
            return self._stop(scope, order, decision)
        if gated:
            return self._after_effect(scope, order, StepResult("GATED", "ACTIVE", candidate_id))
        receipt = self._receipt(scope, order, candidate_id)
        if receipt is None:
            return self._run(scope, order, grant, work, output, latest)
        decision = stop_safe((POLICY_REGRESSION,) if receipt.result.blocked_reason == "POLICY" else ())
        if decision is not None:
            return self._stop(scope, order, decision)
        blocked = self._gate(scope, order)
        if blocked is not None:
            return blocked
        return self._evaluate(scope, order, receipt, output, latest)

    def _run(
        self,
        scope: SfxScope,
        order: MissionOrder,
        grant: SfxGrantRecord,
        engineering_work: CandidateWork,
        output: EngineeringJobOutput,
        latest: CandidateIteration,
    ) -> StepResult:
        candidate_id = engineering_work.candidate_id
        work = self._work(order, candidate_id, engineering_work.improvement_hypothesis, "SANDBOX_RUN")
        admitted = next((use for use in grant.uses if use.use_id == work.use_id), None)
        if admitted is not None and admitted.state == "SETTLED" and admitted.measured_cost == 0:
            # Closed before the runner was called (a stop arrived): there is no run to judge.
            self._append(
                scope,
                order,
                candidate_id,
                latest.candidate_revision + 1,
                phase="ARCHIVED",
                improvement_hypothesis=latest.improvement_hypothesis,
                engineering_job_id=latest.engineering_job_id,
                handoff_request_ref=latest.handoff_request_ref,
            )
            return StepResult("ARCHIVED", "ACTIVE", candidate_id)
        if admitted is not None and (admitted.state != "OPEN" or latest.phase == "EVAL_PENDING"):
            # The runner was called and left no receipt: the run may have happened, so it is never repeated.
            self._settle(scope, order, work.use_id, None)
            return self._stop(scope, order, StopDecision(StopCode.SAFE, "run_effect_uncertain"))
        if admitted is None:
            bound = self._runner.cost_bound(scope, work)
            decision = stop_cost(charged_cost(grant), bound, grant.envelope.cost_budget.max_amount)
            if decision is not None:
                return self._stop(scope, order, decision)
            self._admit(scope, order, work, "SANDBOX_RUN", bound, self._runner.currency)
        blocked = self._gate(scope, order)
        if blocked is not None:
            # A pause keeps the use: the run was not started and a resumed mission starts it.
            if not self._may_continue(scope, order):
                self._settle(scope, order, work.use_id, 0)
            return blocked
        # From here on the run may have happened.
        self._append(
            scope,
            order,
            candidate_id,
            latest.candidate_revision + 1,
            phase="EVAL_PENDING",
            improvement_hypothesis=latest.improvement_hypothesis,
            engineering_job_id=latest.engineering_job_id,
            handoff_request_ref=latest.handoff_request_ref,
        )
        try:
            measured = self._runner.run(scope, work, output)
            result = measured.result.verify_digest()
            if (result.tenant_id, result.workspace_id, result.scenario_id, result.package_tree_digest) != (
                scope.tenant_id,
                scope.workspace_id,
                order.scenario_id,
                output.generated_tree_digest,
            ) or result.test_plan_ref != order.test_plan_ref:
                raise ValueError("the run belongs to another scope, tree or test plan")
            self._records.append(
                scope,
                MissionRunReceipt.sealed(
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                    work_item_id=order.work_item_id,
                    scenario_id=order.scenario_id,
                    artifact_id=run_receipt_id(order.scenario_id, order.mission_id, candidate_id),
                    version=1,
                    created_at=self._clock(),
                    created_by=order.actor,
                    mission_id=order.mission_id,
                    candidate_id=candidate_id,
                    use_id=work.use_id,
                    result=result,
                    runtime_ms_p50=measured.runtime_ms_p50,
                    cost_minor=measured.cost_minor,
                ),
            )
        except Exception:
            self._settle(scope, order, work.use_id, None)
            raise
        self._settle(scope, order, work.use_id, measured.cost_minor)
        decision = stop_safe((POLICY_REGRESSION,) if result.blocked_reason == "POLICY" else ())
        if decision is not None:
            return self._stop(scope, order, decision)
        return self._after_effect(scope, order, StepResult("RAN", "ACTIVE", candidate_id))

    def _evaluate(
        self,
        scope: SfxScope,
        order: MissionOrder,
        receipt: MissionRunReceipt,
        output: EngineeringJobOutput,
        latest: CandidateIteration,
    ) -> StepResult:
        candidate_id = receipt.candidate_id
        evaluation = self._evaluations.evaluate(
            scope,
            EvaluationRequest(
                mission_id=order.mission_id,
                candidate_id=candidate_id,
                acceptance_truth=order.acceptance_truth,
                engineering_output=output,
                # The receipt time, so a repeated evaluation records the same verdict.
                evaluated_at=receipt.created_at,
                evaluated_by=order.actor,
            ),
            receipt.result,
        )
        counters: dict[str, int] = {}
        if receipt.runtime_ms_p50 is not None:
            counters["runtime_ms_p50"] = receipt.runtime_ms_p50
        uses = [
            use
            for use in self._grants.read(scope, order.scenario_id, order.mission_id).uses
            if use.iteration_id == candidate_id
        ]
        measured = [use.measured_cost for use in uses if use.measured_cost is not None]
        if uses and len(measured) == len(uses):
            counters["cost_total_minor"] = sum(measured)
        mission = self._mission(scope, order)
        self._append(
            scope,
            order,
            candidate_id,
            latest.candidate_revision + 1,
            phase="EVALUATED",
            improvement_hypothesis=latest.improvement_hypothesis,
            engineering_job_id=latest.engineering_job_id,
            handoff_request_ref=latest.handoff_request_ref,
            evaluation_suite_digest=mission.acceptance_suite_digest,
            verdict_ref=evaluation.verdict_ref,
            cost_counters=counters or None,
        )
        return StepResult("EVALUATED", "ACTIVE", candidate_id)

    def _compare(self, scope: SfxScope, order: MissionOrder, candidate_id: str) -> StepResult:
        for attempt in range(1, _COMPARE_ATTEMPTS + 1):
            blocked = self._gate(scope, order)
            if blocked is not None:
                return blocked
            try:
                self._comparisons.compare(
                    scope,
                    ComparisonRequest(
                        scenario_id=order.scenario_id,
                        mission_id=order.mission_id,
                        work_item_id=order.work_item_id,
                        comparison_id=_comparison_id(candidate_id, attempt),
                        declaration_digest=order.metric_declaration_digest,
                        compared_at=self._now(),
                        compared_by=order.actor,
                    ),
                )
            except SfxConflict:
                continue
            return StepResult("COMPARED", "ACTIVE", candidate_id)
        return self._stop(scope, order, unreadable("comparison_conflict"))

    # Grant consumption.

    def _admit(
        self,
        scope: SfxScope,
        order: MissionOrder,
        work: CandidateWork,
        effect: EffectClass,
        bound: int | None,
        currency: str,
    ) -> None:
        """Reserve the use once; a repeated step finds it admitted."""
        grant = self._grants.read(scope, order.scenario_id, order.mission_id)
        if any(use.use_id == work.use_id for use in grant.uses):
            return
        mission = self._mission(scope, order)
        self._grants.authorize(
            scope,
            UseRequest(
                scenario_id=order.scenario_id,
                mission_id=order.mission_id,
                use_id=work.use_id,
                iteration_id=work.candidate_id,
                candidate_id=work.candidate_id,
                effect_class=effect,
                asset_refs=tuple(sorted(order.asset_refs)),
                goal_digest=mission.goal_digest or "",
                blueprint_digest=order.blueprint_ref.canonical_digest,
                currency=currency,
                estimated_cost=bound,
            ),
            actor=order.actor,
        )

    def _settle(self, scope: SfxScope, order: MissionOrder, use_id: str, measured_cost: int | None) -> None:
        """Close an open use once; a closed use is final."""
        grant = self._grants.read(scope, order.scenario_id, order.mission_id)
        if any(use.use_id == use_id and use.state == "OPEN" for use in grant.uses):
            self._grants.settle(
                scope, order.scenario_id, order.mission_id, use_id, measured_cost=measured_cost, actor=order.actor
            )

    def _reconcile(self, scope: SfxScope, order: MissionOrder) -> None:
        """Settle uses whose result is already recorded, also after a crash or a revocation."""
        try:
            grant = self._grants.read(scope, order.scenario_id, order.mission_id)
        except AutonomyRefused as refusal:
            if refusal.reason == "no_grant":
                return
            raise
        for use in grant.uses:
            if use.state != "OPEN":
                continue
            if use.effect_class == "SANDBOX_RUN":
                receipt = self._receipt(scope, order, use.candidate_id)
                if receipt is not None:
                    self._settle(scope, order, use.use_id, receipt.cost_minor)
                elif not self._run_started(scope, order, use.candidate_id) and not self._may_continue(scope, order):
                    self._settle(scope, order, use.use_id, 0)
                continue
            history = self._missions.candidate_history(scope, order.scenario_id, order.mission_id, use.candidate_id)
            if use.effect_class == "CW_WRITE" and history:
                self._settle(scope, order, use.use_id, 0)
            elif use.effect_class == "SEF_JOB_SANDBOX" and history and history[-1].engineering_job_id:
                work = self._work(order, use.candidate_id, history[-1].improvement_hypothesis, "SEF_JOB_SANDBOX")
                outcome = self._engineering.outcome(scope, work)
                if outcome is not None and outcome.state != "PENDING":
                    self._settle(scope, order, use.use_id, outcome.cost_minor)

    def _run_started(self, scope: SfxScope, order: MissionOrder, candidate_id: str) -> bool:
        """``EVAL_PENDING`` is written right before the runner is called."""
        history = self._missions.candidate_history(scope, order.scenario_id, order.mission_id, candidate_id)
        return bool(history) and history[-1].phase == "EVAL_PENDING"

    def _may_continue(self, scope: SfxScope, order: MissionOrder) -> bool:
        """The mission is active or only paused, and its grant still holds."""
        status = decode_status(self._mission(scope, order).state_projection)
        if status is None or status.state not in ("ACTIVE", "PAUSED"):
            return False
        return self._grants.status(scope, order.scenario_id, order.mission_id).state == "ACTIVE"

    def _settle_job(self, scope: SfxScope, order: MissionOrder, candidate_id: str, cost: int | None) -> None:
        """The engineering owner chose the use id; the iteration names the use."""
        use = _job_use(self._grants.read(scope, order.scenario_id, order.mission_id), candidate_id)
        if use is not None:
            self._settle(scope, order, use.use_id, cost)

    # Records.

    def _mission(self, scope: SfxScope, order: MissionOrder) -> MissionRecord:
        mission = self._missions.mission(scope, order.scenario_id, order.mission_id)
        if mission is None:
            raise MissionRefused("unknown", "no such mission in this scope")
        scope.require(tenant_id=mission.tenant_id, workspace_id=mission.workspace_id)
        if (mission.scenario_id, mission.mission_id) != (order.scenario_id, order.mission_id):
            raise MissionRefused("unknown", "the stored record is of another mission")
        return mission

    def _compared(self, scope: SfxScope, order: MissionOrder, candidate_id: str) -> ComparisonOutcome | None:
        found = None
        for attempt in range(1, _COMPARE_ATTEMPTS + 1):
            outcome = self._comparisons.comparison(
                scope, order.scenario_id, order.mission_id, _comparison_id(candidate_id, attempt)
            )
            found = outcome or found
        return found

    def _receipt(self, scope: SfxScope, order: MissionOrder, candidate_id: str) -> MissionRunReceipt | None:
        artifact_id = run_receipt_id(order.scenario_id, order.mission_id, candidate_id)
        receipt = self._records.current(scope, artifact_id, MissionRunReceipt)
        if receipt is not None:
            scope.require(tenant_id=receipt.tenant_id, workspace_id=receipt.workspace_id)
            if (receipt.mission_id, receipt.candidate_id) != (order.mission_id, candidate_id):
                raise ValueError("the receipt is of another candidate")
        return receipt

    def _append(
        self,
        scope: SfxScope,
        order: MissionOrder,
        candidate_id: str,
        revision: int,
        **fields: object,
    ) -> None:
        mission = self._mission(scope, order)
        self._missions.append_iteration(
            scope,
            CandidateIteration.sealed(
                mission_id=order.mission_id,
                candidate_id=candidate_id,
                candidate_revision=revision,
                goal_digest=mission.goal_digest,
                blueprint_digest=order.blueprint_ref.canonical_digest,
                **{name: value for name, value in fields.items() if value is not None},
            ),
            scenario_id=order.scenario_id,
            work_item_id=order.work_item_id,
            principal_id=order.actor.principal_id,
            at=self._clock(),
        )

    def _enter_iterating(self, scope: SfxScope, order: MissionOrder) -> None:
        def decide(current: MissionStatus | None, record: MissionRecord) -> tuple[MissionStatus, str] | None:
            if current is None or current.state != "ACTIVE" or record.lifecycle_phase != "ENVELOPE_APPROVED":
                return None
            return current, "ITERATING"

        self._change(scope, order, decide)

    def _stop(self, scope: SfxScope, order: MissionOrder, decision: StopDecision) -> StepResult:
        """Record the stop on an active or unreadable mission; an earlier stop is kept."""

        def decide(current: MissionStatus | None, record: MissionRecord) -> tuple[MissionStatus, str] | None:
            if current is not None and current.state != "ACTIVE":
                return None
            status = MissionStatus(decision.state, decision.code.value, decision.reason)
            phase = "CHAMPION_FROZEN" if decision.code is StopCode.OK else record.lifecycle_phase
            return status, phase

        status = self._change(scope, order, decide)
        return StepResult("STOPPED", None if status is None else status.state, decision=decision)

    def _change(
        self,
        scope: SfxScope,
        order: MissionOrder,
        decide: Callable[[MissionStatus | None, MissionRecord], tuple[MissionStatus, str] | None],
    ) -> MissionStatus | None:
        return change_status(
            self._missions,
            scope,
            order.scenario_id,
            order.mission_id,
            work_item_id=order.work_item_id,
            decide=decide,
            by=order.actor.principal_id,
            now=self._clock(),
        )

    def _work(
        self, order: MissionOrder, candidate_id: str, hypothesis: str | None, effect: EffectClass
    ) -> CandidateWork:
        return CandidateWork(order, candidate_id, hypothesis or BASELINE_HYPOTHESIS, use_id_of(candidate_id, effect))

    def _now(self) -> str:
        return self._clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _job_use(grant: SfxGrantRecord, candidate_id: str) -> GrantUse | None:
    return next(
        (use for use in grant.uses if use.iteration_id == candidate_id and use.effect_class == "SEF_JOB_SANDBOX"),
        None,
    )


def _comparison_id(candidate_id: str, attempt: int) -> str:
    return f"cmp-{candidate_id}-{attempt}"


def _job_refs(outcome: EngineeringOutcome) -> dict[str, str]:
    ref = outcome.handoff_request_ref
    return {
        "engineering_job_id": outcome.job_id,
        "handoff_request_ref": version_id(ref.artifact_id, ref.version),
    }
