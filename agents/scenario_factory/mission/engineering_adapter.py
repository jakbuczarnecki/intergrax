# © Artur Czarnecki. All rights reserved.

"""``CandidateEngineering`` over the delegated submit path and the SEF-X job read.

One handoff request is persisted per candidate and one job is submitted for it. Once the grant
use of a job is reserved a send may have happened, so nothing is submitted again. A state or a
delivery that cannot be read stays ``PENDING``, and no job cost is reported: SEF-X publishes none.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from ..autonomy import AutonomyGrantService, AutonomyRefused, SfxGrantRecord
from ..canonical import canonical_digest, parse_json_strict
from ..contracts import (
    BusinessScenarioSpecification,
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SefIntentDraft,
    SefJobRef,
)
from ..engineering.agentic import SefEngineeringClient, SubmissionLedger, job_state_for_sef_state
from ..engineering.delegated import DelegatedEngineeringAdapter, DelegatedUse, GrantRefused
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from .errors import MissionRefused
from .pinned import read_pinned
from .ports import BASELINE_HYPOTHESIS, CandidateBuildRecords, CandidateTrees, CandidateWork, EngineeringOutcome

_HANDOFF_KIND = "mission_handoff"


class DelegatedCandidateEngineering:
    """Off by default: it acts only through an adapter that the composition enabled."""

    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        grants: AutonomyGrantService,
        adapter: DelegatedEngineeringAdapter,
        ledger: SubmissionLedger,
        currency: str,
        builds: CandidateBuildRecords,
        client: SefEngineeringClient | None = None,
        trees: CandidateTrees | None = None,
        cost_bound_minor: int | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._records = records
        self._grants = grants
        self._adapter = adapter
        self._ledger = ledger
        self._currency = currency
        self._builds = builds
        self._client = client
        self._trees = trees
        self._cost_bound = cost_bound_minor
        self._clock = clock

    @property
    def currency(self) -> str:
        return self._currency

    def cost_bound(self, scope: SfxScope, work: CandidateWork) -> int | None:
        return self._cost_bound

    def advance(self, scope: SfxScope, work: CandidateWork) -> EngineeringOutcome:
        try:
            return self._advance(scope, work)
        except GrantRefused as refusal:
            if refusal.reason is None:
                raise
            # The refusal of the grant owner, so the mission stops for the reason it gave.
            raise AutonomyRefused(refusal.reason, "the grant does not cover this submit") from refusal

    def _advance(self, scope: SfxScope, work: CandidateWork) -> EngineeringOutcome:
        order = work.order
        grant = self._grants.read(scope, order.scenario_id, order.mission_id)
        reserved = _job_reserved(grant, work.candidate_id)
        request = self._request(scope, work)
        if request is not None:
            job = self._job(scope, request)
            if job is not None:
                return self._read(scope, work, request, job)
        if reserved:
            raise MissionRefused("job_unknown", "a job may have been sent; nothing is submitted again")
        approval_ref = grant.envelope.approval_ref
        blueprint = read_pinned(self._records, scope, order.blueprint_ref, ScenarioBlueprint)
        specification = read_pinned(self._records, scope, blueprint.specification_ref, BusinessScenarioSpecification)
        test_plan = read_pinned(self._records, scope, order.test_plan_ref, ScenarioTestPlan)
        draft = self._adapter.prepare_delegated_draft(
            tenant_id=scope.tenant_id,
            mission_id=order.mission_id,
            candidate_id=work.candidate_id,
            approval_ref=approval_ref,
            blueprint=blueprint,
            specification=specification,
            test_plan=test_plan,
        )
        _require_hypothesis(work, draft)
        if request is None:
            request = self._persist(scope, work, blueprint, approval_ref, draft)
        job = self._adapter.submit_delegated(
            tenant_id=scope.tenant_id,
            mission_id=order.mission_id,
            candidate_id=work.candidate_id,
            request=request,
            blueprint=blueprint,
            specification=specification,
            test_plan=test_plan,
            use=DelegatedUse(
                iteration_id=work.candidate_id,
                asset_refs=tuple(sorted(order.asset_refs)),
                currency=self._currency,
                estimated_cost=self._cost_bound,
            ),
        )
        return self._read(scope, work, request, job)

    def outcome(self, scope: SfxScope, work: CandidateWork) -> EngineeringOutcome | None:
        request = self._request(scope, work)
        if request is None:
            return None
        job = self._job(scope, request)
        return None if job is None else self._read(scope, work, request, job)

    def _request(self, scope: SfxScope, work: CandidateWork) -> EngineeringHandoffRequest | None:
        return self._records.current(scope, _request_id(work), EngineeringHandoffRequest)

    def _persist(
        self,
        scope: SfxScope,
        work: CandidateWork,
        blueprint: ScenarioBlueprint,
        approval_ref: str,
        draft: SefIntentDraft,
    ) -> EngineeringHandoffRequest:
        request = EngineeringHandoffRequest.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work.order.work_item_id,
            scenario_id=work.order.scenario_id,
            artifact_id=_request_id(work),
            version=1,
            created_at=self._clock().isoformat(),
            created_by=work.order.actor,
            schema_version="sfx.engineering_handoff_request.v1",
            blueprint_ref=blueprint.artifact_ref(),
            blueprint_digest=blueprint.canonical_digest,
            approval_ref=approval_ref,
            mode="AGENTIC_ENGINEERING",
            workspace_path=blueprint.workspace_path,
            sef_intent_draft=draft,
        )
        try:
            self._records.append_envelope(scope, request)
        except SfxConflict:
            stored = self._request(scope, work)
            if stored is None:
                raise
            return stored
        return request

    def _job(self, scope: SfxScope, request: EngineeringHandoffRequest) -> SefJobRef | None:
        """The recorded or recoverable job of the persisted request; reading sends nothing."""
        draft = request.sef_intent_draft
        if draft is None:
            raise MissionRefused("job_unknown", "the handoff request holds no draft")
        record = self._ledger.get(tenant_id=scope.tenant_id, intent_id=draft.intent_id)
        if record is None:
            return None
        if (record.path, record.draft_digest) != ("DELEGATED", canonical_digest(draft)):
            raise MissionRefused("job_unknown", "the recorded submission is of another draft or path")
        if record.job is not None or self._client is None:
            return record.job
        return self._client.find_job(tenant_id=scope.tenant_id, intent_id=draft.intent_id)

    def _read(
        self, scope: SfxScope, work: CandidateWork, request: EngineeringHandoffRequest, job: SefJobRef
    ) -> EngineeringOutcome:
        def outcome(state: str, output: EngineeringJobOutput | None = None) -> EngineeringOutcome:
            if state != "PENDING":
                self._builds.settled(scope, request, job, output, work.order.actor)
            return EngineeringOutcome(
                state=state,  # type: ignore[arg-type]
                job_id=job.job_id,
                handoff_request_ref=request.artifact_ref(),
                output=output,
                cost_minor=None,
            )

        self._builds.submitted(scope, request, job, work.order.actor)
        if self._client is None:
            return outcome("PENDING")
        view = self._client.read_delivery(tenant_id=scope.tenant_id, job_id=job.job_id)
        if view is None or view.execution is None:
            return outcome("PENDING")
        if (view.execution.job_id, view.execution.intent_id) != (job.job_id, job.intent_id):
            raise MissionRefused("job_unknown", "SEF-X answered with another job")
        mapped = job_state_for_sef_state(view.execution.state)
        if mapped is not None:
            return outcome("FAILED" if mapped == "FAILED" else "PENDING")
        tree = None if self._trees is None else self._trees.tree(scope, work)
        if tree is None:
            return outcome("PENDING")
        verification = self._adapter.verify_delivery(
            tenant_id=scope.tenant_id,
            request=request,
            blueprint=read_pinned(self._records, scope, work.order.blueprint_ref, ScenarioBlueprint),
            delivered_root=tree.root,
        )
        if not verification.verified or verification.output is None:
            return outcome("PENDING")
        return outcome("SUCCEEDED", verification.output)


def _request_id(work: CandidateWork) -> str:
    key = canonical_digest([work.order.mission_id, work.candidate_id]).removeprefix("sha256:")
    return sfx_artifact_id(work.order.scenario_id, _HANDOFF_KIND, key)


def _job_reserved(grant: SfxGrantRecord, candidate_id: str) -> bool:
    return any(use.iteration_id == candidate_id and use.effect_class == "SEF_JOB_SANDBOX" for use in grant.uses)


def _require_hypothesis(work: CandidateWork, draft: SefIntentDraft) -> None:
    """A candidate whose improvement the job would not be told about is not built."""
    hypothesis = work.improvement_hypothesis
    if hypothesis != BASELINE_HYPOTHESIS and _stated_hypothesis(draft) != hypothesis:
        raise MissionRefused("hypothesis_not_carried", "the derived intent does not state the improvement hypothesis")


def _stated_hypothesis(draft: SefIntentDraft) -> object:
    """The hypothesis field of the delegation block, or ``None`` when the draft states none."""
    try:
        body = parse_json_strict(draft.text_untrusted.encode("utf-8"))
    except ValueError:
        return None
    block = body.get("delegation") if isinstance(body, dict) else None
    return block.get("improvement_hypothesis") if isinstance(block, dict) else None
