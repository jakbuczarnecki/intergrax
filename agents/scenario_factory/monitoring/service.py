# © Artur Czarnecki. All rights reserved.

"""SFP-S11-04: one evaluation of one deployed version; a schedule calls ``evaluate``.

Every condition that is not within its declared limit, including one that cannot be measured, is an
alert record. The same cause is one alert until an evaluation saw the subject within its limit again.
Raising an alert suspends nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime

from ..canonical import canonical_digest
from ..contracts import ArtifactVersionRef, PrincipalRef
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.scope import PRODUCTION_ALERT_KIND, PRODUCTION_EVALUATION_KIND
from .contracts import (
    SAMPLE_SUBJECT,
    AlertCause,
    ProductionAlert,
    ProductionEvaluationRecord,
    ProductionIndicatorPlan,
)
from .errors import MonitoringRefused
from .independence import require_independent
from .measure import evaluate_samples, measure_indicator
from .plan import lab_deployment, plan_artifact_id
from .ports import IndicatorSource, SampleEvaluator, SampleSource

#: subject, cause, when the condition began (if measured), evidence digests.
Finding = tuple[str, AlertCause, datetime | None, tuple[str, ...]]


def evaluation_artifact_id(scenario_id: str, deployment_id: str) -> str:
    return sfx_artifact_id(scenario_id, PRODUCTION_EVALUATION_KIND, deployment_id)


def alert_artifact_id(plan: ProductionIndicatorPlan, subject: str, cause: AlertCause) -> str:
    part = canonical_digest([plan.deployment_id, plan.package.package_checksum, subject, cause])
    return sfx_artifact_id(plan.scenario_id, PRODUCTION_ALERT_KIND, part.removeprefix("sha256:"))


class ProductionMonitor:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        indicators: IndicatorSource,
        samples: SampleSource,
        evaluator: SampleEvaluator,
        clock: Callable[[], datetime],
    ) -> None:
        self._records = records
        self._indicators = indicators
        self._samples = samples
        self._evaluator = evaluator
        self._clock = clock

    def evaluate(
        self, scope: SfxScope, scenario_id: str, deployment_id: str, *, actor: PrincipalRef
    ) -> ProductionEvaluationRecord:
        deployment = lab_deployment(self._records, scope, scenario_id, deployment_id)
        plan_id = plan_artifact_id(scenario_id, deployment_id)
        plan = self._records.current(scope, plan_id, ProductionIndicatorPlan)
        if plan is None or plan.package != deployment.package:
            raise MonitoringRefused(
                "sfx.monitoring.no_plan",
                f"deployment {deployment_id} has no declared limits for the deployed version; declare them",
            )
        require_independent(self._records, scope, deployment, plan, self._evaluator.identity)
        now = self._clock()
        results = []
        findings: list[Finding] = []
        for indicator in plan.indicators:
            result, began = measure_indicator(self._indicators, deployment, indicator, now)
            results.append(result)
            if result.status != "WITHIN":
                evidence = () if result.evidence_digest is None else (result.evidence_digest,)
                findings.append((result.indicator_id, result.status, began, evidence))
        sample = evaluate_samples(self._samples, self._evaluator, deployment, plan.sampling)
        if sample.status != "WITHIN":
            judged = tuple(item.evidence_digest for item in sample.judgements if item.evidence_digest is not None)
            findings.append((SAMPLE_SUBJECT, sample.status, None, judged))
        record_id = evaluation_artifact_id(scenario_id, deployment_id)
        history = self._records.history(scope, record_id, ProductionEvaluationRecord)
        alerts = self._alerts(scope, plan, findings, history, now, actor)
        record = ProductionEvaluationRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=plan.work_item_id,
            scenario_id=scenario_id,
            artifact_id=record_id,
            version=len(history) + 1,
            created_at=now,
            created_by=actor,
            deployment_id=deployment_id,
            package=deployment.package,
            plan_ref=plan.artifact_ref(),
            environment_class="LAB",
            data_origin="SYNTHETIC",
            production_proof="NONE",
            indicators=tuple(results),
            sample=sample,
            alert_refs=alerts,
        )
        self._records.append_envelope(scope, record)
        return record

    def _alerts(
        self,
        scope: SfxScope,
        plan: ProductionIndicatorPlan,
        findings: Iterable[Finding],
        history: tuple[ProductionEvaluationRecord, ...],
        now: datetime,
        actor: PrincipalRef,
    ) -> tuple[ArtifactVersionRef, ...]:
        return tuple(
            self._alert(scope, plan, finding, history, now, actor).artifact_ref()
            for finding in sorted(findings, key=lambda item: (item[0], item[1]))
        )

    def _alert(
        self,
        scope: SfxScope,
        plan: ProductionIndicatorPlan,
        finding: Finding,
        history: tuple[ProductionEvaluationRecord, ...],
        now: datetime,
        actor: PrincipalRef,
    ) -> ProductionAlert:
        subject, cause, began, evidence = finding
        artifact_id = alert_artifact_id(plan, subject, cause)
        current = self._records.current(scope, artifact_id, ProductionAlert)
        if current is not None and not _recovered_since(history, subject, current):
            return current
        delay = None if began is None else max(0, int((now - began).total_seconds()))
        alert = ProductionAlert.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=plan.work_item_id,
            scenario_id=plan.scenario_id,
            artifact_id=artifact_id,
            version=1 if current is None else current.version + 1,
            created_at=now,
            created_by=actor,
            deployment_id=plan.deployment_id,
            package=plan.package,
            plan_ref=plan.artifact_ref(),
            subject=subject,
            cause=cause,
            condition_began_at=began,
            detection_seconds=delay,
            detect_within_seconds=plan.detect_within_seconds,
            within_declared_time=None if delay is None else delay <= plan.detect_within_seconds,
            evidence_digests=tuple(sorted(set(evidence))),
        )
        try:
            self._records.append_envelope(scope, alert)
        except SfxConflict:
            raised = self._records.current(scope, artifact_id, ProductionAlert)
            if raised is None:
                raise
            return raised
        return alert


def _recovered_since(history: tuple[ProductionEvaluationRecord, ...], subject: str, alert: ProductionAlert) -> bool:
    raised = datetime.fromisoformat(alert.created_at)
    return any(
        datetime.fromisoformat(record.created_at) > raised
        and (
            (subject == SAMPLE_SUBJECT and record.sample.status == "WITHIN")
            or any(item.indicator_id == subject and item.status == "WITHIN" for item in record.indicators)
        )
        for record in history
    )
