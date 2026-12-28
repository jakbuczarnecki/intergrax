# © Artur Czarnecki. All rights reserved.

"""Schema drift classification of REF-2 through the platform external contract compatibility
contracts (Integrations owner). Only the pure fixture evaluator is defined here.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from agents.scenario_factory.canonical import canonical_digest
from intergrax.integrations.contracts.external_contract_compatibility import (
    DimensionCompatibilityStatus,
    ExternalContractAssessmentWindow,
    ExternalContractCompatibilityAssessment,
    ExternalContractCompatibilityAssessmentRequest,
    ExternalContractCompatibilityDimension,
    ExternalContractCompatibilityEvaluationContext,
    ExternalContractCompatibilityEvidence,
    ExternalContractCompatibilityExpectation,
    ExternalContractCompatibilityFinding,
    ExternalContractCompatibilityReasonCode,
    ExternalContractCompatibilitySubject,
    ExternalContractEvidenceAuthority,
    ExternalContractPin,
    ExternalContractSchemaEvidenceFact,
    SchemaValidationStatus,
)
from intergrax.integrations.external_contract_compatibility_service import (
    ExternalContractCompatibilityService,
)

from .schemas import SOURCE_SCHEMA_REF, SOURCE_SCHEMA_V1, V1_SHAPE, shape_of, violations

_EVALUATOR_ID = "ref2.schema_shape"
_ASSESSED_AT = datetime(2026, 1, 1, tzinfo=UTC)


class _ShapeEvaluator:
    """Compatible only when validation passed and the shape fingerprint is the pinned one."""

    evaluator_id = _EVALUATOR_ID
    supported_dimensions = frozenset({ExternalContractCompatibilityDimension.SCHEMA})

    def can_evaluate(
        self,
        expectation: ExternalContractCompatibilityExpectation,
        evidence: tuple[ExternalContractCompatibilityEvidence, ...],
        *,
        dimension: ExternalContractCompatibilityDimension,
    ) -> bool:
        return (
            dimension is ExternalContractCompatibilityDimension.SCHEMA
            and expectation.schema_expectation_ref == SOURCE_SCHEMA_REF
        )

    def evaluate(
        self,
        expectation: ExternalContractCompatibilityExpectation,
        evidence: tuple[ExternalContractCompatibilityEvidence, ...],
        context: ExternalContractCompatibilityEvaluationContext,
    ) -> tuple[ExternalContractCompatibilityFinding, ...]:
        pinned = canonical_digest({"shape": V1_SHAPE})
        findings: list[ExternalContractCompatibilityFinding] = []
        for item in evidence:
            fact = item.fact
            assert isinstance(fact, ExternalContractSchemaEvidenceFact)
            compatible = fact.validation_status is SchemaValidationStatus.PASS and fact.schema_fingerprint == pinned
            findings.append(
                ExternalContractCompatibilityFinding(
                    dimension=context.dimension,
                    status=DimensionCompatibilityStatus.COMPATIBLE
                    if compatible
                    else DimensionCompatibilityStatus.INCOMPATIBLE,
                    reason_code=ExternalContractCompatibilityReasonCode.NONE
                    if compatible
                    else ExternalContractCompatibilityReasonCode.SCHEMA_MISMATCH,
                    evidence_refs=item.evidence_refs,
                    evaluator_id=self.evaluator_id,
                    source_authority=item.authority,
                )
            )
        return tuple(findings)


class _AnyAge:
    """Fixture evidence is produced by the same generator call; age is not under test."""

    def accepts(
        self,
        evidence: ExternalContractCompatibilityEvidence,
        *,
        assessed_at: datetime,
        window: ExternalContractAssessmentWindow,
    ) -> bool:
        return evidence.observed_at <= assessed_at


def assess_event(tenant_id: str, event: Mapping[str, Any]) -> ExternalContractCompatibilityAssessment:
    """Assess one source payload against the pinned v1 contract of the tenant."""
    subject = ExternalContractCompatibilitySubject(
        tenant_id=tenant_id,
        integration_id="ref2_source_a:order_api",
        provider_id="ref2_source_a",
        integration_kind="order_api",
        external_operation_id="list_order_events",
    )
    pin = ExternalContractPin(contract_ref=SOURCE_SCHEMA_REF, contract_version=SOURCE_SCHEMA_V1)
    found = violations(event)
    ref = f"ref2-event:{canonical_digest(dict(event))}"
    evidence = ExternalContractCompatibilityEvidence(
        evidence_id=ref,
        subject=subject,
        observed_contract=ExternalContractPin(
            contract_ref=SOURCE_SCHEMA_REF,
            contract_version=str(event.get("schema_version") or "undeclared"),
        ),
        dimension=ExternalContractCompatibilityDimension.SCHEMA,
        observed_at=_ASSESSED_AT,
        authority=ExternalContractEvidenceAuthority.PROVIDER_ADAPTER,
        evidence_refs=(ref,),
        fact=ExternalContractSchemaEvidenceFact(
            schema_ref=SOURCE_SCHEMA_REF,
            schema_fingerprint=canonical_digest({"shape": shape_of(event)}),
            validation_status=SchemaValidationStatus.FAIL if found else SchemaValidationStatus.PASS,
            violation_codes=found,
        ),
    )
    service = ExternalContractCompatibilityService(evaluators=(_ShapeEvaluator(),), evidence_policy=_AnyAge())
    return service.assess(
        ExternalContractCompatibilityAssessmentRequest(
            assessment_id=f"ref2-assess:{ref}",
            expectation=ExternalContractCompatibilityExpectation(
                expectation_id="ref2.order_event.v1",
                subject=subject,
                expected_contract=pin,
                required_dimensions=frozenset({ExternalContractCompatibilityDimension.SCHEMA}),
                schema_expectation_ref=SOURCE_SCHEMA_REF,
            ),
            evidence=(evidence,),
            assessed_at=_ASSESSED_AT,
            assessment_window=ExternalContractAssessmentWindow(max_age=timedelta(days=1)),
        )
    )
