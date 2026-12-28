# © Artur Czarnecki. All rights reserved.

"""SFX-CON-09, 10, 16, 17: run report, value report, qualification and dossier."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import ConfigDict, SerializerFunctionWrapHandler, model_serializer, model_validator

from .base import (
    ArrayOf,
    ArtifactVersionRef,
    BasisPoints,
    CurrencyCode,
    Digest,
    GitSha,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    PackageIdentity,
    PrincipalRef,
    SfxArtifactRecord,
    SfxContractModel,
    SignedInt,
    Timestamp,
    bounded,
    matching,
    sorted_set,
)

#: A code of the sandbox or the platform. Free text does not fit it, so none can be recorded.
FailureCode = Annotated[str, bounded(200), matching(r"^[a-z0-9][a-z0-9_.]*(: [a-z0-9][a-z0-9_]*)?$")]


class CaseFailure(SfxContractModel):
    """Why the sandbox says a case did not complete."""

    code: FailureCode
    #: The platform's detail code; absent where the platform gave none.
    detail_code: FailureCode | None = None

    @model_serializer(mode="wrap")
    def _omit_no_detail(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if self.detail_code is None:
            data.pop("detail_code", None)
        return data

    @property
    def cause(self) -> str:
        """The most specific code, as one identifier."""
        return self.code if self.detail_code is None else self.detail_code.rsplit(": ", 1)[-1]


class TestResult(SfxContractModel):
    __test__: ClassVar[bool] = False

    test_id: Identifier
    status: Literal["PASS", "FAIL", "SKIPPED", "ERROR"]
    evidence_ref: Identifier | None
    #: Stable codes of why the case did not complete; absent where the sandbox stated none.
    failure: CaseFailure | None = None

    @model_serializer(mode="wrap")
    def _omit_no_failure(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if self.failure is None:
            data.pop("failure", None)
        return data


class RunMeasurements(SfxContractModel):
    latency_p50_ms: NonNegativeInt | None
    latency_p95_ms: NonNegativeInt | None
    throughput_per_minute: NonNegativeInt | None
    tokens_total: NonNegativeInt | None
    cost_minor_units: NonNegativeInt | None
    currency: CurrencyCode | None


class ScenarioRunReport(SfxArtifactRecord):
    """SFX-CON-09. Report of one L2 sandbox run; run facts are referenced."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_run_report.v1"

    schema_version: Literal["sfx.scenario_run_report.v1"]
    blueprint_ref: ArtifactVersionRef
    package: PackageIdentity
    run_id: Identifier
    measurement_sha: GitSha
    authority_level: Literal["L2"]
    environment_profile: Literal["LAB"]
    started_at: Timestamp
    finished_at: Timestamp
    outcome: Literal["SUCCEEDED", "FAILED", "PARTIAL", "ABORTED"]
    test_results: Annotated[ArrayOf[TestResult], sorted_set("test_id")]
    measurements: RunMeasurements
    evidence_refs: Annotated[ArrayOf[Identifier], sorted_set()]
    proof_artifact_path: Annotated[str, matching(r"^\.tmp/proof/sfx/[A-Za-z0-9._-]+/$")]


class Assumption(SfxContractModel):
    assumption_id: Identifier
    statement: Annotated[str, bounded(1000)]
    source: Literal["MEASURED", "OPERATOR_PROVIDED", "ESTIMATED"]


class ValueBaseline(SfxContractModel):
    manual_minutes_per_case: NonNegativeInt
    cases_per_month: NonNegativeInt
    cost_per_hour_minor_units: NonNegativeInt


class ValueProjection(SfxContractModel):
    automated_share_bp: BasisPoints
    run_cost_per_case_minor_units: NonNegativeInt


class ValueEstimate(SfxContractModel):
    savings_per_month_minor_units: SignedInt
    payback_months: Annotated[str, matching(r"^[0-9]+(\.[0-9]{1,2})?$")] | None


class ScenarioValueReport(SfxArtifactRecord):
    """SFX-CON-10. ROI estimate from run reports and stated assumptions."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_value_report.v1"

    schema_version: Literal["sfx.scenario_value_report.v1"]
    run_report_refs: Annotated[
        NonEmptyArrayOf[ArtifactVersionRef],
        sorted_set("artifact_id", "version"),
    ]
    currency: CurrencyCode
    assumptions: Annotated[ArrayOf[Assumption], sorted_set("assumption_id")]
    baseline: ValueBaseline
    projected: ValueProjection
    estimate: ValueEstimate
    basis: Literal["ESTIMATE", "MEASURED"]


QualificationCheckId = Literal[
    "HO-1",
    "HO-2",
    "HO-3",
    "HO-4",
    "HO-5",
    "HO-6",
    "HO-7",
    "ARCHITECTURE_CONFORMANCE",
    "TEST_PLAN",
    "SAST",
    "DEPENDENCY_AUDIT",
    "WORKSPACE_ISOLATION",
    "NETWORK_RESTRICTION",
    "SAFE_TOOLS",
    "NO_SELF_ESCALATION",
]


class QualificationCheck(SfxContractModel):
    check_id: QualificationCheckId
    status: Literal["PASS", "FAIL", "NOT_APPLICABLE", "BLOCKED"]
    evidence_ref: Identifier | None


class ScenarioQualificationRecord(SfxArtifactRecord):
    """SFX-CON-16. Sandbox qualification; certifies nothing for production."""

    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"qualification_level": {"const": "SANDBOX_CERTIFIED"}},
                        "required": ["qualification_level"],
                    },
                    "then": {
                        "properties": {
                            "verifier": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["principal_id", "actor_kind"],
                                "properties": {
                                    "principal_id": {
                                        "type": "string",
                                        "minLength": 1,
                                        "maxLength": 256,
                                        "pattern": r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$",
                                    },
                                    "actor_kind": {"enum": ["HUMAN", "AGENT", "SYSTEM"]},
                                },
                            }
                        }
                    },
                }
            ]
        }
    )
    SCHEMA_ID: ClassVar[str] = "sfx.scenario_qualification_record.v1"

    schema_version: Literal["sfx.scenario_qualification_record.v1"]
    package: PackageIdentity
    blueprint_digest: Digest
    engineering_job_ref: ArtifactVersionRef
    measurement_sha: GitSha
    qualification_level: Literal["SANDBOX_TESTED", "SANDBOX_CERTIFIED"]
    checks: Annotated[NonEmptyArrayOf[QualificationCheck], sorted_set("check_id")]
    verdict: Literal["PASS", "FAIL"]
    implementer: PrincipalRef
    verifier: PrincipalRef | None
    evidence_bundle_digest: Digest | None
    limitations: Annotated[ArrayOf[Annotated[str, bounded(2000)]], sorted_set()]
    certifies_production: Literal[False]

    @model_validator(mode="after")
    def _independent_verifier(self) -> ScenarioQualificationRecord:
        if self.qualification_level == "SANDBOX_CERTIFIED":
            if self.verifier is None:
                raise ValueError("SANDBOX_CERTIFIED requires a verifier")
            if self.verifier.principal_id == self.implementer.principal_id:
                raise ValueError("the verifier must not be the implementer")
        return self


class SecurityGateResult(SfxContractModel):
    gate_id: Identifier
    status: Literal["PASS", "FAIL", "NOT_APPLICABLE"]
    evidence_ref: Identifier


class ProdQualificationNeed(SfxContractModel):
    integration_id: Identifier
    kind: Identifier
    prod_q_status: Literal["NOT_QUALIFIED", "QUALIFIED_ELSEWHERE"]


class ScenarioAdmissionDossier(SfxArtifactRecord):
    """SFX-CON-17. Export bundle for the admission owner; never an admission."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_admission_dossier.v1"

    schema_version: Literal["sfx.scenario_admission_dossier.v1"]
    package: PackageIdentity
    canonical_artifacts: Annotated[
        NonEmptyArrayOf[ArtifactVersionRef],
        sorted_set("schema_id", "artifact_id"),
    ]
    engineering_evidence_bundle_digest: Digest | None
    qualification_record_refs: Annotated[
        NonEmptyArrayOf[ArtifactVersionRef],
        sorted_set("artifact_id", "version"),
    ]
    security_gate_results: Annotated[ArrayOf[SecurityGateResult], sorted_set("gate_id")]
    required_integrations_for_prod_q: Annotated[ArrayOf[ProdQualificationNeed], sorted_set("integration_id")]
    known_limitations: Annotated[ArrayOf[Annotated[str, bounded(2000)]], sorted_set()]
    admission_owner_ref: Identifier | None
    is_admission: Literal[False]
