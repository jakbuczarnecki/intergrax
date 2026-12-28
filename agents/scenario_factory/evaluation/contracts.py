# © Artur Czarnecki. All rights reserved.

"""CON-R2-05 ``ScenarioEvaluationVerdict`` and the report that carries what it cannot.

The verdict is exactly the proposed design schema (it forbids extra members). The code
verdict, the per-oracle results with their failure classification and the referenced
engineering evidence therefore live in the report, bound to the verdict by its digest.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from intergrax.contracts.resilience_policy import FailureClass
from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

from agents.scenario_factory.contracts import ArtifactVersionRef, PackageIdentity
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    SfxArtifactRecord,
    SfxContractModel,
    sorted_set,
)
from agents.scenario_factory.persistence.contracts import R2Record
from agents.scenario_factory.testplan import CaseInputRef

EvaluationResult = Literal[
    "PASS",
    "FAIL",
    "INSUFFICIENT_EVIDENCE",
    "BLOCKED_POLICY",
    "BLOCKED_ENVIRONMENT",
]
# Where a result comes from.
ResultSource = Literal["ORACLE_COMPARISON", "CASE_EXECUTION", "RUN_OBSERVATION", "RUN_BLOCK", "EVIDENCE"]
EvidenceRefs = Annotated[ArrayOf[Identifier], sorted_set()]


class CriterionVerdict(SfxContractModel):
    criterion_id: Identifier
    result: EvaluationResult
    evidence_refs: EvidenceRefs = ()


class ScenarioEvaluationVerdict(R2Record):
    """CON-R2-05. Business verdict of one run; it states nothing about the code."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_evaluation_verdict.v1"

    schema_version: Literal["sfx.scenario_evaluation_verdict.v1"]
    mission_id: Identifier
    candidate_id: Identifier
    run_id: Identifier
    criteria: Annotated[NonEmptyArrayOf[CriterionVerdict], sorted_set("criterion_id")]
    overall: EvaluationResult


class CaseEvaluation(SfxContractModel):
    """Result of one planned oracle; ``failure_class`` is absent when nothing failed."""

    test_id: Identifier
    criterion_id: Identifier
    kind: Literal["POSITIVE", "NEGATIVE", "SECURITY", "PERFORMANCE", "EVAL"]
    result: EvaluationResult
    source: ResultSource
    reason: Identifier
    failure_class: Annotated[FailureClass, Field(strict=False)] | None
    evidence_refs: EvidenceRefs
    #: The sources the case received, with their digests.
    inputs: Annotated[ArrayOf[CaseInputRef], sorted_set("fixture_ref")] = ()

    @model_serializer(mode="wrap")
    def _omit_no_inputs(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if not self.inputs:
            data.pop("inputs", None)
        return data


class ScenarioEvaluationReport(SfxArtifactRecord):
    """Traceability of one verdict; engineering evidence is referenced, never reissued."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_evaluation_report.v1"

    schema_version: Literal["sfx.scenario_evaluation_report.v1"]
    mission_id: Identifier
    candidate_id: Identifier
    run_id: Identifier
    verdict_digest: Digest
    business_verdict: EvaluationResult
    code_verdict: Literal["PASSED", "FAILED", "BLOCKED", "ERROR"]
    blocked_reason: Literal["POLICY", "ENVIRONMENT"] | None
    test_plan_ref: ArtifactVersionRef
    acceptance_truth_digest: Digest
    package: PackageIdentity
    package_tree_digest: Digest
    engineering_evidence_digests: Annotated[ArrayOf[Digest], sorted_set()]
    cases: Annotated[ArrayOf[CaseEvaluation], sorted_set("test_id")]
    # SFX_METRICS G-3d for this run: every planned test result is PASS.
    all_test_results_pass: bool
