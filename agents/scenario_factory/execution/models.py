# © Artur Czarnecki. All rights reserved.

"""Immutable, digest-bound record of one sandbox run.

It states what the code did. It carries no business verdict (SFS-W2-07) and references
platform run evidence without copying it.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import SerializerFunctionWrapHandler, model_serializer, model_validator

from agents.scenario_factory.canonical import parse_json_strict
from agents.scenario_factory.contracts import (
    ArrayOf,
    ArtifactVersionRef,
    CaseFailure,
    Identifier,
    NonEmptyArrayOf,
    SfxRecord,
)
from agents.scenario_factory.contracts.base import Digest, SfxContractModel, sorted_set
from agents.scenario_factory.intake.environment import EnvironmentClass
from agents.scenario_factory.testplan import CaseInputRef

CodeVerdict = Literal["PASSED", "FAILED", "BLOCKED", "ERROR"]
BlockedReason = Literal["POLICY", "ENVIRONMENT"]
CaseStatus = Literal["COMPLETED", "FAILED", "BLOCKED", "NOT_RUN"]
#: Why a case has its status, where the status alone does not say it. Neither one can pass.
CaseFinding = Literal["DOMAIN_JOB_NOT_IMPLEMENTED", "RUN_BUDGET_EXHAUSTED"]


class CaseObservation(SfxContractModel):
    """What one test case produced; ``output_json`` is canonical JSON, so it cannot be mutated."""

    case_id: Identifier
    status: CaseStatus
    output_json: str | None
    evidence_refs: ArrayOf[Identifier]
    #: Digests of the sources handed to the candidate with this case; absent when none was.
    inputs: Annotated[ArrayOf[CaseInputRef], sorted_set("fixture_ref")] = ()

    finding: CaseFinding | None = None
    #: Stable codes of the failure; absent where the sandbox stated none.
    failure: CaseFailure | None = None

    @property
    def failure_cause(self) -> str | None:
        return None if self.failure is None else self.failure.cause

    @model_serializer(mode="wrap")
    def _omit_empty(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if not self.inputs:
            data.pop("inputs", None)
        if self.finding is None:
            data.pop("finding", None)
        if self.failure is None:
            data.pop("failure", None)
        return data

    @model_validator(mode="after")
    def _finding_never_completes(self) -> CaseObservation:
        if self.finding is not None and self.status == "COMPLETED":
            raise ValueError("a case with a finding did not complete")
        return self

    @model_validator(mode="after")
    def _failure_never_completes(self) -> CaseObservation:
        if self.failure is not None and self.status == "COMPLETED":
            raise ValueError("a completed case has no failure")
        return self

    @model_validator(mode="after")
    def _output_only_when_completed(self) -> CaseObservation:
        if self.status != "COMPLETED" and self.output_json is not None:
            raise ValueError("only a completed case has an output")
        return self

    @property
    def output(self) -> object:
        """The canonical JSON value (a fresh copy), or ``None``."""
        return None if self.output_json is None else parse_json_strict(self.output_json)


class RunIsolation(SfxContractModel):
    """The platform sandbox a run ran in, as its opened session attested it."""

    provider_id: Identifier
    isolation_tier: Literal["container", "cloud"]


class SandboxRunResult(SfxRecord):
    """Code-level outcome of running one approved package against one test plan at L2."""

    SCHEMA_ID: ClassVar[str] = "sfx.sandbox_run_result.v1"

    schema_version: Literal["sfx.sandbox_run_result.v1"]
    run_id: Identifier
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    blueprint_digest: Digest
    test_plan_ref: ArtifactVersionRef
    test_plan_digest: Digest
    package_tree_digest: Digest
    sandbox_profile_digest: Digest
    #: The environment class of the run; absent only in records made before the class was kept.
    environment_class: EnvironmentClass | None = None
    result_label: Literal["SCAFFOLD_NOT_A_POC"] | None
    code_verdict: CodeVerdict
    blocked_reason: BlockedReason | None
    observations: Annotated[NonEmptyArrayOf[CaseObservation], sorted_set("case_id")]
    evidence_refs: ArrayOf[Identifier]

    # No return annotation: it would replace the published JSON schema of the model.
    @model_serializer(mode="wrap")
    def _omit_absent_class(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if self.environment_class is None:
            data.pop("environment_class", None)
        return data

    @model_validator(mode="after")
    def _verdict_is_consistent(self) -> SandboxRunResult:
        if (self.code_verdict == "BLOCKED") != (self.blocked_reason is not None):
            raise ValueError("blocked_reason is set exactly for a BLOCKED verdict")
        if self.code_verdict == "PASSED" and any(item.status != "COMPLETED" for item in self.observations):
            raise ValueError("a run with a case that did not complete never passes")
        return self
