# © Artur Czarnecki. All rights reserved.

"""Inputs of the operations that are not a single artifact.

A command names a workspace and references; it has no member for a tenant or a principal,
which come only from the caller's context. An unknown member is refused.
"""

from __future__ import annotations

from typing import Annotated, Literal

from intergrax.contracts.decision_record import DecisionProposalRef
from pydantic import Field, JsonValue, StringConstraints, ValidationError

from ..candidates import MetricRule
from ..canonical import canonical_json_bytes
from ..contracts import (
    AllowedTool,
    BlueprintAgent,
    DataClassification,
    Digest,
    EngineeringHandoffRequest,
    Identifier,
    IntegrationSetup,
    PrincipalRef,
    QualificationCheck,
    SfxContractModel,
    SfxSessionState,
    Stakeholder,
    SuccessCriterion,
)
from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    NonEmptyArrayOf,
    NonNegativeInt,
    PositiveInt,
    Timestamp,
    bounded,
    sorted_set,
)
from ..engineering.delegated import DelegatedUse
from ..error_location import schema_message, schema_pointer
from ..resolution.resolver import CapabilityClaim
from ..testplan import AcceptanceTruth, PlanningRequest
from .artifacts import _parse_object
from .errors import SfxError, SfxPolicyError

#: The words a person gives with a decision.
Reason = Annotated[str, StringConstraints(min_length=1, max_length=2000, pattern=r"\S")]


class Command(SfxContractModel):
    workspace_id: Identifier


class ScenarioCommand(Command):
    scenario_id: Identifier


class OpenSessionCommand(ScenarioCommand):
    session_id: Identifier
    work_item_id: Identifier


class SaveSessionCommand(Command):
    state: SfxSessionState


class PlanTestsCommand(Command):
    approval_ref: Identifier
    planning: PlanningRequest


class ApproveBlueprintCommand(ScenarioCommand):
    blueprint_ref: ArtifactVersionRef
    #: The digest the human reviewed.
    reviewed_digest: Digest
    reason: Reason
    #: Derived by the service; one that is sent must be of this exact artifact version.
    decision_proposal: DecisionProposalRef | None = None


class RejectBlueprintCommand(ScenarioCommand):
    blueprint_ref: ArtifactVersionRef
    #: The digest the human reviewed.
    reviewed_digest: Digest
    reason: Reason
    #: Derived by the service; one that is sent must be of this exact artifact version.
    decision_proposal: DecisionProposalRef | None = None


class ApproveDossierExportCommand(ScenarioCommand):
    """A human releases one dossier for export (OD-SFX-18, a decision of its own)."""

    dossier_ref: ArtifactVersionRef
    #: The digest the human reviewed.
    reviewed_digest: Digest
    reason: Reason
    #: Derived by the service; one that is sent must be of this exact artifact version.
    decision_proposal: DecisionProposalRef | None = None


class SubmitEngineeringCommand(Command):
    request: EngineeringHandoffRequest


class JobCommand(ScenarioCommand):
    job_id: Identifier


class RunSandboxCommand(JobCommand):
    run_id: Identifier
    test_plan_ref: ArtifactVersionRef


class EvaluateRunCommand(JobCommand):
    run_id: Identifier
    mission_id: Identifier
    candidate_id: Identifier
    acceptance_truth: AcceptanceTruth


class RecordQualificationCommand(JobCommand):
    """A human states the checks and the verdict about one recorded and evaluated run."""

    run_id: Identifier
    mission_id: Identifier
    candidate_id: Identifier
    checks: Annotated[NonEmptyArrayOf[QualificationCheck], sorted_set("check_id")]
    verdict: Literal["PASS", "FAIL"]
    limitations: Annotated[ArrayOf[Annotated[str, bounded(2000)]], sorted_set()]


class CertifySandboxCommand(ScenarioCommand):
    """A human who is not the implementer certifies one reviewed qualification (OD-SFX-18)."""

    qualification_ref: ArtifactVersionRef
    #: The digest the human reviewed.
    reviewed_digest: Digest
    #: Derived by the service; one that is sent must be of this exact artifact version.
    decision_proposal: DecisionProposalRef | None = None


class ShowVerdictCommand(ScenarioCommand):
    run_id: Identifier
    mission_id: Identifier
    candidate_id: Identifier


class DraftEngineeringCommand(ScenarioCommand):
    approval_ref: Identifier
    blueprint_ref: ArtifactVersionRef
    specification_ref: ArtifactVersionRef
    test_plan_ref: ArtifactVersionRef


class SubmitAgenticCommand(Command):
    request: EngineeringHandoffRequest
    specification_ref: ArtifactVersionRef
    test_plan_ref: ArtifactVersionRef


class DeclareMetricsCommand(ScenarioCommand):
    mission_id: Identifier
    work_item_id: Identifier
    #: The order is the priority of the comparison.
    rules: ArrayOf[MetricRule]


class CompareCandidatesCommand(ScenarioCommand):
    mission_id: Identifier
    work_item_id: Identifier
    comparison_id: Identifier
    declaration_digest: Digest


class SubmitDelegatedCommand(Command):
    mission_id: Identifier
    candidate_id: Identifier
    request: EngineeringHandoffRequest
    specification_ref: ArtifactVersionRef
    test_plan_ref: ArtifactVersionRef
    use: DelegatedUse


class RunReportCommand(ScenarioCommand):
    mission_id: Identifier
    candidate_id: Identifier
    blueprint_ref: ArtifactVersionRef
    run_id: Identifier


class ExportPackageCommand(JobCommand):
    """Names one reported run; the content comes from the stored records only."""

    mission_id: Identifier
    candidate_id: Identifier
    run_id: Identifier
    scenario_origin: Literal["REFERENCE", "SYNTHETIC", "SEALED"]
    demonstration_expires_at: Timestamp | None = None


class OpenScenarioCommand(ScenarioCommand):
    work_item_id: Identifier
    problem_text_untrusted: str
    language: str
    domain: str
    business_objective: str
    stakeholders: ArrayOf[Stakeholder] = ()
    constraints: ArrayOf[str] = ()
    success_criteria: ArrayOf[SuccessCriterion] = ()
    data_classification: DataClassification


class SourceInput(SfxContractModel):
    source_id: Identifier
    source_kind: str
    origin: str
    data_classification: str
    allowed_use_scope: str
    content_base64: str
    retention_policy_ref: str | None = None


class IntakeSourcesCommand(ScenarioCommand):
    mission_id: Identifier
    sources: ArrayOf[SourceInput]


class DiscoveryTurnCommand(ScenarioCommand):
    action: Literal["START", "ANSWER"]
    question_id: Identifier | None = None
    question_text: str | None = Field(
        default=None,
        description=(
            "The question as the person was shown it. When the open question reads otherwise by now, the answer is "
            "refused with sfx.discovery.stale_question. Without this member only question_id is compared."
        ),
    )
    #: ``None`` or blank skips the question.
    answer: str | None = None


class ConfirmAssumptionCommand(ScenarioCommand):
    #: The id of an open assumption, as ``sfx.read_interview`` returns it.
    fact_id: Annotated[str, bounded(200)]


class EditDiscoveryCommand(ScenarioCommand):
    #: Facts to add or change, by fact id (``goal:``, ``truth:``, ``group:`` or ``assume:``).
    set_facts: dict[str, str] = {}
    remove_facts: ArrayOf[str] = ()
    #: Replaces the free open questions; gap questions are always computed from the facts.
    open_questions: ArrayOf[str] | None = None


class ReplacingCommand(ScenarioCommand):
    """Stores the next version of a record that other people may be changing at the same time."""

    expected_version: NonNegativeInt | None = Field(
        default=None,
        description=(
            "The stored version this change was made from, 0 when none was stored. A newer stored version then refuses "
            "the call with sfx.persistence.conflict. Without this member the call replaces whatever is stored, "
            "also a version another person saved meanwhile."
        ),
    )


class PreviewSpecificationCommand(ScenarioCommand):
    scenario_slug: str
    #: Manual edits of editable specification fields; the validator judges the result.
    edits: dict[str, JsonValue] | None = None


class StoreSpecificationCommand(PreviewSpecificationCommand, ReplacingCommand):
    discovery_version: PositiveInt | None = Field(
        default=None,
        description=(
            "The interview version the caller has seen. A newer interview then refuses the call with "
            "sfx.persistence.conflict. Without this member the current interview is taken, whatever it says."
        ),
    )


class StoreBlueprintCommand(ReplacingCommand):
    specification_version: PositiveInt | None = Field(
        default=None,
        description=(
            "The specification version the claims were made for. A newer specification then refuses the call with "
            "sfx.persistence.conflict. Without this member the claims are taken for the current specification."
        ),
    )
    claims: ArrayOf[CapabilityClaim]
    agents: ArrayOf[BlueprintAgent] = ()
    tools: ArrayOf[AllowedTool] = ()
    configuration_refs: dict[str, str] = {}


class StoreMissionCommand(ScenarioCommand):
    mission_id: Identifier
    #: A bounded autonomous mission is not stored: OD-SFX-R2-01 is not signed.
    execution_mode: Literal["MANUAL", "ASSISTED"]
    acceptance_truth: AcceptanceTruth


class StoreIntegrationPlanCommand(ReplacingCommand):
    #: The plan is of this exact blueprint version, which must be the current one.
    blueprint_ref: ArtifactVersionRef
    integrations: ArrayOf[IntegrationSetup]


class RecordIterationCommand(JobCommand):
    """Names the candidate and the job; digests and references come from the stored records."""

    mission_id: Identifier
    candidate_id: Identifier
    improvement_hypothesis: Annotated[str, bounded(2000)] | None = None


class VerifyDeliveryCommand(ScenarioCommand):
    handoff_request_ref: ArtifactVersionRef
    #: Required for a job submitted under a delegation grant.
    mission_id: Identifier | None = None


def require_own_authorship(created_by: PrincipalRef, principal_id: str) -> None:
    """A submitted record is authored by the caller, so nobody writes in another's name."""
    if created_by.principal_id != principal_id:
        raise SfxPolicyError("sfx.policy.author_mismatch", "the record names another author")


def load_command[CommandT: Command](command_type: type[CommandT], content: bytes) -> CommandT:
    """Strictly parsed command; refusals use the codes and pointers of artifact parsing."""
    _parse_object(content)
    try:
        command = command_type.model_validate_json(content)
        canonical_json_bytes(command)
    except ValidationError as error:
        pointer, _, message = min(
            (schema_pointer(command_type, item["loc"]), item["type"], schema_message(item))
            for item in error.errors(include_url=False)
        )
        # ``from None``: the validation error holds the input.
        raise SfxError("sfx.validation.failed", message, pointer=pointer) from None
    except (RecursionError, TypeError, ValueError) as error:
        raise SfxError("sfx.canonical.invalid_value", "input has no canonical form") from error
    return command
