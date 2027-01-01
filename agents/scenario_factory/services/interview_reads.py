# © Artur Czarnecki. All rights reserved.

"""The interview and the specification: open question, preview, statement sources and confirmation.

The preview composes with the author and validator that storing uses and stores nothing. Confirming a
statement appends one interview turn and changes no word of the specification.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug
from pydantic import JsonValue

from ..contracts import (
    BusinessScenarioSpecification,
    DiscoveryRecord,
    Identifier,
    InferredFact,
    ScenarioBlueprint,
    SfxContractModel,
)
from ..contracts.base import ArrayOf, ArtifactVersionRef, NonNegativeInt, PositiveInt
from ..discovery.interview import next_question, record_confirmation
from ..persistence import SfxScope, sfx_artifact_id
from ..specification.author import draft_specification
from ..specification.notices import specification_notices
from ..specification.statement_sources import (
    StatementList,
    StatementSource,
    confirmation_question,
    entries,
    statement_sources,
)
from ..specification.validator import ValidationIssue, validate_specification
from . import commands as c
from .discovery_models import assigned_model
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .product import (
    BLUEPRINT_KIND,
    DISCOVERY_KIND,
    SPECIFICATION_KIND,
    actor_of,
    current_problem,
    keep_discovery,
    open_discovery,
    specification_draft_of,
)
from .rule_checks import (
    PreviousRunFailures,
    RuleCheck,
    last_run_failures,
    rule_checks,
    test_plan_of,
)
from .support import Operation, command_operation, scope_of, stored_record, view_result


class ModelAssistanceView(SfxContractModel):
    """Whether this host asks a model for assumptions, and which one."""

    configured: bool
    #: ``None``: no model is configured; discovery asks its fixed questions only.
    provider: str | None = None
    #: ``None``: the model is the host's own setting or there is none.
    configuration_version: PositiveInt | None = None
    model: str | None = None


class InterviewView(SfxContractModel):
    scenario_id: Identifier
    #: ``None``: discovery has not started.
    discovery_ref: ArtifactVersionRef | None
    completeness_bp: NonNegativeInt | None
    #: ``None``: no question is open.
    next_question_id: str | None
    next_question_text: str | None
    open_assumptions: ArrayOf[InferredFact]
    open_questions: ArrayOf[str]
    model_assistance: ModelAssistanceView


def model_assistance(ports: SfxPorts, scope: SfxScope) -> ModelAssistanceView:
    assigned = assigned_model(ports, scope)
    if assigned is not None:
        provider, model, version = assigned
        return ModelAssistanceView(configured=True, provider=provider, model=model, configuration_version=version)
    llm = ports.discovery_model
    if llm is None:
        return ModelAssistanceView(configured=False)
    return ModelAssistanceView(configured=True, provider=llm_provider_slug(llm.provider), model=llm.model)


class PreviewIssue(SfxContractModel):
    pointer: str
    code: str
    message: str


def issue_views(issues: Iterable[ValidationIssue]) -> tuple[PreviewIssue, ...]:
    return tuple(PreviewIssue(pointer=item.pointer, code=item.code, message=item.message) for item in issues)


class SpecificationPreviewView(SfxContractModel):
    scenario_id: Identifier
    discovery_record_ref: ArtifactVersionRef
    #: The document storing this input would compose; its time and digest are of this preview.
    document: dict[str, JsonValue]
    #: What is missing or wrong; empty: the validator accepts the document.
    issues: ArrayOf[PreviewIssue]
    #: Where the document says less or something else than the discovery answers; nothing is refused.
    notices: ArrayOf[PreviewIssue]
    #: An open question of the interview; a draft scenario cannot be specified while one is open.
    pending_question_id: str | None
    #: ``None``: the document is not well formed enough to name its statements.
    statements: ArrayOf[StatementSource] | None
    #: Implementation and tests of each rule, taken from the newest blueprint for the rules this
    #: document leaves unchanged; ``None`` with ``statements``.
    rule_checks: ArrayOf[RuleCheck] | None
    #: Cases that did not pass in the last run of the scenario; ``None``: it was never run.
    previous_run: PreviousRunFailures | None


class ReadStatementSourcesCommand(c.ScenarioCommand):
    #: ``None``: the newest specification version.
    version: PositiveInt | None = None


class ConfirmStatementCommand(c.ScenarioCommand):
    """One statement of the newest specification version, confirmed exactly as it stands."""

    version: PositiveInt
    list_name: StatementList
    entry_id: Identifier


class StatementSourceListView(SfxContractModel):
    scenario_id: Identifier
    specification_ref: ArtifactVersionRef
    statements: ArrayOf[StatementSource]


def specification_history(
    ports: SfxPorts, scope: SfxScope, scenario_id: str, version: int
) -> list[tuple[BusinessScenarioSpecification, DiscoveryRecord | None]]:
    """The specification versions up to ``version``, each with the discovery record it names."""
    records = bound(ports.records, "records")
    artifact_id = sfx_artifact_id(scenario_id, SPECIFICATION_KIND)
    history: list[tuple[BusinessScenarioSpecification, DiscoveryRecord | None]] = []
    for number in range(1, version + 1):
        specification = records.get(scope, artifact_id, number, BusinessScenarioSpecification)
        if specification is None:
            continue
        ref = specification.discovery_record_ref
        history.append((specification, records.get(scope, ref.artifact_id, ref.version, DiscoveryRecord)))
    return history


def _read_interview(ports: SfxPorts, command: c.ScenarioCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    problem = current_problem(ports, scope, command.scenario_id)
    record = bound(ports.discovery_records, "discovery records").load_discovery(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        artifact_id=sfx_artifact_id(command.scenario_id, DISCOVERY_KIND),
    )
    question = None if record is None else next_question(scope, problem, record)
    view = InterviewView(
        scenario_id=command.scenario_id,
        discovery_ref=None if record is None else record.artifact_ref(),
        completeness_bp=None if record is None else record.completeness_bp,
        next_question_id=None if question is None else question.question_id,
        next_question_text=None if question is None else question.text,
        open_assumptions=()
        if record is None
        else tuple(fact for fact in record.inferred_facts if fact.source == "INFERRED"),
        open_questions=() if record is None else record.open_questions,
        model_assistance=model_assistance(ports, scope),
    )
    return view_result("sfx.read_interview", "sfx.interview_view.v1", view)


def _draft_links(
    ports: SfxPorts, scope: SfxScope, scenario_id: str, draft: BusinessScenarioSpecification | None
) -> tuple[tuple[RuleCheck, ...] | None, PreviousRunFailures | None]:
    records = bound(ports.records, "records")
    history = records.history(scope, sfx_artifact_id(scenario_id, BLUEPRINT_KIND), ScenarioBlueprint)
    previous = last_run_failures(records, scope, scenario_id, {item.canonical_digest: item.version for item in history})
    if draft is None:
        return None, previous
    linked: dict[tuple[str, str], RuleCheck] = {}
    if history:
        base = stored_record(records, scope, scenario_id, history[-1].specification_ref, BusinessScenarioSpecification)
        plan = test_plan_of(records, scope, history[-1])
        linked = {(item.kind, item.requirement_id): item for item in rule_checks(base, history[-1], plan)}
    checks = tuple(
        linked[item.kind, item.requirement_id]
        if (item.kind, item.requirement_id) in linked and linked[item.kind, item.requirement_id].text == item.text
        else item
        for item in rule_checks(draft, None, None)
    )
    return checks, previous


def _preview_specification(
    ports: SfxPorts, command: c.PreviewSpecificationCommand, context: SfxRequestContext
) -> SfxResult:
    scope, problem, discovery, arguments = specification_draft_of(ports, command, context)
    document = draft_specification(scope, problem, discovery, **arguments)
    issues = validate_specification(scope, document, problem=problem, discovery=discovery)
    question = next_question(scope, problem, discovery)
    statements: tuple[StatementSource, ...] | None = None
    draft: BusinessScenarioSpecification | None = None
    if not issues:
        draft = BusinessScenarioSpecification.model_validate(document)
        history = specification_history(ports, scope, command.scenario_id, arguments["version"] - 1)
        statements = statement_sources(problem, [*history, (draft, discovery)], discovery)
    checks, previous_run = _draft_links(ports, scope, command.scenario_id, draft)
    view = SpecificationPreviewView(
        scenario_id=command.scenario_id,
        discovery_record_ref=discovery.artifact_ref(),
        document=document,
        issues=issue_views(issues),
        notices=issue_views(specification_notices(document, problem=problem, discovery=discovery)),
        pending_question_id=None if question is None else question.question_id,
        statements=statements,
        rule_checks=checks,
        previous_run=previous_run,
    )
    return view_result("sfx.preview_specification", "sfx.specification_preview_view.v1", view)


def _read_statement_sources(
    ports: SfxPorts, command: ReadStatementSourcesCommand, context: SfxRequestContext
) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    problem = current_problem(ports, scope, command.scenario_id)
    records = bound(ports.records, "records")
    version = command.version or records.current_version_number(
        scope, sfx_artifact_id(command.scenario_id, SPECIFICATION_KIND)
    )
    history = specification_history(ports, scope, command.scenario_id, version)
    if not history or history[-1][0].version != version:
        raise SfxError("sfx.persistence.not_found", "no such specification version")
    view = StatementSourceListView(
        scenario_id=command.scenario_id,
        specification_ref=history[-1][0].artifact_ref(),
        statements=statement_sources(problem, history, current_interview(ports, scope, command.scenario_id)),
    )
    return view_result("sfx.read_statement_sources", "sfx.statement_source_list_view.v1", view)


def current_interview(ports: SfxPorts, scope: SfxScope, scenario_id: str) -> DiscoveryRecord | None:
    return bound(ports.discovery_records, "discovery records").load_discovery(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        artifact_id=sfx_artifact_id(scenario_id, DISCOVERY_KIND),
    )


def _confirm_statement(ports: SfxPorts, command: ConfirmStatementCommand, context: SfxRequestContext) -> SfxResult:
    scope, stored, progress, problem, record = open_discovery(ports, command, context)
    records = bound(ports.records, "records")
    artifact_id = sfx_artifact_id(command.scenario_id, SPECIFICATION_KIND)
    newest = records.current_version_number(scope, artifact_id)
    specification = records.get(scope, artifact_id, command.version, BusinessScenarioSpecification)
    if specification is None:
        raise SfxError("sfx.persistence.not_found", "no such specification version")
    if command.version != newest:
        raise SfxError("sfx.persistence.conflict", "the statement is not of the newest specification version")
    value = next(
        (
            value
            for list_name, entry_id, _, value in entries(specification)
            if (list_name, entry_id) == (command.list_name, command.entry_id)
        ),
        None,
    )
    if value is None:
        raise SfxError("sfx.persistence.not_found", "the specification has no such statement")
    question_id, question_text = confirmation_question(command.list_name, command.entry_id, value)
    record = record_confirmation(
        scope,
        problem,
        record,
        question_id=question_id,
        question_text=question_text,
        confirmed_by=actor_of(context),
        created_at=ports.clock().isoformat(),
    )
    return keep_discovery(ports, stored, progress, scope, problem, record, "sfx.confirm_statement")


INTERVIEW_READ_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.confirm_statement", "L1", ConfirmStatementCommand, _confirm_statement),
    command_operation("sfx.read_interview", "L0", c.ScenarioCommand, _read_interview, writes=False),
    command_operation(
        "sfx.preview_specification", "L0", c.PreviewSpecificationCommand, _preview_specification, writes=False
    ),
    command_operation(
        "sfx.read_statement_sources", "L0", ReadStatementSourcesCommand, _read_statement_sources, writes=False
    ),
)
