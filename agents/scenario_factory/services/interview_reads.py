# © Artur Czarnecki. All rights reserved.

"""Reads of the interview and the specification: open question, preview and statement sources.

Read only. The preview composes with the author and validator that storing uses and stores nothing.
"""

from __future__ import annotations

from typing import Final

from pydantic import JsonValue

from ..contracts import (
    BusinessScenarioSpecification,
    DiscoveryRecord,
    Identifier,
    InferredFact,
    SfxContractModel,
)
from ..contracts.base import ArrayOf, ArtifactVersionRef, NonNegativeInt, PositiveInt
from ..discovery.interview import next_question
from ..persistence import SfxScope, sfx_artifact_id
from ..specification.author import draft_specification
from ..specification.statement_sources import StatementSource, statement_sources
from ..specification.validator import validate_specification
from . import commands as c
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .product import DISCOVERY_KIND, SPECIFICATION_KIND, current_problem, specification_draft_of
from .support import Operation, command_operation, scope_of, view_result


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


class PreviewIssue(SfxContractModel):
    pointer: str
    code: str
    message: str


class SpecificationPreviewView(SfxContractModel):
    scenario_id: Identifier
    discovery_record_ref: ArtifactVersionRef
    #: The document storing this input would compose; its time and digest are of this preview.
    document: dict[str, JsonValue]
    #: What is missing or wrong; empty: the validator accepts the document.
    issues: ArrayOf[PreviewIssue]
    #: An open question of the interview; a draft scenario cannot be specified while one is open.
    pending_question_id: str | None
    #: ``None``: the document is not well formed enough to name its statements.
    statements: ArrayOf[StatementSource] | None


class ReadStatementSourcesCommand(c.ScenarioCommand):
    #: ``None``: the newest specification version.
    version: PositiveInt | None = None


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
    )
    return view_result("sfx.read_interview", "sfx.interview_view.v1", view)


def _preview_specification(
    ports: SfxPorts, command: c.StoreSpecificationCommand, context: SfxRequestContext
) -> SfxResult:
    scope, problem, discovery, arguments = specification_draft_of(ports, command, context)
    document = draft_specification(scope, problem, discovery, **arguments)
    issues = validate_specification(scope, document, problem=problem, discovery=discovery)
    question = next_question(scope, problem, discovery)
    statements: tuple[StatementSource, ...] | None = None
    if not issues:
        draft = BusinessScenarioSpecification.model_validate(document)
        history = specification_history(ports, scope, command.scenario_id, arguments["version"] - 1)
        statements = statement_sources(problem, [*history, (draft, discovery)])
    view = SpecificationPreviewView(
        scenario_id=command.scenario_id,
        discovery_record_ref=discovery.artifact_ref(),
        document=document,
        issues=tuple(PreviewIssue(pointer=item.pointer, code=item.code, message=item.message) for item in issues),
        pending_question_id=None if question is None else question.question_id,
        statements=statements,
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
        statements=statement_sources(problem, history),
    )
    return view_result("sfx.read_statement_sources", "sfx.statement_source_list_view.v1", view)


INTERVIEW_READ_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.read_interview", "L0", c.ScenarioCommand, _read_interview, writes=False),
    command_operation(
        "sfx.preview_specification", "L0", c.StoreSpecificationCommand, _preview_specification, writes=False
    ),
    command_operation(
        "sfx.read_statement_sources", "L0", ReadStatementSourcesCommand, _read_statement_sources, writes=False
    ),
)
