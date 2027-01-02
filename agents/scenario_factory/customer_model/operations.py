# © Artur Czarnecki. All rights reserved.

"""The doors of the customer domain model (SFP-S13-01, SFP-S16-03): read and decide.

Contribution has no door: it needs an approved semantic mapping, and no door approves a mapping.
Reads are paged by term. A person decides an open conflict and never one of the model's authors.
"""

from __future__ import annotations

from typing import Final

from ..contracts import SfxContractModel
from ..contracts.base import ArrayOf, ArtifactVersionRef, Digest, Identifier
from ..services import commands as c
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.reads import DEFAULT_PAGE, PageLimit, page_of
from ..services.support import (
    command_operation,
    human_approver,
    record_result,
    scope_of,
    view_result,
)
from ..specification.domain_model import FieldType
from .contracts import CustomerTerm
from .service import CustomerModelService


class CustomerModelQuery(c.Command):
    after_term_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE
    #: Only the terms a person still has to decide.
    open_conflicts_only: bool = False


class DecideTermCommand(c.Command):
    term_id: Identifier
    definition_digest: Digest
    reason: c.Reason
    #: The model version the person looked at.
    model_ref: ArtifactVersionRef


class ProposedMeaning(SfxContractModel):
    """One meaning of one term: its words and the digest that ``sfx.customer_model_decide`` takes."""

    term_id: Identifier
    definition_digest: Digest
    meaning: str
    field_type: FieldType
    units: ArrayOf[str]
    #: The scenarios that mean this by the term.
    needed_by: ArrayOf[Identifier]
    chosen: bool


class CustomerModelView(SfxContractModel):
    #: ``None``: no scenario has contributed yet.
    model_ref: ArtifactVersionRef | None
    terms: ArrayOf[CustomerTerm]
    next_after_term_id: Identifier | None
    #: Every meaning of the terms of this page.
    meanings: ArrayOf[ProposedMeaning]


def _meanings(term: CustomerTerm) -> list[ProposedMeaning]:
    chosen = None if term.decision is None else term.decision.definition_digest
    return [
        ProposedMeaning(
            term_id=term.term_id,
            definition_digest=definition.digest(),
            meaning=definition.meaning,
            field_type=definition.field_type,
            units=definition.units,
            needed_by=tuple(
                sorted(need.scenario_id for need in term.needs if need.definition_digest == definition.digest())
            ),
            chosen=definition.digest() == chosen,
        )
        for definition in term.definitions
    ]


def _service(ports: SfxPorts) -> CustomerModelService:
    return CustomerModelService(records=bound(ports.records, "records"), approvals=bound(ports.approvals, "approvals"))


def _read(ports: SfxPorts, command: CustomerModelQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    model = _service(ports).current(scope)
    terms = () if model is None else model.terms
    after = command.after_term_id or ""
    wanted = sorted(
        (term for term in terms if term.term_id > after and (term.open_conflict or not command.open_conflicts_only)),
        key=lambda term: term.term_id,
    )
    page, last = page_of(wanted, command.limit)
    view = CustomerModelView(
        model_ref=None if model is None else model.artifact_ref(),
        terms=tuple(page),
        next_after_term_id=None if last is None else last.term_id,
        meanings=tuple(meaning for term in page for meaning in _meanings(term)),
    )
    return view_result("sfx.customer_model_read", "sfx.customer_model_view.v1", view)


def _decide(ports: SfxPorts, command: DecideTermCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    model = _service(ports).decide(
        scope,
        term_id=command.term_id,
        definition_digest=command.definition_digest,
        reason=command.reason,
        model_ref=command.model_ref,
        approver=evidence,
        principal=principal,
        at=ports.clock(),
    )
    return record_result("sfx.customer_model_decide", model)


CUSTOMER_MODEL_OPERATIONS: Final = (
    command_operation("sfx.customer_model_read", "L0", CustomerModelQuery, _read, writes=False),
    command_operation("sfx.customer_model_decide", "L2", DecideTermCommand, _decide),
)
