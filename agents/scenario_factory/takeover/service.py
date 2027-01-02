# © Artur Czarnecki. All rights reserved.

"""SFP-S15-02: take an existing description over.

Two entrances. ``take_over_upload`` is the product path: the documents pass source intake
(SFS-W1-04), so without a clean malware verdict there is no record. ``take_over_text`` reads a
description that already is committed text of this repository; it screens it for secrets and form,
and the record says that no malware scan was measured.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal

from intergrax.contracts.validation import compute_sha256_content_digest

from ..contracts import PrincipalRef
from ..discovery.facts import ACCEPTANCE_GROUP
from ..discovery.interview import GROUP_QUESTIONS
from ..intake import (
    IntakeScope,
    ScreeningLimits,
    SourceIntakeManifest,
    SourceIntakeService,
    SourceUpload,
    screen_upload,
)
from ..resolution.resolver import CapabilityClaim, CatalogSnapshotSource, claim_completion
from .code_screen import require_no_source_code, require_text_origin
from .document import read_document
from .errors import TakeoverRefusalCode, TakeoverRefused
from .records import (
    NEED_GROUPS,
    REQUIRED_GROUPS,
    CapabilityNeed,
    NotTaken,
    OpenQuestion,
    ScenarioTakeoverRecord,
    TakeoverSource,
    TakeoverStatement,
)

MAX_DOCUMENTS: Final = 8
MAX_DOCUMENT_BYTES: Final = 1024 * 1024

_QUESTIONS: Final = {
    **GROUP_QUESTIONS,
    "problem": "Which business problem does the scenario solve, and for whom does it happen?",
    "objective": "Which outcomes must this solve, each one measurable? One per line.",
    ACCEPTANCE_GROUP: "How will you know that each goal is met: which measure and threshold?",
}


@dataclass(frozen=True, slots=True)
class Description:
    source_id: str
    origin: str
    content: bytes


def take_over_text(
    *,
    scope: IntakeScope,
    scenario_name: str,
    given_by: PrincipalRef,
    documents: Sequence[Description],
    claims: Sequence[CapabilityClaim] = (),
    catalog: CatalogSnapshotSource | None = None,
    measured_at: datetime | None = None,
) -> ScenarioTakeoverRecord:
    texts = [_checked_text(document) for document in documents]
    _require_count(documents)
    for document in documents:
        result = screen_upload(document.content, kind="TEXT", limits=ScreeningLimits())
        if result.status != "SCAN_PASS":
            raise TakeoverRefused(
                TakeoverRefusalCode.SCREENING_FAILED,
                f"{document.origin}: {', '.join(reason.value for reason in result.reasons)}; remove it and retry",
            )
    return _record(
        scope, scenario_name, given_by, documents, texts, "MALWARE_SCAN_NOT_MEASURED", claims, catalog, measured_at
    )


def take_over_upload(
    *,
    intake: SourceIntakeService,
    authorized: IntakeScope,
    requested: IntakeScope,
    scenario_name: str,
    given_by: PrincipalRef,
    documents: Sequence[Description],
    claims: Sequence[CapabilityClaim] = (),
    catalog: CatalogSnapshotSource | None = None,
    measured_at: datetime | None = None,
    keep_manifest: Callable[[SourceIntakeManifest], None] | None = None,
) -> ScenarioTakeoverRecord:
    """``keep_manifest`` stores what intake released, also when another document is refused."""
    # Code is refused before intake, so that it is never released to the content store.
    texts = [_checked_text(document) for document in documents]
    _require_count(documents)
    outcome = intake.intake(
        authorized=authorized,
        requested=requested,
        uploads=[
            SourceUpload(
                source_id=document.source_id,
                source_kind="TEXT",
                origin=document.origin,
                data_classification="SYNTHETIC_LAB",
                allowed_use_scope="DISCOVERY_ONLY",
                content=document.content,
            )
            for document in documents
        ],
    )
    if keep_manifest is not None:
        keep_manifest(outcome.manifest)
    refused = [source for source in outcome.manifest.sources if source.validation_status != "SCAN_PASS"]
    if refused:
        reasons = ", ".join(reason.value for reason in outcome.findings[refused[0].source_id])
        raise TakeoverRefused(
            TakeoverRefusalCode.SCREENING_FAILED,
            f"{refused[0].origin}: intake did not release the document ({reasons})",
        )
    return _record(
        requested, scenario_name, given_by, documents, texts, "MALWARE_SCAN_CLEAN", claims, catalog, measured_at
    )


def verify_statements(record: ScenarioTakeoverRecord, documents: Sequence[Description]) -> None:
    """Refuse a record whose statements are not what its sources say at the cited lines."""
    record.verify_digest()
    by_id = {document.source_id: document for document in documents}
    blocks: dict[str, set[tuple[str, int, int]]] = {}
    for source in record.sources:
        document = by_id.get(source.source_id)
        if document is None or compute_sha256_content_digest(document.content) != source.content_digest:
            raise TakeoverRefused(
                TakeoverRefusalCode.SOURCE_MISMATCH, f"{source.origin}: the source is absent or was changed"
            )
        read = read_document(_checked_text(document))
        blocks[source.source_id] = {(block.text, block.line_start, block.line_end) for block in read.blocks}
    for statement in record.statements:
        if (statement.text, statement.line_start, statement.line_end) not in blocks[statement.source_id]:
            raise TakeoverRefused(
                TakeoverRefusalCode.SOURCE_MISMATCH,
                f"{statement.statement_id}: the cited lines do not state this",
            )


def _require_count(documents: Sequence[Description]) -> None:
    ids = [document.source_id for document in documents]
    if not 0 < len(ids) <= MAX_DOCUMENTS or len(set(ids)) != len(ids):
        raise TakeoverRefused(
            TakeoverRefusalCode.INVALID_SOURCE,
            f"hand in 1 to {MAX_DOCUMENTS} documents with different source ids",
        )


def _checked_text(document: Description) -> str:
    require_text_origin(document.origin)
    if len(document.content) > MAX_DOCUMENT_BYTES:
        raise TakeoverRefused(
            TakeoverRefusalCode.TOO_LARGE, f"{document.origin}: split the document; the limit is 1 MiB"
        )
    if b"\x00" in document.content:
        raise TakeoverRefused(TakeoverRefusalCode.NOT_TEXT, f"{document.origin}: binary content; hand in text")
    try:
        text = document.content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TakeoverRefused(
            TakeoverRefusalCode.NOT_TEXT, f"{document.origin}: not UTF-8 text; save it as UTF-8 and retry"
        ) from exc
    require_no_source_code(text, origin=document.origin)
    return text


def _record(
    scope: IntakeScope,
    scenario_name: str,
    given_by: PrincipalRef,
    documents: Sequence[Description],
    texts: Sequence[str],
    screening: Literal["MALWARE_SCAN_CLEAN", "MALWARE_SCAN_NOT_MEASURED"],
    claims: Sequence[CapabilityClaim],
    catalog: CatalogSnapshotSource | None,
    measured_at: datetime | None,
) -> ScenarioTakeoverRecord:
    statements: list[TakeoverStatement] = []
    not_taken: list[NotTaken] = []
    for document, text in zip(documents, texts, strict=True):
        read = read_document(text)
        statements.extend(
            TakeoverStatement.model_validate(
                {
                    "statement_id": f"{document.source_id}:L{block.line_start}",
                    "group": block.group,
                    "text": block.text,
                    "source_id": document.source_id,
                    "section": block.section,
                    "line_start": block.line_start,
                    "line_end": block.line_end,
                }
            )
            for block in read.blocks
        )
        not_taken.extend(
            NotTaken.model_validate(
                {
                    "source_id": document.source_id,
                    "reason": item.reason,
                    "line_start": item.line_start,
                    "line_end": item.line_end,
                }
            )
            for item in read.skipped
        )
    stated = {statement.group for statement in statements}
    questions = tuple(
        OpenQuestion.model_validate({"question_id": f"q.{group}", "group": group, "text": _QUESTIONS[group]})
        for group in REQUIRED_GROUPS
        if group not in stated
    )
    match, needs = _capability_needs(statements, claims, catalog, measured_at)
    return ScenarioTakeoverRecord.sealed(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        scenario_name=scenario_name,
        given_by=given_by,
        content_screening=screening,
        sources=tuple(
            TakeoverSource(
                source_id=document.source_id,
                origin=document.origin,
                content_digest=compute_sha256_content_digest(document.content),
            )
            for document in documents
        ),
        statements=tuple(statements),
        open_questions=questions,
        capability_match=match,
        capability_needs=needs,
        not_taken=tuple(not_taken),
    )


def _capability_needs(
    statements: Sequence[TakeoverStatement],
    claims: Sequence[CapabilityClaim],
    catalog: CatalogSnapshotSource | None,
    measured_at: datetime | None,
) -> tuple[Literal["MEASURED", "NOT_MEASURED"], tuple[CapabilityNeed, ...]]:
    wanted = [statement.statement_id for statement in statements if statement.group in NEED_GROUPS]
    by_need = {claim.requirement_id: claim for claim in claims}
    if len(by_need) != len(claims) or set(by_need) - set(wanted):
        raise TakeoverRefused(
            TakeoverRefusalCode.INVALID_SOURCE, "a claim names one need of the record, once; correct the claims"
        )
    if claims and (catalog is None or measured_at is None):
        raise TakeoverRefused(TakeoverRefusalCode.INVALID_SOURCE, "claims need a catalog and the time of the match")
    if not wanted or catalog is None or measured_at is None:
        return "NOT_MEASURED", tuple(
            CapabilityNeed(statement_id=item, outcome="incomplete", capability_id=None) for item in wanted
        )
    snapshot = catalog.snapshot()
    needs: list[CapabilityNeed] = []
    for statement_id in wanted:
        claim = by_need.get(statement_id)
        outcome, capability_id = "incomplete", None
        if claim is not None and claim.kind is not None:
            completion, matches = claim_completion(
                statement_id, claim, snapshot, correlation_id=f"sfx-takeover:{statement_id}", created_at=measured_at
            )
            outcome = completion.outcome.value
            if outcome == "realization_required":
                key = matches[0]
                capability_id = f"{key.kind.value}:{key.source_id}:{key.logical_id}"
        needs.append(
            CapabilityNeed.model_validate(
                {"statement_id": statement_id, "outcome": outcome, "capability_id": capability_id}
            )
        )
    return "MEASURED", tuple(needs)
