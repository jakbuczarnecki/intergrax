# © Artur Czarnecki. All rights reserved.

"""Root-cause record (CON-P-06, SFP-S8-04): a symptom, its possible causes and the evidence.

A hypothesis states both the supporting and the contradicting evidence, or that none was found.
It is shown as a cause only when it names a confirming source: a supporting item that is not one
of the findings it explains, with nothing found against it. Findings are named by id and digest;
their records belong to SFP-S8-02, and the sources named here are not resolved against a store.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, ClassVar, Literal, Self

from pydantic import ValidationError, model_validator

from agents.scenario_factory.contracts.base import (
    ArrayOf,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    PrincipalRef,
    SfxArtifactRecord,
    SfxContractModel,
    bounded,
    sorted_set,
)
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import ROOT_CAUSE_KIND
from agents.scenario_factory.proof_level import require_proven

from .errors import DiscoveryError

EvidenceKind = Literal["FINDING", "SYSTEM_RECORD", "DOCUMENT", "PERSON_STATEMENT", "MEASUREMENT"]
HypothesisStatus = Literal["HYPOTHESIS", "CONFIRMED"]
Text = Annotated[str, bounded(2000)]


class FindingRef(SfxContractModel):
    finding_id: Identifier
    finding_digest: Digest


class EvidenceItem(SfxContractModel):
    kind: EvidenceKind
    source_ref: Identifier
    source_digest: Digest
    statement: Text


class EvidenceSide(SfxContractModel):
    """The evidence on one side of a hypothesis: the items, or that a search found none."""

    items: Annotated[ArrayOf[EvidenceItem], sorted_set("source_ref")]
    none_found: bool

    @model_validator(mode="after")
    def _stated(self) -> Self:
        if bool(self.items) == self.none_found:
            raise ValueError("list the evidence items, or set none_found and list none")
        return self


class Hypothesis(SfxContractModel):
    hypothesis_id: Identifier
    statement: Text
    supporting: EvidenceSide
    contradicting: EvidenceSide
    status: HypothesisStatus
    #: ``source_ref`` of the supporting item that confirms the cause; ``None`` for a hypothesis.
    confirming_source_ref: Identifier | None

    def confirming_source(self) -> EvidenceItem | None:
        return next((item for item in self.supporting.items if item.source_ref == self.confirming_source_ref), None)

    @model_validator(mode="after")
    def _no_fact_without_a_source(self) -> Self:
        if self.status == "HYPOTHESIS":
            if self.confirming_source_ref is not None:
                raise ValueError("a hypothesis names no confirming source; set status CONFIRMED or remove it")
            return self
        source = self.confirming_source()
        if source is None:
            raise ValueError("a confirmed cause names its confirming source among the supporting evidence")
        if source.kind == "FINDING":
            raise ValueError("a finding cannot confirm its own cause; name a record, document or statement")
        if self.contradicting.items:
            raise ValueError("a cause with contradicting evidence stays a hypothesis")
        return self


class OpenQuestion(SfxContractModel):
    question_id: Identifier
    text: Text
    #: The person who can answer.
    addressed_to: Identifier
    hypothesis_id: Identifier | None


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(".!? ")


class RootCauseRecord(SfxArtifactRecord):
    """SFX-CON-P-06. Possible causes of one symptom, linked to the findings that show it."""

    SCHEMA_ID: ClassVar[str] = "sfx.root_cause_record.v1"

    schema_version: Literal["sfx.root_cause_record.v1"]
    finding_refs: Annotated[NonEmptyArrayOf[FindingRef], sorted_set("finding_id")]
    symptom: Text
    hypotheses: Annotated[NonEmptyArrayOf[Hypothesis], sorted_set("hypothesis_id")]
    open_questions: Annotated[ArrayOf[OpenQuestion], sorted_set("question_id")]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        finding_names = {ref.finding_id for ref in self.finding_refs}
        finding_digests = {ref.finding_digest for ref in self.finding_refs}
        for hypothesis in self.hypotheses:
            if _normalized(hypothesis.statement) == _normalized(self.symptom):
                raise ValueError(f"hypothesis {hypothesis.hypothesis_id} repeats the symptom; state a cause")
            source = hypothesis.confirming_source()
            if source is not None and (source.source_ref in finding_names or source.source_digest in finding_digests):
                raise ValueError(f"hypothesis {hypothesis.hypothesis_id} is confirmed by a finding it explains")
        known = {hypothesis.hypothesis_id for hypothesis in self.hypotheses}
        for question in self.open_questions:
            if question.hypothesis_id is not None and question.hypothesis_id not in known:
                raise ValueError(f"question {question.question_id} names an unknown hypothesis")
        return self


class RootCauseService:
    """Seals and stores root-cause records; a changed content is a new version."""

    def __init__(self, *, records: SfxArtifactStore) -> None:
        self._records = records

    def record(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        work_item_id: str,
        root_cause_id: str,
        finding_refs: Sequence[FindingRef],
        symptom: str,
        hypotheses: Sequence[Hypothesis],
        open_questions: Sequence[OpenQuestion],
        created_by: PrincipalRef,
        created_at: datetime,
    ) -> RootCauseRecord:
        artifact_id = sfx_artifact_id(scenario_id, ROOT_CAUSE_KIND, root_cause_id)
        number = self._records.current_version_number(scope, artifact_id)
        try:
            record = RootCauseRecord.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=work_item_id,
                scenario_id=scenario_id,
                artifact_id=artifact_id,
                version=number + 1,
                created_at=created_at.isoformat(),
                created_by=created_by,
                finding_refs=tuple(finding_refs),
                symptom=symptom,
                hypotheses=tuple(hypotheses),
                open_questions=tuple(open_questions),
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = "/".join(str(part) for part in first["loc"])
            raise DiscoveryError("sfx.root_cause.invalid", f"{where}: {first['msg']}") from error
        current = self._records.current(scope, artifact_id, RootCauseRecord)
        stamp = {"version", "created_at", "canonical_digest"}
        if current is not None and current.model_dump(exclude=stamp) == record.model_dump(exclude=stamp):
            return current
        self._records.append_envelope(scope, record)
        return record


def _line(text: str) -> str:
    return " ".join(text.split())


def _evidence(title: str, side: EvidenceSide) -> list[str]:
    if side.none_found:
        return [f"  {title}: none was found"]
    return [f"  {title}:"] + [f"    - {_line(item.statement)} [{item.kind} {item.source_ref}]" for item in side.items]


def render_root_cause(record: RootCauseRecord) -> str:
    """Text for a reader; only a confirmed cause is called a cause. Entries are kept on one line."""
    record.verify_digest()
    require_proven(record.SCHEMA_ID, record.model_dump(mode="json", by_alias=True))
    lines = [f"Symptom: {_line(record.symptom)}"]
    lines.append("Findings: " + ", ".join(ref.finding_id for ref in record.finding_refs))
    for hypothesis in record.hypotheses:
        label = "Confirmed cause" if hypothesis.status == "CONFIRMED" else "Hypothesis (not confirmed)"
        lines.append(f"{label}: {_line(hypothesis.statement)}")
        if hypothesis.status == "CONFIRMED":
            lines.append(f"  Confirming source: {hypothesis.confirming_source_ref}")
        lines.extend(_evidence("Supporting evidence", hypothesis.supporting))
        lines.extend(_evidence("Contradicting evidence", hypothesis.contradicting))
    lines.extend(
        f"Open question for {question.addressed_to}: {_line(question.text)}" for question in record.open_questions
    )
    return "\n".join(lines) + "\n"
