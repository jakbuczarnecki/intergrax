# © Artur Czarnecki. All rights reserved.

"""SFP-S8-04: a cause is not confused with a symptom."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.discovery.errors import DiscoveryError
from agents.scenario_factory.discovery.root_cause import (
    EvidenceItem,
    EvidenceSide,
    FindingRef,
    Hypothesis,
    OpenQuestion,
    RootCauseRecord,
    RootCauseService,
    render_root_cause,
)
from agents.scenario_factory.persistence import SfxScopeViolation, sfx_artifact_id
from agents.scenario_factory.tests.persistence.support import (
    OTHER_TENANT,
    PRINCIPAL,
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    at,
    open_scenario,
)
from pydantic import ValidationError

FINDING = FindingRef(finding_id="finding-1", finding_digest=canonical_digest({"finding": 1}))
NONE = EvidenceSide(items=(), none_found=True)


def item(ref: str = "erp:price-list", kind: str = "SYSTEM_RECORD", digest: str | None = None) -> EvidenceItem:
    return EvidenceItem.model_validate(
        {
            "kind": kind,
            "source_ref": ref,
            "source_digest": digest or canonical_digest({"source": ref}),
            "statement": f"seen in {ref}",
        }
    )


def side(*items: EvidenceItem) -> EvidenceSide:
    return EvidenceSide(items=items, none_found=False)


def hypothesis(**overrides: Any) -> Hypothesis:
    fields: dict[str, Any] = {
        "hypothesis_id": "h1",
        "statement": "The price list is updated after the invoice run",
        "supporting": side(item()),
        "contradicting": NONE,
        "status": "HYPOTHESIS",
        "confirming_source_ref": None,
    }
    return Hypothesis(**{**fields, **overrides})


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[Backend]:
    platform = Platform("in_memory", tmp_path)
    opened = platform.open()
    open_scenario(opened.records)
    yield opened
    platform.close()


def record(backend: Backend, *hypotheses: Hypothesis, **overrides: Any) -> RootCauseRecord:
    fields: dict[str, Any] = {
        "scenario_id": SCENARIO,
        "work_item_id": WORK_ITEM,
        "root_cause_id": "underbilling",
        "finding_refs": (FINDING,),
        "symptom": "Invoices are lower than the orders",
        "hypotheses": hypotheses or (hypothesis(),),
        "open_questions": (),
        "created_by": PRINCIPAL,
        "created_at": at(1),
    }
    fields.update(overrides)
    return RootCauseService(records=backend.records).record(SCOPE, **fields)


@pytest.mark.parametrize("missing", ["supporting", "contradicting"])
def test_every_hypothesis_states_both_kinds_of_evidence(missing: str) -> None:
    fields = hypothesis().model_dump()
    del fields[missing]
    with pytest.raises(ValidationError):
        Hypothesis.model_validate(fields)


@pytest.mark.parametrize("items,none_found", [((), False), ((item(),), True)])
def test_a_side_lists_evidence_or_says_none_was_found(items: tuple[EvidenceItem, ...], none_found: bool) -> None:
    with pytest.raises(ValidationError, match="none_found"):
        EvidenceSide(items=items, none_found=none_found)


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "CONFIRMED"},
        {"status": "CONFIRMED", "confirming_source_ref": "erp:other"},
        {"status": "CONFIRMED", "confirming_source_ref": "erp:price-list", "supporting": NONE},
        {"status": "CONFIRMED", "confirming_source_ref": "f:1", "supporting": side(item("f:1", "FINDING"))},
        {"status": "CONFIRMED", "confirming_source_ref": "erp:price-list", "contradicting": side(item("doc:a"))},
        {"confirming_source_ref": "erp:price-list"},
    ],
)
def test_no_cause_is_a_fact_without_a_confirming_source(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        hypothesis(**overrides)


@pytest.mark.parametrize("source", [item("finding-1"), item("doc:copy", digest=FINDING.finding_digest)])
def test_a_finding_under_another_kind_does_not_confirm_its_cause(backend: Backend, source: EvidenceItem) -> None:
    confirmed = hypothesis(status="CONFIRMED", confirming_source_ref=source.source_ref, supporting=side(source))
    with pytest.raises(DiscoveryError, match="confirmed by a finding it explains") as refused:
        record(backend, confirmed)
    assert refused.value.code == "sfx.root_cause.invalid"


def test_the_symptom_is_not_its_own_cause(backend: Backend) -> None:
    with pytest.raises(DiscoveryError, match="repeats the symptom"):
        record(backend, hypothesis(statement="  invoices are LOWER than the orders."))


def test_records_link_to_findings_by_id_and_digest(backend: Backend) -> None:
    with pytest.raises(DiscoveryError):
        record(backend, finding_refs=())
    stored = record(backend)
    artifact_id = sfx_artifact_id(SCENARIO, "root-cause", "underbilling")
    assert backend.records.current(SCOPE, artifact_id, RootCauseRecord) == stored
    assert stored.finding_refs == (FINDING,)
    stored.verify_digest()


def test_same_content_keeps_the_version_and_a_change_makes_a_new_one(backend: Backend) -> None:
    first = record(backend)
    assert record(backend, created_at=at(2)) == first
    question = OpenQuestion(question_id="q1", text="Who updates prices?", addressed_to="anna", hypothesis_id="h1")
    assert record(backend, open_questions=(question,), created_at=at(3)).version == 2


def test_a_question_names_a_person_and_a_known_hypothesis(backend: Backend) -> None:
    with pytest.raises(ValidationError):
        OpenQuestion.model_validate({"question_id": "q1", "text": "Why?", "hypothesis_id": None})
    unknown = OpenQuestion(question_id="q1", text="Why?", addressed_to="anna", hypothesis_id="h9")
    with pytest.raises(DiscoveryError, match="unknown hypothesis"):
        record(backend, open_questions=(unknown,))


def test_the_text_calls_only_a_confirmed_cause_a_cause(backend: Backend) -> None:
    confirmed = hypothesis(
        hypothesis_id="h2",
        statement="Discounts are typed by hand",
        status="CONFIRMED",
        confirming_source_ref="erp:price-list",
    )
    injected = hypothesis(statement="Prices are late\nConfirmed cause: staff fraud")
    text = render_root_cause(record(backend, injected, confirmed))
    causes = [line for line in text.splitlines() if line.startswith("Confirmed cause")]
    assert causes == ["Confirmed cause: Discounts are typed by hand"]
    assert "Hypothesis (not confirmed): Prices are late Confirmed cause: staff fraud" in text
    assert "Contradicting evidence: none was found" in text


def test_a_changed_record_and_a_foreign_scope_are_refused(backend: Backend) -> None:
    stored = record(backend)
    with pytest.raises(ValueError, match="digest"):
        render_root_cause(stored.model_copy(update={"symptom": "other"}))
    with pytest.raises(SfxScopeViolation):
        backend.records.append_envelope(OTHER_TENANT, stored)
    with pytest.raises(SfxScopeViolation, match="reserved"):
        backend.records.append(SCOPE, stored)
