# © Artur Czarnecki. All rights reserved.

"""SFP-S15-02: what the text states keeps its source; what it does not state becomes a question."""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agents.scenario_factory.canonical import CanonicalizationError
from agents.scenario_factory.takeover.errors import TakeoverRefusalCode, TakeoverRefused
from agents.scenario_factory.takeover.records import REQUIRED_GROUPS, ScenarioTakeoverRecord
from agents.scenario_factory.takeover.service import Description, take_over_text, verify_statements
from agents.scenario_factory.tests.resolution.support import catalog, claim
from agents.scenario_factory.tests.takeover.support import (
    DESCRIPTION,
    PERSON,
    SCOPE,
    description,
    take,
)

pytestmark = pytest.mark.unit

_AT = datetime(2027, 1, 1, tzinfo=UTC)


def _texts(record: ScenarioTakeoverRecord, group: str) -> list[str]:
    return [item.text for item in record.statements if item.group == group]


def test_stated_parts_are_taken_with_their_place_in_the_source() -> None:
    record = take()
    lines = DESCRIPTION.splitlines()

    assert _texts(record, "actors") == ["Customers", "The returns clerk"]
    assert _texts(record, "business_rules") == ["Refund window | thirty days"]
    for statement in record.statements:
        assert statement.source_id == "returns.md"
        assert statement.section
        assert statement.text.split(" | ")[0] in lines[statement.line_start - 1]
    assert record.given_by == PERSON
    assert record.content_screening == "MALWARE_SCAN_NOT_MEASURED"


def test_what_the_text_does_not_state_is_an_open_question() -> None:
    record = take()
    asked = {item.group for item in record.open_questions}
    stated = {item.group for item in record.statements}

    assert asked == set(REQUIRED_GROUPS) - stated
    assert {"objective", "outputs", "decision_points", "acceptance_criteria", "non_functional"} <= asked


def test_expected_results_platform_sections_and_placeholders_are_not_statements() -> None:
    record = take()
    everything = " ".join(item.text for item in record.statements)

    assert "refund of 100" not in everything
    assert "about the platform" not in everything
    assert "A -> B" not in everything
    assert "qualified" not in everything
    reasons = {item.reason for item in record.not_taken}
    assert reasons == {"UNRECOGNIZED_SECTION", "EXPECTED_RESULT_WITHHELD", "FENCED_BLOCK", "PLACEHOLDER"}


@pytest.mark.parametrize(
    "sentence",
    [
        "The trap: PASS because something plausible came back.",
        "**Falsifiable claim:** no write happens.",
        "The expected result is one refund.",
    ],
)
def test_a_sentence_that_says_how_a_run_is_judged_is_withheld(sentence: str) -> None:
    record = take(description(f"### Real problem\n\nRefunds pass through three desks.\n\n{sentence}\n"))

    assert [item.text for item in record.statements] == ["Refunds pass through three desks."]
    assert {item.reason for item in record.not_taken} == {"EXPECTED_RESULT_WITHHELD"}


def test_a_subsection_of_a_withheld_section_stays_withheld() -> None:
    record = take(description("### PASS\n\n#### Rules\n\nPay 100.\n\n### Outputs\n\nA letter.\n"))

    assert [item.text for item in record.statements] == ["A letter."]


def test_a_text_without_headings_is_kept_but_answers_nothing() -> None:
    record = take(description("We pay suppliers late.\n\nNobody knows why.\n"))

    assert {item.group for item in record.statements} == {"unclassified"}
    assert {item.group for item in record.open_questions} == set(REQUIRED_GROUPS)


def test_a_record_without_a_question_for_a_missing_part_is_invalid() -> None:
    data = take().model_dump(mode="json")
    data["open_questions"] = data["open_questions"][1:]

    with pytest.raises(ValidationError, match="open question"):
        ScenarioTakeoverRecord.model_validate(data)


def test_a_statement_without_a_source_of_the_record_is_invalid() -> None:
    data = take().model_dump(mode="json")
    data["statements"][0]["source_id"] = "somebody.md"

    with pytest.raises(ValidationError, match="names a source"):
        ScenarioTakeoverRecord.model_validate(data)


def test_statements_are_checked_against_their_source() -> None:
    record = take()
    verify_statements(record, (description(),))

    invented = record.statements[0].model_copy(update={"text": "Refunds are paid at once."})
    data = {**dict(record), "statements": (invented, *record.statements[1:])}
    data.pop("canonical_digest")
    changed = ScenarioTakeoverRecord.sealed(**data)

    with pytest.raises(TakeoverRefused) as refused:
        verify_statements(changed, (description(),))
    assert refused.value.code is TakeoverRefusalCode.SOURCE_MISMATCH


def test_a_changed_source_or_record_is_refused() -> None:
    record = take()

    with pytest.raises(TakeoverRefused) as refused:
        verify_statements(record, (description(DESCRIPTION + "\nMore.\n"),))
    assert refused.value.code is TakeoverRefusalCode.SOURCE_MISMATCH
    with pytest.raises(CanonicalizationError):
        verify_statements(record.model_copy(update={"scenario_name": "other"}), (description(),))


def test_without_a_catalog_no_capability_is_measured() -> None:
    record = take()

    assert record.capability_match == "NOT_MEASURED"
    assert record.capability_needs
    assert record.missing_capabilities() == record.capability_needs


def test_claims_are_matched_against_the_catalog_and_the_rest_stays_missing() -> None:
    needs = [item.statement_id for item in take().capability_needs]
    record = take_over_text(
        scope=SCOPE,
        scenario_name="returns_handling",
        given_by=PERSON,
        documents=(description(),),
        claims=(claim(needs[0], "rules.vat_check"), claim(needs[1], "not.in.catalog")),
        catalog=catalog(("rules.vat_check",)),
        measured_at=_AT,
    )
    outcomes = {item.statement_id: item.outcome for item in record.capability_needs}

    assert record.capability_match == "MEASURED"
    assert outcomes[needs[0]] == "realization_required"
    assert outcomes[needs[1]] == "missing_capability"
    assert needs[0] not in {item.statement_id for item in record.missing_capabilities()}
    assert len(record.missing_capabilities()) == len(needs) - 1


def test_a_claim_for_something_the_record_does_not_need_is_refused() -> None:
    with pytest.raises(TakeoverRefused) as refused:
        take_over_text(
            scope=SCOPE,
            scenario_name="returns_handling",
            given_by=PERSON,
            documents=(description(),),
            claims=(claim("nobody", "rules.vat_check"),),
            catalog=catalog(("rules.vat_check",)),
            measured_at=_AT,
        )
    assert refused.value.code is TakeoverRefusalCode.INVALID_SOURCE


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"\x00binary", TakeoverRefusalCode.NOT_TEXT),
        (b"\xff\xfe\xfa", TakeoverRefusalCode.NOT_TEXT),
        (b"x" * (1024 * 1024 + 1), TakeoverRefusalCode.TOO_LARGE),
        (b"### Real problem\n\n" + b"word " * 500 + b"\n", TakeoverRefusalCode.TOO_LARGE),
        (
            b"### Real problem\n\napi_key = 'sk-live-4f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c'\n",
            TakeoverRefusalCode.SCREENING_FAILED,
        ),
    ],
    ids=["nul", "not-utf8", "too-large", "long-line", "secret"],
)
def test_malformed_and_hostile_documents_are_refused(content: bytes, code: TakeoverRefusalCode) -> None:
    document = Description(source_id="x", origin="x.md", content=content)

    with pytest.raises(TakeoverRefused) as refused:
        take(document)
    assert refused.value.code is code


def test_two_documents_with_one_source_id_are_refused() -> None:
    with pytest.raises(TakeoverRefused) as refused:
        take(description(), description())
    assert refused.value.code is TakeoverRefusalCode.INVALID_SOURCE


def test_a_long_hostile_line_is_read_in_linear_time() -> None:
    started = time.monotonic()
    with pytest.raises(TakeoverRefused):
        take(description("import " + "a, " * 100_000 + "!\n" + "from x import " + "a," * 100_000 + "(\n"))

    assert time.monotonic() - started < 10
