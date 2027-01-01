# © Artur Czarnecki. All rights reserved.

"""Golden and negative validator cases on REF-1."""

from __future__ import annotations

import json
from typing import Any

import pytest
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.discovery import (
    ScopeMismatchError,
    next_question,
    start_discovery,
    submit_answer,
)
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.specification import (
    SpecificationInvalidError,
    compose_specification,
    draft_specification,
    specification_notices,
    validate_specification,
)

pytestmark = pytest.mark.unit

SCOPE = SfxScope("tenant-a", "ws-a")


@pytest.fixture
def ref1(ref1_problem, ref1_answers, human, now):
    """The problem and a fully answered REF-1 discovery record."""
    record = start_discovery(SCOPE, ref1_problem, artifact_id="discovery-1", created_by=human, created_at=now)
    while (question := next_question(SCOPE, ref1_problem, record)) is not None:
        record = submit_answer(
            SCOPE,
            ref1_problem,
            record,
            question_id=question.question_id,
            answer=ref1_answers[question.question_id],
            answered_by=human,
            created_at=now,
        )
    return ref1_problem, record


def _compose_args(human: PrincipalRef, now: str) -> dict[str, Any]:
    return {
        "artifact_id": "spec-1",
        "version": 1,
        "scenario_slug": "invoice_validation",
        "created_by": human,
        "created_at": now,
    }


def _codes(ref1, document):
    problem, record = ref1
    return [
        (issue.pointer, issue.code)
        for issue in validate_specification(SCOPE, document, problem=problem, discovery=record)
    ]


def test_golden_ref1_specification_is_valid_and_deterministic(ref1, human, now):
    first = compose_specification(SCOPE, *ref1, **_compose_args(human, now))
    second = compose_specification(SCOPE, *ref1, **_compose_args(human, now))

    assert first.canonical_digest == second.canonical_digest
    assert [c.criterion_id for c in first.acceptance_criteria] == ["SC-1"]
    assert first.field_provenance["actors"] == "INFERRED"
    assert first.field_provenance["acceptance_criteria"] == "ANSWERED"
    assert _codes(ref1, first.model_dump(mode="json")) == []


def test_goal_without_acceptance_truth_blocks(ref1_problem, human, now):
    record = start_discovery(SCOPE, ref1_problem, artifact_id="discovery-1", created_by=human, created_at=now)

    with pytest.raises(SpecificationInvalidError) as error:
        compose_specification(SCOPE, ref1_problem, record, **_compose_args(human, now))

    assert ("/acceptance_criteria", "sfx.spec.goal_without_acceptance_truth") in [
        (issue.pointer, issue.code) for issue in error.value.issues
    ]


def test_placeholder_truth_is_rejected_at_its_pointer(ref1, human, now):
    document = draft_specification(
        SCOPE,
        *ref1,
        **_compose_args(human, now),
        edits={"acceptance_criteria": [{"criterion_id": "SC-1", "statement": "s", "measured_by": "TBD"}]},
    )

    assert _codes(ref1, document) == [
        ("/acceptance_criteria/0/measured_by", "sfx.spec.acceptance_truth_not_measurable")
    ]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"title": None}, ("/title", "sfx.spec.value_invalid")),
        ({"authority_level_requested": "L3"}, ("/authority_level_requested", "sfx.spec.value_invalid")),
        ({"unexpected": 1}, ("", "sfx.spec.field_unknown")),
    ],
)
def test_schema_violations_have_pointers(ref1, human, now, change, expected):
    document = compose_specification(SCOPE, *ref1, **_compose_args(human, now)).model_dump(mode="json")
    document.update(change)

    assert expected in _codes(ref1, document)


def test_missing_field_has_a_pointer(ref1, human, now):
    document = compose_specification(SCOPE, *ref1, **_compose_args(human, now)).model_dump(mode="json")
    del document["objective"]

    assert ("/objective", "sfx.spec.field_missing") in _codes(ref1, document)


def test_tampered_content_fails_the_digest(ref1, human, now):
    document = compose_specification(SCOPE, *ref1, **_compose_args(human, now)).model_dump(mode="json")
    document["objective"] = "Pay every invoice"

    assert _codes(ref1, document) == [("/canonical_digest", "sfx.spec.digest_mismatch")]


def test_stale_discovery_reference_is_rejected(ref1, human, now):
    document = compose_specification(SCOPE, *ref1, **_compose_args(human, now)).model_dump(mode="json")
    document["discovery_record_ref"]["version"] += 1
    document["canonical_digest"] = canonical_digest(document)

    assert _codes(ref1, document) == [("/discovery_record_ref", "sfx.spec.discovery_ref_mismatch")]


def test_specification_of_another_tenant_is_refused(ref1, human, now):
    problem, record = ref1
    document = compose_specification(SCOPE, *ref1, **_compose_args(human, now)).model_dump(mode="json")
    document["tenant_id"] = "tenant-b"

    with pytest.raises(ScopeMismatchError):
        validate_specification(SCOPE, document, problem=problem, discovery=record)
    with pytest.raises(ScopeMismatchError):
        compose_specification(SfxScope("tenant-b", "ws-a"), *ref1, **_compose_args(human, now))


def test_a_missing_target_and_reworded_goals_are_noticed(ref1, human, now):
    problem, record = ref1
    document = draft_specification(SCOPE, problem, record, **_compose_args(human, now))

    def notices(changed):
        return [(item.pointer, item.code) for item in specification_notices(changed, problem=problem, discovery=record)]

    assert notices(document) == [("/non_functional", "sfx.spec.targets_not_set")]

    half = json.loads(json.dumps(document))
    half["non_functional"]["volume_per_day"] = 1
    (left,) = specification_notices(half, problem=problem, discovery=record)
    assert left.code == "sfx.spec.targets_not_set"
    assert "no target is set for speed," in left.message

    reworded = json.loads(json.dumps(document))
    reworded["non_functional"] = dict.fromkeys(reworded["non_functional"], 1)
    reworded["acceptance_criteria"][0]["statement"] = "Something easier."
    reworded["acceptance_criteria"][0]["measured_by"] = "A look at the result."
    assert notices(reworded) == [
        ("/acceptance_criteria/0/measured_by", "sfx.spec.measure_reworded"),
        ("/acceptance_criteria/0/statement", "sfx.spec.goal_reworded"),
    ]


def test_targets_set_by_hand_are_shown_next_to_the_answer(ref1, human, now):
    problem, record = ref1
    targets = {"latency_p95_target_ms": 1, "volume_per_day": 1}
    args = {**_compose_args(human, now), "edits": {"non_functional": targets}}
    document = draft_specification(SCOPE, problem, record, **args)

    (notice,) = specification_notices(document, problem=problem, discovery=record)
    assert (notice.pointer, notice.code) == ("/non_functional", "sfx.spec.targets_set_by_hand")
    answer = next(fact.statement for fact in record.inferred_facts if fact.fact_id == "group:non_functional")
    assert notice.message.endswith(answer)

    document["non_functional"]["latency_p95_target_ms"] = None
    codes = [item.code for item in specification_notices(document, problem=problem, discovery=record)]
    assert codes == ["sfx.spec.targets_not_set", "sfx.spec.targets_set_by_hand"]
