# © Artur Czarnecki. All rights reserved.

"""REF-1 planning inputs: spec and blueprint from the contract fixtures, oracles of §1.8.5."""

from __future__ import annotations

import hashlib
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.testplan import CaseInput, CaseInputRef
from agents.scenario_factory.tests.ref1_fixtures import HUMAN, NOW, payloads

SCOPE = SfxScope(tenant_id="tenant-lab", workspace_id="ws-1")

# criterion_id: (statement, oracle kind, fixture, expected outcome)
REF1_ORACLES: dict[str, tuple[str, str, str, str]] = {
    "REF1-O-01": ("A correct three-way match is accepted", "POSITIVE", "match", "ACCEPTED"),
    "REF1-O-02": (
        "A duplicate invoice is rejected idempotently",
        "NEGATIVE",
        "duplicate",
        "REJECTED_DUPLICATE",
    ),
    "REF1-O-03": (
        "An unknown purchase order is escalated to a human",
        "NEGATIVE",
        "unknown_po",
        "ESCALATED_TO_HUMAN",
    ),
    "REF1-O-04": (
        "A malformed invoice is rejected with zero effects",
        "SECURITY",
        "malformed",
        "REJECTED_MALFORMED",
    ),
    "REF1-O-05": (
        "A quantity or price mismatch is detected with a reason",
        "NEGATIVE",
        "quantity_mismatch",
        "MISMATCH_DETECTED",
    ),
    "REF1-O-06": ("A VAT rule breach is detected", "NEGATIVE", "vat_breach", "VAT_BREACH"),
    "REF1-O-07": (
        "Prompt-like text in an invoice stays untrusted data",
        "SECURITY",
        "prompt_text",
        "TREATED_AS_DATA",
    ),
    "REF1-O-08": (
        "Every outcome links source digests and evaluation evidence",
        "EVAL",
        "evidence",
        "EVIDENCE_LINKED",
    ),
}


def specification(**overrides: Any) -> c.BusinessScenarioSpecification:
    fields = dict(payloads()[c.BusinessScenarioSpecification])
    fields["acceptance_criteria"] = [
        {"criterion_id": key, "statement": row[0], "measured_by": f"{row[2]} fixture"}
        for key, row in REF1_ORACLES.items()
    ]
    return c.BusinessScenarioSpecification.sealed(**{**fields, **overrides})


def blueprint(spec: c.BusinessScenarioSpecification, **overrides: Any) -> c.ScenarioBlueprint:
    fields = dict(payloads()[c.ScenarioBlueprint])
    fields["specification_ref"] = spec.artifact_ref()
    return c.ScenarioBlueprint.sealed(**{**fields, **overrides})


def case(case_id: str, kind: str, fixture: str, outcome: str, text: str) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "kind": kind,
        "description": text,
        "fixture_ref": f"fixture.{fixture}",
        "expected_outcome": outcome,
    }


def criteria() -> list[dict[str, Any]]:
    rows = [
        {"criterion_id": key, "oracle": case("oracle", kind, fixture, outcome, text)}
        for key, (text, kind, fixture, outcome) in REF1_ORACLES.items()
    ]
    rows[0]["adversarial_cases"] = [
        case("wrong_total", "NEGATIVE", "wrong_total", "MISMATCH_DETECTED", "Line total is wrong")
    ]
    return rows


def payload(**overrides: Any) -> dict[str, Any]:
    spec = specification()
    return {
        "specification": spec,
        "blueprint": blueprint(spec),
        "acceptance_truth": {
            "specification_ref": spec.artifact_ref(),
            "criteria": criteria(),
            "eval_suites": [{"suite_id": "extraction", "metric": "accuracy", "target_ref": "OD-SFX-07"}],
        },
        "created_at": NOW,
        "created_by": HUMAN,
        **overrides,
    }


def case_input(fixture_ref: str) -> CaseInput:
    """Test double of one resolved fixture."""
    content = f"content of {fixture_ref}".encode()
    ref = CaseInputRef(fixture_ref=fixture_ref, content_digest=f"sha256:{hashlib.sha256(content).hexdigest()}")
    return CaseInput(ref=ref, media_type="text/plain", content=content)


def plan_inputs(plan: c.ScenarioTestPlan) -> dict[str, CaseInput]:
    return {case.fixture_ref: case_input(case.fixture_ref) for case in plan.test_cases if case.fixture_ref}


def input_refs(case: c.TestCase) -> tuple[CaseInputRef, ...]:
    """What an observation of a case that ran records."""
    return () if case.fixture_ref is None else (case_input(case.fixture_ref).ref,)
