# © Artur Czarnecki. All rights reserved.

"""REF-1 recorded run whose cases all pass or one fails, plus value request builders.

Built on the reporting fixtures: the evidence owner and the sandbox run record are test doubles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.tests.ref1_fixtures import HUMAN, NOW
from agents.scenario_factory.tests.reporting import support as reporting
from agents.scenario_factory.value import (
    DeclaredMoney,
    DeclaredNumber,
    DeclaredShare,
    HandoffRequest,
    InputSource,
    PilotTerms,
    RunInput,
    ValueRequest,
)

SCOPE = reporting.SCOPE
AUTHOR = c.PrincipalRef.model_validate(HUMAN)


def money(value: int, currency: str = "EUR", source: InputSource = "OPERATOR_PROVIDED") -> DeclaredMoney:
    return DeclaredMoney(value=value, currency=currency, source=source, reference="interview:cost")


def number(value: int, source: InputSource = "OPERATOR_PROVIDED") -> DeclaredNumber:
    return DeclaredNumber(value=value, source=source, reference="interview:volume")


def share(value: int) -> DeclaredShare:
    return DeclaredShare(value=value, source="ESTIMATED", reference="workshop:share")


def terms(**overrides: Any) -> PilotTerms:
    fields: dict[str, Any] = {
        "environment": "LAB",
        "authority_level": "L2",
        "data_origins": ("SYNTHETIC",),
        "writes_to_client_systems": False,
        "uses_production_credentials": False,
        "human_submit": True,
        "self_service": False,
        "states_a_price": False,
    }
    return PilotTerms(**{**fields, **overrides})


@dataclass
class Delivery:
    world: reporting.World
    run: RunInput
    report: c.ScenarioRunReport

    def request(self, **overrides: Any) -> ValueRequest:
        fields: dict[str, Any] = {
            "tenant_id": SCOPE.tenant_id,
            "workspace_id": SCOPE.workspace_id,
            "scenario_id": self.report.scenario_id,
            "requested_at": NOW,
            "runs": (self.run,),
            "manual_minutes_per_case": number(10),
            "cases_per_month": number(1000),
            "cost_per_hour": money(3000),
            "automated_share_bp": share(8000),
            "run_cost_per_case": money(20),
        }
        return ValueRequest.sealed(**{**fields, **overrides})

    def handoff_request(self, **overrides: Any) -> HandoffRequest:
        fields: dict[str, Any] = {
            "tenant_id": SCOPE.tenant_id,
            "workspace_id": SCOPE.workspace_id,
            "scenario_id": self.report.scenario_id,
            "runs": (self.run,),
            "pilot_terms": terms(),
        }
        return HandoffRequest.sealed(**{**fields, **overrides})


def delivery(tmp_path: Path, *, passing: bool = True, cost: int | None = None, currency: str = "EUR") -> Delivery:
    """``passing`` removes the deliberately wrong case of the reporting fixtures."""
    wrong = reporting.WRONG_CASE
    if passing:
        reporting.WRONG_CASE = ""
    try:
        world = reporting.world(tmp_path)
    finally:
        reporting.WRONG_CASE = wrong
    if cost is not None:
        world.evidence.facts = reporting.run_facts(
            measurements=c.RunMeasurements(
                latency_p50_ms=None,
                latency_p95_ms=None,
                throughput_per_minute=None,
                tokens_total=None,
                cost_minor_units=cost,
                currency=currency,
            ),
            measurements_evidence_ref="test-evidence:cost",
        )
    report = world.report().run_report
    world.records.append_envelope(SCOPE, report)
    run = RunInput(
        run_report_ref=report.artifact_ref(),
        mission_id=reporting.MISSION_ID,
        candidate_id=reporting.CANDIDATE_ID,
    )
    return Delivery(world, run, report)
