# © Artur Czarnecki. All rights reserved.

"""Test-only world of the regeneration comparison: the real SFX store and a small repository tree."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.regeneration import (
    FreezeRequest,
    FrozenCriterion,
    FrozenMeasure,
    GeneratingRunReader,
    Measurement,
    RegenerationComparisonRecord,
    RegenerationComparisons,
)
from agents.scenario_factory.takeover.scenario_list import ScenarioList, ScenarioRow
from agents.scenario_factory.tests.persistence.support import SCOPE, WORK_ITEM, Platform, at, open_scenario

HIDDEN = "applications/legal_application"
EXTRA = "tests/legal_application"
AUTHOR = PrincipalRef(principal_id="verifier", actor_kind="HUMAN")
GENERATOR = PrincipalRef(principal_id="factory", actor_kind="AGENT")
JUDGE = PrincipalRef(principal_id="judge", actor_kind="HUMAN")
DATA = {"claims.csv": b"id,amount\n1,10\n"}
SCENARIO = "ref1"


def listed(disposition: str = "GENERATE") -> ScenarioList:
    row = ScenarioRow.model_validate(
        {
            "path": HIDDEN,
            "kind": "BUSINESS_SCENARIO",
            "disposition": disposition,
            "reason": "test",
            "order": 1,
            "state": "HOLDS_CODE",
            "description_sources": [],
            "missing": [],
            "factory_record": None,
        }
    )
    return ScenarioList.model_validate(
        {
            "schema_version": "sfx.existing_scenario_list.v1",
            "operator_signature": {"signed_by": None, "signed_on": None},
            "rows": (row,),
        }
    )


def freeze_request(**changes: object) -> FreezeRequest:
    fields: dict[str, object] = {
        "scenario_id": SCENARIO,
        "work_item_id": WORK_ITEM,
        "scenario_path": HIDDEN,
        "criteria": (
            FrozenCriterion(criterion_id="AC-1", statement="every claim gets a decision"),
            FrozenCriterion(criterion_id="AC-2", statement="no claim is paid twice"),
        ),
        "data": DATA,
        "measures": (FrozenMeasure(measure_id="open_claims", unit="count", description="claims left open"),),
        "hand_built": (
            Measurement.recorded("time", 7200, "s", "log:build"),
            Measurement.not_recorded("cost"),
            Measurement.recorded("interventions", 5, "count", "log:build"),
        ),
        "hand_built_by": ("developer",),
        "further_hidden_paths": (EXTRA,),
    }
    return FreezeRequest(**{**fields, **changes})  # type: ignore[arg-type]


class World:
    def __init__(self, root: Path) -> None:
        self.platform = Platform("memory", root)
        self.records: SfxArtifactStore = self.platform.open().records
        open_scenario(self.records)
        self.comparisons = RegenerationComparisons(self.records)
        self.scope: SfxScope = SCOPE
        self.tree = root / "tree"
        for name in (f"{HIDDEN}/app.py", f"{EXTRA}/test_app.py", "templates/base.md", "applications/other/a.py"):
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_text(name, encoding="utf-8")
        self.minute = 1

    def clock(self) -> datetime:
        self.minute += 1
        return at(self.minute)

    def freeze(self, **changes: object) -> RegenerationComparisonRecord:
        return self.comparisons.freeze(
            SCOPE, freeze_request(**changes), listed=listed(), author=AUTHOR, at=self.clock()
        )

    def start(self, run_id: str = "run-1") -> RegenerationComparisonRecord:
        return self.comparisons.start_run(
            SCOPE,
            SCENARIO,
            run_id=run_id,
            criteria_digest=self.comparisons.record(SCOPE, SCENARIO).criteria_digest,
            generator=GENERATOR,
            at=self.clock(),
        )

    def finish(self, **changes: object) -> RegenerationComparisonRecord:
        fields: dict[str, object] = {
            "run_id": "run-1",
            "data": DATA,
            "cost": Measurement.recorded("cost", 40, "USD_MINOR", "meter:run-1"),
            "interventions": Measurement.recorded("interventions", 2, "count", "log:run-1"),
            "measures": (Measurement.not_recorded("open_claims"),),
            "at": self.clock(),
        }
        return self.comparisons.finish_run(SCOPE, SCENARIO, **{**fields, **changes})  # type: ignore[arg-type]

    def reader(self, run_id: str = "run-1") -> GeneratingRunReader:
        return GeneratingRunReader(self.comparisons, SCOPE, SCENARIO, run_id=run_id, root=self.tree, clock=self.clock)
