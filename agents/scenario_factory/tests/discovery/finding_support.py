# © Artur Czarnecki. All rights reserved.

"""A recorded diagnostic run over synthetic CSV exports of two systems.

The store, the run record and the check are real; the source of released fixtures is a test double
that hands back the bytes it was given.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import agents.scenario_factory.contracts as c
from agents.scenario_factory.discovery.finding_check import record_digest
from agents.scenario_factory.discovery.finding_service import DiagnosticFindingService, FindingDraft
from agents.scenario_factory.discovery.findings import (
    DiagnosticFinding,
    Loss,
    LossLine,
    LossTerm,
    RecordRef,
    SourceLayout,
)
from agents.scenario_factory.execution.models import CaseObservation, SandboxRunResult
from agents.scenario_factory.execution.recorded import SandboxRunRecorder
from agents.scenario_factory.intake.read_csv import read_csv
from agents.scenario_factory.intake.tabular import ExportLimits
from agents.scenario_factory.testplan import CaseInput, CaseInputRef
from agents.scenario_factory.tests.persistence.support import (
    PRINCIPAL,
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    at,
    open_scenario,
)
from agents.scenario_factory.tests.ref1_fixtures import payloads
from intergrax.contracts.validation import compute_sha256_content_digest

RUN_ID = "diagnostic-run-1"
AUTHOR = c.PrincipalRef.model_validate(PRINCIPAL)
SHA = "a" * 40

ERP = (
    "line_id,invoice_no,qty,price,agreed_price,currency\n"
    "E1,INV-100,10,12.50,11.00,EUR\n"
    "E2,INV-101,3,100.10,100.00,EUR\n"
    "E3,INV-102,1,500.00,0,EUR\n"
    "E4,INV-102,1,500.00,0,EUR\n"
    "E5,INV-200,2,40.00,30.00,USD\n"
    "E6,INV-300,1,text,1,EUR\n"
)
BANK = "ref;invoice;amount;ccy;name\nB1;inv 102;500,00;EUR;Anna\nB2;INV-102;500,00;EUR;Piotr\nB3;INV-900;75,00;;Ewa\n"
CONTENT = {"erp": ERP.encode(), "bank": BANK.encode()}

ERP_LAYOUT = SourceLayout(
    source="erp",
    format="CSV",
    key_column="line_id",
    identity_columns=("invoice_no",),
    currency_column="currency",
)
BANK_LAYOUT = SourceLayout(
    source="bank",
    format="CSV",
    key_column="ref",
    identity_columns=("invoice",),
    currency_column="ccy",
    decimal_separator=",",
    delimiter=";",
)
LAYOUTS = {"erp": ERP_LAYOUT, "bank": BANK_LAYOUT}


def ref(source: str, key: str, content: Mapping[str, bytes] = CONTENT) -> RecordRef:
    layout = LAYOUTS[source]
    table = read_csv(
        content[source],
        table=source,
        source_id=source,
        digest=compute_sha256_content_digest(content[source]),
        limits=ExportLimits(),
        separator=layout.decimal_separator,
        delimiter=layout.delimiter,
    )
    index = table.column_index(layout.key_column)
    assert index is not None
    record = next(item for item in table.records if item.values[index].text == key)
    return RecordRef(source=source, record_key=key, content_digest=record_digest(table, record))


def term(source: str, key: str, *factors: str, sign: str = "PLUS") -> LossTerm:
    return LossTerm.model_validate({"source": source, "record_key": key, "sign": sign, "factors": factors})


def overcharge(key: str) -> tuple[LossTerm, LossTerm]:
    return term("erp", key, "qty", "price"), term("erp", key, "qty", "agreed_price", sign="MINUS")


def draft(
    finding_id: str,
    amount: str,
    lines: Mapping[str, Collection[LossTerm]],
    *,
    currency: str = "EUR",
    refs: tuple[RecordRef, ...] | None = None,
    statement: str = "Invoiced above the agreed price",
    layouts: tuple[SourceLayout, ...] | None = None,
) -> FindingDraft:
    loss = Loss(
        amount=amount,
        currency=currency,
        lines=tuple(LossLine(line_id=name, terms=tuple(terms)) for name, terms in lines.items()),
    )
    used = {(item.source, item.record_key) for terms in lines.values() for item in terms}
    stated = tuple(ref(*pair) for pair in sorted(used)) if refs is None else refs
    sources = sorted({item.source for item in stated})
    return FindingDraft(
        finding_id=finding_id,
        statement=statement,
        confidence="HIGH",
        owner="role:accounts-payable",
        layouts=tuple(LAYOUTS[name] for name in sources) if layouts is None else layouts,
        record_refs=stated,
        loss=loss,
    )


@dataclass
class Fixtures:
    """Test double of the released fixtures of the scenario."""

    content: dict[str, bytes] = field(default_factory=lambda: dict(CONTENT))

    def resolve(
        self, *, tenant_id: str, workspace_id: str, scenario_id: str, fixture_refs: Collection[str]
    ) -> Mapping[str, CaseInput]:
        return {
            name: CaseInput(
                ref=CaseInputRef(fixture_ref=name, content_digest=compute_sha256_content_digest(self.content[name])),
                media_type="text/csv",
                content=self.content[name],
            )
            for name in fixture_refs
        }


class _Source:
    def measurement_sha(self) -> str:
        return SHA


@dataclass
class World:
    backend: Backend
    fixtures: Fixtures
    service: DiagnosticFindingService

    def record(self, item: FindingDraft, run_id: str = RUN_ID, minute: int = 5) -> DiagnosticFinding:
        return self.service.record(
            SCOPE, item, scenario_id=SCENARIO, run_id=run_id, created_by=AUTHOR, created_at=at(minute)
        )


def add_run(
    backend: Backend,
    *,
    run_id: str = RUN_ID,
    scenario_type: str | None = "diagnostic",
    verdict: str = "PASSED",
    plan_id: str = "sfx:ref1:test-plan",
    content: Mapping[str, bytes] = CONTENT,
    minute: int = 1,
) -> None:
    fields: dict[str, Any] = {
        **payloads()[c.ScenarioTestPlan],
        "tenant_id": SCOPE.tenant_id,
        "workspace_id": SCOPE.workspace_id,
        "work_item_id": WORK_ITEM,
        "scenario_id": SCENARIO,
        "artifact_id": plan_id,
        "scenario_type": scenario_type,
    }
    plan = c.ScenarioTestPlan.sealed(**fields)
    # A later run of the same rules reuses its stored plan.
    if backend.records.current_version_number(SCOPE, plan_id) == 0:
        backend.records.append(SCOPE, plan)
    inputs = tuple(
        CaseInputRef(fixture_ref=name, content_digest=compute_sha256_content_digest(body))
        for name, body in sorted(content.items())
    )
    run = SandboxRunResult.sealed(
        run_id=run_id,
        tenant_id=SCOPE.tenant_id,
        workspace_id=SCOPE.workspace_id,
        scenario_id=SCENARIO,
        blueprint_digest=plan.canonical_digest,
        test_plan_ref=plan.artifact_ref(),
        test_plan_digest=plan.canonical_digest,
        package_tree_digest=plan.canonical_digest,
        sandbox_profile_digest=plan.canonical_digest,
        environment_class="LAB",
        result_label=None,
        code_verdict=verdict,
        blocked_reason=None,
        observations=(
            CaseObservation(
                case_id="t-duplicate", status="COMPLETED", output_json=None, evidence_refs=(), inputs=inputs
            ),
        ),
        evidence_refs=(),
    )
    recorder = SandboxRunRecorder(
        records=backend.records, clock=lambda: at(minute), source=_Source(), recorded_by=AUTHOR
    )
    recorder.record(
        SCOPE,
        recorder.start(SCOPE, scenario_id=SCENARIO, run_id=run_id, work_item_id=WORK_ITEM),
        run,
        work_item_id=WORK_ITEM,
    )


def build_world(root: Path, **run: Any) -> World:
    backend = Platform("in_memory", root).open()
    open_scenario(backend.records)
    add_run(backend, **run)
    fixtures = Fixtures(dict(run.get("content", CONTENT)))
    return World(backend, fixtures, DiagnosticFindingService(records=backend.records, inputs=fixtures))
