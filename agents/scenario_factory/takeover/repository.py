# © Artur Czarnecki. All rights reserved.

"""The takeover records of the listed scenarios, made from their committed descriptions.

    python -m agents.scenario_factory.takeover.repository

Reads the description files each row of the list names (never a code file), writes one record per
included scenario and names it in the row. Capability matching is not measured here: no claim and
no catalog are given.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from ..contracts import PrincipalRef
from ..intake import IntakeScope
from .records import ScenarioTakeoverRecord
from .scenario_list import LIST_DIR, LIST_FILE, PAGE_FILE, ScenarioList, ScenarioRow, load_list, render_page
from .service import Description, take_over_text

RECORD_DIR: Final = f"{LIST_DIR}/scenario_records"
SCOPE: Final = IntakeScope(tenant_id="sfx-lab", workspace_id="sfx-existing-scenarios", mission_id="takeover")
GIVEN_BY: Final = PrincipalRef(principal_id="agent:sfp-s15-02-takeover", actor_kind="AGENT")


def descriptions(repo: Path, row: ScenarioRow) -> list[Description]:
    return [
        Description(
            source_id=source.rsplit("/", 1)[-1],
            origin=source,
            # The digest of a text file must not depend on the line ends of the checkout.
            content=(repo / source).read_bytes().replace(b"\r\n", b"\n"),
        )
        for source in row.description_sources
    ]


def record_for(repo: Path, row: ScenarioRow) -> ScenarioTakeoverRecord:
    return take_over_text(
        scope=SCOPE,
        scenario_name=row.path.rsplit("/", 1)[-1],
        given_by=GIVEN_BY,
        documents=descriptions(repo, row),
    )


def write_records(repo: Path) -> int:
    listed = load_list(repo / LIST_FILE)
    rows: list[ScenarioRow] = []
    (repo / RECORD_DIR).mkdir(parents=True, exist_ok=True)
    for row in listed.rows:
        if row.disposition == "LEFT_OUT":
            rows.append(row)
            continue
        record = record_for(repo, row)
        relative = f"{RECORD_DIR}/{record.scenario_name}.json"
        _write(repo / relative, record.model_dump(mode="json"))
        rows.append(row.model_copy(update={"factory_record": relative}))
    updated = ScenarioList(
        schema_version=listed.schema_version, operator_signature=listed.operator_signature, rows=tuple(rows)
    )
    _write(repo / LIST_FILE, updated.model_dump(mode="json"))
    (repo / PAGE_FILE).write_text(render_page(updated), encoding="utf-8", newline="\n")
    return sum(row.factory_record is not None for row in rows)


def _write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    print(f"{write_records(Path(__file__).resolve().parents[3])} records written")
