# © Artur Czarnecki. All rights reserved.

"""EC-10: the STATE-X evidence catalogue agrees with the accepted checklist verdict."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.qualification.state_x._state_x_final_support import (
    PRIMARY_FRZ_CRITERION_EVIDENCE,
    TENANT_ISOLATION_AUDIT_FINAL,
)

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_CHECKLIST = (
    Path(__file__).resolve().parents[3]
    / "docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md"
)


def _accepted_statuses(checklist: str) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for line in checklist.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 6 and cells[1].startswith(("FRZ-STA-", "FRZ-REC-")):
            statuses[cells[1]] = cells[5]
    return statuses


def _disagreements(accepted: dict[str, str]) -> list[str]:
    catalogue = {row.criterion_id: row.status for row in PRIMARY_FRZ_CRITERION_EVIDENCE}
    return sorted(
        criterion
        for criterion in catalogue.keys() | accepted.keys()
        if catalogue.get(criterion) != accepted.get(criterion)
    )


def test_catalogue_status_equals_accepted_checklist_status() -> None:
    assert _disagreements(_accepted_statuses(_CHECKLIST.read_text(encoding="utf-8"))) == []


def test_a_diverging_checklist_status_is_reported() -> None:
    accepted = _accepted_statuses(_CHECKLIST.read_text(encoding="utf-8"))
    accepted["FRZ-STA-01"] = "OPEN"
    assert _disagreements(accepted) == ["FRZ-STA-01"]


def test_tenant_audit_cites_existing_tests() -> None:
    source = "".join(path.read_text(encoding="utf-8") for path in Path(__file__).parent.glob("*.py"))
    missing = [name for name in TENANT_ISOLATION_AUDIT_FINAL.adversarial_evidence if f"def {name}(" not in source]
    assert missing == []
