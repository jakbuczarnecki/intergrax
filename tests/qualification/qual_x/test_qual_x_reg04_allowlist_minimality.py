# © Artur Czarnecki. All rights reserved.

"""FRZ-REG-04 — allowlists are minimal and justified (F11 inventory; QUAL-X Q11)."""

from __future__ import annotations

import pytest
from tests.qualification.qual_x._p5_freeze_selection_catalog import QUAL_X_P5_FREEZE_SELECTION_MANIFEST
from tests.qualification.qual_x._reg04_allowlist_inventory import (
    Reg04Allowlist,
    evaluate_allowlist,
    reg04_allowlist_inventory,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_THIS = "tests/qualification/qual_x/test_qual_x_reg04_allowlist_minimality.py"
_EXPECTED_IDS = frozenset(
    {
        "HARNESS-QINF-NEXUS-IMPORTERS",
        "HARNESS-QINF-AUTHORIZED-INVOKER-CALLSITES",
        "HARNESS-QINF-INVOKER-REFERENCE-FILES",
        "HARDENING-3-CONTRACTS-RUNTIME-IMPORTS",
        "EBH-2I-PUBLIC-CONTRACT-DEPENDENCY-DEBT",
    }
)


def _fixture(
    entries: set[str], hit: set[str], justification: str, per_entry: dict[str, str] | None = None
) -> Reg04Allowlist:
    return Reg04Allowlist(
        allowlist_id="FIXTURE",
        owner_gate="tests/fixture.py",
        frz_criteria=("FRZ-REG-04",),
        justification=justification,
        entries=frozenset(entries),
        hit_entries=lambda: frozenset(hit),
        entry_justifications=per_entry or {},
    )


def test_reg04_fixture_justified_and_hit_passes() -> None:
    assert evaluate_allowlist(_fixture({"a", "b"}, {"a", "b"}, "documented deferral")) == []


def test_reg04_unjustified_entry_fails() -> None:
    spec = _fixture({"a", "b"}, {"a", "b"}, "", per_entry={"a": "reason a"})
    violations = evaluate_allowlist(spec)
    assert violations == ["FIXTURE: unjustified entry 'b'"], violations


def test_reg04_never_hit_entry_fails() -> None:
    spec = _fixture({"a", "ghost"}, {"a"}, "documented deferral")
    violations = evaluate_allowlist(spec)
    assert violations == ["FIXTURE: never-hit (stale) entry 'ghost'"], violations


def test_reg04_inventory_covers_f11_gate_families() -> None:
    assert {spec.allowlist_id for spec in reg04_allowlist_inventory()} == _EXPECTED_IDS


def test_reg04_real_allowlists_are_minimal_and_justified() -> None:
    failures: list[str] = []
    for spec in reg04_allowlist_inventory():
        assert spec.owner_gate.strip() and spec.frz_criteria
        failures.extend(evaluate_allowlist(spec))
    assert failures == [], failures


def test_reg04_gate_registered_in_f11_selection() -> None:
    f11 = next(e for e in QUAL_X_P5_FREEZE_SELECTION_MANIFEST if e.freeze_family == "F11")
    assert _THIS in f11.pytest_modules
