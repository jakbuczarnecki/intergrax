# © Artur Czarnecki. All rights reserved.

"""NT-DEBT-03-1 — no temporary compatibility seam outside the owned inventory.

RW-PLAN row FRZ-DEBT-03; ticket T-IGX-051-H, amendment A1. The checks run in
process; the script exit code is not used.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance.check_compatibility_seam_inventory import (
    REPO_ROOT,
    SEAM_INVENTORY,
    check_seams,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SEED_PATH = "intergrax/rw_debt03_seed/adapter.py"
_SEED_SYMBOL = "rw_debt03_seed_compat"


def _write_module(root: Path, path: str, source: str) -> None:
    module = root / path
    module.parent.mkdir(parents=True)
    module.write_text(source, encoding="utf-8")


def test_debt03_1a_frozen_scope_has_no_uninventoried_seam() -> None:
    findings = check_seams(REPO_ROOT, SEAM_INVENTORY)
    rejected = ("SEAM_NOT_INVENTORIED:", "SEAM_OWNER_MISSING:")
    assert [finding for finding in findings if finding.startswith(rejected)] == []


def test_debt03_1b_inventory_has_no_stale_entry() -> None:
    findings = check_seams(REPO_ROOT, SEAM_INVENTORY)
    assert [finding for finding in findings if finding.startswith("SEAM_INVENTORY_STALE:")] == []


def test_debt03_1c_gate_reports_seeded_temporary_compat_seam(tmp_path: Path) -> None:
    _write_module(tmp_path, _SEED_PATH, f'def {_SEED_SYMBOL}() -> None:\n    """Temporary compat seam."""\n')

    findings = check_seams(tmp_path, SEAM_INVENTORY)

    assert f"SEAM_NOT_INVENTORIED: {_SEED_PATH}::{_SEED_SYMBOL}" in findings


def test_debt03_1d_scope_compatibility_predicate_is_not_a_seam(tmp_path: Path) -> None:
    _write_module(
        tmp_path,
        "intergrax/rw_debt03_control/scope.py",
        "def source_candidate_scope_compatible() -> bool:\n    return True\n",
    )

    assert check_seams(tmp_path, {}) == []
