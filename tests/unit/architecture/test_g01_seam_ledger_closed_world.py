# © Artur Czarnecki. All rights reserved.

"""PT-G01 — closed world of the seam ledger (EQOA-A4-011, NT-ROW-004).

Nothing may cross a tracked boundary without a ledger row: an undeclared import (absolute or
relative) is reported, a file that cannot be read or parsed is a finding rather than a silent
skip, and every ledger row names a declared seam type whose validation mechanism exists.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance.seam_ledger_lib import (
    SeamFinding,
    SeamFindingKind,
    collect_import_rule_findings,
    collect_missing_seam_findings,
    error_findings,
    load_ledger,
    validate_ledger_structure,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LEDGER = _REPO_ROOT / "governance/architecture/seam_ledger.yaml"


def _seed(root: Path, rel: str, content: bytes) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)


def _undeclared(root: Path) -> list[SeamFinding]:
    return error_findings(collect_missing_seam_findings(load_ledger(_LEDGER), repo_root=root))


def test_repository_has_no_undeclared_cross_seam_import() -> None:
    assert _undeclared(_REPO_ROOT) == []


@pytest.mark.parametrize(
    "source",
    [
        b"from intergrax.applications.contracts import thing\n",
        b"from ..applications import contracts\n",
        b"from .. import applications\n",
    ],
    ids=["absolute", "relative-module", "relative-bare"],
)
def test_seeded_undeclared_import_is_reported(tmp_path: Path, source: bytes) -> None:
    _seed(tmp_path, "intergrax/zz_new_package/leaky.py", source)

    findings = _undeclared(tmp_path)

    assert {(f.kind, f.path) for f in findings} == {
        (SeamFindingKind.MISSING_SEAM, "intergrax/zz_new_package/leaky.py"),
    }


def test_relative_import_inside_own_package_is_not_a_crossing(tmp_path: Path) -> None:
    _seed(tmp_path, "intergrax/zz_new_package/ok.py", b"from . import applications\n")

    assert _undeclared(tmp_path) == []


@pytest.mark.parametrize(
    "content",
    [b"def broken(:\n", b"x = '\xff\xfe'\n"],
    ids=["syntax-error", "not-utf8"],
)
def test_seeded_unreadable_module_fails_closed(tmp_path: Path, content: bytes) -> None:
    _seed(tmp_path, "intergrax/zz_new_package/unreadable.py", content)
    _seed(tmp_path, "intergrax/zz_new_package/zz_leaky.py", b"import intergrax.applications\n")

    findings = _undeclared(tmp_path)

    assert {f.path for f in findings} == {
        "intergrax/zz_new_package/unreadable.py",
        "intergrax/zz_new_package/zz_leaky.py",
    }


def test_seeded_unreadable_module_inside_rule_scan_root_is_reported(tmp_path: Path) -> None:
    _seed(tmp_path, "agents/demo/unreadable.py", b"x = '\xff\xfe'\n")

    findings = error_findings(collect_import_rule_findings(load_ledger(_LEDGER), repo_root=tmp_path))

    assert {f.path for f in findings} == {"agents/demo/unreadable.py"}


def test_seeded_row_with_undeclared_seam_type_is_reported() -> None:
    ledger = load_ledger(_LEDGER)
    ledger["import_rules"] = [
        *ledger["import_rules"],
        {"id": "zz_rogue", "seam_type": "zz_undeclared", "owner": "T-IGX-046-H"},
    ]

    findings = validate_ledger_structure(ledger, repo_root=_REPO_ROOT)

    assert [(f.kind, f.rule_id) for f in findings] == [(SeamFindingKind.STALE_ENTRY, "zz_rogue")]


def test_seeded_missing_validation_mechanism_is_reported() -> None:
    ledger = load_ledger(_LEDGER)
    ledger["seam_types"]["contract"]["validation_mechanism"] = "scripts/maintenance/zz_absent_gate.py"

    findings = validate_ledger_structure(ledger, repo_root=_REPO_ROOT)

    assert [(f.kind, f.path) for f in findings] == [
        (SeamFindingKind.STALE_ENTRY, "scripts/maintenance/zz_absent_gate.py"),
    ]
