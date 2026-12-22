# © Artur Czarnecki. All rights reserved.

"""P0 — execution certification parallelization inventory static gates."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import pytest
from testing_support.execution_qualification.catalog.mandatory_sources import (
    NPSC5E_R3_FINAL_MANDATORY,
)
from testing_support.execution_qualification.embedded_harness_kexpr import (
    CANONICAL_FINAL_EMBEDDED_HARNESS_KEXPR,
)
from testing_support.pytest_temp_root import PYTEST_TEMP_NAMESPACE

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]

_P0_QUAL_DOC = (
    _REPO_ROOT / "docs" / "project" / "maintainers" / "qualification" / "EXECUTION_CERTIFICATION_ACCELERATION_P0.md"
)
_P0_ARCH_DOC = (
    _REPO_ROOT
    / "docs"
    / "project"
    / "maintainers"
    / "architecture"
    / "EXECUTION_QUALIFICATION_ACCELERATION_ARCHITECTURE.md"
)
_P0_DOC_INVENTORY = (
    _REPO_ROOT / "docs" / "project" / "maintainers" / "architecture" / "EXECUTION_ENGINE_DOCUMENTATION_INVENTORY.md"
)

_R3_FINAL_GATE = (
    _REPO_ROOT
    / "tests"
    / "unit"
    / "runtime"
    / "architecture"
    / "test_npsc5e_r3_final_child_fanout_partial_recovery_qualification.py"
)
_R3_IMPLEMENTATION_GATE = (
    _REPO_ROOT / "tests" / "unit" / "runtime" / "architecture" / "test_npsc5e_r3_child_fanout_partial_recovery.py"
)
_R2_FINAL_GATE = (
    _REPO_ROOT
    / "tests"
    / "unit"
    / "runtime"
    / "architecture"
    / "test_npsc5e_r2_final_checkpoint_durable_resume_qualification.py"
)
_ROOT_CONFTEST = _REPO_ROOT / "conftest.py"

_EXPECTED_R3_FINAL_LABELS: frozenset[str] = frozenset(
    {
        "R1 Final",
        # R2 predecessors run as their own suites since the canonical catalog migration.
        "R2 Original",
        "R2-H1",
        "R2-H2",
        "R2-H2-Q1",
        "R2 Final",
        "R3 implementation gate",
        "P0A",
        "DG_001",
        "NPSC-5A",
        "NPSC-5B Final",
        "NPSC-5C",
        "NPSC-5D Final",
        "HITL R3",
        "Attempt lifecycle",
        "Child execution",
        "Terminal",
        "Cancellation",
        "Checkpoint store",
        "Long-running",
        "Fan-out",
    },
)


@dataclass(frozen=True, slots=True)
class MandatorySuiteEntry:
    label: str
    targets: tuple[str, ...]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _parse_mandatory_suite_labels(qualification_gate: Path) -> tuple[MandatorySuiteEntry, ...]:
    """Return the catalog inventory, after proving the gate takes its suites from it."""
    module = ast.parse(_read_text(qualification_gate), filename=str(qualification_gate))
    assignments = [
        node
        for node in module.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_MANDATORY_SUITES"
    ]
    if len(assignments) != 1 or assignments[0].value is None:
        raise AssertionError("_MANDATORY_SUITES must be assigned exactly once")
    assert ast.unparse(assignments[0].value) == (
        "tuple(((label, list(targets)) for label, targets in NPSC5E_R3_FINAL_MANDATORY))"
    )
    return tuple(
        MandatorySuiteEntry(label=label, targets=tuple(targets)) for label, targets in NPSC5E_R3_FINAL_MANDATORY
    )


def test_p0_required_documentation_artifacts_exist() -> None:
    assert _P0_QUAL_DOC.is_file()
    assert _P0_ARCH_DOC.is_file()
    assert _P0_DOC_INVENTORY.is_file()


def test_p0_qualification_doc_links_architecture_companion() -> None:
    body = _read_text(_P0_QUAL_DOC)
    assert "EXECUTION_QUALIFICATION_ACCELERATION_ARCHITECTURE.md" in body
    assert "MISSING REUSABLE ABSTRACTION" in body


def test_p0_architecture_doc_defines_deterministic_aggregation() -> None:
    body = _read_text(_P0_ARCH_DOC)
    assert "Deterministic aggregation" in body
    assert "COLLECT ALL" in body


def test_root_conftest_applies_invocation_basetemp() -> None:
    source = _read_text(_ROOT_CONFTEST)
    assert "apply_invocation_pytest_basetemp" in source
    assert PYTEST_TEMP_NAMESPACE == "build/pytest"


def test_r2_final_gate_exposes_subprocess_run_pytest_helper() -> None:
    source = _read_text(_R2_FINAL_GATE)
    assert "def _run_pytest" in source
    assert '"uv"' in source or "'uv'" in source
    assert "subprocess.run" in source


def test_r3_final_mandatory_suite_inventory_matches_p0_contract() -> None:
    entries = _parse_mandatory_suite_labels(_R3_FINAL_GATE)
    labels = {entry.label for entry in entries}
    assert labels == _EXPECTED_R3_FINAL_LABELS
    by_label = {entry.label: entry for entry in entries}
    r3_impl = by_label["R3 implementation gate"]
    assert tuple(r3_impl.targets) == (
        "tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py",
        "-k",
        CANONICAL_FINAL_EMBEDDED_HARNESS_KEXPR,
    )


def test_r3_implementation_gate_uses_fixed_cross_db_path() -> None:
    source = _read_text(_R3_IMPLEMENTATION_GATE)
    assert "npsc5e-r3" in source
    assert "cross.db" in source
    assert ".tmp" in source


def test_p0_inventory_documents_fixed_cross_db_serial_risk() -> None:
    body = _read_text(_P0_QUAL_DOC)
    assert "npsc5e-r3/cross.db" in body
    assert "SERIAL ONLY" in body


def test_r3_final_gate_runs_mandatory_suites_through_shared_qualification() -> None:
    source = _read_text(_R3_FINAL_GATE)
    assert re.search(r"^def test_mandatory_frozen_suites_pass_via_parallel_qualification\(", source, re.M)
    assert "run_npsc5e_r3_mandatory_qualification(_MANDATORY_SUITES, _REPO_ROOT)" in source


@pytest.mark.gate
def test_p0_doc_inventory_lists_uea_canonical_owner() -> None:
    body = _read_text(_P0_DOC_INVENTORY)
    assert "UNIFIED_EXECUTION_ARCHITECTURE.md" in body
    assert "CANONICAL" in body


def test_p0_qualification_status_inventory_qualified() -> None:
    body = _read_text(_P0_QUAL_DOC)
    assert "INVENTORY QUALIFIED" in body.splitlines()[2]


def test_p0_mandatory_suite_table_has_no_unknown_classification() -> None:
    body = _read_text(_P0_QUAL_DOC)
    start = body.index("## R3 Final mandatory subprocess suites")
    end = body.index("## Safe parallelization groups", start)
    section = body[start:end]
    assert "UNKNOWN" not in section
    assert "ISOLATION SAFETY" in section
    assert "COMPOSITION / PARITY" in section


def test_p0_architecture_doc_separates_isolation_from_composition() -> None:
    body = _read_text(_P0_ARCH_DOC)
    assert "ISOLATION SAFETY" in body
    assert "COMPOSITION" in body


def _is_pytest_path_target(target: str) -> bool:
    if target.startswith("-"):
        return False
    return target.startswith("tests/")


def test_r3_mandatory_suite_target_paths_exist() -> None:
    entries = _parse_mandatory_suite_labels(_R3_FINAL_GATE)
    for entry in entries:
        for target in entry.targets:
            if not _is_pytest_path_target(target):
                continue
            rel = target.rstrip("/")
            path = _REPO_ROOT / rel
            if target.endswith("/"):
                assert path.is_dir(), f"{entry.label}: missing dir {rel}"
            else:
                assert path.is_file(), f"{entry.label}: missing file {rel}"
