"""AFS-W2-01: node ledger disposition and FRZ matrix <-> trace reconciliation.

Specification: docs/project/maintainers/delivery-specifications/
ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W2-01, Appendix B, X-4, X-5).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
QUAL = ROOT / "docs/project/maintainers/qualification"
SPEC = ROOT / "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md"
DISPOSITION = QUAL / "arch_freeze_program/ARCH_FREEZE_NODE_AFS_DISPOSITION.md"
ARCHIVE = ROOT / "agent-env/plans/archive/ARCH_FREEZE_COVERAGE_MATRIX.md"
MATRIX = QUAL / "ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md"
TRACE = QUAL / "ARCH_FREEZE_REQUIREMENT_TRACE.md"

EXPECTED_NODES = 218
EXPECTED_FRZ_ROWS = 225
EXPECTED_FAMILIES = 26
DISPOSITIONS = {"MAPPED", "VOID", "OPTIONAL"}
AFS_RE = re.compile(r"AFS-[A-Z0-9]+-\d+")
RANGE_RE = re.compile(r"(AFS-[A-Z0-9]+)-(\d+)\s*\.\.\s*AFS-[A-Z0-9]+-(\d+)")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def spec_afs_ids(text: str) -> set[str]:
    """AFS task IDs defined by the specification headings (ranges expanded)."""
    found: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("#### AFS-"):
            continue
        rng = RANGE_RE.search(line)
        if rng:
            prefix, lo, hi = rng.group(1), int(rng.group(2)), int(rng.group(3))
            width = len(rng.group(2))
            found.update(f"{prefix}-{n:0{width}d}" for n in range(lo, hi + 1))
        else:
            found.add(AFS_RE.search(line).group(0))
    return found


def parse_disposition(text: str) -> list[tuple[str, str, str]]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith(("| Node", "|---")):
            continue
        cells = _cells(line)
        if len(cells) == 4:
            rows.append((cells[0], cells[1], cells[2]))
    return rows


def expand_afs(cell: str) -> set[str]:
    out: set[str] = set()
    rest = cell
    for rng in RANGE_RE.finditer(cell):
        prefix, lo, hi = rng.group(1), int(rng.group(2)), int(rng.group(3))
        width = len(rng.group(2))
        out.update(f"{prefix}-{n:0{width}d}" for n in range(lo, hi + 1))
        rest = rest.replace(rng.group(0), "")
    out.update(AFS_RE.findall(rest))
    return out


def reconcile_nodes(rows: list[tuple[str, str, str]], known_afs: set[str], expected: int) -> list[str]:
    errors: list[str] = []
    ids = [r[0] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate node IDs")
    if len(ids) != expected:
        errors.append(f"node count {len(ids)} != {expected}")
    for node, disp, afs in rows:
        if disp not in DISPOSITIONS:
            errors.append(f"{node}: bad disposition {disp!r}")
            continue
        refs = expand_afs(afs)
        if disp == "VOID":
            if refs:
                errors.append(f"{node}: VOID node must not carry an AFS task")
            continue
        if not refs:
            errors.append(f"{node}: unmapped")
        for ref in sorted(refs - known_afs):
            errors.append(f"{node}: unknown AFS ID {ref}")
    return errors


def frz_rows(text: str) -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        if re.match(r"\| FRZ-[A-Z]+-\d+ \|", line):
            cells = _cells(line)
            rows[cells[0]] = cells
    return rows


def trace_families(text: str) -> dict[str, int]:
    fams: dict[str, int] = {}
    for line in text.splitlines():
        if re.match(r"\| FRZ-[A-Z]+ \| \d+ \|", line):
            cells = _cells(line)
            fams[cells[0]] = int(cells[1])
    return fams


def reconcile_frz(matrix: dict[str, list[str]], trace: dict[str, list[str]], families: dict[str, int]) -> list[str]:
    errors: list[str] = []
    if set(matrix) != set(trace):
        errors.append(f"ID diff: {sorted(set(matrix) ^ set(trace))[:5]}")
    if len(matrix) != EXPECTED_FRZ_ROWS:
        errors.append(f"matrix rows {len(matrix)} != {EXPECTED_FRZ_ROWS}")
    if len(families) != EXPECTED_FAMILIES:
        errors.append(f"families {len(families)} != {EXPECTED_FAMILIES}")
    by_family: dict[str, int] = {}
    for frz in matrix:
        fam = frz.rsplit("-", 1)[0]
        by_family[fam] = by_family.get(fam, 0) + 1
    if by_family != families:
        errors.append("family counters differ from row counts")
    # Status, owner and remediation columns are point-in-time snapshots (the
    # matrix carries a currency note); the requirement text is the stable key.
    for frz in sorted(set(matrix) & set(trace)):
        if matrix[frz][2] != trace[frz][2]:
            errors.append(f"{frz}: requirement text differs between matrix and trace")
    return errors


@pytest.fixture(scope="module")
def spec_ids() -> set[str]:
    return spec_afs_ids(SPEC.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def node_rows() -> list[tuple[str, str, str]]:
    return parse_disposition(DISPOSITION.read_text(encoding="utf-8"))


def test_spec_defines_111_afs_tasks(spec_ids: set[str]) -> None:
    assert len(spec_ids) == 111
    assert "AFS-W2-01" in spec_ids and "AFS-W7-20" in spec_ids


def test_all_218_nodes_mapped(node_rows, spec_ids) -> None:
    assert reconcile_nodes(node_rows, spec_ids, EXPECTED_NODES) == []


def test_exclusions_x4_x5(node_rows) -> None:
    disp = {n: d for n, d, _ in node_rows}
    void = {n for n, d in disp.items() if d == "VOID"}
    assert void == {"PT-Q10", "PT-WE", "T-AF2-MAIN-SYNC", "T-IGX-050-K"}
    assert {n for n, d in disp.items() if d == "OPTIONAL"} == {"PT-S07"}


def test_node_set_matches_archived_coverage_matrix(node_rows) -> None:
    if not ARCHIVE.exists():
        pytest.skip("archived coverage matrix absent")
    archived = {
        _cells(line)[0]
        for line in ARCHIVE.read_text(encoding="utf-8").splitlines()
        if line.startswith("| ") and not line.startswith(("| Node", "|---"))
    }
    assert archived == {n for n, _, _ in node_rows}
    assert len(archived) == EXPECTED_NODES


def test_appendix_b_single_task_legacy_ids_agree(node_rows) -> None:
    """Appendix B rows with exactly one task and one legacy ID are honoured."""
    text = SPEC.read_text(encoding="utf-8").split("## Appendix B", 1)[1]
    mapped = {n: expand_afs(a) for n, _, a in node_rows}
    checked = 0
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith(("| Legacy", "|---")):
            continue
        legacy, tasks = _cells(line)[:2]
        if legacy in mapped and "(" not in tasks:
            assert expand_afs(tasks) <= mapped[legacy], legacy
            checked += 1
    assert checked >= 40


def test_frz_matrix_and_trace_agree() -> None:
    matrix = frz_rows(MATRIX.read_text(encoding="utf-8"))
    trace_text = TRACE.read_text(encoding="utf-8")
    trace = frz_rows(trace_text)
    assert reconcile_frz(matrix, trace, trace_families(trace_text)) == []


def test_negative_unmapped_node_fails(node_rows, spec_ids) -> None:
    seeded = [*node_rows, ("T-SEEDED-UNMAPPED", "MAPPED", "-")]
    errors = reconcile_nodes(seeded, spec_ids, EXPECTED_NODES + 1)
    assert any("T-SEEDED-UNMAPPED: unmapped" in e for e in errors)
    assert reconcile_nodes(seeded, spec_ids, EXPECTED_NODES)  # count drift also fails


def test_negative_unknown_afs_id_fails(node_rows, spec_ids) -> None:
    seeded = [*node_rows[:-1], (node_rows[-1][0], "MAPPED", "AFS-W9-99")]
    errors = reconcile_nodes(seeded, spec_ids, EXPECTED_NODES)
    assert any("unknown AFS ID AFS-W9-99" in e for e in errors)


def test_negative_void_with_task_fails(spec_ids) -> None:
    errors = reconcile_nodes([("PT-Q10", "VOID", "AFS-W2-01")], spec_ids, 1)
    assert any("VOID node must not carry" in e for e in errors)


def test_negative_frz_drift_fails() -> None:
    matrix = frz_rows(MATRIX.read_text(encoding="utf-8"))
    trace_text = TRACE.read_text(encoding="utf-8")
    trace = frz_rows(trace_text)
    fams = trace_families(trace_text)
    dropped = dict(trace)
    dropped.pop("FRZ-BND-01")
    assert reconcile_frz(matrix, dropped, fams)
    changed = {k: list(v) for k, v in trace.items()}
    changed["FRZ-BND-02"][2] = "Seeded drift"
    assert any("FRZ-BND-02" in e for e in reconcile_frz(matrix, changed, fams))
