# © Artur Czarnecki. All rights reserved.

"""QUAL-X Population E rollup gate (FRZ-REG-01/02/03) with negative controls."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.qualification.governance.pytest_node_integrity import (
    parse_collect_only_q,
    run_pytest_collect_only_q,
)
from tests.qualification.qual_x._qual_x_final_invariant_coverage_catalog import (
    QUAL_X_FINAL_CLOSED_WORLD_INVENTORY,
    QualXFinalInvariantDisposition,
)
from tests.qualification.qual_x._qual_x_population_e_rollup import (
    POPULATION_E_ROW_NODES,
    ROLLUP_ROW_ID,
    PopulationERowNodes,
    population_e_all_nodes,
    population_e_required_rows,
    population_e_rollup_violations,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _collect(nodes: tuple[str, ...]) -> frozenset[str]:
    proc = run_pytest_collect_only_q(nodes, _REPO_ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return parse_collect_only_q(proc.stdout)


def test_population_e_every_invariant_blocker_and_negative_maps_to_a_collected_node() -> None:
    collected = _collect(population_e_all_nodes())
    assert population_e_rollup_violations(collected) == ()


def test_population_e_rollup_row_is_not_platform_blocked() -> None:
    rollup = next(r for r in QUAL_X_FINAL_CLOSED_WORLD_INVENTORY if r.row_id == ROLLUP_ROW_ID)
    assert rollup.disposition is not QualXFinalInvariantDisposition.REG_01_PLATFORM_BLOCKED
    assert "test_qual_x_population_e_rollup.py" in rollup.test_gate


def test_population_e_negative_control_unmapped_row_fails() -> None:
    victim = population_e_required_rows()[0]
    table = {k: v for k, v in POPULATION_E_ROW_NODES.items() if k != victim}
    violations = population_e_rollup_violations(population_e_all_nodes(), table=table)
    assert any(victim in v and "no node mapping" in v for v in violations)


def test_population_e_negative_control_missing_negative_test_fails() -> None:
    victim = population_e_required_rows()[0]
    table = dict(POPULATION_E_ROW_NODES)
    table[victim] = PopulationERowNodes(table[victim].proof_nodes, ())
    violations = population_e_rollup_violations(population_e_all_nodes(), table=table)
    assert any(victim in v and "negative test" in v for v in violations)


def test_population_e_negative_control_nonexistent_node_fails() -> None:
    victim = population_e_required_rows()[0]
    fake = "tests/qualification/qual_x/test_qual_x_population_e_rollup.py::test_never_existed_node"
    table = dict(POPULATION_E_ROW_NODES)
    table[victim] = replace(table[victim], proof_nodes=(fake,))
    collected = _collect(population_e_all_nodes())  # the fake node is never collected
    violations = population_e_rollup_violations(collected, table=table)
    assert f"node is not collected: {fake}" in violations


def test_population_e_negative_control_new_catalog_row_without_mapping_fails() -> None:
    base = next(r for r in QUAL_X_FINAL_CLOSED_WORLD_INVENTORY if r.row_id != ROLLUP_ROW_ID)
    extra = replace(base, row_id="CW-SYNTHETIC-UNMAPPED")
    violations = population_e_rollup_violations(
        population_e_all_nodes(), inventory=(*QUAL_X_FINAL_CLOSED_WORLD_INVENTORY, extra)
    )
    assert any("CW-SYNTHETIC-UNMAPPED" in v for v in violations)


def test_population_e_negative_control_collection_not_run_fails() -> None:
    assert "collection did not run" in population_e_rollup_violations(None)
