# © Artur Czarnecki. All rights reserved.

"""QUAL-X Population E rollup (FRZ-REG-01/02/03): invariant, blocker and negative-test node mapping.

Reuses the closed-world catalog rows, the P2 ingress catalog and the P3 Q06 recovery matrix. The only
data added here is the per-row node table (the catalog ``test_gate`` field is free text). The evaluation
fails closed on an unmapped row, an unmapped entry, a missing negative test or a node that is not collected.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from tests.qualification.qual_x._p2_ingress_catalog import QUAL_X_P2_INGRESS_CATALOG
from tests.qualification.qual_x._p3_inventory_integrity_catalog import (
    QUAL_X_P3_Q06_RECOVERY_EVIDENCE_MATRIX,
)
from tests.qualification.qual_x._qual_x_final_invariant_coverage_catalog import (
    QUAL_X_FINAL_CLOSED_WORLD_INVENTORY,
    QualXFinalClosedWorldRow,
    QualXFinalInvariantDisposition,
)

ROLLUP_ROW_ID = "CW-PLATFORM-FRZ-ROLLUP"

_Q = "tests/qualification/qual_x/"
_P2T = _Q + "test_qual_x_p2_negative_ingress_matrix.py"
_P3T = _Q + "test_qual_x_p3_inventory_allowlist_recovery_integrity.py"
_P4T = _Q + "test_qual_x_p4_determinism_environment_classification_reproducibility.py"
_P5T = _Q + "test_qual_x_p5_freeze_qualification_suite_assembly.py"
_H1 = "tests/qualification/harness_01/test_harness_01_gates.py"
_EBH2I = "tests/unit/architecture/test_ebh_2i_final_rescan_gate.py"
_UE9 = "tests/unit/runtime/architecture/test_ue_9br1_runtime_event_legacy_retirement_gate.py"
_W5 = "tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py"
_EPB = "tests/unit/runtime/events/test_evidence_persistence_boundary.py"
_H3 = "tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py"
_SX = "tests/qualification/state_x/test_state_x_p0_baseline.py"
_STORM = "tests/unit/llm_adapters/test_enterprise_scale_resilience_w2_c_retry_containment.py"


@dataclass(frozen=True, slots=True)
class PopulationERowNodes:
    """Proof node(s) of the frozen invariant and negative-test node(s) of its gate family."""

    proof_nodes: tuple[str, ...]
    negative_nodes: tuple[str, ...]


def _n(module: str, name: str) -> str:
    return f"{module}::{name}"


POPULATION_E_ROW_NODES: Mapping[str, PopulationERowNodes] = {
    "CW-HARNESS-QINF-NEXUS": PopulationERowNodes(
        (_n(_H1, "test_harness_01_higher_layer_nexus_imports_are_classified"),),
        (_n(_H1, "test_harness_01_unknown_importer_is_unclassified_not_legal"),),
    ),
    "CW-HARNESS-QINF-RTI": PopulationERowNodes(
        (_n(_P3T, "test_qual_x_p3_harness_qinf_runtime_tool_invoker_callsites_bidirectional"),),
        (_n(_H1, "test_harness_01_synthetic_d5_unauthorized_callsite_would_fail_allowlist"),),
    ),
    "CW-EBH-2I-DEBT": PopulationERowNodes(
        (_n(_EBH2I, "test_ebh_2i_public_contract_boundary_gate_passes"),),
        (_n(_EBH2I, "test_ebh_2i_csp_negative_stale_debt_fails"),),
    ),
    "CW-UE-9BR1-RUNTIME-EVENT": PopulationERowNodes(
        (_n(_UE9, "test_production_runtime_event_constructions_include_execution_id"),),
        (_n(_UE9, "test_ue_9br1_synthetic_mint_execution_id_call_detected"),),
    ),
    "CW-HARNESS-W5-BND-06": PopulationERowNodes(
        (_n(_W5, "test_g1_otlp_transport_port_export_parameter"),),
        (_n(_W5, "test_synthetic_runtime_event_transport_export_parameter_would_fail_g1"),),
    ),
    "CW-FRZ-BND-03-EXEC-PERSISTENCE": PopulationERowNodes(
        (_n(_EPB, "test_runtime_event_bus_uses_evidence_persistence_port_only"),),
        (_n(_EPB, "test_execution_engine_rejects_synthetic_runtime_event_persistence_import"),),
    ),
    "CW-HARDENING-3-LAYER": PopulationERowNodes(
        (_n(_H3, "test_hardening_3_contracts_do_not_import_runtime_except_allowlist"),),
        (_n(_H3, "test_hardening_3_unallowlisted_runtime_import_detected_in_isolated_tree"),),
    ),
    "CW-HARDENING-3-P3-RECON": PopulationERowNodes(
        (_n(_P3T, "test_qual_x_p3_hardening_3_contract_runtime_import_allowlist_bidirectional"),),
        (_n(_H3, "test_hardening_3_synthetic_stale_allowlist_entry_detected"),),
    ),
    "CW-STATE-X-FAMILY": PopulationERowNodes(
        (_n(_P3T, "test_qual_x_p3_state_x_family_inventory_mandatory_coverage"),),
        (_n(_SX, "test_sx_p0_q23_regression_known_invalid_paths_absent"),),
    ),
    "CW-P2-INGRESS-LINK": PopulationERowNodes(
        (_n(_P3T, "test_qual_x_p3_p2_catalog_proof_modules_exist_and_no_duplicate_node_ids"),),
        (_n(_P2T, "test_qual_x_p2_each_ingress_declares_direct_negative_proof"),),
    ),
    "CW-W2-C-STORM-HYGIENE": PopulationERowNodes(
        (_n(_STORM, "test_retry_storm_caps_provider_calls"),),
        (_n(_STORM, "test_retry_budget_exhaustion_blocks_third_attempt"),),
    ),
    "CW-W2-C-P4-VISIBILITY": PopulationERowNodes(
        (_n(_P4T, "test_qual_x_p4_w2_c_disposition_r3_remediated_test_hygiene"),),
        (_n(_P4T, "test_qual_x_p4_synthetic_stale_mandatory_node_would_fail_collectability"),),
    ),
    "CW-P5-MANIFEST": PopulationERowNodes(
        (_n(_P5T, "test_qual_x_p5_mandatory_collectable_nodes_exist"),),
        (_n(_P5T, "test_qual_x_p5_synthetic_duplicate_selection_id_would_fail"),),
    ),
    "CW-DIM-A-FULL-BATCH": PopulationERowNodes(
        (_n(_P5T, "test_qual_x_p5_p5_integrity_nodes_are_collectable"),),
        (_n(_P5T, "test_qual_x_p5_synthetic_stale_mandatory_node_would_fail_collectability"),),
    ),
}

# A row owned by live (Dimension B) qualification is excluded by its disposition, not by name.
_EXEMPT_DISPOSITIONS = frozenset({QualXFinalInvariantDisposition.DIMENSION_B_LIVE_QUALIFICATION})


def population_e_required_rows(
    inventory: Sequence[QualXFinalClosedWorldRow] = QUAL_X_FINAL_CLOSED_WORLD_INVENTORY,
) -> tuple[str, ...]:
    return tuple(
        row.row_id for row in inventory if row.row_id != ROLLUP_ROW_ID and row.disposition not in _EXEMPT_DISPOSITIONS
    )


def population_e_all_nodes(
    inventory: Sequence[QualXFinalClosedWorldRow] = QUAL_X_FINAL_CLOSED_WORLD_INVENTORY,
    table: Mapping[str, PopulationERowNodes] = POPULATION_E_ROW_NODES,
) -> tuple[str, ...]:
    """Nodes of (a) frozen invariants, (b) corrected blockers and (c) gate-family negatives, unique, ordered."""
    ordered: dict[str, None] = {}
    for row_id in population_e_required_rows(inventory):
        mapped = table.get(row_id)
        if mapped is not None:
            for node in (*mapped.proof_nodes, *mapped.negative_nodes):
                ordered[node] = None
    for ingress in QUAL_X_P2_INGRESS_CATALOG:
        for node in ingress.primary_proof_node_ids:
            ordered[node] = None
    for recovery in QUAL_X_P3_Q06_RECOVERY_EVIDENCE_MATRIX:
        for node in recovery.primary_proof_node_ids:
            ordered[node] = None
    return tuple(ordered)


def population_e_rollup_violations(
    collected: Iterable[str] | None,
    inventory: Sequence[QualXFinalClosedWorldRow] = QUAL_X_FINAL_CLOSED_WORLD_INVENTORY,
    table: Mapping[str, PopulationERowNodes] = POPULATION_E_ROW_NODES,
) -> tuple[str, ...]:
    """Fail closed. ``collected`` None means the collection itself did not run."""
    violations: list[str] = []
    required = population_e_required_rows(inventory)
    for row_id in required:
        mapped = table.get(row_id)
        if mapped is None:
            violations.append(f"(a) frozen invariant {row_id}: no node mapping")
            continue
        if not mapped.proof_nodes:
            violations.append(f"(a) frozen invariant {row_id}: no proof node")
        if not mapped.negative_nodes:
            violations.append(f"(c) gate family {row_id}: no negative test node")
    for row_id in sorted(set(table) - set(required)):
        violations.append(f"stale mapping for unknown or exempt row {row_id}")
    for ingress in QUAL_X_P2_INGRESS_CATALOG:
        if not ingress.primary_proof_node_ids:
            violations.append(f"(b) corrected blocker {ingress.ingress_id}: no proof node")
    for recovery in QUAL_X_P3_Q06_RECOVERY_EVIDENCE_MATRIX:
        if not recovery.primary_proof_node_ids:
            violations.append(f"(b) corrected blocker {recovery.row_id}: no proof node")
    if collected is None:
        violations.append("collection did not run")
        return tuple(violations)
    present = frozenset(collected)
    for node in population_e_all_nodes(inventory, table):
        if node not in present:
            violations.append(f"node is not collected: {node}")
    return tuple(violations)
