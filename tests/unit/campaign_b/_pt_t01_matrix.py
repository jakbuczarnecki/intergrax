# © Artur Czarnecki. All rights reserved.

"""Canonical PT-T01 matrix: Campaign B NT-01..NT-16 tracked pytest nodes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest

MatrixStatus = Literal["ACTIVE", "HELD_OUT", "CONDITIONAL"]


@dataclass(frozen=True, slots=True)
class PtT01Row:
    nt_id: str
    finding_id: str
    status: MatrixStatus
    tracked_pytest: tuple[str, ...]
    owner: str
    held_out_reason: str = ""
    baseline_red: str = ""


PT_T01_MATRIX: tuple[PtT01Row, ...] = (
    PtT01Row(
        "NT-01",
        "A4-044",
        "ACTIVE",
        ("tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py",),
        "T-IGX-043-A",
    ),
    PtT01Row(
        "NT-02",
        "A4-015",
        "ACTIVE",
        (
            "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py::test_tier2_build_context_takes_posture_from_the_host",
        ),
        "T-IGX-043-A",
    ),
    PtT01Row(
        "NT-03",
        "A4-026",
        "ACTIVE",
        ("tests/unit/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py",),
        "T-IGX-043-C",
    ),
    PtT01Row(
        "NT-04a",
        "A4-027",
        "ACTIVE",
        ("tests/unit/applications/test_strict_production_serving_execution_tenant_authority.py",),
        "T-IGX-043-J",
    ),
    PtT01Row(
        "NT-04b",
        "A4-026",
        "ACTIVE",
        ("tests/unit/architecture/test_nt_ten_10_3_default_tenant_detector.py",),
        "AFS-W3-18",
    ),
    PtT01Row(
        "NT-05",
        "A4-037",
        "ACTIVE",
        (
            "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py::test_reject_and_escalate_verdicts_are_recorded_through_materialization",
            "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py::test_strict_harness_runtime_refuses_missing_human_store_without_ack",
            "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py::test_strict_worker_composition_refuses_missing_persistence",
        ),
        "T-IGX-043-A",
    ),
    PtT01Row(
        "NT-06",
        "A4-007",
        "ACTIVE",
        (
            "tests/unit/applications/test_a4007_caller_import_refusal.py",
            "tests/unit/scripts/test_a4007_migration_gate_allowlist.py",
        ),
        "T-IGX-043-G",
    ),
    PtT01Row(
        "NT-07",
        "A2-049",
        "ACTIVE",
        (
            "tests/qualification/trace_x/test_trace_x_p6_nt07_new_file_not_self_inventoried.py",
            "tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py",
        ),
        "T-IGX-051-J",
    ),
    PtT01Row(
        "NT-08",
        "A6-007",
        "CONDITIONAL",
        ("tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py",),
        "T-IGX-043-I",
        held_out_reason="PT-WD owns",
    ),
    PtT01Row(
        "NT-09",
        "X-ESC-E2",
        "ACTIVE",
        (
            "tests/unit/runtime/execution/test_decision_finalization_persistence.py",
            "tests/unit/runtime/execution/test_wf_decision_finalization_strict.py",
        ),
        "T-IGX-043-J",
    ),
    PtT01Row("NT-10", "X-TLX", "ACTIVE", ("tests/unit/runtime/tools/test_tools_side_effect_safety.py",), "T-IGX-043-E"),
    PtT01Row(
        "NT-11",
        "A8-020",
        "ACTIVE",
        (
            "tests/unit/rag/document_loaders/test_legacy_runtime_document_tenant_scope.py",
            "tests/unit/compat/langchain/test_wf_campaign_b_tenant_bridge.py",
        ),
        "T-IGX-043-J",
    ),
    PtT01Row(
        "NT-12",
        "X-A4-016",
        "ACTIVE",
        (
            "tests/unit/applications/test_wb_llm_resolver_delegation.py::test_foreign_tenant_run_does_not_receive_the_routing_record",
            "tests/unit/applications/test_wb_llm_resolver_delegation.py::test_unscoped_routing_record_is_consumed_once",
            "tests/unit/applications/test_wb_llm_resolver_canonical.py::test_nt_wb_27_shared_adapter_record_is_tenant_scoped",
            "tests/unit/applications/test_wb_llm_resolver_canonical.py::test_nt_wb_28_foreign_tenant_consume_returns_nothing",
        ),
        "T-IGX-043-H",
    ),
    PtT01Row(
        "NT-13",
        "X-A8-003",
        "CONDITIONAL",
        (
            "tests/unit/contracts/test_wb_profile_projection.py",
            "tests/unit/applications/test_wb_profile_projection_registry.py",
            "tests/unit/applications/test_nt13_not_projected_values_have_a_consumer.py",
        ),
        "T-IGX-043-H",
        held_out_reason=(
            "NOT PASSED: KR-35 / criterion Q-WB-03 is undecided (Operator decision); RW_PLAN_v21 NT-ROW-147 "
            "requires each Tier-3-only value to be carried or refused. The mapped nodes pass but do not decide "
            "the criterion; AdaptiveProfile.business_outcome_webhook has no production consumer."
        ),
    ),
    PtT01Row(
        "NT-14",
        "X-S2b",
        "ACTIVE",
        (
            "tests/unit/tools/providers/rag/test_nt14_step_metadata_cannot_widen_rag_scope.py",
            "tests/unit/tools/providers/rag/test_rag_source_scope_seal.py",
        ),
        "T-IGX-043-G",
    ),
    PtT01Row(
        "NT-15",
        "X-ESC-E4",
        "ACTIVE",
        (
            "tests/unit/experiments/test_wf_experiment_store_tenant.py",
            "tests/unit/applications/test_harness_auth.py::test_sec_r1_idp_only_dependency_fail_closed",
            "tests/unit/debug/test_wf_debug_tenant_authority.py::test_wf_debug_identity_provider_tenant_authority_enforced",
            "tests/unit/debug/test_wf_debug_tenant_authority.py::test_wf_debug_experiment_cross_tenant_mutations_rejected",
        ),
        "T-IGX-043-J",
    ),
    PtT01Row(
        "NT-15e",
        "X-ESC-E5",
        "ACTIVE",
        ("tests/unit/runtime/enterprise_reliability/test_afs_w3_18_provider_invocation_tenant.py",),
        "AFS-W3-18",
    ),
    PtT01Row(
        "NT-16",
        "A7-031",
        "ACTIVE",
        (
            "tests/qualification/pdc_x/d6/test_xd06_provider_boundary.py::test_xd06_tenant_credential_is_not_released_for_another_tenant_scope",
            "tests/qualification/ebh_7/tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py::test_ebh7_ten_e2e_04_exec_tool_tenant_boundary_tool_runtime",
            "tests/qualification/ebh_7/test_ebh_7_w6_tenant_e2e_behavioral_gates.py::test_ebh7_w6_tenant_e2e_scenario_07_durable_cross_tenant",
            "tests/qualification/ebh_7/tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py::test_ebh7_ten_e2e_11_trace_attribution_cross_tenant_rejected",
            "tests/qualification/ebh_7/tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py::test_ebh7_ten_e2e_14_backend_switch_preserves_tenant",
            "tests/qualification/ebh_7/test_ebh_7_w7_cross_domain_behavioral_gates.py::test_ebh7_w7_cross_domain_xdm_010_sqlite_behavioral",
            "tests/qualification/ebh_7/cross_domain_e2e/test_ebh7_cross_domain_platform_proofs.py::test_ebh7_xdm_010_backend_persistence_sqlite_behavioral",
            "tests/qualification/ebh_7/cross_domain_e2e/test_ebh7_cross_domain_platform_proofs.py::test_ebh7_xdm_016_vbn_composition_factory_behavioral",
            "tests/qualification/ebh_7/cross_domain_e2e/test_ebh7_cross_domain_platform_proofs.py::test_ebh7_xdm_017_failure_diagnostics_tenant_leak",
            "tests/qualification/ebh_7/test_ebh_7_w7_cross_domain_behavioral_gates.py::test_ebh7_w7_cross_domain_xdm_029_integration_external_di_boundary",
            "tests/qualification/ebh_7/cross_domain_e2e/test_ebh7_cross_domain_platform_proofs.py::test_ebh7_xdm_029_integration_external_di_boundary",
        ),
        "T-IGX-051-A",
    ),
)

A4_006_TRACKED = "tests/unit/scripts/test_check_runtime_event_tenant_propagation.py"
A4_006_DISCOVERY_TRACKED = "tests/unit/scripts/test_runtime_event_tenant_propagation_discovery.py"

EXPECTED_NT_IDS = frozenset(
    {
        "NT-01",
        "NT-02",
        "NT-03",
        "NT-04a",
        "NT-04b",
        "NT-05",
        "NT-06",
        "NT-07",
        "NT-08",
        "NT-09",
        "NT-10",
        "NT-11",
        "NT-12",
        "NT-13",
        "NT-14",
        "NT-15",
        "NT-15e",
        "NT-16",
    }
)

ACTIVE_TRACKED_PYTEST_ARGS: tuple[str, ...] = tuple(
    path for row in PT_T01_MATRIX if row.status == "ACTIVE" for path in row.tracked_pytest
) + (A4_006_TRACKED, A4_006_DISCOVERY_TRACKED)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_KNOWN_STATUSES = frozenset({"ACTIVE", "HELD_OUT", "CONDITIONAL"})


def test_pt_t01_matrix_row_count_is_canonical() -> None:
    assert len(PT_T01_MATRIX) == 18


def test_pt_t01_matrix_identifier_set_matches_canonical_inventory() -> None:
    assert {row.nt_id for row in PT_T01_MATRIX} == EXPECTED_NT_IDS


def test_pt_t01_matrix_no_duplicate_nt_identifiers() -> None:
    ids = [row.nt_id for row in PT_T01_MATRIX]
    assert len(ids) == len(set(ids))


def test_pt_t01_active_rows_have_tracked_pytest_targets() -> None:
    for row in PT_T01_MATRIX:
        if row.status == "ACTIVE":
            assert row.tracked_pytest, f"{row.nt_id}: ACTIVE without pytest targets"


def test_pt_t01_held_out_rows_have_no_targets_and_reason() -> None:
    for row in PT_T01_MATRIX:
        if row.status == "HELD_OUT":
            assert not row.tracked_pytest
            assert row.held_out_reason.strip(), f"{row.nt_id}: HELD_OUT without reason"


def test_pt_t01_conditional_rows_have_reason_and_mapping() -> None:
    for row in PT_T01_MATRIX:
        if row.status == "CONDITIONAL":
            assert row.held_out_reason.strip(), f"{row.nt_id}: CONDITIONAL without reason"
            assert row.tracked_pytest, f"{row.nt_id}: CONDITIONAL without test mapping"


def test_pt_t01_disposition_counts() -> None:
    counts = Counter(row.status for row in PT_T01_MATRIX)
    assert counts["ACTIVE"] == 16
    assert counts["HELD_OUT"] == 0
    assert counts["CONDITIONAL"] == 2


def test_pt_t01_held_out_ids() -> None:
    held = {row.nt_id for row in PT_T01_MATRIX if row.status == "HELD_OUT"}
    assert held == set()


def test_pt_t01_unknown_disposition_rejected() -> None:
    for row in PT_T01_MATRIX:
        assert row.status in _KNOWN_STATUSES


def test_a4_006_emitter_gate_listed() -> None:
    assert A4_006_TRACKED in ACTIVE_TRACKED_PYTEST_ARGS


@pytest.mark.parametrize("pytest_arg", ACTIVE_TRACKED_PYTEST_ARGS)
def test_pt_t01_active_tracked_source_file_exists(pytest_arg: str) -> None:
    assert (_REPO_ROOT / pytest_arg.split("::", 1)[0]).is_file()


def test_pt_t01_mapped_source_files_exist() -> None:
    for row in PT_T01_MATRIX:
        for path in row.tracked_pytest:
            assert (_REPO_ROOT / path.split("::", 1)[0]).is_file(), path
    assert (_REPO_ROOT / A4_006_TRACKED).is_file()
