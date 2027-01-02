# © Artur Czarnecki. All rights reserved.

"""EBH-5 proof integrity gates (EBH5-A01 negative + EBH5-A04 provenance)."""

from __future__ import annotations

import pytest
from tests.qualification.ebh_5._behavioral_proof_registry import (
    QUALIFIED_CONCERN_BEHAVIORAL_PROOF_NODE,
    QUALIFIED_CONCERN_IDS,
)
from tests.qualification.ebh_5._evidence_manifest import (
    AUDIT_BASELINE_SHA,
    assert_audit_baseline_resolvable,
    evidence_git_head_sha,
    proof_execution_sha,
)
from tests.qualification.ebh_5._proof_validation import (
    is_valid_git_sha40,
    parse_pytest_node_id,
    pytest_test_function_exists,
    qualified_rows_with_invalid_proofs,
    validate_behavioral_proof_node_for_concern,
)
from tests.qualification.ebh_5._replaceability_matrix import CROSS_LAYER_REPLACEABILITY_MATRIX
from tests.qualification.ebh_5._sqlite_touchpoint_registry import (
    SQLITE_TOUCHPOINT_COUNT,
    assert_closed_world_sqlite_accountability,
)
from tests.qualification.ebh_7._ebh7_terminal_operator_authorization import (
    fixed_substrate_rpl_concern_ids,
    internal_rpl_concern_ids,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


def test_ebh5_proof_inventory_matrix_qualified_parity() -> None:
    # PDC-X B-REG-T (T-IGX-036-I): aligned with EBH-7 terminal reclassification d4937889f
    from tests.qualification.ebh_5._vendor_backend_inventory import VENDOR_BACKEND_DEPENDENCY_INVENTORY
    from tests.qualification.ebh_5._vendor_backend_types import ExtensibilityClassification

    expected_qualified_at_head = QUALIFIED_CONCERN_IDS - internal_rpl_concern_ids() - fixed_substrate_rpl_concern_ids()
    matrix_q = {
        row.concern_id
        for row in CROSS_LAYER_REPLACEABILITY_MATRIX
        if row.rpl_h == ExtensibilityClassification.REPLACEABLE_QUALIFIED
    }
    inv_q = {
        row.concern_id
        for row in VENDOR_BACKEND_DEPENDENCY_INVENTORY
        if row.extensibility_classification == ExtensibilityClassification.REPLACEABLE_QUALIFIED
    }
    assert matrix_q == inv_q == expected_qualified_at_head


def test_ebh5_proof_all_qualified_rows_resolve() -> None:
    assert qualified_rows_with_invalid_proofs(CROSS_LAYER_REPLACEABILITY_MATRIX) == ()


def test_ebh5_proof_registry_covers_every_matrix_concern() -> None:
    # PDC-X B-REG-T (T-IGX-036-I): aligned with EBH-7 terminal reclassification d4937889f
    assert len(QUALIFIED_CONCERN_BEHAVIORAL_PROOF_NODE) == len(CROSS_LAYER_REPLACEABILITY_MATRIX)
    assert QUALIFIED_CONCERN_IDS == {row.concern_id for row in CROSS_LAYER_REPLACEABILITY_MATRIX}


def test_ebh5_proof_audit_baseline_sha_resolves() -> None:
    assert_audit_baseline_resolvable()
    assert is_valid_git_sha40(AUDIT_BASELINE_SHA)


def test_ebh5_proof_execution_sha_is_valid_at_run_time() -> None:
    sha = proof_execution_sha()
    assert is_valid_git_sha40(sha)
    assert sha == evidence_git_head_sha()


def test_ebh5_proof_sqlite_closed_world_accountability() -> None:
    # 51 + consent registry (#1891, AHS-XP-03) + stage approval store (#1796, AHS-XP-07)
    # + ADAS selection report store (#2038, AFS-W3-22-P68; annex row in _sqlite_touchpoint_registry.py)
    # - ADAS promotion approval record, replaced by the Governance stage approval store (AHS-W6-01)
    # + ADAS stage records (AHS-W2-06), search budget store (AHS-W5-01), experience usage journal (AHS-W4-04)
    assert SQLITE_TOUCHPOINT_COUNT == 56
    assert_closed_world_sqlite_accountability()


@pytest.mark.parametrize(
    ("concern_id", "bad_ref", "fragment"),
    [
        (
            "persistence.relational_sqlite_lab",
            "INT-CONFIG-REAL-X @ a59744517b92847f55def1db22826d17d89ee155",
            "historical",
        ),
        (
            "int_config.configure_existing",
            "tests/qualification/ebh_5/test_ebh_5_behavioral_proofs.py::test_nonexistent",
            "pytest node",
        ),
        (
            "observability.otlp_transport",
            "tests/unit/foo.py::test_ebh5_behavioral_otlp_transport_via_sanctioned_composition_wiring",
            "ebh_5",
        ),
        (
            "tokenizer.selection",
            "PENDING",
            "pending",
        ),
        (
            "integration.key_value_cache",
            QUALIFIED_CONCERN_BEHAVIORAL_PROOF_NODE["persistence.relational_sqlite_lab"],
            "wrong concern",
        ),
    ],
)
def test_ebh5_proof_rejects_pozorny_qualified_refs(
    concern_id: str,
    bad_ref: str,
    fragment: str,
) -> None:
    err = validate_behavioral_proof_node_for_concern(concern_id, bad_ref)
    assert err is not None, fragment
    assert fragment in err or "wrong concern" in err or "pending" in err or "historical" in err


def test_ebh5_proof_sha_format_does_not_imply_git_object() -> None:
    fake = "0" * 40
    assert is_valid_git_sha40(fake)
    assert (
        parse_pytest_node_id(
            "tests/qualification/ebh_5/test_ebh_5_behavioral_proofs.py::test_ebh5_behavioral_otlp_transport_via_sanctioned_composition_wiring",
        )
        is not None
    )
    assert pytest_test_function_exists(
        "tests/qualification/ebh_5/test_ebh_5_behavioral_proofs.py::test_ebh5_behavioral_otlp_transport_via_sanctioned_composition_wiring",
    )
