# © Artur Czarnecki. All rights reserved.

"""TENANT-X delta-scoped production gate (AFS-W7-06, TEN-12).

The production delta from the accepted FINAL evidence SHA to the pin must be fully classified: each
changed path that mentions a tenant maps to a TENANT-X inventory node or a declared no-impact class.
The negative tests prove that an unmapped tenant surface, a missing row and an invalid range fail closed.
"""

from __future__ import annotations

import re
from dataclasses import replace

import pytest
from tests.qualification.tenant_x._final_production_delta import (
    DELTA_CLASS_INVENTORIED,
    DELTA_CLASS_NO_SURFACE_DISCOVERED,
    DELTA_CLASS_NO_TENANT_IMPACT_NONSERVING,
    DELTA_CLASS_REMOVED_AT_PIN,
    DELTA_CLASS_UNCLASSIFIED,
    TENANT_X_DELTA_PIN_SHA,
    TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA,
    DeltaScopedEvidence,
    build_delta_scoped_evidence,
    classify_delta_paths,
    delta_classification_violations,
)
from tests.qualification.tenant_x._inventory import tenant_x_inventory
from tests.qualification.tenant_x._types import TenantPropagationRole

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


@pytest.fixture(scope="module")
def evidence() -> DeltaScopedEvidence:
    built = build_delta_scoped_evidence()
    assert built is not None, "delta evidence unavailable: the accepted evidence SHA and the pin must be present"
    return built


def test_delta_pin_is_a_distinct_full_sha() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", TENANT_X_DELTA_PIN_SHA)
    assert TENANT_X_DELTA_PIN_SHA != TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA


def test_delta_evidence_head_is_the_pin_not_the_historical_range(evidence: DeltaScopedEvidence) -> None:
    assert evidence.base_sha == TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA
    assert evidence.head_sha == TENANT_X_DELTA_PIN_SHA
    assert evidence.changed_production_paths
    assert evidence.tenant_text_paths
    assert set(evidence.tenant_text_paths) <= set(evidence.changed_production_paths)


def test_real_delta_is_fully_classified(evidence: DeltaScopedEvidence) -> None:
    rows = classify_delta_paths(evidence, tenant_x_inventory())
    assert {row.path for row in rows} == set(evidence.tenant_text_paths)
    assert delta_classification_violations(evidence, rows) == []
    assert all(row.classification != DELTA_CLASS_UNCLASSIFIED for row in rows)
    assert any(row.classification == DELTA_CLASS_INVENTORIED for row in rows)


def _synthetic(*paths: str, removed: tuple[str, ...] = ()) -> DeltaScopedEvidence:
    return DeltaScopedEvidence(
        base_sha=TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA,
        head_sha=TENANT_X_DELTA_PIN_SHA,
        changed_production_paths=tuple(sorted(paths)),
        tenant_text_paths=tuple(sorted(paths)),
        removed_paths=removed,
    )


def test_added_unmapped_tenant_surface_fails_the_gate() -> None:
    probe = "intergrax/_ten12_probe_unmapped.py"
    template = next(r for r in tenant_x_inventory() if r.propagation_role != TenantPropagationRole.UNKNOWN)
    unmapped = replace(
        template,
        surface_id=f"{probe}::Probe.tenant_id::class.field.tenant",
        module_path=probe,
        propagation_role=TenantPropagationRole.UNKNOWN,
    )
    synthetic = _synthetic(probe)
    rows = classify_delta_paths(synthetic, (*tenant_x_inventory(), unmapped))
    violations = delta_classification_violations(synthetic, rows)
    assert violations
    assert probe in violations[0]


def test_missing_classification_row_fails_the_gate() -> None:
    synthetic = _synthetic("intergrax/_ten12_probe_missing.py")
    violations = delta_classification_violations(synthetic, ())
    assert violations == ["delta path without classification row: intergrax/_ten12_probe_missing.py"]


def test_declared_classes_for_nonserving_removed_and_surface_free_paths() -> None:
    synthetic = _synthetic(
        "applications/_ten12_probe/tests/test_probe.py",
        "intergrax/_ten12_probe_removed.py",
        "intergrax/_ten12_probe_text_only.py",
        removed=("intergrax/_ten12_probe_removed.py",),
    )
    by_path = {row.path: row.classification for row in classify_delta_paths(synthetic, tenant_x_inventory())}
    assert by_path["applications/_ten12_probe/tests/test_probe.py"] == DELTA_CLASS_NO_TENANT_IMPACT_NONSERVING
    assert by_path["intergrax/_ten12_probe_removed.py"] == DELTA_CLASS_REMOVED_AT_PIN
    assert by_path["intergrax/_ten12_probe_text_only.py"] == DELTA_CLASS_NO_SURFACE_DISCOVERED


@pytest.mark.parametrize(
    ("base", "head"),
    [
        ("0" * 40, TENANT_X_DELTA_PIN_SHA),
        (TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA, "abc"),
        (TENANT_X_DELTA_PIN_SHA, TENANT_X_FINAL_ACCEPTED_EVIDENCE_SHA),
    ],
)
def test_invalid_or_reversed_range_yields_no_evidence(base: str, head: str) -> None:
    assert build_delta_scoped_evidence(base_sha=base, head_sha=head) is None
