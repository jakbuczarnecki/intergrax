# © Artur Czarnecki. All rights reserved.

"""EC04-DELTA-02: id-exact EC03 replay disposition registration (OD-EC-02-02 A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from tests.qualification.roadmap_replay_x._ec03_prod_delta import (
    EC03_PROD_DELTA_BATCHES,
    ec03_accepted_scoped_paths,
    ec03_accounting_paths,
    ec03_batch_witness,
    ec03_residual_scoped_paths,
)
from tests.qualification.roadmap_replay_x._prod_delta_disposition import (
    REPLAY_X_L2_SCOPED_PROD_DELTA,
    REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS,
    historical_evidence_invalidation_violations,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_EC03_RUN = (
    "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e"
)
_JSONL = _REPO_ROOT / _EC03_RUN / "REPLAY_UNSCOPED_PATHS.jsonl"

_UNAUTHORIZED_EXTRA_PATH = "intergrax/runtime/otlp_transport.py"

_EC04_REJECTED_SUPPLEMENTAL_PATHS: Final[frozenset[str]] = frozenset(
    {
        "agents/external_contractor_adapter/strict_host_dependency_injection.py",
        "intergrax/runtime/nexus/tracing/tools/tools_summary.py",
        "intergrax/runtime/observability/exporters/otlp/otlp_transport.py",
    }
)


def _ec03_authoritative_paths() -> frozenset[str]:
    records = [json.loads(line) for line in _JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    return frozenset(record["path"] for record in records)


def _ec03_l2_wired_paths() -> frozenset[str]:
    accounting = ec03_accounting_paths()
    return frozenset(row.path for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.path in accounting)


def test_ec03_accounting_exact_set_matches_authoritative_jsonl() -> None:
    authoritative = _ec03_authoritative_paths()
    accounting = ec03_accounting_paths()
    assert accounting == authoritative
    assert len(accounting) == 26


def test_ec03_accepted_and_residual_subsets_partition_accounting() -> None:
    accounting = ec03_accounting_paths()
    accepted = ec03_accepted_scoped_paths()
    residual = ec03_residual_scoped_paths()
    assert accepted | residual == accounting
    assert accepted & residual == frozenset()
    assert len(accepted) == 20
    assert len(residual) == 6


def test_ec03_l2_scoped_prod_delta_wires_only_accepted_subset() -> None:
    accepted = ec03_accepted_scoped_paths()
    wired = _ec03_l2_wired_paths()
    assert wired == accepted
    assert accepted <= REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS
    rows = {row.path: row for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.path in accepted}
    assert rows.keys() == accepted
    for _path, row in rows.items():
        assert ec03_batch_witness(row.disposition) == "PASS"
        assert "EC04-DELTA-02" in row.disposition
        assert row.regression_evidence
        assert "witness=RED" not in row.disposition
        assert "witness=MISSING" not in row.disposition


def test_ec03_residual_paths_are_not_in_l2_scoped_prod_delta() -> None:
    residual = ec03_residual_scoped_paths()
    assert residual.isdisjoint(REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS)
    for batch in EC03_PROD_DELTA_BATCHES:
        *batch_paths, disposition, _ = batch
        witness = ec03_batch_witness(disposition)
        if witness in {"RED", "MISSING"}:
            for path in batch_paths:
                assert path in residual
                assert witness in {"RED", "MISSING"}


def test_ec03_rejects_unauthorized_additional_path_in_accepted_set() -> None:
    accepted = ec03_accepted_scoped_paths()
    assert _UNAUTHORIZED_EXTRA_PATH not in accepted
    assert _UNAUTHORIZED_EXTRA_PATH not in ec03_accounting_paths()
    assert _UNAUTHORIZED_EXTRA_PATH not in REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS


def test_ec04_rejects_unauthorized_supplemental_paths_from_ec03_membership() -> None:
    accepted = ec03_accepted_scoped_paths()
    accounting = ec03_accounting_paths()
    assert _EC04_REJECTED_SUPPLEMENTAL_PATHS.isdisjoint(accepted)
    assert _EC04_REJECTED_SUPPLEMENTAL_PATHS.isdisjoint(accounting)
    assert _EC04_REJECTED_SUPPLEMENTAL_PATHS.isdisjoint(REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS)


def test_ec03_red_residual_witnesses_remain_unqualified_production_deltas() -> None:
    residual = ec03_residual_scoped_paths()
    red_paths = {
        path for batch in EC03_PROD_DELTA_BATCHES for path in batch[:-2] if ec03_batch_witness(batch[-2]) == "RED"
    }
    assert red_paths <= residual
    assert red_paths.isdisjoint(ec03_accepted_scoped_paths())
    assert red_paths.isdisjoint(REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS)


def test_ec03_residual_accounting_not_exempt_from_historical_invalidation_gate() -> None:
    residual = ec03_residual_scoped_paths()
    violations = historical_evidence_invalidation_violations(_REPO_ROOT)
    unscoped_violations = [v for v in violations if v.startswith("unscoped_prod_delta:")]
    assert unscoped_violations
    assert residual.isdisjoint(REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS)
