# © Artur Czarnecki. All rights reserved.

"""EC04-DELTA-02: id-exact EC03 replay disposition registration (OD-EC-02-02 A)."""

from __future__ import annotations

import json
from pathlib import Path

from tests.qualification.roadmap_replay_x._ec03_prod_delta import EC03_PROD_DELTA_BATCHES
from tests.qualification.roadmap_replay_x._prod_delta_disposition import (
    REPLAY_X_L2_SCOPED_PROD_DELTA,
    REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_EC03_RUN = (
    "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e"
)
_JSONL = _REPO_ROOT / _EC03_RUN / "REPLAY_UNSCOPED_PATHS.jsonl"


def _ec03_authoritative_paths() -> frozenset[str]:
    records = [json.loads(line) for line in _JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    return frozenset(record["path"] for record in records)


def _ec03_registered_paths() -> frozenset[str]:
    paths: set[str] = set()
    for batch in EC03_PROD_DELTA_BATCHES:
        *batch_paths, _, _ = batch
        paths.update(batch_paths)
    return frozenset(paths)


def test_ec03_disposition_exact_set_matches_authoritative_jsonl() -> None:
    authoritative = _ec03_authoritative_paths()
    registered = _ec03_registered_paths()
    assert registered == authoritative
    assert len(authoritative) == 26


def test_ec03_dispositions_are_wired_into_l2_scoped_prod_delta() -> None:
    registered = _ec03_registered_paths()
    assert registered <= REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS
    rows = {row.path: row for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.path in registered}
    assert rows.keys() == registered
    for path, row in rows.items():
        assert "EC04-DELTA-02" in row.disposition
        assert row.regression_evidence
