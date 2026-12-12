# © Artur Czarnecki. All rights reserved.

"""ECS-S4-01: the SCHED-01 recertification evidence is complete, consistent and bound to its run artifacts."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest
from tests.qualification.sched_01.catalog import SCHED_01_Q_CATALOG

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[4]
_EVIDENCE = _ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S4-01"

# The four negatives the item names, mapped to the SCHED-Q items that carry them.
_NEGATIVES = {
    "duplicate_resume": "SCHED-Q5",
    "lost_fencing": "SCHED-Q6",
    "restart": "SCHED-Q9",
    "idempotency": "SCHED-Q8",
}


def _sha(name: str) -> str:
    return hashlib.sha256((_EVIDENCE / name).read_bytes()).hexdigest()


def test_every_catalog_node_id_names_an_existing_test_function() -> None:
    for entry in SCHED_01_Q_CATALOG:
        for node in entry.pytest_node_ids:
            rel, _, name = node.partition("::")
            tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"))
            defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            assert name in defined, f"{entry.q_id}: {node} does not exist"


def test_recorded_results_cover_q1_to_q15_all_pass_with_all_nodes_passed() -> None:
    rows = json.loads((_EVIDENCE / "q_results.json").read_text(encoding="utf-8"))
    assert [r["q"] for r in rows] == [f"SCHED-Q{i}" for i in range(1, 16)]
    for row in rows:
        assert row["verdict"] == "PASS", row["q"]
        assert row["nodes"], row["q"]
        assert set(row["nodes"].values()) == {"passed"}, row["q"]


def test_recorded_results_match_the_catalog_nodes_exactly() -> None:
    rows = {r["q"]: r for r in json.loads((_EVIDENCE / "q_results.json").read_text(encoding="utf-8"))}
    for entry in SCHED_01_Q_CATALOG:
        assert tuple(rows[entry.q_id]["nodes"]) == entry.pytest_node_ids


def test_the_four_named_negatives_are_each_backed_by_a_passing_item() -> None:
    rows = {r["q"]: r for r in json.loads((_EVIDENCE / "q_results.json").read_text(encoding="utf-8"))}
    for negative, q_id in _NEGATIVES.items():
        assert rows[q_id]["verdict"] == "PASS", negative


def test_manifest_digests_bind_the_run_artifacts() -> None:
    manifest = json.loads((_EVIDENCE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["exit_code"] == 0
    assert len(manifest["revision"]) == 40
    for name, digest in manifest["artifact_sha256"].items():
        assert _sha(name) == digest, name
