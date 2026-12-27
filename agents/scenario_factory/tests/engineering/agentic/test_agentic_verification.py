# © Artur Czarnecki. All rights reserved.

"""SFS-W2-08: HO-1..HO-7, workspace lease, confinement and egress, each failing on its own."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.engineering.agentic import (
    LIMITATION_EGRESS,
    BundleVerification,
    job_state_for_sef_state,
)
from agents.scenario_factory.tests.engineering.agentic import support as s


@pytest.fixture
def root() -> Iterator[Path]:
    # Outside the repository, as the scaffold that builds the fixture requires.
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory).resolve()
        s.delivered_tree(target)
        yield target


def _verify(root: Path, harness: s.Harness | None = None, **parts: Any) -> BundleVerification:
    harness = harness or s.Harness()
    draft = harness.draft()
    harness.submit(draft)
    harness.client.delivery = s.delivery(root, draft, **parts)
    return harness.adapter.verify_delivery(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), delivered_root=root
    )


def _part(root: Path, name: str, **changes: Any) -> Any:
    return dict(s.delivery(root, s.Harness().draft()))[name].model_copy(update=changes)


def _failed(report: BundleVerification) -> set[str]:
    assert not report.verified and report.output is None
    return {item.check_id for item in report.checks if not item.passed}


def test_complete_delivery_is_an_engineering_result(root: Path) -> None:
    report = _verify(root)
    assert report.verified and report.output is not None
    assert report.result_label == "ENGINEERING_RESULT_NOT_BUSINESS_VERDICT"
    assert report.head_sha == s.SHA
    assert LIMITATION_EGRESS in report.limitations


def test_evidenced_enforcement_drops_the_egress_limitation(root: Path) -> None:
    egress = _part(root, "egress", enforcement="PROVIDER_ENFORCED", enforcement_evidence_digest=s.DIGEST)
    assert LIMITATION_EGRESS not in _verify(root, egress=egress).limitations


@pytest.mark.parametrize(
    ("part", "changes", "expected"),
    [
        ("manifest", {"blueprint_digest": s.DIGEST}, {"HO1_LINEAGE"}),
        ("manifest", {"job_id": "other-job"}, {"HO3_JOB_REFERENCE"}),
        ("manifest", {"tenant_id": "tenant-other"}, {"TENANT_BINDING"}),
        ("execution", {"state": "failed"}, {"HO5_OUTCOME"}),
        ("execution", {"state": "paused"}, {"HO5_OUTCOME"}),
        ("execution", {"state": "executing"}, {"HO5_OUTCOME"}),
        ("merge", {"merged": True, "merged_by_kind": "AGENT"}, {"HO6_OPERATOR_MERGE"}),
        ("evidence_bundle", {"head_sha": "c" * 40}, {"HO7_PINNED_EVIDENCE"}),
        ("evidence_bundle", {"bundle_digest": "sha256:" + "d" * 64}, {"HO7_PINNED_EVIDENCE"}),
        ("lease", {"lease_id": "other-lease"}, {"WORKSPACE_LEASE"}),
        ("lease", {"expires_at": "2000-01-01T00:00:00.000000Z"}, {"WORKSPACE_LEASE"}),
        ("lease", {"allowed_prefixes": ("applications/", "agents/matcher/")}, {"WORKSPACE_LEASE"}),
        ("egress", {"deny_egress": False}, {"EGRESS"}),
        ("egress", {"job_id": "other-job"}, {"EGRESS"}),
    ],
)
def test_each_check_fails_on_its_own(root: Path, part: str, changes: dict[str, Any], expected: set[str]) -> None:
    assert _failed(_verify(root, **{part: _part(root, part, **changes)})) == expected


@pytest.mark.parametrize(
    ("part", "check_id"),
    [("lease", "WORKSPACE_LEASE"), ("egress", "EGRESS"), ("merge", "HO6_OPERATOR_MERGE")],
)
def test_missing_evidence_fails_closed(root: Path, part: str, check_id: str) -> None:
    assert check_id in _failed(_verify(root, **{part: None}))


def test_a_changed_artifact_breaks_lineage(root: Path) -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.submit(draft)
    harness.client.delivery = s.delivery(root, draft)
    (root / s.APP / "application" / "tools.py").write_bytes(b"VALUE = 1\n")
    report = harness.adapter.verify_delivery(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), delivered_root=root
    )
    assert _failed(report) == {"HO1_LINEAGE"}


def test_an_unlisted_file_fails_confinement(root: Path) -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.submit(draft)
    harness.client.delivery = s.delivery(root, draft)
    (root / "outside.txt").write_bytes(b"x")
    report = harness.adapter.verify_delivery(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), delivered_root=root
    )
    assert _failed(report) == {"WORKSPACE_CONFINEMENT"}


def test_a_listed_write_outside_the_workspace_fails(root: Path) -> None:
    (root / "outside.txt").write_bytes(b"x")
    assert _failed(_verify(root)) == {"WORKSPACE_CONFINEMENT"}


def test_violated_gates_fail_conformance(root: Path) -> None:
    assert _failed(_verify(root, s.Harness(gates=s.Gates("sfx.gate.sast")))) == {"HO4_CONFORMANCE"}


def test_no_answer_fails_every_delivery_check(root: Path) -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.submit(draft)
    report = harness.adapter.verify_delivery(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), delivered_root=root
    )
    assert {"HO1_LINEAGE", "WORKSPACE_LEASE", "EGRESS", "HO7_PINNED_EVIDENCE"} <= _failed(report)


def test_a_record_of_another_submitter_fails_ho2(root: Path) -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.submit(draft)
    key = (s.TENANT, draft.intent_id)
    harness.ledger.records[key] = harness.ledger.records[key].model_copy(update={"submitted_by": "agent-builder"})
    harness.client.delivery = s.delivery(root, draft)
    report = harness.adapter.verify_delivery(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), delivered_root=root
    )
    assert _failed(report) == {"HO2_HUMAN_SUBMIT"}


def test_failure_states_map_one_to_one() -> None:
    assert job_state_for_sef_state("failed") == "FAILED"
    assert job_state_for_sef_state("paused") == "WAITING"
    assert job_state_for_sef_state("publishable") is None
