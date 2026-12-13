# © Artur Czarnecki. All rights reserved.

"""P5 dimension J — reuse matrix + gap tests for ordering/concurrency."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.qualification, pytest.mark.unit]

_REPO_ROOT = Path(__file__).resolve().parents[3]

J_REUSE_EVIDENCE: dict[str, tuple[str, str]] = {
    "J-01_competing_writers": (
        "8656fb7d8c42e24e1448c4b7e97f18a15c1d765c",
        "wl_03_hot_key_contention::test_p3_wl03_hot_idempotency_key_single_logical_effect",
    ),
    "J-02_duplicate_delivery": (
        "e6020efc3f299afc9ff776fd8a1e4a4ac1ac913c",
        "wl_06_rabbit_broker_storm::test_p3_wl06_rabbit_m_celery_dispatcher_retry_storm",
    ),
    "J-04_lost_ack_after_commit": (
        "e6020efc3f299afc9ff776fd8a1e4a4ac1ac913c",
        "wl_04_http_physical_qualification::test_p3_wl04_lost_ack_single_logical_effect",
    ),
    "J-07_failed_commit_retry": (
        "e6020efc3f299afc9ff776fd8a1e4a4ac1ac913c",
        "wl_06_retry_storm::test_p3_wl06_retry_storm_http_invoker_supplementary",
    ),
    "J-08_delayed_after_timeout": (
        "e6020efc3f299afc9ff776fd8a1e4a4ac1ac913c",
        "wl_04_http_physical_qualification::test_p3_wl04_http_scenario_classes",
    ),
}


def history_available(sha: str) -> bool:
    """False in a shallow or partial clone that does not hold the cited commit."""
    probe = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def reuse_evidence_violations(sha: str, anchor: str) -> tuple[str, ...]:
    """The cited test must exist at the cited SHA, and that SHA must be in this history."""
    module, _, test_name = anchor.partition("::")
    path = f"tests/qualification/dist_scale_x/{module}.py"
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "HEAD"],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        return (f"{sha} is not an ancestor of HEAD",)
    source = subprocess.run(
        ["git", "show", f"{sha}:{path}"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if source.returncode != 0:
        return (f"{path} missing at {sha}",)
    if f"def {test_name}(" not in source.stdout:
        return (f"{test_name} missing in {path} at {sha}",)
    return ()


@pytest.mark.parametrize("case_id", tuple(J_REUSE_EVIDENCE.keys()))
def test_p5_j_reuse_contract_registered(case_id: str) -> None:
    sha, anchor = J_REUSE_EVIDENCE[case_id]
    assert len(sha) == 40
    if not history_available(sha):
        pytest.skip(f"NOT RUN, not a pass: {sha} is not in the local Git history (shallow or partial clone)")
    assert reuse_evidence_violations(sha, anchor) == ()


def test_p5_j_gap_stale_replay_rejected_by_idempotency_ledger() -> None:
    """A replayed submission after completion reaches the product queue and runs nothing."""
    from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
    from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
    from testing_support.uca6c_process_restart_durable_document_store import (
        ProcessRestartQualificationDocumentStore,
    )
    from tests.qualification.dist_scale_x.wl07_backends import build_queue_worker

    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    effects: list[str] = []
    worker = build_queue_worker(store, task_name="dist_scale_x.p5.j", effects=effects)
    request = TaskRequest(
        tenant_id="tenant-a",
        run_id="p5-j-first",
        task_name="dist_scale_x.p5.j",
        payload=b"j",
        idempotency_key="p5-j-stale-replay",
    )
    first = queue.enqueue(request)
    worker.drain_once()
    assert queue.get_status(first) is TaskStatus.SUCCEEDED
    replay = queue.enqueue(request)
    worker.drain_once()
    assert replay.task_id == first.task_id
    assert effects == ["p5-j-stale-replay"]
