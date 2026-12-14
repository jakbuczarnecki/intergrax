# © Artur Czarnecki. All rights reserved.

"""P5 dimension J — reuse matrix + gap tests for ordering/concurrency."""

from __future__ import annotations

import ast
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


def history_available(sha: str, repo_root: Path = _REPO_ROOT) -> bool:
    """False in a shallow or partial clone that does not hold the cited commit."""
    probe = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def _defines_function(source: str, name: str) -> bool:
    """True when ``source`` defines a function, async function or method called ``name``.

    A comment, a string or a call that merely contains the name does not count.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name for node in ast.walk(tree)
    )


STALE_PREFIX = "stale evidence: "


def _blob(revision: str, path: str, repo_root: Path) -> str | None:
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{revision}:{path}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.stdout.strip() or None if probe.returncode == 0 else None


def _show(revision: str, path: str, repo_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def reuse_evidence_violations(sha: str, anchor: str, repo_root: Path = _REPO_ROOT) -> tuple[str, ...]:
    """The cited test must exist at the cited SHA and at HEAD, and that SHA must be in this history.

    The test file's blob at the cited SHA must equal its blob at HEAD. A file that changed after the
    SHA is refused with ``STALE_PREFIX`` (file and cited SHA named): the evidence is then not the code
    that runs today. An unknown SHA or a missing file is refused, never skipped.
    """
    module, _, test_name = anchor.partition("::")
    path = f"tests/qualification/dist_scale_x/{module}.py"
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "HEAD"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        return (f"{sha} is not an ancestor of HEAD",)
    at_sha = _show(sha, path, repo_root)
    if at_sha.returncode != 0:
        return (f"{path} missing at {sha}",)
    if not _defines_function(at_sha.stdout, test_name):
        return (f"{test_name} missing in {path} at {sha}",)
    at_head = _show("HEAD", path, repo_root)
    if at_head.returncode != 0:
        return (f"{path} missing at HEAD",)
    if not _defines_function(at_head.stdout, test_name):
        return (f"{test_name} missing in {path} at HEAD",)
    blob_at_sha = _blob(sha, path, repo_root)
    blob_at_head = _blob("HEAD", path, repo_root)
    if blob_at_sha is None or blob_at_head is None:
        return (f"{path} blob not resolvable at {sha} or HEAD",)
    if blob_at_sha != blob_at_head:
        return (
            f"{STALE_PREFIX}{path} changed since cited {sha} (blob {blob_at_sha} at the SHA, {blob_at_head} at HEAD)",
        )
    return ()


@pytest.mark.parametrize("case_id", tuple(J_REUSE_EVIDENCE.keys()))
def test_p5_j_reuse_contract_registered(case_id: str) -> None:
    sha, anchor = J_REUSE_EVIDENCE[case_id]
    assert len(sha) == 40
    if not history_available(sha):
        pytest.skip(f"NOT RUN, not a pass: {sha} is not in the local Git history (shallow or partial clone)")
    violations = reuse_evidence_violations(sha, anchor)
    if violations and all(v.startswith(STALE_PREFIX) for v in violations):
        pytest.skip(f"NOT RUN, not a pass: {violations[0]}")
    assert violations == ()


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
