# © Artur Czarnecki. All rights reserved.

"""T-IGX-051-E NT-RW-REC-08 (EX-D7-03, F-D7-09): the enqueue sites carry ``TaskRequest.identity``.

Structural pin over the six identity-carrying ``TaskRequest(...)`` constructor sites (the last three
adopted by T-IGX-203-A) plus a behavioural check of the retention-sweep builder. A discovery test
(ECS-S5-13-RES, A-06) requires every production constructor site to be classified.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity

pytestmark = [pytest.mark.unit]

_REPO_ROOT = Path(__file__).resolve().parents[3]

ADOPTED_ENQUEUE_SITES: tuple[str, ...] = (
    "applications/local_workspace_application/background_ingest/worker_handler.py",
    "intergrax/memory/retention_sweep.py",
    "intergrax/queueing/providers/document_store/document_store_task_queue.py",
    "intergrax/runtime/task/queued_host_task_execution_adapter.py",
    "intergrax/runtime/vendor_knowledge/sync_jobs.py",
    "intergrax/tools/providers/message_bus/service.py",
)

#: Sites that hold no caller principal, so there is no identity to carry (and none may be minted).
NO_CALLER_IDENTITY_SITES: dict[str, str] = {
    "applications/local_workspace_application/host/artifact_retention.py": (
        "system-initiated periodic retention tick; the sweep handler takes its identity from re-entry"
    ),
    "intergrax/runtime/task/worker_bootstrap.py": (
        "system-initiated Celery beat retention tick; the sweep handler takes its identity from re-entry"
    ),
}

_PRODUCTION_ROOTS: tuple[str, ...] = ("intergrax", "agents", "applications")


def _task_request_calls(relative_path: str) -> list[ast.Call]:
    tree = ast.parse((_REPO_ROOT / relative_path).read_text(encoding="utf-8"), filename=relative_path)
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and _is_task_request(node.func)]


def _is_task_request(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id == "TaskRequest"
    return isinstance(func, ast.Attribute) and func.attr == "TaskRequest"


def _discovered_enqueue_sites() -> set[str]:
    sites: set[str] = set()
    for root in _PRODUCTION_ROOTS:
        for path in (_REPO_ROOT / root).rglob("*.py"):
            relative = path.relative_to(_REPO_ROOT)
            if "tests" in relative.parts or "TaskRequest" not in path.read_text(encoding="utf-8"):
                continue
            if _task_request_calls(relative.as_posix()):
                sites.add(relative.as_posix())
    return sites


def test_rw_rec_08_every_production_enqueue_site_is_classified() -> None:
    assert not set(ADOPTED_ENQUEUE_SITES) & set(NO_CALLER_IDENTITY_SITES)
    assert _discovered_enqueue_sites() == set(ADOPTED_ENQUEUE_SITES) | set(NO_CALLER_IDENTITY_SITES)


def test_rw_rec_08_adopted_enqueue_sites_pass_identity() -> None:
    missing: list[str] = []
    for relative_path in ADOPTED_ENQUEUE_SITES:
        calls = _task_request_calls(relative_path)
        assert calls, f"no TaskRequest(...) constructor found in {relative_path}"
        for call in calls:
            if not any(keyword.arg == "identity" for keyword in call.keywords):
                missing.append(f"{relative_path}:{call.lineno}")
    assert missing == [], f"TaskRequest built without identity=: {missing}"

    from intergrax.memory.retention_sweep import memory_retention_sweep_task_request

    identity = TaskExecutionIdentity(
        task_id="task_" + "a" * 32,
        run_id="run_" + "b" * 32,
        attempt_id="attempt_" + "c" * 32,
        execution_id="exec_" + "d" * 32,
    )
    carried = memory_retention_sweep_task_request(
        tenant_id="t-rec08",
        run_id="transport-run-1",
        user_id="user-1",
        identity=identity,
    )
    assert carried.identity == identity
    assert memory_retention_sweep_task_request(tenant_id="t-rec08", run_id="r", user_id="u").identity is None
