# © Artur Czarnecki. All rights reserved.

"""HARDEN-2A/2C subprocess worker — cross-process Problem persistence and lifecycle proofs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.contracts.execution_identity import RunId, TaskId
from intergrax.integrations._shared.conformance import assert_conditional_document_store
from intergrax.integrations.contracts.base import IntegrationCategory, IntegrationConfigurationError
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.integrations.registry.factory import resolve as resolve_integration
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.diagnostics.deterministic_problem_grouping import (
    STRATEGY_ID,
    STRATEGY_VERSION,
)
from intergrax.runtime.diagnostics.persistence_conformance import (
    _sample_signature,
    _sample_subject_ref,
    query_all_problems_for_tenant,
    sample_occurrences,
    sample_problem,
)
from intergrax.runtime.diagnostics.problem_grouping import (
    DeterministicProblemGroupingBasis,
    ProblemGroupingCandidate,
    ProblemGroupingMethod,
    ProblemGroupingProvenance,
    ProblemGroupingResult,
    ProblemGroupingSubjectRef,
    problem_grouping_subject_ref_for_execution,
)
from intergrax.runtime.diagnostics.problem_lifecycle import (
    Problem,
    ProblemId,
    ProblemLifecycleEngine,
    ProblemOccurrence,
    ProblemStatus,
)
from intergrax.runtime.diagnostics.problem_persistence import (
    ProblemPersistence,
    ProblemPersistenceConflictError,
)
from intergrax.tools.registry.wiring import document_store_surface
from testing_support.runtime.diagnostics.problem_persistence_test_support import (
    document_store_occurrence_persistence_for_tests,
    document_store_problem_persistence_for_tests,
    query_all_occurrences_for_problem,
)

_EXIT_OK = 0
_EXIT_ERROR = 1
_EXIT_SKIP = 2

_DOCUMENT_PARTITION_PREFIX = "intergrax.diagnostic_problem.v1"
_DEFAULT_URI = "mongodb://localhost:27017"
_DEFAULT_DATABASE = "intergrax_harden_2a"
_START_POLL_SECONDS = 0.05
_START_TIMEOUT_SECONDS = 30.0


def _json_default(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _json_default(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_default(item) for item in value]
    if is_dataclass(value):
        return {key: _json_default(item) for key, item in asdict(value).items()}
    raise TypeError(f"unsupported JSON value type: {type(value)!r}")


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, default=_json_default))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _fail(message: str, *, code: int = _EXIT_ERROR) -> None:
    sys.stderr.write(message)
    if not message.endswith("\n"):
        sys.stderr.write("\n")
    sys.stderr.flush()
    raise SystemExit(code)


def _resolve_platform_document_store() -> ConditionalDocumentStore:
    bootstrap_application_integration_catalog()
    integration_profile = IntegrationProfile(document_store="mongodb")
    store = resolve_integration(
        IntegrationCategory.DOCUMENT_STORE,
        profile=integration_profile,
    )
    return assert_conditional_document_store(document_store_surface(store))


def _document_partition(tenant_id: str) -> str:
    return f"{_DOCUMENT_PARTITION_PREFIX}:{tenant_id}"


def _purge_tenant_documents(store: ConditionalDocumentStore, tenant_id: str) -> None:
    partition_key = _document_partition(tenant_id)
    cursor: str | None = None
    while True:
        page = store.query(partition_key, limit=5000, cursor=cursor)
        for document in page.documents:
            store.delete(document.partition_key, document.row_key)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor


def _wait_for_start(start_path: Path) -> None:
    deadline = time.monotonic() + _START_TIMEOUT_SECONDS
    while not start_path.exists():
        if time.monotonic() >= deadline:
            _fail(f"start signal not observed: {start_path}")
        time.sleep(_START_POLL_SECONDS)


class ObservingProblemPersistence:
    """Test-only delegate that counts CAS conflicts without changing semantics."""

    def __init__(
        self,
        delegate: ProblemPersistence,
        *,
        before_first_create: Callable[[], None] | None = None,
    ) -> None:
        self._delegate = delegate
        self._before_first_create = before_first_create
        self.conflicts_observed = 0

    def get(self, *, tenant_id: str, problem_id: ProblemId) -> Problem | None:
        return self._delegate.get(tenant_id=tenant_id, problem_id=problem_id)

    def query_problems(self, *, tenant_id: str, status=None, limit: int, cursor=None):
        return self._delegate.query_problems(
            tenant_id=tenant_id,
            status=status,
            limit=limit,
            cursor=cursor,
        )

    def find_by_reconciliation_key(self, *, tenant_id: str, reconciliation_key):
        return self._delegate.find_by_reconciliation_key(
            tenant_id=tenant_id,
            reconciliation_key=reconciliation_key,
        )

    def find_by_subject_ref(
        self,
        *,
        tenant_id: str,
        subject_ref: ProblemGroupingSubjectRef,
    ) -> Problem | None:
        return self._delegate.find_by_subject_ref(
            tenant_id=tenant_id,
            subject_ref=subject_ref,
        )

    def create(
        self,
        record: Problem,
        *,
        indexed_subject_refs: tuple[ProblemGroupingSubjectRef, ...] = (),
    ) -> Problem:
        if self._before_first_create is not None:
            rendezvous, self._before_first_create = self._before_first_create, None
            rendezvous()
        try:
            return self._delegate.create(
                record,
                indexed_subject_refs=indexed_subject_refs,
            )
        except ProblemPersistenceConflictError:
            self.conflicts_observed += 1
            raise

    def update(
        self,
        record: Problem,
        *,
        expected_version: int,
        indexed_subject_refs: tuple[ProblemGroupingSubjectRef, ...] = (),
    ) -> Problem:
        try:
            return self._delegate.update(
                record,
                expected_version=expected_version,
                indexed_subject_refs=indexed_subject_refs,
            )
        except ProblemPersistenceConflictError:
            self.conflicts_observed += 1
            raise

    def close(self) -> None:
        self._delegate.close()


def _subject_ref_from_ids(
    *,
    tenant_id: str,
    task_id: str,
    run_id: str,
) -> ProblemGroupingSubjectRef:
    return problem_grouping_subject_ref_for_execution(
        tenant_id=tenant_id,
        task_id=TaskId(task_id),
        run_id=RunId(run_id),
    )


def _singleton_grouping_result(
    *,
    tenant_id: str,
    member: ProblemGroupingSubjectRef,
) -> ProblemGroupingResult:
    basis = DeterministicProblemGroupingBasis(signature=_sample_signature())
    provenance = ProblemGroupingProvenance(
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        method=ProblemGroupingMethod.DETERMINISTIC,
        supporting_subject_refs=(member,),
        basis=basis,
    )
    candidate = ProblemGroupingCandidate(members=(member,), provenance=provenance)
    return ProblemGroupingResult(
        tenant_id=tenant_id,
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        method=ProblemGroupingMethod.DETERMINISTIC,
        candidates=(candidate,),
        ungrouped_subjects=(),
    )


def _worker_observed_at(worker_label: str) -> datetime:
    minute = 1 if worker_label == "a" else 2
    return datetime(2026, 8, 29, 12, minute, tzinfo=UTC)


def _append_occurrence(
    base: Problem,
    *,
    subject_ref,
    observed_at: datetime,
) -> tuple[Problem, ProblemOccurrence]:
    new_occurrence = ProblemOccurrence(
        subject_ref=subject_ref,
        observed_at=observed_at,
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        method=ProblemGroupingMethod.DETERMINISTIC,
    )
    candidate = Problem(
        problem_id=base.problem_id,
        tenant_id=base.tenant_id,
        status=ProblemStatus.OPEN,
        first_seen_at=min(base.first_seen_at, observed_at),
        last_seen_at=max(base.last_seen_at, observed_at),
        occurrence_count=base.occurrence_count + 1,
        provenance=base.provenance,
        record_version=base.record_version + 1,
    )
    return candidate, new_occurrence


def _run_probe() -> None:
    try:
        store = _resolve_platform_document_store()
        store.close()
    except (IntegrationConfigurationError, ConnectionError, TimeoutError, OSError) as exc:
        _fail(
            "MongoDB backend unavailable for HARDEN-2A: "
            f"{type(exc).__name__}: {exc}. "
            "Start infra/docker/mongodb/docker-compose.yml or set INTERGRAX_MONGODB_URI.",
            code=_EXIT_SKIP,
        )
    _emit({"ok": True, "pid": os.getpid(), "phase": "probe"})


def _run_seed_baseline(*, tenant_id: str, other_tenant_id: str) -> None:
    store = _resolve_platform_document_store()
    persistence = document_store_problem_persistence_for_tests(store)
    occurrence_persistence = document_store_occurrence_persistence_for_tests(store)
    _purge_tenant_documents(store, tenant_id)
    _purge_tenant_documents(store, other_tenant_id)
    baseline_subject_refs = (_sample_subject_ref(tenant_id=tenant_id),)
    baseline = sample_problem(tenant_id=tenant_id, subject_refs=baseline_subject_refs)
    created = persistence.create(baseline)
    for baseline_occurrence in sample_occurrences(subject_refs=baseline_subject_refs):
        occurrence_persistence.append_if_absent(
            tenant_id=tenant_id,
            problem_id=created.problem_id,
            occurrence=baseline_occurrence,
        )
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "phase": "seed",
        "tenant_id": tenant_id,
        "other_tenant_id": other_tenant_id,
        "problem_id": str(created.problem_id),
        "baseline_occurrence_count": created.occurrence_count,
        "baseline_record_version": created.record_version,
        "baseline_subject_refs": baseline_subject_refs,
        "reconciliation_key": created.provenance.reconciliation_key,
    }
    persistence.close()
    store.close()
    _emit(payload)


def _run_concurrent_update(
    *,
    tenant_id: str,
    problem_id: str,
    worker_label: str,
    start_path: Path,
    update_path: Path,
    read_snapshot_path: Path,
    done_path: Path,
) -> None:
    _wait_for_start(start_path)
    store = _resolve_platform_document_store()
    persistence = document_store_problem_persistence_for_tests(store)
    occurrence_persistence = document_store_occurrence_persistence_for_tests(store)
    validated_id = ProblemId(problem_id)
    baseline = persistence.get(tenant_id=tenant_id, problem_id=validated_id)
    if baseline is None:
        _fail(f"baseline problem missing for update worker {worker_label!r}")

    read_snapshot_path.write_text(
        json.dumps(
            {
                "worker": worker_label,
                "record_version": baseline.record_version,
                "occurrence_count": baseline.occurrence_count,
            },
            default=_json_default,
        ),
        encoding="utf-8",
    )

    _wait_for_start(update_path)

    observed_at = datetime(2026, 8, 29, 12, worker_label.count("a") + 1, tzinfo=UTC)
    new_subject = _sample_subject_ref(tenant_id=tenant_id)
    candidate, new_occurrence = _append_occurrence(
        baseline,
        subject_ref=new_subject,
        observed_at=observed_at,
    )

    outcome: dict[str, Any]
    try:
        updated = persistence.update(
            candidate,
            expected_version=baseline.record_version,
        )
        occurrence_persistence.append_if_absent(
            tenant_id=tenant_id,
            problem_id=validated_id,
            occurrence=new_occurrence,
        )
        outcome = {
            "status": "updated",
            "occurrence_count": updated.occurrence_count,
            "record_version": updated.record_version,
            "new_subject_ref": new_subject,
        }
    except ProblemPersistenceConflictError as exc:
        outcome = {
            "status": "conflict",
            "error": str(exc),
            "new_subject_ref": new_subject,
        }

    persistence.close()
    store.close()
    done_path.write_text(
        json.dumps(
            {
                "ok": True,
                "pid": os.getpid(),
                "phase": "update",
                "worker": worker_label,
                "problem_id": problem_id,
                "tenant_id": tenant_id,
                **outcome,
            },
            default=_json_default,
        ),
        encoding="utf-8",
    )
    _emit({"ok": True, "pid": os.getpid(), "phase": "update", "worker": worker_label})


def _run_concurrent_lifecycle_reconcile(
    *,
    tenant_id: str,
    problem_id: str | None,
    worker_label: str,
    subject_task_id: str,
    subject_run_id: str,
    start_path: Path,
    update_path: Path,
    read_snapshot_path: Path | None,
    done_path: Path,
    create_ready_path: Path | None,
    peer_create_ready_path: Path | None,
) -> None:
    _wait_for_start(start_path)
    store = _resolve_platform_document_store()
    delegate = document_store_problem_persistence_for_tests(store)

    before_first_create: Callable[[], None] | None = None
    if create_ready_path is not None and peer_create_ready_path is not None:

        def before_first_create() -> None:
            # Both writers have looked up "no Problem yet" before either one creates it.
            create_ready_path.write_text("ready\n", encoding="utf-8")
            _wait_for_start(peer_create_ready_path)

    persistence = ObservingProblemPersistence(delegate, before_first_create=before_first_create)
    lifecycle = ProblemLifecycleEngine(
        persistence,
        document_store_occurrence_persistence_for_tests(store),
    )

    snapshot_record_version: int | None = None
    snapshot_occurrence_count: int | None = None
    if problem_id is not None and read_snapshot_path is not None:
        validated_id = ProblemId(problem_id)
        baseline = persistence.get(tenant_id=tenant_id, problem_id=validated_id)
        if baseline is None:
            _fail(f"baseline problem missing for lifecycle worker {worker_label!r}")
        snapshot_record_version = baseline.record_version
        snapshot_occurrence_count = baseline.occurrence_count
        read_snapshot_path.write_text(
            json.dumps(
                {
                    "worker": worker_label,
                    "record_version": snapshot_record_version,
                    "occurrence_count": snapshot_occurrence_count,
                },
                default=_json_default,
            ),
            encoding="utf-8",
        )

    _wait_for_start(update_path)

    member = _subject_ref_from_ids(
        tenant_id=tenant_id,
        task_id=subject_task_id,
        run_id=subject_run_id,
    )
    grouping_result = _singleton_grouping_result(tenant_id=tenant_id, member=member)
    observed_at = _worker_observed_at(worker_label)

    outcome: dict[str, Any]
    try:
        result = lifecycle.reconcile(grouping_result, observed_at=observed_at)
        updated = result.updated
        created = result.created
        if len(updated) == 1:
            persisted = updated[0]
            outcome = {
                "status": "updated",
                "occurrence_count": persisted.occurrence_count,
                "record_version": persisted.record_version,
                "problem_id": str(persisted.problem_id),
                "subject_task_id": subject_task_id,
                "subject_run_id": subject_run_id,
            }
        elif len(created) == 1:
            persisted = created[0]
            outcome = {
                "status": "created",
                "occurrence_count": persisted.occurrence_count,
                "record_version": persisted.record_version,
                "problem_id": str(persisted.problem_id),
                "subject_task_id": subject_task_id,
                "subject_run_id": subject_run_id,
            }
        else:
            _fail(
                f"lifecycle reconcile for worker {worker_label!r} did not create or update "
                f"exactly one Problem: created={len(created)} updated={len(updated)}",
            )
    except Exception as exc:  # noqa: BLE001
        outcome = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "subject_task_id": subject_task_id,
            "subject_run_id": subject_run_id,
        }

    conflicts_observed = persistence.conflicts_observed
    persistence.close()
    store.close()
    done_path.write_text(
        json.dumps(
            {
                "ok": outcome.get("status") != "error",
                "pid": os.getpid(),
                "phase": "lifecycle-reconcile",
                "worker": worker_label,
                "tenant_id": tenant_id,
                "conflicts_observed": conflicts_observed,
                "snapshot_record_version": snapshot_record_version,
                **outcome,
            },
            default=_json_default,
        ),
        encoding="utf-8",
    )
    if outcome.get("status") == "error":
        _fail(str(outcome["error"]))
    _emit(
        {
            "ok": True,
            "pid": os.getpid(),
            "phase": "lifecycle-reconcile",
            "worker": worker_label,
            "conflicts_observed": conflicts_observed,
        },
    )


def _run_concurrent_lifecycle_resolve(
    *,
    tenant_id: str,
    problem_id: str,
    worker_label: str,
    start_path: Path,
    update_path: Path,
    read_snapshot_path: Path,
    done_path: Path,
) -> None:
    _wait_for_start(start_path)
    store = _resolve_platform_document_store()
    delegate = document_store_problem_persistence_for_tests(store)
    persistence = ObservingProblemPersistence(delegate)
    lifecycle = ProblemLifecycleEngine(
        persistence,
        document_store_occurrence_persistence_for_tests(store),
    )

    validated_id = ProblemId(problem_id)
    baseline = persistence.get(tenant_id=tenant_id, problem_id=validated_id)
    if baseline is None:
        _fail(f"baseline problem missing for lifecycle resolve worker {worker_label!r}")

    read_snapshot_path.write_text(
        json.dumps(
            {
                "worker": worker_label,
                "record_version": baseline.record_version,
                "occurrence_count": baseline.occurrence_count,
            },
            default=_json_default,
        ),
        encoding="utf-8",
    )

    _wait_for_start(update_path)

    resolved_at = datetime(2026, 8, 29, 13, worker_label.count("a") + 1, tzinfo=UTC)
    outcome: dict[str, Any]
    try:
        resolved = lifecycle.resolve(
            tenant_id=tenant_id,
            problem_id=validated_id,
            resolved_at=resolved_at,
        )
        outcome = {
            "status": "resolved",
            "record_version": resolved.record_version,
            "problem_id": str(resolved.problem_id),
            "problem_status": resolved.status.value,
        }
    except Exception as exc:  # noqa: BLE001
        outcome = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    conflicts_observed = persistence.conflicts_observed
    persistence.close()
    store.close()
    done_path.write_text(
        json.dumps(
            {
                "ok": outcome.get("status") != "error",
                "pid": os.getpid(),
                "phase": "lifecycle-resolve",
                "worker": worker_label,
                "tenant_id": tenant_id,
                "conflicts_observed": conflicts_observed,
                **outcome,
            },
            default=_json_default,
        ),
        encoding="utf-8",
    )
    if outcome.get("status") == "error":
        _fail(str(outcome["error"]))
    _emit(
        {
            "ok": True,
            "pid": os.getpid(),
            "phase": "lifecycle-resolve",
            "worker": worker_label,
            "conflicts_observed": conflicts_observed,
        },
    )


def _run_read_final(*, tenant_id: str, problem_id: str, other_tenant_id: str) -> None:
    store = _resolve_platform_document_store()
    persistence = document_store_problem_persistence_for_tests(store)
    occurrence_persistence = document_store_occurrence_persistence_for_tests(store)
    validated_id = ProblemId(problem_id)
    final = persistence.get(tenant_id=tenant_id, problem_id=validated_id)
    if final is None:
        _fail(f"final problem missing for tenant {tenant_id!r}")

    by_key = persistence.find_by_reconciliation_key(
        tenant_id=tenant_id,
        reconciliation_key=final.provenance.reconciliation_key,
    )
    final_occurrences = query_all_occurrences_for_problem(
        occurrence_persistence,
        tenant_id=tenant_id,
        problem_id=validated_id,
    )
    listed = query_all_problems_for_tenant(persistence, tenant_id)
    other_listed = query_all_problems_for_tenant(persistence, other_tenant_id)

    payload = {
        "ok": True,
        "pid": os.getpid(),
        "phase": "read",
        "tenant_id": tenant_id,
        "problem_id": problem_id,
        "occurrence_count": final.occurrence_count,
        "record_version": final.record_version,
        "occurrence_subject_refs": [item.subject_ref for item in final_occurrences],
        "listed_problem_ids": [str(item.problem_id) for item in listed],
        "reconciliation_lookup_problem_id": (None if by_key is None else str(by_key.problem_id)),
        "other_tenant_problem_count": len(other_listed),
    }
    persistence.close()
    store.close()
    _emit(payload)


def _run_cleanup(*, tenant_ids: tuple[str, ...]) -> None:
    store = _resolve_platform_document_store()
    for tenant_id in tenant_ids:
        _purge_tenant_documents(store, tenant_id)
    store.close()
    _emit({"ok": True, "pid": os.getpid(), "phase": "cleanup"})


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HARDEN-2A process concurrency proof worker")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("probe", help="verify MongoDB via platform document-store resolution")

    seed = subparsers.add_parser("seed-baseline", help="purge tenants and seed baseline Problem")
    seed.add_argument("--tenant-id", required=True)
    seed.add_argument("--other-tenant-id", required=True)

    update = subparsers.add_parser(
        "concurrent-update",
        help="wait for start signal and append one occurrence via CAS update",
    )
    update.add_argument("--tenant-id", required=True)
    update.add_argument("--problem-id", required=True)
    update.add_argument("--worker-label", required=True)
    update.add_argument("--start-path", type=Path, required=True)
    update.add_argument("--update-path", type=Path, required=True)
    update.add_argument("--read-snapshot-path", type=Path, required=True)
    update.add_argument("--done-path", type=Path, required=True)

    read_final = subparsers.add_parser("read-final", help="fresh read-side verification")
    read_final.add_argument("--tenant-id", required=True)
    read_final.add_argument("--problem-id", required=True)
    read_final.add_argument("--other-tenant-id", required=True)

    lifecycle = subparsers.add_parser(
        "concurrent-lifecycle-reconcile",
        help="wait for start signal and append one occurrence via lifecycle reconcile",
    )
    lifecycle.add_argument("--tenant-id", required=True)
    lifecycle.add_argument("--problem-id", default=None)
    lifecycle.add_argument("--worker-label", required=True)
    lifecycle.add_argument("--subject-task-id", required=True)
    lifecycle.add_argument("--subject-run-id", required=True)
    lifecycle.add_argument("--start-path", type=Path, required=True)
    lifecycle.add_argument("--update-path", type=Path, required=True)
    lifecycle.add_argument("--read-snapshot-path", type=Path, default=None)
    lifecycle.add_argument("--done-path", type=Path, required=True)
    lifecycle.add_argument("--create-ready-path", type=Path, default=None)
    lifecycle.add_argument("--peer-create-ready-path", type=Path, default=None)

    lifecycle_resolve = subparsers.add_parser(
        "concurrent-lifecycle-resolve",
        help="wait for start signal and resolve one Problem via lifecycle engine",
    )
    lifecycle_resolve.add_argument("--tenant-id", required=True)
    lifecycle_resolve.add_argument("--problem-id", required=True)
    lifecycle_resolve.add_argument("--worker-label", required=True)
    lifecycle_resolve.add_argument("--start-path", type=Path, required=True)
    lifecycle_resolve.add_argument("--update-path", type=Path, required=True)
    lifecycle_resolve.add_argument("--read-snapshot-path", type=Path, required=True)
    lifecycle_resolve.add_argument("--done-path", type=Path, required=True)

    cleanup = subparsers.add_parser("cleanup", help="purge proof tenant documents via store API")
    cleanup.add_argument("--tenant-id", action="append", required=True)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "probe":
        _run_probe()
        return
    if args.command == "seed-baseline":
        _run_seed_baseline(
            tenant_id=args.tenant_id,
            other_tenant_id=args.other_tenant_id,
        )
        return
    if args.command == "concurrent-update":
        _run_concurrent_update(
            tenant_id=args.tenant_id,
            problem_id=args.problem_id,
            worker_label=args.worker_label,
            start_path=args.start_path,
            update_path=args.update_path,
            read_snapshot_path=args.read_snapshot_path,
            done_path=args.done_path,
        )
        return
    if args.command == "concurrent-lifecycle-reconcile":
        _run_concurrent_lifecycle_reconcile(
            tenant_id=args.tenant_id,
            problem_id=args.problem_id,
            worker_label=args.worker_label,
            subject_task_id=args.subject_task_id,
            subject_run_id=args.subject_run_id,
            start_path=args.start_path,
            update_path=args.update_path,
            read_snapshot_path=args.read_snapshot_path,
            done_path=args.done_path,
            create_ready_path=args.create_ready_path,
            peer_create_ready_path=args.peer_create_ready_path,
        )
        return
    if args.command == "concurrent-lifecycle-resolve":
        _run_concurrent_lifecycle_resolve(
            tenant_id=args.tenant_id,
            problem_id=args.problem_id,
            worker_label=args.worker_label,
            start_path=args.start_path,
            update_path=args.update_path,
            read_snapshot_path=args.read_snapshot_path,
            done_path=args.done_path,
        )
        return
    if args.command == "read-final":
        _run_read_final(
            tenant_id=args.tenant_id,
            problem_id=args.problem_id,
            other_tenant_id=args.other_tenant_id,
        )
        return
    if args.command == "cleanup":
        _run_cleanup(tenant_ids=tuple(args.tenant_id))
        return
    _fail(f"unsupported command: {args.command!r}")


if __name__ == "__main__":
    main()
