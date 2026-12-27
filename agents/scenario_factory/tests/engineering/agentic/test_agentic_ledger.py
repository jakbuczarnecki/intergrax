# © Artur Czarnecki. All rights reserved.

"""SFS-W2-08: the durable submission ledger over the platform conditional document store."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering.agentic import (
    AgenticEngineeringAdapter,
    AgenticEngineeringSettings,
    DocumentStoreSubmissionLedger,
    LedgerRefused,
    SubmissionClaim,
    SubmissionConflict,
    SubmissionInFlight,
)
from agents.scenario_factory.tests.engineering.agentic import support as s

INTENT = "sfx-intent-1"


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def _ledger(store: InMemoryDocumentStore, clock: _Clock) -> DocumentStoreSubmissionLedger:
    return DocumentStoreSubmissionLedger(store, claim_seconds=60, clock=clock)


def _claim(
    ledger: DocumentStoreSubmissionLedger,
    *,
    tenant_id: str = s.TENANT,
    draft_digest: str = s.DIGEST,
    submitted_by: str = "user-operator",
) -> SubmissionClaim:
    return ledger.claim(
        tenant_id=tenant_id,
        intent_id=INTENT,
        draft_digest=draft_digest,
        submitted_by=submitted_by,
        path="HUMAN",
        build_key="build-1",
    )


def _job(job_id: str = s.JOB_ID) -> c.SefJobRef:
    return c.SefJobRef(job_id=job_id, intent_id=INTENT, execution_record_digest=None)


def test_concurrent_claims_have_one_holder() -> None:
    store, clock = InMemoryDocumentStore(), _Clock()
    ledgers = [_ledger(store, clock) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        claims = list(pool.map(_claim, ledgers))
    assert [claim.acquired for claim in claims].count(True) == 1


def test_an_expired_claim_is_taken_over_once() -> None:
    store, clock = InMemoryDocumentStore(), _Clock()
    ledger = _ledger(store, clock)
    assert _claim(ledger).acquired
    clock.now += timedelta(seconds=59)
    assert not _claim(ledger).acquired
    clock.now += timedelta(seconds=1)
    assert _claim(ledger).acquired
    assert not _claim(_ledger(store, clock)).acquired


def test_the_first_digest_and_submitter_are_kept() -> None:
    store, clock = InMemoryDocumentStore(), _Clock()
    ledger = _ledger(store, clock)
    _claim(ledger)
    clock.now += timedelta(seconds=61)
    for claim in (_claim(ledger, draft_digest="sha256:" + "e" * 64), _claim(ledger, submitted_by="someone-else")):
        assert not claim.acquired
        assert (claim.record.draft_digest, claim.record.submitted_by) == (s.DIGEST, "user-operator")


def test_the_job_is_set_once() -> None:
    store, clock = InMemoryDocumentStore(), _Clock()
    ledger = _ledger(store, clock)
    _claim(ledger)
    assert ledger.record_job(tenant_id=s.TENANT, intent_id=INTENT, job=_job()).job == _job()
    assert ledger.record_job(tenant_id=s.TENANT, intent_id=INTENT, job=_job("sef-job-2")).job == _job()
    clock.now += timedelta(seconds=61)
    claim = _claim(_ledger(store, clock))
    assert not claim.acquired and claim.record.job == _job()


def test_a_job_needs_a_claim_and_its_own_intent() -> None:
    ledger = _ledger(InMemoryDocumentStore(), _Clock())
    with pytest.raises(SubmissionConflict):
        ledger.record_job(tenant_id=s.TENANT, intent_id=INTENT, job=_job())
    _claim(ledger)
    with pytest.raises(SubmissionConflict):
        ledger.record_job(tenant_id=s.TENANT, intent_id="another", job=_job())


def test_tenants_do_not_share_records() -> None:
    ledger = _ledger(InMemoryDocumentStore(), _Clock())
    _claim(ledger)
    assert ledger.get(tenant_id="tenant-other", intent_id=INTENT) is None
    with pytest.raises(SubmissionConflict):
        ledger.record_job(tenant_id="tenant-other", intent_id=INTENT, job=_job())
    assert _claim(ledger, tenant_id="tenant-other").acquired
    record = ledger.get(tenant_id=s.TENANT, intent_id=INTENT)
    assert record is not None and record.job is None


def test_an_empty_tenant_is_refused() -> None:
    with pytest.raises(LedgerRefused):
        _claim(_ledger(InMemoryDocumentStore(), _Clock()), tenant_id="")


def test_crash_after_send_is_recovered_without_a_second_send() -> None:
    store, clock, client = InMemoryDocumentStore(), _Clock(), s.SefClient()

    class _Crashing(DocumentStoreSubmissionLedger):
        def record_job(self, *, tenant_id: str, intent_id: str, job: c.SefJobRef) -> s.SubmissionRecord:
            raise ConnectionError("crash after the intent was sent")

    def harness(ledger: DocumentStoreSubmissionLedger) -> s.Harness:
        built = s.Harness()
        built.client = client
        built.adapter = AgenticEngineeringAdapter(
            approvals=s.Approvals(),
            ledger=ledger,
            settings=AgenticEngineeringSettings(enabled=True),
            client=client,
        )
        return built

    first = harness(_Crashing(store, claim_seconds=60, clock=clock))
    draft = first.draft()
    with pytest.raises(ConnectionError):
        first.submit(draft)
    second = harness(_ledger(store, clock))
    with pytest.raises(SubmissionInFlight):
        second.submit(draft)
    clock.now += timedelta(seconds=61)
    assert second.submit(draft).job_id == s.JOB_ID
    assert len(client.submits) == 1


def _delegated(ledger: DocumentStoreSubmissionLedger, intent_id: str = "sfx-intent-d-1") -> SubmissionClaim:
    return ledger.claim(
        tenant_id=s.TENANT,
        intent_id=intent_id,
        draft_digest=s.DIGEST,
        submitted_by="agent-sfx",
        path="DELEGATED",
        build_key="build-1",
        grant_ref="grant-1",
        envelope_digest=s.DIGEST,
    )


def _release(ledger: DocumentStoreSubmissionLedger, claim: SubmissionClaim) -> None:
    ledger.release(
        tenant_id=s.TENANT, intent_id=claim.record.intent_id, claim_epoch=claim.claim_epoch, build_key="build-1"
    )


def test_one_build_is_held_by_one_path() -> None:
    ledger = _ledger(InMemoryDocumentStore(), _Clock())
    _claim(ledger)
    with pytest.raises(SubmissionConflict):
        _delegated(ledger)
    assert ledger.get(tenant_id=s.TENANT, intent_id="sfx-intent-d-1") is None


def test_concurrent_paths_have_one_winner() -> None:
    ledger = _ledger(InMemoryDocumentStore(), _Clock())

    def attempt(delegated: bool) -> str | None:
        try:
            claim = _delegated(ledger) if delegated else _claim(ledger)
        except SubmissionConflict:
            return None
        return claim.record.path if claim.acquired else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = list(pool.map(attempt, [True, False] * 4))
    assert len({path for path in winners if path is not None}) == 1


def test_a_released_claim_frees_the_build_at_once() -> None:
    ledger = _ledger(InMemoryDocumentStore(), _Clock())
    _release(ledger, _delegated(ledger))
    assert _claim(ledger).acquired


def test_a_released_claim_is_taken_again_at_once() -> None:
    ledger = _ledger(InMemoryDocumentStore(), _Clock())
    _release(ledger, _claim(ledger))
    assert _claim(ledger).acquired
    assert not _claim(ledger).acquired


def test_a_lost_claim_keeps_the_build_even_after_a_later_release() -> None:
    store, clock = InMemoryDocumentStore(), _Clock()
    ledger = _ledger(store, clock)
    lost = _delegated(ledger)
    clock.now += timedelta(seconds=61)
    later = _delegated(ledger)
    _release(ledger, lost)  # not the holder any more: nothing changes
    assert not _delegated(ledger).acquired
    _release(ledger, later)
    with pytest.raises(SubmissionConflict):
        _claim(ledger)


def test_a_row_without_a_path_is_unknown() -> None:
    store = InMemoryDocumentStore()
    ledger = _ledger(store, _Clock())
    _claim(ledger)
    document = store.get("sfx.engineering.submission:" + s.TENANT, INTENT)
    assert document is not None
    old = {
        key: value
        for key, value in document.data.items()
        if key not in ("path", "grant_ref", "envelope_digest", "released", "send_possible")
    }
    store.put(DocumentRecord(partition_key=document.partition_key, row_key=document.row_key, data=old))
    record = ledger.get(tenant_id=s.TENANT, intent_id=INTENT)
    assert record is not None and record.path == "UNKNOWN"
