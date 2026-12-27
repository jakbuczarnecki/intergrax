# © Artur Czarnecki. All rights reserved.

"""``SubmissionLedger`` over the platform ``ConditionalDocumentStore``.

One document per ``(tenant_id, intent_id)``. Creation is ``put_if_absent``; every change is
``replace_if_match``, so instances and hosts sharing one store agree on one claim holder and
one job reference. Durability is that of the store the host composes. The claim excludes
concurrent senders only while it lives: a holder that outlives it can still be sending when
another takes over, so ``intent_id`` stays the idempotency key towards SEF-X.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Literal

from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord, DocumentStore
from pydantic import ValidationError

from agents.scenario_factory.contracts import SefJobRef
from agents.scenario_factory.contracts.base import (
    Digest,
    Identifier,
    PositiveInt,
    SfxContractModel,
    Timestamp,
)

from .boundaries import SubmissionClaim, SubmissionRecord
from .errors import LedgerRefused, SubmissionConflict

_PARTITION_PREFIX = "sfx.engineering.submission:"
_WRITE_ATTEMPTS = 8


class _Row(SfxContractModel):
    schema_version: Literal["sfx.engineering_submission.v1"]
    tenant_id: Identifier
    intent_id: Identifier
    draft_digest: Digest
    submitted_by: Identifier
    job: SefJobRef | None
    claim_expires_at: Timestamp
    claim_epoch: PositiveInt

    def record(self) -> SubmissionRecord:
        return SubmissionRecord(
            tenant_id=self.tenant_id,
            intent_id=self.intent_id,
            draft_digest=self.draft_digest,
            submitted_by=self.submitted_by,
            job=self.job,
        )


class DocumentStoreSubmissionLedger:
    """Submission records with an exclusive, expiring claim and a set-once job reference."""

    def __init__(
        self,
        store: DocumentStore,
        *,
        claim_seconds: int = 300,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not isinstance(store, ConditionalDocumentStore):
            raise LedgerRefused("the submission ledger needs a compare-and-set document store")
        if claim_seconds <= 0:
            raise LedgerRefused("the claim must have a positive lifetime")
        self._store = store
        self._claim_lifetime = timedelta(seconds=claim_seconds)
        self._clock = clock

    def get(self, *, tenant_id: str, intent_id: str) -> SubmissionRecord | None:
        found = self._read(tenant_id, intent_id)
        return None if found is None else found[1].record()

    def claim(self, *, tenant_id: str, intent_id: str, draft_digest: str, submitted_by: str) -> SubmissionClaim:
        now = self._now()
        fresh = self._row(
            tenant_id=tenant_id,
            intent_id=intent_id,
            draft_digest=draft_digest,
            submitted_by=submitted_by,
            job=None,
            claim_expires_at=now + self._claim_lifetime,
            claim_epoch=1,
        )
        if self._store.put_if_absent(_document(fresh)):
            return SubmissionClaim(record=fresh.record(), acquired=True)
        document, row = self._existing(tenant_id, intent_id)
        takeover = (
            row.job is None
            and (row.draft_digest, row.submitted_by) == (draft_digest, submitted_by)
            # Both are canonical UTC timestamps, so text order is time order.
            and row.claim_expires_at <= self._row_time(now)
        )
        if takeover:
            claimed = row.model_copy(
                update={
                    "claim_expires_at": self._row_time(now + self._claim_lifetime),
                    "claim_epoch": row.claim_epoch + 1,
                }
            )
            if self._store.replace_if_match(expected=document, replacement=_document(claimed)):
                return SubmissionClaim(record=claimed.record(), acquired=True)
            _, row = self._existing(tenant_id, intent_id)
        return SubmissionClaim(record=row.record(), acquired=False)

    def record_job(self, *, tenant_id: str, intent_id: str, job: SefJobRef) -> SubmissionRecord:
        if job.intent_id != intent_id:
            raise SubmissionConflict("the job reference answers another intent")
        for _ in range(_WRITE_ATTEMPTS):
            document, row = self._existing(tenant_id, intent_id)
            if row.job is not None:
                return row.record()
            updated = row.model_copy(update={"job": job})
            if self._store.replace_if_match(expected=document, replacement=_document(updated)):
                return updated.record()
        raise SubmissionConflict("the job reference could not be written")

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            raise LedgerRefused("the clock must return an aware time")
        return now

    def _row_time(self, moment: datetime) -> str:
        return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @staticmethod
    def _row(**fields: object) -> _Row:
        try:
            return _Row.model_validate({"schema_version": "sfx.engineering_submission.v1", **fields})
        except ValidationError as exc:
            raise LedgerRefused("the submission is not a valid ledger entry") from exc

    def _read(self, tenant_id: str, intent_id: str) -> tuple[DocumentRecord, _Row] | None:
        if not tenant_id or not intent_id:
            raise LedgerRefused("tenant and intent are required")
        document = self._store.get(_PARTITION_PREFIX + tenant_id, intent_id)
        if document is None:
            return None
        row = self._row(**document.data)
        if (row.tenant_id, row.intent_id) != (tenant_id, intent_id):
            raise SubmissionConflict("the stored submission belongs to another key")
        return document, row

    def _existing(self, tenant_id: str, intent_id: str) -> tuple[DocumentRecord, _Row]:
        found = self._read(tenant_id, intent_id)
        if found is None:
            raise SubmissionConflict("no submission was claimed for this intent")
        return found


def _document(row: _Row) -> DocumentRecord:
    return DocumentRecord(
        partition_key=_PARTITION_PREFIX + row.tenant_id,
        row_key=row.intent_id,
        data=row.model_dump(mode="json"),
    )
