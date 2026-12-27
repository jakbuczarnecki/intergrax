# © Artur Czarnecki. All rights reserved.

"""``SubmissionLedger`` over the platform ``ConditionalDocumentStore``.

One document per ``(tenant_id, intent_id)``. Creation is ``put_if_absent``; every change is
``replace_if_match``, so instances and hosts sharing one store agree on one claim holder and
one job reference. A second document per ``(tenant_id, build_key)`` names the path and the
intents that hold the build, so both submit paths cannot send one blueprint. Durability is
that of the store the host composes. The claim excludes concurrent senders only while it
lives: a holder that outlives it can still be sending when another takes over, so
``intent_id`` stays the idempotency key towards SEF-X.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Literal

from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord, DocumentStore
from pydantic import ValidationError

from agents.scenario_factory.contracts import SefJobRef
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    Digest,
    Identifier,
    PositiveInt,
    SfxContractModel,
    Timestamp,
)

from .boundaries import SubmissionClaim, SubmissionPath, SubmissionRecord
from .errors import LedgerRefused, SubmissionConflict

_PARTITION_PREFIX = "sfx.engineering.submission:"
_BUILD_PREFIX = "sfx.engineering.build:"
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
    path: SubmissionPath | Literal["UNKNOWN"] = "UNKNOWN"
    grant_ref: Identifier | None = None
    envelope_digest: Digest | None = None
    #: The current claim was given back without a send.
    released: bool = False
    #: A holder lost its claim without giving it back, so a send may be under way.
    send_possible: bool = False

    def claim(self, *, acquired: bool) -> SubmissionClaim:
        return SubmissionClaim(record=self.record(), acquired=acquired, claim_epoch=self.claim_epoch)

    def record(self) -> SubmissionRecord:
        return SubmissionRecord(
            tenant_id=self.tenant_id,
            intent_id=self.intent_id,
            draft_digest=self.draft_digest,
            submitted_by=self.submitted_by,
            job=self.job,
            path=self.path,
            grant_ref=self.grant_ref,
            envelope_digest=self.envelope_digest,
        )


class _Build(SfxContractModel):
    schema_version: Literal["sfx.engineering_build.v1"]
    path: SubmissionPath
    intents: ArrayOf[Identifier]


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

    def claim(
        self,
        *,
        tenant_id: str,
        intent_id: str,
        draft_digest: str,
        submitted_by: str,
        path: SubmissionPath,
        build_key: str,
        grant_ref: str | None = None,
        envelope_digest: str | None = None,
    ) -> SubmissionClaim:
        delegated = path == "DELEGATED"
        if not build_key or any((value is not None) != delegated for value in (grant_ref, envelope_digest)):
            raise LedgerRefused("a delegated submit, and only it, names its grant; every submit names its build")
        now = self._now()
        fresh = self._row(
            tenant_id=tenant_id,
            intent_id=intent_id,
            draft_digest=draft_digest,
            submitted_by=submitted_by,
            job=None,
            claim_expires_at=now + self._claim_lifetime,
            claim_epoch=1,
            path=path,
            grant_ref=grant_ref,
            envelope_digest=envelope_digest,
        )
        self._hold_build(tenant_id, build_key, intent_id, path)
        if self._store.put_if_absent(_document(fresh)):
            claim = fresh.claim(acquired=True)
        else:
            claim = self._take_over(tenant_id, intent_id, draft_digest, submitted_by, now)
        if claim.acquired:
            # The previous holder may have freed the build before it gave this claim back.
            try:
                self._hold_build(tenant_id, build_key, intent_id, path)
            except SubmissionConflict:
                self.release(
                    tenant_id=tenant_id, intent_id=intent_id, claim_epoch=claim.claim_epoch, build_key=build_key
                )
                raise
        return claim

    def release(self, *, tenant_id: str, intent_id: str, claim_epoch: int, build_key: str) -> None:
        document, row = self._existing(tenant_id, intent_id)
        if row.job is not None or row.released or row.claim_epoch != claim_epoch:
            return
        # Renewed first: nobody takes the claim over while the build is being freed.
        renewed = row.model_copy(update={"claim_expires_at": self._row_time(self._now() + self._claim_lifetime)})
        if not self._store.replace_if_match(expected=document, replacement=_document(renewed)):
            return
        if not row.send_possible:
            self._free_build(tenant_id, build_key, intent_id)
        document, row = self._existing(tenant_id, intent_id)
        if row.job is None and row.claim_epoch == claim_epoch:
            given_back = row.model_copy(update={"released": True, "claim_expires_at": self._row_time(self._now())})
            self._store.replace_if_match(expected=document, replacement=_document(given_back))

    def _take_over(
        self, tenant_id: str, intent_id: str, draft_digest: str, submitted_by: str, now: datetime
    ) -> SubmissionClaim:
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
                    "released": False,
                    "send_possible": row.send_possible or not row.released,
                }
            )
            if self._store.replace_if_match(expected=document, replacement=_document(claimed)):
                return claimed.claim(acquired=True)
            _, row = self._existing(tenant_id, intent_id)
        return row.claim(acquired=False)

    def _hold_build(self, tenant_id: str, build_key: str, intent_id: str, path: SubmissionPath) -> None:
        for _ in range(_WRITE_ATTEMPTS):
            found = self._read_build(tenant_id, build_key)
            if found is None:
                first = _Build(schema_version="sfx.engineering_build.v1", path=path, intents=(intent_id,))
                if self._store.put_if_absent(_build_document(tenant_id, build_key, first)):
                    return
                continue
            document, build = found
            if build.path != path and build.intents:
                raise SubmissionConflict("this blueprint already has a submission on the other submit path")
            if build.path == path and intent_id in build.intents:
                return
            held = build.intents if build.path == path else ()
            updated = build.model_copy(update={"path": path, "intents": (*held, intent_id)})
            if self._store.replace_if_match(
                expected=document, replacement=_build_document(tenant_id, build_key, updated)
            ):
                return
        raise SubmissionConflict("the build could not be reserved")

    def _free_build(self, tenant_id: str, build_key: str, intent_id: str) -> None:
        for _ in range(_WRITE_ATTEMPTS):
            found = self._read_build(tenant_id, build_key)
            if found is None or intent_id not in found[1].intents:
                return
            document, build = found
            remaining = tuple(item for item in build.intents if item != intent_id)
            updated = build.model_copy(update={"intents": remaining})
            if self._store.replace_if_match(
                expected=document, replacement=_build_document(tenant_id, build_key, updated)
            ):
                return

    def _read_build(self, tenant_id: str, build_key: str) -> tuple[DocumentRecord, _Build] | None:
        document = self._store.get(_BUILD_PREFIX + tenant_id, build_key)
        if document is None:
            return None
        try:
            return document, _Build.model_validate(document.data)
        except ValidationError as exc:
            raise LedgerRefused("the build reservation is not a valid ledger entry") from exc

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


def _build_document(tenant_id: str, build_key: str, build: _Build) -> DocumentRecord:
    return DocumentRecord(
        partition_key=_BUILD_PREFIX + tenant_id,
        row_key=build_key,
        data=build.model_dump(mode="json"),
    )


def _document(row: _Row) -> DocumentRecord:
    return DocumentRecord(
        partition_key=_PARTITION_PREFIX + row.tenant_id,
        row_key=row.intent_id,
        data=row.model_dump(mode="json"),
    )
