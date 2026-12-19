# © Artur Czarnecki. All rights reserved.

"""T-IGX-051-B Part E: audit-trail tamper evidence (NT-RW-SUP-07), listing and redaction (NT-RW-SUP-17).

Both trails are exercised: the in-memory trail and the evidence-plane trail over a temporary SQLite
runtime event store (in-process fixture, no live backend). Secret-shaped values are generated at
run time and never printed.
"""

from __future__ import annotations

import dataclasses
import json
import secrets
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from intergrax.contracts.execution_event_position import ExecutionEventPosition
from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.positioned_runtime_event import PositionedRuntimeEvent
from intergrax.runtime.events.store import resolve_runtime_event_persistence
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.security import security_audit_trail as trail_module
from intergrax.runtime.security.security_audit_trail import (
    AuditTrailPaginationError,
    EvidencePlaneSecurityAuditTrail,
    SecurityAuditTrail,
)
from intergrax.utils.attribute_access import optional as optional_attr

pytestmark = [pytest.mark.unit]

_TENANT = "tenant-a"


def _evidence_trail(db_path: Path) -> EvidencePlaneSecurityAuditTrail:
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    return EvidencePlaneSecurityAuditTrail(port)


def _append_three(trail: SecurityAuditTrail | EvidencePlaneSecurityAuditTrail) -> None:
    for index in range(3):
        trail.append(
            tenant_id=_TENANT,
            action=f"action-{index}",
            actor_id="operator-1",
            resource=f"resource-{index}",
            metadata={"index": index},
        )


def _report(trail: SecurityAuditTrail | EvidencePlaneSecurityAuditTrail) -> object:
    verify = optional_attr(trail, "verify_chain", None)
    assert callable(verify), "the trail exposes no chain verification (EX-D6-01)"
    return verify(_TENANT)


def _stored_rows(db_path: Path) -> list[tuple[int, str]]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT id, event_json FROM runtime_events ORDER BY id").fetchall()
    conn.close()
    return [(int(row_id), str(text)) for row_id, text in rows]


def _credential_shaped_value() -> str:
    return "".join(("s", "k", "-")) + secrets.token_hex(16)


# --------------------------------------------------------------------- NT-RW-SUP-07 (EX-D6-01, F-D6-02)


def test_sup_07a_modified_entry_detected(tmp_path: Path) -> None:
    memory = SecurityAuditTrail()
    _append_three(memory)
    entries = memory._entries
    entries[1] = dataclasses.replace(entries[1], metadata={"index": 99})
    report = _report(memory)
    assert optional_attr(report, "intact") is False
    assert optional_attr(report, "first_broken_index") == 1

    db_path = tmp_path / "evidence.db"
    durable = _evidence_trail(db_path)
    _append_three(durable)
    row_id, text = _stored_rows(db_path)[1]
    data = json.loads(text)
    data["payload"]["data"]["action"] = "action-forged"
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE runtime_events SET event_json = ? WHERE id = ?", (json.dumps(data), row_id))
    conn.close()
    report = _report(_evidence_trail(db_path))
    assert optional_attr(report, "intact") is False
    assert optional_attr(report, "first_broken_index") == 1
    assert optional_attr(report, "reason") == "entry_digest_mismatch"


def test_sup_07b_removed_interior_entry_detected(tmp_path: Path) -> None:
    memory = SecurityAuditTrail()
    _append_three(memory)
    del memory._entries[1]
    report = _report(memory)
    assert optional_attr(report, "intact") is False
    assert optional_attr(report, "first_broken_index") == 1

    db_path = tmp_path / "evidence.db"
    durable = _evidence_trail(db_path)
    _append_three(durable)
    row_id, _text = _stored_rows(db_path)[1]
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM runtime_events WHERE id = ?", (row_id,))
    conn.close()
    report = _report(_evidence_trail(db_path))
    assert optional_attr(report, "intact") is False
    assert optional_attr(report, "reason") == "prev_digest_mismatch"


def test_sup_07c_clean_chain_verifies(tmp_path: Path) -> None:
    memory = SecurityAuditTrail()
    _append_three(memory)
    report = _report(memory)
    assert optional_attr(report, "intact") is True
    assert optional_attr(report, "verified_count") == 3

    db_path = tmp_path / "evidence.db"
    durable = _evidence_trail(db_path)
    _append_three(durable)
    first = _report(durable)
    restarted = _evidence_trail(db_path)
    second = _report(restarted)
    assert optional_attr(first, "intact") is True and optional_attr(second, "intact") is True
    assert optional_attr(first, "verified_count") == 3
    assert optional_attr(first, "head_digest") == optional_attr(second, "head_digest") == restarted.head_digest(_TENANT)
    entries = restarted.list_entries(tenant_id=_TENANT)
    assert entries[0].prev_digest == trail_module.SECURITY_AUDIT_CHAIN_GENESIS
    assert [e.prev_digest for e in entries[1:]] == [e.entry_digest for e in entries[:-1]]
    # A restarted trail continues the stored chain.
    restarted.append(tenant_id=_TENANT, action="action-3", actor_id="operator-1", resource="resource-3")
    assert optional_attr(_report(_evidence_trail(db_path)), "verified_count") == 4


# --------------------------------------------------------------------- NT-RW-SUP-17 (F-D6-03)


def test_sup_17a_listing_reports_possible_truncation() -> None:
    store = InMemoryRuntimeEventStore()
    port = resolve_runtime_event_persistence(implementation=store)
    assert port is not None
    trail = EvidencePlaneSecurityAuditTrail(port)
    for index in range(999):
        trail.append(tenant_id=_TENANT, action="a", actor_id="u", resource=f"r-{index}")
    assert len(trail.list_entries(tenant_id=_TENANT)) == 999
    trail.append(tenant_id=_TENANT, action="a", actor_id="u", resource="r-999")
    truncated = optional_attr(trail_module, "AuditTrailListingTruncated", None)
    assert truncated is not None, "a listing at the port limit must not silently return the oldest entries"
    with pytest.raises(truncated):
        trail.list_entries(tenant_id=_TENANT)


def test_sup_17b_in_memory_value_redacted() -> None:
    value = _credential_shaped_value()
    trail = SecurityAuditTrail()
    entry = trail.append(tenant_id=_TENANT, action="a", actor_id="u", resource="r", metadata={"note": value})
    stored = trail.list_entries(tenant_id=_TENANT)[0]
    leaked = value in json.dumps(stored.metadata) or value in json.dumps(entry.metadata)
    assert not leaked, "secret-shaped value stored unredacted (value not shown)"
    redacted = stored.metadata["note"] == "[REDACTED:secret-shaped]"
    assert redacted, "secret-shaped value not replaced by the marker (value not shown)"


def test_sup_17c_evidence_plane_value_redacted(tmp_path: Path) -> None:
    value = _credential_shaped_value()
    db_path = tmp_path / "evidence.db"
    trail = _evidence_trail(db_path)
    trail.append(tenant_id=_TENANT, action="a", actor_id="u", resource="r", metadata={"note": value, "count": 2})
    stored = _evidence_trail(db_path).list_entries(tenant_id=_TENANT)[0]
    redacted = stored.metadata["note"] == "[REDACTED:secret-shaped]"
    assert redacted, "secret-shaped value not replaced by the marker (value not shown)"
    assert stored.metadata["count"] == 2
    leaked = any(value in text for _row_id, text in _stored_rows(db_path))
    assert not leaked, "secret-shaped value stored unredacted (value not shown)"


def test_sup_07e_stripped_digests_are_not_fully_chained() -> None:
    """Review L-4: blanking every digest is reported as not fully chained (no false tamper evidence)."""
    memory = SecurityAuditTrail()
    _append_three(memory)
    entries = memory._entries
    for index, entry in enumerate(entries):
        entries[index] = dataclasses.replace(entry, prev_digest="", entry_digest="")
    report = _report(memory)
    assert optional_attr(report, "verified_count") == 0
    assert optional_attr(report, "unchained_count") == 3
    assert optional_attr(report, "fully_chained", True) is False
    assert optional_attr(_report(_clean_trail()), "fully_chained", False) is True


def _clean_trail() -> SecurityAuditTrail:
    trail = SecurityAuditTrail()
    _append_three(trail)
    return trail


# --------------------------------------------------------------------- audit stream pagination (EX-D6-01, F-D6-02)


class _HeadReadListForTaskGuardPort:
    """Fails ``list_for_task`` while head reads or append are in progress."""

    def __init__(self, inner: EvidencePersistencePort) -> None:
        self._inner = inner
        self._forbid_list_for_task = False
        self.list_for_task_calls_while_forbidden = 0

    def list_for_task(self, *args: object, **kwargs: object) -> object:
        if self._forbid_list_for_task:
            self.list_for_task_calls_while_forbidden += 1
            raise RuntimeError("list_for_task must not be used for audit chain head reads")
        return self._inner.list_for_task(*args, **kwargs)  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> object:
        return optional_attr(self._inner, name)


class _PaginatingEvidencePort:
    """Delegate evidence port with a replaceable ``list_positioned_for_run`` (bounded faulty backend)."""

    def __init__(
        self,
        inner: EvidencePersistencePort,
        handler: Callable[..., list[PositionedRuntimeEvent]],
        *,
        max_calls: int = 12,
    ) -> None:
        self._inner = inner
        self._handler = handler
        self._max_calls = max_calls
        self.list_positioned_for_run_calls = 0

    def list_positioned_for_run(
        self,
        run_id: str,
        *,
        tenant_id: str,
        limit: int = 1000,
        through: object = None,
        after: object = None,
    ) -> list[PositionedRuntimeEvent]:
        self.list_positioned_for_run_calls += 1
        if self.list_positioned_for_run_calls > self._max_calls:
            raise RuntimeError("faulty pagination test guard: list_positioned_for_run call budget exceeded")
        return self._handler(
            self._inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=self.list_positioned_for_run_calls,
        )

    def __getattr__(self, name: str) -> object:
        return optional_attr(self._inner, name)


def _small_page_trail(db_path: Path, *, page_limit: int = 2) -> EvidencePlaneSecurityAuditTrail:
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(trail_module, "_PAGE_LIMIT", page_limit)
    trail = EvidencePlaneSecurityAuditTrail(port)
    trail._pagination_monkeypatch = monkeypatch  # type: ignore[attr-defined]
    return trail


def _append_n(trail: EvidencePlaneSecurityAuditTrail, count: int) -> None:
    for index in range(count):
        trail.append(
            tenant_id=_TENANT,
            action=f"action-{index}",
            actor_id="operator-1",
            resource=f"resource-{index}",
            metadata={"index": index},
        )


def _pass_through_list(
    inner: object,
    run_id: str,
    *,
    tenant_id: str,
    limit: int,
    through: object,
    after: object,
    call_number: int,
) -> list[PositionedRuntimeEvent]:
    return inner.list_positioned_for_run(  # type: ignore[union-attr]
        run_id,
        tenant_id=tenant_id,
        limit=limit,
        through=through,
        after=after,
    )


def test_sup_07f_multipage_chain_verifies(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    trail = _small_page_trail(db_path, page_limit=2)
    try:
        _append_n(trail, 5)
        report = trail.verify_chain(_TENANT)
        assert report.intact is True
        assert report.verified_count == 5
        assert report.head_digest == trail.head_digest(_TENANT)
    finally:
        trail._pagination_monkeypatch.undo()  # type: ignore[attr-defined]


def test_sup_07g_append_continues_across_stream_pages(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    trail = _small_page_trail(db_path, page_limit=2)
    try:
        _append_n(trail, 4)
        head_before = trail.head_digest(_TENANT)
        trail.append(tenant_id=_TENANT, action="action-4", actor_id="operator-1", resource="resource-4")
        report = trail.verify_chain(_TENANT)
        assert report.intact is True
        assert report.verified_count == 5
        assert report.head_digest != head_before
    finally:
        trail._pagination_monkeypatch.undo()  # type: ignore[attr-defined]


def test_sup_07h_repeated_page_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    first_page: list[PositionedRuntimeEvent] = []

    def repeating_list(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        nonlocal first_page
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if after is None:
            first_page = list(page)
            return page
        return first_page

    wrapper = _PaginatingEvidencePort(port, repeating_list, max_calls=6)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trail_module, "_PAGE_LIMIT", 2)
        trail = EvidencePlaneSecurityAuditTrail(port)
        _append_n(trail, 4)
        trail._evidence = cast(EvidencePersistencePort, wrapper)
        with pytest.raises(AuditTrailPaginationError):
            trail.verify_chain(_TENANT)
        assert wrapper.list_positioned_for_run_calls <= 6


def test_sup_07i_unordered_page_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None

    def shuffled_page(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if len(page) >= 2 and after is not None:
            return [page[1], page[0], *page[2:]]
        return page

    wrapper = _PaginatingEvidencePort(port, shuffled_page, max_calls=8)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trail_module, "_PAGE_LIMIT", 2)
        trail = EvidencePlaneSecurityAuditTrail(cast(EvidencePersistencePort, wrapper))
        _append_n(trail, 4)
        with pytest.raises(AuditTrailPaginationError):
            trail.verify_chain(_TENANT)


def test_sup_07j_foreign_tenant_on_page_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None

    def foreign_tenant(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if page and call_number > 1:
            foreign_event = page[0].event.model_copy(update={"tenant_id": "tenant-b"})
            return [PositionedRuntimeEvent(event=foreign_event, position=page[0].position), *page[1:]]
        return page

    wrapper = _PaginatingEvidencePort(port, foreign_tenant, max_calls=8)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trail_module, "_PAGE_LIMIT", 2)
        trail = EvidencePlaneSecurityAuditTrail(port)
        _append_n(trail, 3)
        trail._evidence = cast(EvidencePersistencePort, wrapper)
        with pytest.raises(AuditTrailPaginationError):
            trail.verify_chain(_TENANT)


def test_sup_07k_bad_terminal_page_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None

    def corrupt_tail(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if page and len(page) < limit and after is not None:
            regressed = ExecutionEventPosition(page[-1].position.value - 1)
            return [*page[:-1], PositionedRuntimeEvent(event=page[-1].event, position=regressed)]
        return page

    wrapper = _PaginatingEvidencePort(port, corrupt_tail, max_calls=8)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trail_module, "_PAGE_LIMIT", 2)
        trail = EvidencePlaneSecurityAuditTrail(cast(EvidencePersistencePort, wrapper))
        _append_n(trail, 3)
        with pytest.raises(AuditTrailPaginationError):
            trail.verify_chain(_TENANT)


def test_sup_07m_foreign_run_on_page_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None

    def foreign_run(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if page and call_number > 1:
            foreign_event = page[0].event.model_copy(update={"run_id": "run_foreign"})
            return [PositionedRuntimeEvent(event=foreign_event, position=page[0].position), *page[1:]]
        return page

    wrapper = _PaginatingEvidencePort(port, foreign_run, max_calls=8)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trail_module, "_PAGE_LIMIT", 2)
        trail = EvidencePlaneSecurityAuditTrail(port)
        _append_n(trail, 3)
        trail._evidence = cast(EvidencePersistencePort, wrapper)
        with pytest.raises(AuditTrailPaginationError):
            trail.verify_chain(_TENANT)


def test_sup_07n_empty_stream_genesis_head(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    trail = _evidence_trail(db_path)
    assert trail.head_digest(_TENANT) == trail_module.SECURITY_AUDIT_CHAIN_GENESIS


def test_sup_07o_short_stream_head_continues_chain(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    trail = _evidence_trail(db_path)
    _append_n(trail, 3)
    report = trail.verify_chain(_TENANT)
    assert report.intact is True
    assert report.head_digest == trail.head_digest(_TENANT)
    prior_head = trail.head_digest(_TENANT)
    trail.append(tenant_id=_TENANT, action="action-3", actor_id="operator-1", resource="resource-3")
    report_after = trail.verify_chain(_TENANT)
    assert report_after.intact is True
    assert report_after.verified_count == 4
    assert report_after.head_digest != prior_head


def test_sup_07p_short_stream_foreign_tenant_head_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    fault_active = {"enabled": False}

    def foreign_tenant_single_page(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if fault_active["enabled"] and page:
            foreign_event = page[0].event.model_copy(update={"tenant_id": "tenant-b"})
            return [PositionedRuntimeEvent(event=foreign_event, position=page[0].position), *page[1:]]
        return page

    wrapper = _PaginatingEvidencePort(port, foreign_tenant_single_page, max_calls=4)
    trail = EvidencePlaneSecurityAuditTrail(port)
    _append_n(trail, 3)
    trail._evidence = cast(EvidencePersistencePort, wrapper)
    fault_active["enabled"] = True
    with pytest.raises(AuditTrailPaginationError):
        trail.head_digest(_TENANT)
    assert wrapper.list_positioned_for_run_calls <= 4


def test_sup_07q_short_stream_foreign_run_head_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    fault_active = {"enabled": False}

    def foreign_run_single_page(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if fault_active["enabled"] and page:
            foreign_event = page[-1].event.model_copy(update={"run_id": "run_foreign"})
            return [*page[:-1], PositionedRuntimeEvent(event=foreign_event, position=page[-1].position)]
        return page

    wrapper = _PaginatingEvidencePort(port, foreign_run_single_page, max_calls=4)
    trail = EvidencePlaneSecurityAuditTrail(port)
    _append_n(trail, 3)
    trail._evidence = cast(EvidencePersistencePort, wrapper)
    fault_active["enabled"] = True
    with pytest.raises(AuditTrailPaginationError):
        trail.head_digest(_TENANT)
    assert wrapper.list_positioned_for_run_calls <= 4


def test_sup_07r_short_stream_unordered_positions_head_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    fault_active = {"enabled": False}

    def shuffled_single_page(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if fault_active["enabled"] and len(page) >= 2:
            return [page[1], page[0], *page[2:]]
        return page

    wrapper = _PaginatingEvidencePort(port, shuffled_single_page, max_calls=4)
    trail = EvidencePlaneSecurityAuditTrail(port)
    _append_n(trail, 3)
    trail._evidence = cast(EvidencePersistencePort, wrapper)
    fault_active["enabled"] = True
    with pytest.raises(AuditTrailPaginationError):
        trail.head_digest(_TENANT)
    assert wrapper.list_positioned_for_run_calls <= 4


class _EvidencePortWithoutPositionedReads:
    """Delegates writes but omits ``list_positioned_for_run`` (hostile persistence)."""

    def __init__(self, store: EvidencePersistencePort, *, decoy_events: list[Any]) -> None:
        self._store = store
        self._decoy_events = decoy_events
        self.list_for_task_calls = 0
        self.append_calls = 0

    def append(self, event: object, *, tenant_id: str) -> object:
        self.append_calls += 1
        return self._store.append(event, tenant_id=tenant_id)  # type: ignore[arg-type]

    def list_for_task(self, task_id: str, *, tenant_id: str, limit: int = 1000) -> list[object]:
        self.list_for_task_calls += 1
        return [event for event in self._decoy_events if optional_attr(event, "task_id", None) == task_id][:limit]


def test_sup_07u_port_without_positioned_reads_fails_closed_with_decoy_task_data(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    trail = EvidencePlaneSecurityAuditTrail(port)
    _append_n(trail, 2)
    stream = trail_module._tenant_stream(_TENANT)
    decoys = port.list_for_task(stream.task_id, tenant_id=_TENANT, limit=1000)
    assert len(decoys) >= 2

    defective = _EvidencePortWithoutPositionedReads(port, decoy_events=decoys)
    rows_before = len(_stored_rows(db_path))
    trail._evidence = cast(EvidencePersistencePort, defective)

    with pytest.raises(AuditTrailPaginationError):
        trail.head_digest(_TENANT)
    assert defective.list_for_task_calls == 0

    with pytest.raises(AuditTrailPaginationError):
        trail.verify_chain(_TENANT)
    assert defective.list_for_task_calls == 0

    with pytest.raises(AuditTrailPaginationError):
        trail.append(tenant_id=_TENANT, action="blocked", actor_id="operator-1", resource="x")
    assert defective.append_calls == 0
    assert defective.list_for_task_calls == 0
    assert len(_stored_rows(db_path)) == rows_before


def test_sup_07s_head_and_append_never_use_list_for_task(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    guard = _HeadReadListForTaskGuardPort(port)
    trail = EvidencePlaneSecurityAuditTrail(cast(EvidencePersistencePort, guard))
    guard._forbid_list_for_task = True
    assert trail.head_digest(_TENANT) == trail_module.SECURITY_AUDIT_CHAIN_GENESIS
    guard._forbid_list_for_task = False
    _append_n(trail, 2)
    guard._forbid_list_for_task = True
    trail.head_digest(_TENANT)
    trail.append(tenant_id=_TENANT, action="action-2", actor_id="operator-1", resource="resource-2")
    guard._forbid_list_for_task = False
    assert guard.list_for_task_calls_while_forbidden == 0
    assert len(trail.list_entries(tenant_id=_TENANT)) == 3


def test_sup_07t_short_no_append_after_failed_head_read(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    fault_active = {"enabled": False}

    def shuffled_single_page(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if fault_active["enabled"] and len(page) >= 2:
            return [page[1], page[0], *page[2:]]
        return page

    wrapper = _PaginatingEvidencePort(port, shuffled_single_page, max_calls=4)
    trail = EvidencePlaneSecurityAuditTrail(port)
    _append_n(trail, 3)
    trail._evidence = cast(EvidencePersistencePort, wrapper)
    fault_active["enabled"] = True
    rows_before = len(_stored_rows(db_path))
    with pytest.raises(AuditTrailPaginationError):
        trail.append(tenant_id=_TENANT, action="blocked", actor_id="operator-1", resource="x")
    assert len(_stored_rows(db_path)) == rows_before
    assert wrapper.list_positioned_for_run_calls <= 4


def test_sup_07l_no_append_after_failed_head_read(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    fault_active = {"enabled": False}

    def repeating_list(
        inner: object,
        run_id: str,
        *,
        tenant_id: str,
        limit: int,
        through: object,
        after: object,
        call_number: int,
    ) -> list[PositionedRuntimeEvent]:
        page = _pass_through_list(
            inner,
            run_id,
            tenant_id=tenant_id,
            limit=limit,
            through=through,
            after=after,
            call_number=call_number,
        )
        if fault_active["enabled"] and after is not None:
            return inner.list_positioned_for_run(  # type: ignore[union-attr]
                run_id,
                tenant_id=tenant_id,
                limit=limit,
                through=through,
                after=None,
            )
        return page

    wrapper = _PaginatingEvidencePort(port, repeating_list, max_calls=6)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trail_module, "_PAGE_LIMIT", 2)
        trail = EvidencePlaneSecurityAuditTrail(port)
        _append_n(trail, 4)
        trail._evidence = cast(EvidencePersistencePort, wrapper)
        fault_active["enabled"] = True
        rows_before = len(_stored_rows(db_path))
        with pytest.raises(AuditTrailPaginationError):
            trail.append(tenant_id=_TENANT, action="blocked", actor_id="operator-1", resource="x")
        assert len(_stored_rows(db_path)) == rows_before
