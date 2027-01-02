# © Artur Czarnecki. All rights reserved.

"""What of a history was visible at one moment.

At moment ``T`` a ``record_id`` shows its latest version known at ``T``, and only if that version
had happened by ``T``; a superseded version never comes back. Records without a usable time are
never shown and are counted. The view handed to the scenario states nothing about what is withheld.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from ..canonical import CanonicalizationError, canonical_digest, canonical_json_bytes
from .contracts import MAX_RECORDS, HistoryDataset, HistoryRecord
from .errors import BackTestRefused


def instant(text: str | None) -> datetime | None:
    """A time with an offset in UTC; ``None`` when it is not usable."""
    if not text or len(text) > 64:
        return None
    try:
        parsed = datetime.fromisoformat(text)
        return None if parsed.tzinfo is None else parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


@dataclass(frozen=True, slots=True)
class _Version:
    record_id: str
    occurred_at: datetime
    known_at: datetime
    content: bytes
    record: HistoryRecord


@dataclass(frozen=True, slots=True)
class View:
    #: Canonical JSON of the moment and the visible records; this is all the scenario receives.
    message: str
    digest: str
    visible_count: int
    withheld_later_count: int
    excluded_untimed_count: int


@dataclass(frozen=True, slots=True)
class History:
    """A checked dataset."""

    data_digest: str
    versions: tuple[_Version, ...]
    untimed_count: int

    def at(self, moment: datetime) -> View:
        latest: dict[str, _Version] = {}
        for item in self.versions:
            if item.known_at <= moment and (
                item.record_id not in latest or latest[item.record_id].known_at < item.known_at
            ):
                latest[item.record_id] = item
        shown = [latest[key] for key in sorted(latest) if latest[key].occurred_at <= moment]
        withheld = sum(1 for item in self.versions if item.known_at > moment or item.occurred_at > moment)
        body = canonical_json_bytes(
            {
                "moment": moment.isoformat(),
                "records": [
                    {
                        "record_id": item.record_id,
                        "occurred_at": item.occurred_at.isoformat(),
                        "known_at": item.known_at.isoformat(),
                        "content": item.record.content,
                    }
                    for item in shown
                ],
            }
        ).decode("utf-8")
        return View(body, canonical_digest(body), len(shown), withheld, self.untimed_count)


def read_history(dataset: HistoryDataset) -> History:
    """Refuse data no run path exists for, ambiguous versions and values without a canonical form."""
    if dataset.data_origin != "SYNTHETIC":
        raise BackTestRefused(
            "sfx.backtest.customer_data",
            f"dataset {dataset.dataset_id} is customer data and no run path for it exists; use synthetic data",
        )
    if len(dataset.records) > MAX_RECORDS:
        raise BackTestRefused("sfx.backtest.too_large", f"more than {MAX_RECORDS} records; split the dataset")
    rows: list[bytes] = []
    timed: dict[tuple[str, datetime], _Version] = {}
    untimed = 0
    for record in dataset.records:
        try:
            rows.append(canonical_json_bytes(record))
            content = canonical_json_bytes(record.content)
        except CanonicalizationError as exc:
            raise BackTestRefused(
                "sfx.backtest.content", f"record {record.record_id} holds a value without a canonical form: {exc}"
            ) from exc
        occurred, known = instant(record.occurred_at), instant(record.known_at)
        if occurred is None or known is None:
            untimed += 1
            continue
        version = _Version(record.record_id, occurred, known, content, record)
        same = timed.setdefault((record.record_id, known), version)
        if (same.occurred_at, same.content) != (occurred, content):
            raise BackTestRefused(
                "sfx.backtest.ambiguous_version",
                f"record {record.record_id} has two different versions known at {known.isoformat()}; keep one",
            )
    digest = canonical_digest([row.decode("utf-8") for row in sorted(rows)])
    return History(digest, tuple(timed[key] for key in sorted(timed)), untimed)
