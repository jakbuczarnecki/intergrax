# © Artur Czarnecki. All rights reserved.

"""Which billed hours cover which time entry, and whether a missing value could change that.

Billed hours cover entries in date order. An incomplete entry may have taken hours (and room under the
cap) before a later one; an incomplete billed line may cover an entry. An entry is decided when its
uncovered hours are the same for every value the missing ones can take, and undecided otherwise.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from .case import Row
from .netting import NetLine
from .outcome import EXACT

#: One time entry is one person on one day, so a missing number of hours is at most this.
_DAY_HOURS = Decimal(24)
#: Hours that a missing value leaves open; ``None`` is any number of them.
Hours = Decimal | None


def _matches(stated: str, other: str) -> bool:
    return not stated or not other or stated == other


def _add(total: Hours, more: Hours) -> Hours:
    return None if total is None or more is None else EXACT.add(total, more)


@dataclass(slots=True)
class Billed:
    """One invoice line and the hours of it that no time entry has used yet."""

    line: NetLine
    left: Decimal

    def covers(self, project: str, role: str, day: date | None) -> bool:
        """Whether the line may cover such work; a value that is not stated rules nothing out."""
        row = self.line.row
        start, end = row.dates["period_from"], row.dates["period_to"]
        return (
            _matches(row.texts["project_id"], project)
            and _matches(row.texts["role"], role)
            and (day is None or ((start is None or start <= day) and (end is None or end >= day)))
        )

    @property
    def known(self) -> bool:
        row = self.line.row
        stated = all((row.texts["project_id"], row.texts["role"], row.dates["period_from"], row.dates["period_to"]))
        return stated and self.line.blocked is None and self.line.quantity is not None


@dataclass(slots=True)
class Allowed:
    """One billable entry within its contract and cap."""

    row: Row
    uncovered: Decimal
    #: No incomplete entry before it can change its uncovered hours.
    settled: bool
    #: An incomplete billed line may cover some of its uncovered hours.
    reachable: bool = False
    sources: list[Billed] = field(default_factory=list)


def _fixed(
    hours: Decimal, room: Hours, billed: Decimal, shared: Decimal, both: Hours, cover_only: Hours, cap_only: Hours
) -> bool:
    """Whether the uncovered hours of an entry are the same whatever incomplete entries before it took.

    ``room`` is the room left under the cap, ``billed`` the billed hours left for the entry, of which the
    incomplete entries can reach ``shared``. They take ``both`` billed hours and room, ``cover_only``
    billed hours, or ``cap_only`` room. The result is piecewise linear, so its bends are enough.
    """
    beyond = billed + hours + abs(room or Decimal(0)) + 1
    both_most, cover_most, cap_most = (beyond if x is None else x for x in (both, cover_only, cap_only))
    found: set[Decimal] = set()
    for more_cover in (Decimal(0), cover_most):
        for more_cap in (Decimal(0), cap_most):
            bends = [Decimal(0), both_most, shared - more_cover, billed - hours - more_cover]
            if room is not None:
                rest = room - more_cap
                bends += [rest, rest - hours, rest - (billed - shared)]
            for taken in bends:
                if not 0 <= taken <= both_most:
                    continue
                allowed = hours if room is None else max(min(hours, room - taken - more_cap), Decimal(0))
                left = billed - min(taken + more_cover, shared)
                found.add(max(allowed - left, Decimal(0)))
    return len(found) == 1


class Cover:
    """The allocation of billed hours to entries; ``take`` is called in date order."""

    def __init__(self, billed: Sequence[Billed], doubtful: Sequence[Row]) -> None:
        self._known = [line for line in billed if line.known]
        self._unclear = [line for line in billed if not line.known]
        self._doubtful = doubtful
        self._items: list[Allowed] = []

    def take(self, row: Row, contract: Row, hours: Decimal, room: Hours) -> Allowed:
        day = row.dates["worked_on"]
        project, role = row.texts["project_id"], row.texts["role"]
        covering = [line for line in self._known if line.left > 0 and line.covers(project, role, day)]
        settled = self._settled(row, contract, hours, room, covering)
        allowed = hours if room is None else max(min(hours, room), Decimal(0))
        item = Allowed(row, allowed, settled)
        for source in covering:
            if item.uncovered:
                taken = min(source.left, item.uncovered)
                source.left = EXACT.subtract(source.left, taken)
                item.uncovered = EXACT.subtract(item.uncovered, taken)
                item.sources.append(source)
        self._items.append(item)
        return item

    def _settled(self, row: Row, contract: Row, hours: Decimal, room: Hours, covering: Sequence[Billed]) -> bool:
        day = row.dates["worked_on"]
        assert day is not None  # only complete entries are taken
        billed = sum((line.left for line in covering), Decimal(0))
        start, end = contract.dates["valid_from"], contract.dates["valid_to"]
        both: Hours = Decimal(0)
        cover_only: Hours = Decimal(0)
        cap_only: Hours = Decimal(0)
        reached: set[str] = set()
        before = False
        for doubt in self._doubtful:
            other = doubt.dates["worked_on"]
            if other is not None and (other, doubt.ref.key) >= (day, row.ref.key):
                continue
            project, role = doubt.texts["project_id"], doubt.texts["role"]
            in_cap = (
                _matches(contract.texts["project_id"], project)
                and _matches(contract.texts["role"], role)
                and (other is None or (other.year, other.month) == (day.year, day.month))
                and (other is None or ((start is None or start <= other) and (end is None or end >= other)))
            )
            lines = self._within_reach(doubt)
            takes = any(line.line.row.ref.key in lines for line in covering)
            stated = doubt.numbers["hours"]
            worked = _DAY_HOURS if stated is None else stated
            if in_cap and takes:
                both = _add(both, worked)
            elif takes:
                cover_only = _add(cover_only, worked)
            elif in_cap:
                cap_only = _add(cap_only, worked)
            reached |= lines
            before = before or takes or in_cap
        if not before:
            return True
        shared = sum((line.left for line in covering if line.line.row.ref.key in reached), Decimal(0))
        return _fixed(hours, room, billed, shared, both, cover_only, cap_only)

    def _within_reach(self, doubt: Row) -> set[str]:
        """The lines an incomplete entry can take hours from, directly or by moving later entries on."""
        project, role, day = doubt.texts["project_id"], doubt.texts["role"], doubt.dates["worked_on"]
        found = {line.line.row.ref.key for line in self._known if line.covers(project, role, day)}
        for item in self._items:
            worked = item.row.dates["worked_on"]
            if day is not None and worked is not None and (worked, item.row.ref.key) < (day, doubt.ref.key):
                continue
            if any(source.line.row.ref.key in found for source in item.sources):
                texts = item.row.texts
                found |= {
                    line.line.row.ref.key
                    for line in self._known
                    if line.covers(texts["project_id"], texts["role"], worked)
                }
        return found

    def mark_open(self) -> None:
        """Say which uncovered entries an incomplete billed line may cover, earliest entries first."""
        #: A line that states its hours can cover no more than them; without them it can cover any number.
        left: list[Hours] = [line.line.row.numbers["hours"] for line in self._unclear]
        for item in self._items:
            need = item.uncovered
            for index, line in enumerate(self._unclear):
                hours = left[index]
                texts = item.row.texts
                if need <= 0 or hours == 0:
                    continue
                if not line.covers(texts["project_id"], texts["role"], item.row.dates["worked_on"]):
                    continue
                item.reachable = True
                taken = need if hours is None else min(need, hours)
                need = EXACT.subtract(need, taken)
                left[index] = None if hours is None else EXACT.subtract(hours, taken)
