# © Artur Czarnecki. All rights reserved.

"""Deterministic fault plan of the REF-2 stub systems."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class FaultKind(StrEnum):
    TIMEOUT = "timeout"
    SERVER_ERROR_STORM = "server_error_storm"
    UNKNOWN_OUTCOME = "unknown_outcome"
    DUPLICATE_DELIVERY = "duplicate_delivery"
    TENANT_CROSSOVER = "tenant_crossover"


# Faults of system A change the event stream; the others hit writes to system B.
SOURCE_FAULTS = frozenset({FaultKind.DUPLICATE_DELIVERY, FaultKind.TENANT_CROSSOVER})


@dataclass(frozen=True)
class Fault:
    """One planned fault of one event; ``failures`` is how many first write attempts fail."""

    tenant_id: str
    event_id: str
    kind: FaultKind
    failures: int = 1

    def __post_init__(self) -> None:
        if self.failures < 1:
            raise ValueError("a planned fault fails at least once")


@dataclass(frozen=True)
class FaultPlan:
    faults: tuple[Fault, ...]

    def __post_init__(self) -> None:
        keys = [(f.tenant_id, f.event_id) for f in self.faults]
        if len(keys) != len(set(keys)):
            raise ValueError("at most one fault per event")

    def write_fault(self, tenant_id: str, event_id: str, attempt: int) -> Fault | None:
        """The fault of the ``attempt``-th (1-based) write of the event, if any."""
        for fault in self.faults:
            if (fault.tenant_id, fault.event_id) == (tenant_id, event_id):
                if fault.kind not in SOURCE_FAULTS and attempt <= fault.failures:
                    return fault
        return None

    def as_records(self) -> list[dict[str, Any]]:
        return [{**asdict(f), "kind": f.kind.value} for f in self.faults]

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]]) -> FaultPlan:
        return cls(tuple(Fault(**{**r, "kind": FaultKind(r["kind"])}) for r in records))
