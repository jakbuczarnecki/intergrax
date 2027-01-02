# © Artur Czarnecki. All rights reserved.

"""What one line of an answer says about an external system or an actor.

The line counts only when it uses the words the interview question asks with (read, write, system),
in English or Polish. Everything else is unresolved and gets the narrowest value: a system is only
read, an actor is a person. ``stated`` is ``False`` then, and also for words that can mean
something else, so a person sees it as an assumption to confirm or correct.
"""

from __future__ import annotations

import re
from typing import Final, Literal, NamedTuple

IntegrationDirection = Literal["INBOUND", "OUTBOUND", "BIDIRECTIONAL"]
ActorKind = Literal["HUMAN", "SYSTEM", "AGENT"]

DIRECTION_WORDS: Final[dict[IntegrationDirection, str]] = {
    "INBOUND": "only reads from it",
    "OUTBOUND": "only writes to it",
    "BIDIRECTIONAL": "reads from it and writes to it",
}
ACTOR_WORDS: Final[dict[ActorKind, str]] = {
    "HUMAN": "a person",
    "SYSTEM": "a system",
    "AGENT": "a software agent",
}

_READS: Final = re.compile(
    r"\b(?:read|reads|readonly|odczyt(?:u|em|ać|ywa\w*|uj\w*)?|czyta(?:ć|my|ją|ne|nie|nia)?)\b", re.IGNORECASE
)
#: Not the accounting terms ("write-off"), which name data and not an access.
_WRITES: Final = re.compile(
    r"\b(?:(?:write|writes|written)\b(?![\s-]*(?:off|down|up|back)\b)|zapis(?:u|em|ać|ywa\w*|uj\w*)?\b)", re.IGNORECASE
)
_READ_ONLY: Final = re.compile(
    r"\b(?:read[\s-]*only|only\s+reads?|(?:tylko|wyłącznie|jedynie)\s+(?:do\s+)?(?:odczyt|czyta)\w*"
    r"|(?:odczyt|czyta)\w*\s+(?:tylko|wyłącznie|jedynie))\b",
    re.IGNORECASE,
)
_NOT_READ_ONLY: Final = re.compile(
    r"(?:\b(?:not|nie)\b|n't|n’t)\s+(?:\w+\s+)?(?:read[\s-]*only|only|tylko|wyłącznie|jedynie)\b", re.IGNORECASE
)
_NEVER_WRITES: Final = re.compile(
    r"\b(?:no|not|never|without|cannot|nie|bez|nigdy)\s+(?:\w+\s+)?(?:writ|zapis)\w*", re.IGNORECASE
)
#: Words that turn a statement round or limit it; with them only "read only" is still clear.
_LIMITS: Final = re.compile(
    r"\b(?:no|not|never|without|cannot|only|nie|bez|brak|nigdy|tylko|wyłącznie|jedynie"
    r"|except|disabled|forbidden|oprócz|poza|zakaz\w*|zabronion\w*)\b|n't\b|n’t\b",
    re.IGNORECASE,
)
_PARTS: Final = re.compile(r"\s*(?:[,;:()]|\s[-–\u2014]\s)\s*")
#: The plain forms of a wider right, alone between commas or brackets; any other wording about
#: writing has to be confirmed.
_READS_AND_WRITES: Final = re.compile(
    r"^(?:do\s+)?(?:reads?|odczyt(?:u|uje)?)\s*(?:and|&|/|\+|i|oraz)\s*(?:do\s+)?(?:writes?|zapis(?:u|uje)?)$",
    re.IGNORECASE,
)
_WRITE_PART: Final = re.compile(r"^(?:do\s+)?(?:writes?|zapis(?:u|uje)?)$", re.IGNORECASE)
_WRITE_ONLY: Final = re.compile(
    r"\b(?:writes?[\s-]*only|only\s+writes?|(?:tylko|wyłącznie|jedynie)\s+(?:do\s+)?zapis\w*)\b", re.IGNORECASE
)
#: At most three words: "Purchasing system", but not "Users of the system".
_IS_SYSTEM: Final = re.compile(r"^(?:\S+\s+){0,2}(?:systems?|systemy)$", re.IGNORECASE)
_MAY_BE_SYSTEM: Final = re.compile(r"^(?:system|systemy|aplikacja)\s", re.IGNORECASE)


class DirectionReading(NamedTuple):
    direction: IntegrationDirection
    stated: bool


class ActorReading(NamedTuple):
    kind: ActorKind
    stated: bool


def _parts(line: str) -> list[str]:
    return [part for part in _PARTS.split(line.strip().rstrip(".")) if part]


def read_direction(line: str) -> DirectionReading:
    """The direction seen from the scenario: ``INBOUND`` reads from the system."""
    reads, writes = bool(_READS.search(line)), bool(_WRITES.search(line))
    if _LIMITS.search(line):
        if _WRITE_ONLY.search(line) and not reads:
            return DirectionReading("OUTBOUND", False)
        rest = _NEVER_WRITES.sub(" ", line)
        read_only = bool(_READ_ONLY.search(line)) or (reads and rest != line)
        clear = read_only and not _NOT_READ_ONLY.search(line) and not _WRITES.search(rest)
        return DirectionReading("INBOUND", clear)
    if writes:
        plain = _READS_AND_WRITES if reads else _WRITE_PART
        stated = any(plain.search(part) for part in _parts(line))
        return DirectionReading("BIDIRECTIONAL" if reads else "OUTBOUND", stated)
    return DirectionReading("INBOUND", reads)


def read_actor_kind(line: str) -> ActorReading:
    parts = _parts(line)
    if any(_IS_SYSTEM.search(part) for part in parts):
        return ActorReading("SYSTEM", True)
    # "System zakupowy" is a system, "System administrator" is a person: kept, and shown to be confirmed.
    if any(_MAY_BE_SYSTEM.search(part) for part in parts):
        return ActorReading("SYSTEM", False)
    return ActorReading("HUMAN", False)


def integration_statement(purpose: str, direction: IntegrationDirection) -> str:
    """The sentence a person confirms."""
    return f"{purpose} (the scenario {DIRECTION_WORDS[direction]})"


def actor_statement(role: str, kind: ActorKind) -> str:
    return f"{role} (this is {ACTOR_WORDS[kind]})"
