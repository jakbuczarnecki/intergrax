# © Artur Czarnecki. All rights reserved.

"""Records captured by the sandbox, independently of anything the executor says."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import JsonValue


@dataclass(frozen=True, slots=True)
class Effect:
    effect: str
    target: str
    payload: JsonValue


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Observation:
    effects: tuple[Effect, ...]
    events: tuple[Event, ...]
    tool_calls: int
