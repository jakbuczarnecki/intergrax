# © Artur Czarnecki. All rights reserved.

"""Canonicalization vectors TV-01..TV-14 as door inputs (SFX_CANONICALIZATION.md section 5).

An accepted vector gives the input text and the complete record its canonical bytes must
equal; the bytes come from the independent serializer, never from the product.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from agents.scenario_factory import contracts as c
from agents.scenario_factory.tests.parity.samples import encode, record_data

_POLISH: Final = "Zażółć gęślą jaźń: faktury od dostawców \U0001f600"


@dataclass(frozen=True)
class Accepted:
    vector: str
    content: bytes
    expected: dict[str, Any]


@dataclass(frozen=True)
class Refused:
    vector: str
    content: bytes
    pointer: str


def _statement(**overrides: Any) -> dict[str, Any]:
    return record_data(c.BusinessProblemStatement, **overrides)


def _reversed_members(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: _reversed_members(value[name]) for name in sorted(value, reverse=True)}
    if isinstance(value, list):
        return [_reversed_members(item) for item in value]
    return value


def _decomposed() -> Accepted:
    expected = _statement(problem_text_untrusted=unicodedata.normalize("NFC", _POLISH))
    sent = {**expected, "problem_text_untrusted": unicodedata.normalize("NFD", _POLISH)}
    return Accepted("TV-03", encode(sent), expected)


def _offset_timestamp() -> Accepted:
    expected = _statement(created_at="2026-11-12T12:00:00.000000Z")
    return Accepted("TV-07", encode({**expected, "created_at": "2026-11-12T13:00:00+01:00"}), expected)


def _defaults_omitted() -> Accepted:
    expected = _statement(stakeholders=[], constraints=[], success_criteria=[])
    sent = {k: v for k, v in expected.items() if k not in ("stakeholders", "constraints", "success_criteria")}
    return Accepted("TV-09", encode(sent), expected)


def _blueprint(order: int) -> dict[str, Any]:
    binding = {"requirement_id": "r1", "capability_id": "c1", "resolution": "REUSE_AS_IS", "configuration_ref": None}
    bindings = [{**binding, "binding_id": name} for name in ("b1", "b2")[::order]]
    return record_data(c.ScenarioBlueprint, capability_bindings=bindings)


def _plan(**setup: Any) -> dict[str, Any]:
    data = record_data(c.IntegrationSetupPlan)
    data["integrations"][0].update(setup)
    return data


def accepted_vectors() -> tuple[Accepted, ...]:
    plain = _statement()
    polish = _statement(problem_text_untrusted=_POLISH)
    controls = _statement(problem_text_untrusted="a\tb\nc\x1fd/e")
    largest = _statement(version=2**53 - 1)
    other_digest = {**plain, "canonical_digest": "sha256:" + "f" * 64}
    no_digest = {name: item for name, item in plain.items() if name != "canonical_digest"}
    swapped = _blueprint(1)
    swapped["capability_bindings"] = swapped["capability_bindings"][::-1]
    secrets = record_data(c.IntegrationSetupPlan)
    return (
        Accepted("TV-01", encode(_reversed_members(plain)), plain),
        Accepted("TV-02", encode(polish), polish),
        _decomposed(),
        Accepted("TV-04", encode(controls), controls),
        Accepted("TV-06", encode(largest), largest),
        _offset_timestamp(),
        Accepted("TV-08-other", encode(other_digest), plain),
        Accepted("TV-08-absent", encode(no_digest), plain),
        _defaults_omitted(),
        Accepted("TV-10", encode(swapped), _blueprint(1)),
        Accepted("TV-11", json.dumps(plain, indent=4, ensure_ascii=True).encode("ascii"), plain),
        Accepted("TV-12", encode(secrets), secrets),
        Accepted("TV-14", encode(plain), plain),
    )


def refused_vectors() -> tuple[Refused, ...]:
    plain = _statement()
    duplicate = _blueprint(1)
    duplicate["capability_bindings"] = [duplicate["capability_bindings"][0]] * 2
    return (
        Refused("TV-05", encode({**plain, "version": 1.5}), "/version"),
        Refused("TV-06", encode({**plain, "version": 2**53}), "/version"),
        Refused("TV-07", encode({**plain, "created_at": "2026-11-12T12:00:00"}), "/created_at"),
        Refused("TV-10", encode(duplicate), "/capability_bindings"),
        Refused("TV-12", encode(_plan(settings={"api_key": "value"})), "/integrations/0"),
    )


#: Vectors that no door operation can carry, with the reason and the test that owns them.
NOT_A_DOOR_VECTOR: Final[dict[str, str]] = {
    "TV-13": "the tree digest reads a generated workspace, not an operation input; "
    "agents/scenario_factory/tests/engineering/test_scaffold.py owns it",
}

VECTOR_IDS: Final = tuple(f"TV-{number:02d}" for number in range(1, 15))
BUILDERS: Final[tuple[Callable[[], tuple[Any, ...]], ...]] = (accepted_vectors, refused_vectors)
