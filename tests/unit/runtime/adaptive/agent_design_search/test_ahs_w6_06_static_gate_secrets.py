# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 static gate: a secret-like value anywhere in a candidate is rejected and never echoed."""

from __future__ import annotations

import json
from typing import Any

import pytest
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2DeclaredConfigurationSurface,
)
from intergrax.runtime.adaptive.agent_design_search.secret_rule import find_secret_locations
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore

from .test_static_gate import _gate_w2, _merge_draft, w2_objective


def _access_key() -> str:
    return "AK" + "IA" + "0123456789ABCDEF"


def _bearer() -> str:
    return "Bear" + "er " + "a1B2c3D4" * 4


def _opaque() -> str:
    return "".join(chr(ord("A") + (i * 7) % 26) + str(i % 10) for i in range(14))


@pytest.mark.parametrize(
    ("update", "location"),
    [
        (lambda d: {"design_rationale": "use " + _access_key()}, "design_rationale"),
        (lambda d: {"generated_by": _bearer()}, "generated_by"),
        (
            lambda d: {
                "configuration_delta": d.configuration_delta.model_copy(update={"replacement_value": _access_key()})
            },
            "configuration_delta.replacement_value",
        ),
        (
            lambda d: {"declared_surface": W2DeclaredConfigurationSurface(configuration_references=(_access_key(),))},
            "declared_surface.configuration_references[0]",
        ),
    ],
)
def test_secret_is_rejected_with_location_and_rule_but_no_value(update: Any, location: str) -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    draft = _merge_draft(objective)

    decision = _gate_w2(store, objective, draft.model_copy(update=update(draft)))

    assert decision.passed is False
    assert decision.rule_ids == ("secret_like_value",)
    payload = decision.as_record_payload()
    assert json.dumps({"location": location, "rule_id": "secret_like_value"}) in json.dumps(
        payload["rejection"], default=dict
    )
    for value in (_access_key(), _bearer()):
        assert value not in repr(payload) + repr(decision)


def test_clean_candidate_still_passes() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)

    assert _gate_w2(store, objective, _merge_draft(objective)).passed is True


def test_secret_named_key_and_secret_shaped_key_are_found_without_the_value() -> None:
    value = {"nested": [{"api_key": _opaque()}], _access_key(): "x"}

    locations = list(find_secret_locations(value))

    assert locations == ["nested[0].api_key", "[redacted]"]
    assert _access_key() not in repr(locations) and _opaque() not in repr(locations)


def test_unparsable_string_is_not_treated_as_safe() -> None:
    assert list(find_secret_locations({"ref": "http://[broken"})) == ["ref"]
