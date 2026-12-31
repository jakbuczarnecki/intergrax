# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP4: seeded negatives for the id-exact exclusion pins of ``repin_pdc_x_p7_delta.json``.

The pin gate (``test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone``) asks that every
pinned exclusion id is present in the inventory. Here the same question is asked of an altered pin and of an
inventory that lost an id, and the answer must be "not satisfied".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from tests.qualification.compat_x._compat_x_closed_world import build_closed_world_report
from tests.qualification.compat_x._compat_x_semantic_identity_reconciliation import PDC_X_P7_REPIN_MEASURED_AT_SHA

pytestmark = pytest.mark.unit

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "compat_x" / "repin_pdc_x_p7_delta.json"
_UAEP = "exclusion.wire.intergrax.runtime.nexus.uaep.uaep_executor.py::module_level."
_LINE_ID = re.compile(r"^(?P<head>.+:)(?P<line>\d+)(?P<tail>:\d+)$")


def _pinned() -> set[tuple[str, str]]:
    fx = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    return {(row["id"], row["reason"]) for row in fx["added_exclusion_ids"]}


def _inventory() -> set[tuple[str, str]]:
    return {(e.exclusion_id, e.reason) for e in build_closed_world_report().exclusions}


def test_the_pinned_exclusions_are_satisfied_by_the_inventory() -> None:
    assert _pinned() <= _inventory()


def test_the_fixture_is_measured_at_the_revision_the_constant_names() -> None:
    fx = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert fx["measured_at_sha"] == PDC_X_P7_REPIN_MEASURED_AT_SHA


def test_one_altered_pinned_id_is_not_satisfied() -> None:
    pinned = _pinned()
    target = next(p for p in sorted(pinned) if p[0].startswith(_UAEP))
    match = _LINE_ID.match(target[0])
    assert match is not None
    altered = (f"{match['head']}{int(match['line']) + 1}{match['tail']}", target[1])
    mutated = (pinned - {target}) | {altered}
    assert not mutated <= _inventory()


def test_an_inventory_missing_one_pinned_id_does_not_satisfy_the_pin() -> None:
    pinned = _pinned()
    target = sorted(p for p in pinned if p[0].startswith(_UAEP))[0]
    assert not pinned <= (_inventory() - {target})


def test_every_uaep_id_pinned_for_the_wire_helpers_still_has_the_same_site_text() -> None:
    """The old and the new id name the same call: the id carries call name and ordinal, the line is the site."""
    source = (
        (Path(__file__).resolve().parents[3] / "intergrax/runtime/nexus/uaep/uaep_executor.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    for exclusion_id, _ in sorted(p for p in _pinned() if p[0].startswith(_UAEP)):
        match = _LINE_ID.match(exclusion_id)
        assert match is not None
        call = match["head"].rsplit(".", 1)[-1].rstrip(":")
        assert f".{call}(" in source[int(match["line"]) - 1], exclusion_id


_RP5_NEW_EXCLUSIONS = (
    "exclusion.wire.intergrax.runtime.adaptive.promotion_authority.py::module_level.model_dump_json:129:5",
    "exclusion.wire.intergrax.runtime.adaptive.agent_design_search.experience_port_adapter.py"
    "::module_level.model_dump:115:1",
    "exclusion.wire.intergrax.applications.contracts.business_agent_deployment.py::module_level.model_validate:33:1",
)


@pytest.mark.parametrize("exclusion_id", _RP5_NEW_EXCLUSIONS)
def test_every_rp5_exclusion_is_pinned_and_an_inventory_without_it_does_not_satisfy_the_pin(exclusion_id: str) -> None:
    """ECS-S2-01-RP5: the exclusions of the new wire candidates are id-exact pins, not counts."""
    pinned = _pinned()
    target = next(p for p in pinned if p[0] == exclusion_id)
    assert pinned <= _inventory()
    assert not pinned <= (_inventory() - {target})
