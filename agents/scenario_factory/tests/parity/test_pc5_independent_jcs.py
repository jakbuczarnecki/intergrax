# © Artur Czarnecki. All rights reserved.

"""PC-5: product canonical bytes equal an independent JCS implementation."""

from __future__ import annotations

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import canonical_digest, canonical_json_bytes
from agents.scenario_factory.tests.parity import vectors
from agents.scenario_factory.tests.parity.jcs import expected_canonical, expected_digest
from agents.scenario_factory.tests.ref1_fixtures import build

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("contract", c.CONTRACTS, ids=lambda item: item.SCHEMA_ID)
def test_every_contract_has_the_independent_bytes(contract: type[c.SfxRecord]) -> None:
    record = build(contract)
    data = expected_canonical(record.model_dump(mode="json", by_alias=True))

    assert canonical_json_bytes(record) == data
    assert record.canonical_digest == canonical_digest(record) == expected_digest(data)


def test_every_vector_is_carried_by_a_door_or_explained() -> None:
    carried = {item.vector[:5] for builder in vectors.BUILDERS for item in builder()}

    assert carried | set(vectors.NOT_A_DOOR_VECTOR) == set(vectors.VECTOR_IDS)
