# © Artur Czarnecki. All rights reserved.

"""PC-1: one schema per contract with its versioned ``$id``; drift is ``test_sfx_schema_export``."""

from __future__ import annotations

import json
import re

import pytest

from agents.scenario_factory.contracts import CONTRACTS
from agents.scenario_factory.contracts.schema_export import SCHEMA_DIR, schema_file_name

pytestmark = pytest.mark.unit


def test_every_contract_has_a_versioned_schema_id() -> None:
    for contract in CONTRACTS:
        document = json.loads((SCHEMA_DIR / schema_file_name(contract)).read_text(encoding="utf-8"))
        assert re.fullmatch(r"sfx\.[a-z_]+\.v1", contract.SCHEMA_ID), contract.SCHEMA_ID
        assert document["$id"].endswith(contract.SCHEMA_ID), document["$id"]
    assert len({contract.SCHEMA_ID for contract in CONTRACTS}) == len(CONTRACTS)
