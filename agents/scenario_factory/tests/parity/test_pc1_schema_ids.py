# © Artur Czarnecki. All rights reserved.

"""PC-1: one schema per contract with its versioned ``$id``; drift is ``test_sfx_schema_export``."""

from __future__ import annotations

import importlib
import json
import re

import pytest

from agents.scenario_factory.contracts import SfxRecord
from agents.scenario_factory.contracts.schema_export import (
    SCHEMA_CONTRACTS,
    SCHEMA_DIR,
    schema_file_name,
)

pytestmark = pytest.mark.unit


def test_every_contract_has_a_versioned_schema_id() -> None:
    for contract in SCHEMA_CONTRACTS:
        document = json.loads((SCHEMA_DIR / schema_file_name(contract)).read_text(encoding="utf-8"))
        assert re.fullmatch(r"sfx\.[a-z_]+\.v1", contract.SCHEMA_ID), contract.SCHEMA_ID
        assert document["$id"].endswith(contract.SCHEMA_ID), document["$id"]
    assert len({contract.SCHEMA_ID for contract in SCHEMA_CONTRACTS}) == len(SCHEMA_CONTRACTS)


def _record_types(root: type[SfxRecord]) -> set[type[SfxRecord]]:
    found: set[type[SfxRecord]] = set()
    for child in root.__subclasses__():
        found |= _record_types(child)
        if "SCHEMA_ID" in vars(child) and child.__module__.startswith("agents.scenario_factory."):
            found.add(child)
    return found


def test_every_record_of_the_factory_is_in_the_one_schema_set() -> None:
    importlib.import_module("agents.scenario_factory.services")
    missing = _record_types(SfxRecord) - set(SCHEMA_CONTRACTS)
    assert sorted(contract.__qualname__ for contract in missing) == []
