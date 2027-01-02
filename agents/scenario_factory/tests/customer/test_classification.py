# © Artur Czarnecki. All rights reserved.

"""SFP-S13-08: a new kind of record or store that nobody classified fails here and stops a closing."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory.contracts.schema_export import SCHEMA_CONTRACTS
from agents.scenario_factory.customer import CustomerRefused
from agents.scenario_factory.customer import records as customer_records
from agents.scenario_factory.customer.classification import (
    ERASED_RECORD_SCHEMAS,
    KEPT_RECORD_SCHEMAS,
    STORE_TREATMENT,
)
from agents.scenario_factory.intake.stores import DATA_STORES
from agents.scenario_factory.tests.deployment.stop_support import TARGET

from .support import HOME, Customer

pytestmark = pytest.mark.unit


def test_every_record_schema_is_erased_or_kept_with_a_reason() -> None:
    declared = {contract.SCHEMA_ID for contract in SCHEMA_CONTRACTS}

    assert declared - ERASED_RECORD_SCHEMAS - set(KEPT_RECORD_SCHEMAS) == set()
    assert (ERASED_RECORD_SCHEMAS | set(KEPT_RECORD_SCHEMAS)) - declared == set()
    assert not ERASED_RECORD_SCHEMAS & set(KEPT_RECORD_SCHEMAS)
    assert all(KEPT_RECORD_SCHEMAS.values())


def test_every_store_of_the_inventory_has_a_treatment() -> None:
    assert set(STORE_TREATMENT) == {store.store_id for store in DATA_STORES}
    for store in DATA_STORES:
        treatment = STORE_TREATMENT[store.store_id][0]
        assert (treatment == "NOT_PERSISTED") == (store.disposition == "NOT_PERSISTED"), store.store_id
        outside = store.store_id.startswith(("platform.", "external."))
        assert (treatment == "NOT_PROVEN") == outside, store.store_id
        assert store.disposition != "ERASE" or treatment == "ERASED_VERIFIED", store.store_id


def test_a_stored_kind_nobody_classified_stops_the_closing_before_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    customer = Customer(tmp_path)
    customer.open()
    customer.work()
    approval = customer.approve(customer.request())
    unlisted = ERASED_RECORD_SCHEMAS - {"sfx.deployment_record.v1"}
    monkeypatch.setattr(customer_records, "ERASED_RECORD_SCHEMAS", unlisted)
    writes = customer.fuse.writes

    with pytest.raises(CustomerRefused) as refused:
        customer.closing().close(HOME, approval=approval, destination=customer.destination)

    assert refused.value.code == "sfx.customer.unclassified" and "deployment_record" in str(refused.value)
    assert customer.fuse.writes == writes and customer.marker_copies() == 1
    assert customer.deployment is not None and customer.deployment.board.holder(*TARGET) is None
