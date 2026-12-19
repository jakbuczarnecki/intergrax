# © Artur Czarnecki. All rights reserved.

"""EBH-7 one-pass factory RPL qualification tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.qualification.ebh_5 import _marketplace_gap_acquisition_strategy_proofs as marketplace_proofs
from tests.qualification.ebh_5._factory_rpl_normative_nodes import FACTORY_RPL_ONE_PASS_CONCERNS
from tests.qualification.ebh_5._factory_rpl_one_pass_proofs import (
    run_factory_rpl_negative,
    run_factory_rpl_positive,
)

pytestmark = [pytest.mark.unit, pytest.mark.qualification, pytest.mark.gate]


@pytest.mark.parametrize("concern_id", sorted(FACTORY_RPL_ONE_PASS_CONCERNS), ids=lambda c: c)
def test_ebh5_factory_rpl_positive(concern_id: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run_factory_rpl_positive(concern_id, monkeypatch=monkeypatch, tmp_path=tmp_path)


@pytest.mark.parametrize("concern_id", sorted(FACTORY_RPL_ONE_PASS_CONCERNS), ids=lambda c: c)
def test_ebh5_factory_rpl_negative(concern_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    run_factory_rpl_negative(concern_id, monkeypatch=monkeypatch)


@pytest.mark.parametrize(
    "proof",
    [
        marketplace_proofs.prove_strategy_is_a_registry_plugin_replaceable_through_the_port,
        marketplace_proofs.prove_supports_for_the_three_kinds_empty_kinds_and_an_unsupported_kind,
        marketplace_proofs.prove_missing_need_fails_closed_without_a_port_call,
        marketplace_proofs.prove_foreign_operation_or_gap_identity_fails_closed,
        marketplace_proofs.prove_every_port_outcome_has_a_mapping_decision,
    ],
    ids=lambda p: p.__name__,
)
def test_ebh5_marketplace_gap_acquisition_strategy_plugin_contract(proof) -> None:  # type: ignore[no-untyped-def]
    """The UCA marketplace gap acquisition strategy is a replaceable registry plugin that fails closed."""
    proof()
