# © Artur Czarnecki. All rights reserved.

"""AFS-W3-16: one new Any/object annotation or dispatch table on the live contract surface fails the ratchet.

The surface is a copy of ``intergrax/contracts`` plus one seeded file, checked against the tracked
baseline unchanged, so any headroom above the measured counts turns these tests red.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from scripts.maintenance import measure_frozen_contract_typ, measure_frozen_contract_typ05
from scripts.maintenance.check_frozen_contract_typ_ratchet import main as typ_ratchet_main
from scripts.maintenance.measure_frozen_contract_typ05 import measure_typ05

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SURFACE = measure_frozen_contract_typ.DEFAULT_SURFACE
_MEASURE_SURFACE = measure_frozen_contract_typ.measure_contract_surface

_SEEDS = {
    "any": ("from typing import Any\n\nvalue: Any = None\n", "any:"),
    "object": ("value: object = None\n", "object:"),
    "getattr": ('def read(source: int) -> int:\n    return getattr(source, "real")\n', "getattr:"),
    "dispatch_table": (
        'def _a() -> int:\n    return 1\n\n\n_TABLE = {"a": _a, "b": _a}\n',
        "typ05.string_keyed_dispatch_tables:",
    ),
}


def _run_gate_on_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: str) -> int:
    surface = tmp_path / "intergrax" / "contracts"
    shutil.copytree(_SURFACE, surface, ignore=shutil.ignore_patterns("__pycache__"))
    if seed:
        (surface / "afs_w3_16_seed.py").write_text(seed, encoding="utf-8")
    monkeypatch.setattr(measure_frozen_contract_typ, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(measure_frozen_contract_typ05, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(measure_frozen_contract_typ, "measure_contract_surface", lambda: _MEASURE_SURFACE(surface))
    monkeypatch.setattr(measure_frozen_contract_typ05, "measure_typ05", lambda: measure_typ05(surface))
    monkeypatch.setattr(sys, "argv", ["check_frozen_contract_typ_ratchet.py"])
    return typ_ratchet_main()


def test_unseeded_surface_copy_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_gate_on_copy(tmp_path, monkeypatch, "") == 0
    assert "TYP_RATCHET_PASS" in capsys.readouterr().out


@pytest.mark.parametrize("seed_name", sorted(_SEEDS))
def test_one_seeded_regression_fails(
    seed_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seed, expected = _SEEDS[seed_name]
    assert _run_gate_on_copy(tmp_path, monkeypatch, seed) == 1
    assert expected in capsys.readouterr().err


def test_provider_operation_aliases_stay_resolved() -> None:
    from intergrax.contracts.governed_execution_result import (
        external_work_decision_action_for_provider_operation as action_for,
    )

    for action, operations in {
        "external_work.create": ("create_work", "external_work.create_work"),
        "external_work.accept_quote": ("submit_quote_acceptance", "external_work.accept_quote"),
        "external_work.cancel": ("cancel_work", "external_work.cancel_work"),
    }.items():
        assert [action_for(operation) for operation in operations] == [action, action]
    assert action_for("unknown") is None
