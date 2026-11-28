"""NT-TYP-05-2 — string-keyed dispatch metrics are enforced independently of Any/object."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.maintenance.measure_frozen_contract_typ05 import measure_typ05

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_TRACKED_BASELINE = _REPO / "governance" / "qualification" / "typ_ratchet_baseline.v1.json"


def _typ05_regressions(baseline_totals: dict[str, int], surface: Path) -> list[str]:
    current = measure_typ05(surface)["totals"]
    regressions: list[str] = []
    for key, ceiling in baseline_totals.items():
        if current.get(key, 0) > ceiling:
            regressions.append(f"typ05.{key}: baseline={ceiling} current={current.get(key, 0)}")
    return regressions


def _minimal_contract_surface(root: Path) -> Path:
    surface = root / "intergrax" / "contracts"
    surface.mkdir(parents=True)
    (surface / "__init__.py").write_text("", encoding="utf-8")
    (surface / "frozen_stub.py").write_text(
        "class FrozenStub:\n    value: int = 0\n",
        encoding="utf-8",
    )
    return surface


def test_nt_typ05_2_fixture_at_approved_metrics_passes(tmp_path: Path) -> None:
    """Baseline fixture aligned with the measured surface must not report typ05 regressions."""
    surface = _minimal_contract_surface(tmp_path)
    totals = measure_typ05(surface)["totals"]
    baseline_totals = dict(totals)
    assert _typ05_regressions(baseline_totals, surface) == []


def test_nt_typ05_2_extra_string_dispatch_subscript_fails(tmp_path: Path) -> None:
    surface = _minimal_contract_surface(tmp_path)
    baseline_totals = dict(measure_typ05(surface)["totals"])
    dispatch = surface / "handler_dispatch.py"
    dispatch.write_text(
        'dispatch_registry: dict[str, object] = {"by_name": {}}\n\n'
        "def resolve_handler() -> object:\n"
        '    return dispatch_registry["by_name"]["default"]\n',
        encoding="utf-8",
    )
    regressions = _typ05_regressions(baseline_totals, surface)
    assert regressions
    assert any(r.startswith("typ05.string_key_subscripts:") for r in regressions)


def test_nt_typ05_2_plain_data_mapping_does_not_false_positive(tmp_path: Path) -> None:
    surface = _minimal_contract_surface(tmp_path)
    baseline_totals = dict(measure_typ05(surface)["totals"])
    (surface / "metadata.py").write_text(
        '_LABELS = {"alpha": 1, "beta": 2}\n\ndef labels() -> dict[str, int]:\n    return _LABELS\n',
        encoding="utf-8",
    )
    assert _typ05_regressions(baseline_totals, surface) == []


def test_nt_typ05_2_canonical_ratchet_script_accepts_tracked_baseline() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO / "scripts" / "maintenance" / "check_frozen_contract_typ_ratchet.py"),
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    tracked = json.loads(_TRACKED_BASELINE.read_text(encoding="utf-8"))
    typ05_baseline = tracked.get("typ05", {}).get("totals", {})
    assert typ05_baseline, "tracked baseline must carry typ05 totals"
    assert "TYP_RATCHET_PASS" in proc.stdout
