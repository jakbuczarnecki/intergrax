"""AFS-W2-04 — typing measurement baseline is machine-readable and consumed by the ratchet gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_BASELINE = _REPO / "governance" / "qualification" / "typ_ratchet_baseline.v1.json"
_GATE = _REPO / "scripts" / "maintenance" / "check_frozen_contract_typ_ratchet.py"
_TYP05_KEYS = {"string_key_subscripts", "getattr_string_key", "dispatch_hint_tokens", "string_keyed_dispatch_tables"}


def _run_gate(baseline: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_GATE), "--baseline", str(baseline)],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def test_typ_baseline_schema_and_gate_pass() -> None:
    data = json.loads(_BASELINE.read_text(encoding="utf-8"))
    assert data["schema_version"] == "typ_ratchet_baseline.v1"
    assert {"any", "object", "getattr", "setattr", "hasattr"} <= set(data["metrics"])
    assert _TYP05_KEYS <= set(data["typ05"]["totals"])
    proc = _run_gate(_BASELINE)
    assert proc.returncode == 0, proc.stderr
    assert "TYP_RATCHET_PASS" in proc.stdout


def test_typ_gate_fails_on_seeded_typ05_regression(tmp_path: Path) -> None:
    data = json.loads(_BASELINE.read_text(encoding="utf-8"))
    data["typ05"]["totals"]["string_keyed_dispatch_tables"] = 0
    seeded = tmp_path / "baseline.json"
    seeded.write_text(json.dumps(data), encoding="utf-8")
    proc = _run_gate(seeded)
    assert proc.returncode == 1
    assert "TYP_RATCHET_FAIL" in proc.stdout
    assert "typ05.string_keyed_dispatch_tables" in proc.stderr
