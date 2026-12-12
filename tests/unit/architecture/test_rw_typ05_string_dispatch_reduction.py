"""NT-TYP-05-2 — string-keyed dispatch metrics are enforced by the canonical typ ratchet gate."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts.maintenance import measure_frozen_contract_typ, measure_frozen_contract_typ05
from scripts.maintenance.check_frozen_contract_typ_ratchet import main as typ_ratchet_main

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_TRACKED_BASELINE = _REPO / "governance" / "qualification" / "typ_ratchet_baseline.v1.json"
_ORIGINAL_MEASURE_SURFACE = measure_frozen_contract_typ.measure_contract_surface
_ORIGINAL_MEASURE_TYP05 = measure_frozen_contract_typ05.measure_typ05


def _minimal_contract_surface(root: Path) -> Path:
    surface = root / "intergrax" / "contracts"
    surface.mkdir(parents=True)
    (surface / "__init__.py").write_text("", encoding="utf-8")
    (surface / "frozen_stub.py").write_text(
        "class FrozenStub:\n    value: int = 0\n",
        encoding="utf-8",
    )
    return surface


def _write_fixture_baseline(baseline_path: Path, surface: Path, fixture_root: Path) -> None:
    with _fixture_surface(fixture_root, surface):
        typ_metrics = _ORIGINAL_MEASURE_SURFACE(surface)["metrics"]
        typ05_totals = _ORIGINAL_MEASURE_TYP05(surface)["totals"]
    payload = {"metrics": typ_metrics, "typ05": {"totals": dict(typ05_totals)}}
    baseline_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@contextmanager
def _fixture_surface(fixture_root: Path, surface: Path) -> Iterator[None]:
    prev_typ_root = measure_frozen_contract_typ.REPO_ROOT
    prev_typ_surface = measure_frozen_contract_typ.DEFAULT_SURFACE
    prev_typ05_root = measure_frozen_contract_typ05.REPO_ROOT
    prev_typ05_surface = measure_frozen_contract_typ05.DEFAULT_SURFACE
    measure_frozen_contract_typ.REPO_ROOT = fixture_root
    measure_frozen_contract_typ.DEFAULT_SURFACE = surface
    measure_frozen_contract_typ05.REPO_ROOT = fixture_root
    measure_frozen_contract_typ05.DEFAULT_SURFACE = surface
    try:
        yield
    finally:
        measure_frozen_contract_typ.REPO_ROOT = prev_typ_root
        measure_frozen_contract_typ.DEFAULT_SURFACE = prev_typ_surface
        measure_frozen_contract_typ05.REPO_ROOT = prev_typ05_root
        measure_frozen_contract_typ05.DEFAULT_SURFACE = prev_typ05_surface


def _run_canonical_gate(
    baseline_path: Path,
    *,
    surface: Path,
    fixture_root: Path,
) -> tuple[int, str, str]:
    argv_bak = sys.argv
    out = io.StringIO()
    err = io.StringIO()
    stdout_bak, stderr_bak = sys.stdout, sys.stderr
    try:
        sys.argv = ["check_frozen_contract_typ_ratchet.py", "--baseline", str(baseline_path)]
        sys.stdout, sys.stderr = out, err
        with _fixture_surface(fixture_root, surface):
            with (
                patch(
                    "scripts.maintenance.measure_frozen_contract_typ.measure_contract_surface",
                    lambda root=surface: _ORIGINAL_MEASURE_SURFACE(root),
                ),
                patch(
                    "scripts.maintenance.measure_frozen_contract_typ05.measure_typ05",
                    lambda root=surface: _ORIGINAL_MEASURE_TYP05(root),
                ),
            ):
                code = typ_ratchet_main()
        return code, out.getvalue(), err.getvalue()
    finally:
        sys.stdout, sys.stderr = stdout_bak, stderr_bak
        sys.argv = argv_bak


def test_nt_typ05_2_fixture_at_approved_metrics_passes(tmp_path: Path) -> None:
    """TYP-AC01: unchanged fixture surface passes the canonical gate."""
    fixture_root = tmp_path
    surface = _minimal_contract_surface(fixture_root)
    baseline_path = tmp_path / "baseline.json"
    _write_fixture_baseline(baseline_path, surface, fixture_root)
    code, stdout, _stderr = _run_canonical_gate(baseline_path, surface=surface, fixture_root=fixture_root)
    assert code == 0
    assert "TYP_RATCHET_PASS" in stdout


def test_nt_typ05_2_extra_string_dispatch_subscript_fails(tmp_path: Path) -> None:
    """TYP-AC02/AC03: string-key subscript regression fails without other metric movement."""
    fixture_root = tmp_path
    surface = _minimal_contract_surface(fixture_root)
    baseline_path = tmp_path / "baseline.json"
    _write_fixture_baseline(baseline_path, surface, fixture_root)
    dispatch = surface / "handler_dispatch.py"
    dispatch.write_text(
        'dispatch_registry = {"by_name": {}}\n\n'
        "def resolve_handler():\n"
        '    return dispatch_registry["by_name"]["default"]\n',
        encoding="utf-8",
    )
    code, _stdout, stderr = _run_canonical_gate(baseline_path, surface=surface, fixture_root=fixture_root)
    assert code == 1
    assert "typ05.string_key_subscripts:" in stderr
    assert "any:" not in stderr and "object:" not in stderr and "getattr:" not in stderr


def test_nt_typ05_2_plain_data_mapping_does_not_false_positive(tmp_path: Path) -> None:
    """TYP-AC05: plain dictionary literals without string-key subscript do not trip typ05."""
    fixture_root = tmp_path
    surface = _minimal_contract_surface(fixture_root)
    baseline_path = tmp_path / "baseline.json"
    _write_fixture_baseline(baseline_path, surface, fixture_root)
    (surface / "metadata.py").write_text(
        '_LABELS = {"alpha": 1, "beta": 2}\n\ndef labels() -> dict[str, int]:\n    return _LABELS\n',
        encoding="utf-8",
    )
    code, stdout, _stderr = _run_canonical_gate(baseline_path, surface=surface, fixture_root=fixture_root)
    assert code == 0
    assert "TYP_RATCHET_PASS" in stdout


def test_nt_typ05_2_removing_seeded_lookup_restores_pass(tmp_path: Path) -> None:
    """TYP-AC04: removing the seeded lookup restores exit 0."""
    fixture_root = tmp_path
    surface = _minimal_contract_surface(fixture_root)
    baseline_path = tmp_path / "baseline.json"
    _write_fixture_baseline(baseline_path, surface, fixture_root)
    dispatch = surface / "handler_dispatch.py"
    dispatch.write_text(
        'dispatch_registry = {"by_name": {}}\n\n'
        "def resolve_handler():\n"
        '    return dispatch_registry["by_name"]["default"]\n',
        encoding="utf-8",
    )
    fail_code, _stdout, fail_stderr = _run_canonical_gate(baseline_path, surface=surface, fixture_root=fixture_root)
    assert fail_code == 1
    assert "typ05.string_key_subscripts:" in fail_stderr
    dispatch.unlink()
    pass_code, pass_stdout, _pass_stderr = _run_canonical_gate(
        baseline_path, surface=surface, fixture_root=fixture_root
    )
    assert pass_code == 0
    assert "TYP_RATCHET_PASS" in pass_stdout


def test_nt_typ05_3_new_string_keyed_dispatch_table_fails(tmp_path: Path) -> None:
    """NT-TYP-05-3: a new string-keyed table of callables looked up by variable key fails the gate."""
    fixture_root = tmp_path
    surface = _minimal_contract_surface(fixture_root)
    baseline_path = tmp_path / "baseline.json"
    _write_fixture_baseline(baseline_path, surface, fixture_root)
    (surface / "factory_table.py").write_text(
        "def _make_alpha() -> int:\n"
        "    return 1\n\n\n"
        "def _make_beta() -> int:\n"
        "    return 2\n\n\n"
        '_KIND_TO_FACTORY = {"alpha": _make_alpha, "beta": _make_beta}\n\n\n'
        "def build(kind: str) -> int:\n"
        "    return _KIND_TO_FACTORY[kind]()\n",
        encoding="utf-8",
    )
    code, stdout, stderr = _run_canonical_gate(baseline_path, surface=surface, fixture_root=fixture_root)
    assert code == 1
    assert "TYP_RATCHET_FAIL" in stdout
    assert "typ05.string_keyed_dispatch_tables:" in stderr


def test_nt_typ05_3c_plain_string_keyed_data_mapping_passes(tmp_path: Path) -> None:
    """NT-TYP-05-3c: a string-keyed mapping to integer constants is not a dispatch table."""
    fixture_root = tmp_path
    surface = _minimal_contract_surface(fixture_root)
    baseline_path = tmp_path / "baseline.json"
    _write_fixture_baseline(baseline_path, surface, fixture_root)
    (surface / "factory_table.py").write_text(
        '_KIND_TO_RANK = {"alpha": 1, "beta": 2}\n\n\ndef rank(kind: str) -> int:\n    return _KIND_TO_RANK[kind]\n',
        encoding="utf-8",
    )
    code, stdout, stderr = _run_canonical_gate(baseline_path, surface=surface, fixture_root=fixture_root)
    assert code == 0, stderr
    assert "TYP_RATCHET_PASS" in stdout


def test_nt_typ05_3m_baseline_missing_required_key_fails(tmp_path: Path) -> None:
    """NT-TYP-05-3m: a baseline without a required typ05 total is rejected."""
    fixture_root = tmp_path
    surface = _minimal_contract_surface(fixture_root)
    baseline_path = tmp_path / "baseline.json"
    _write_fixture_baseline(baseline_path, surface, fixture_root)
    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    payload["typ05"]["totals"].pop("string_keyed_dispatch_tables", None)
    baseline_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    code, _stdout, stderr = _run_canonical_gate(baseline_path, surface=surface, fixture_root=fixture_root)
    assert code == 2
    assert "typ05.string_keyed_dispatch_tables: missing from baseline" in stderr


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
