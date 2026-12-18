# © Artur Czarnecki. All rights reserved.
"""Campaign B omega manifest integrity and family sweep contract (AFS-W6-01)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_RUNNER = _REPO / "tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py"


def _runner():
    spec = importlib.util.spec_from_file_location("run_campaign_b_omega", _RUNNER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_manifest_is_w00_to_w35_and_valid() -> None:
    mod = _runner()
    manifest = mod.load_manifest()
    assert mod.manifest_errors(manifest) == []
    assert len(manifest["waves"]) == 36


def test_a6_006_is_excluded_not_run() -> None:
    mod = _runner()
    manifest = mod.load_manifest()
    wave = next(w for w in manifest["waves"] if w["case_id"] == "A6-006")
    assert wave["kind"] == "excluded"
    assert mod.run_wave(wave, allow_heavy=False)["result"] == "EXCLUDED"


def test_family_sweeps_partition_all_frz_rows() -> None:
    mod = _runner()
    manifest = mod.load_manifest()
    spec_text = mod._SPEC.read_text(encoding="utf-8")
    total = 0
    for wave in manifest["waves"]:
        if wave["kind"] == "family_sweep":
            result = mod.run_family_sweep(wave, spec_text, mod._TRACE.read_text(encoding="utf-8"))
            assert result["problems"] == [], wave["wave"]
            total += int(result["rows"])
    assert total == len(mod.sweep_family_rows(spec_text, list(_all_families(manifest))))


def _all_families(manifest: dict) -> list[str]:
    return [f for w in manifest["waves"] if w["kind"] == "family_sweep" for f in w["sweep"]["families"]]


def test_sweep_detects_unresolved_task() -> None:
    mod = _runner()
    wave = {"wave": "W99", "case_id": "FS-X", "sweep": {"families": ["ZZZ"], "expected_rows": 1}}
    spec_text = "| FRZ-ZZZ-01 | OPEN | req | owner | AFS-W9-99 |  |\n"
    result = mod.run_family_sweep(wave, spec_text, "FRZ-ZZZ-01")
    assert result["result"] == "FAIL"
    assert any("AFS-W9-99" in p for p in result["problems"])


def test_heavy_wave_not_run_without_operator_flag() -> None:
    mod = _runner()
    wave = next(w for w in mod.load_manifest()["waves"] if w["klass"] == "heavy")
    assert mod.run_wave(wave, allow_heavy=False)["result"] == "NOT_RUN_HEAVY"
