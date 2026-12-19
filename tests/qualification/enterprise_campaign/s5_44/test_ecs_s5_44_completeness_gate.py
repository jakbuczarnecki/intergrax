# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
_BASE = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-44"
_CHECK = _BASE / "check_completeness_matrix.py"


def _load_check():
    spec = importlib.util.spec_from_file_location("ecs_s5_44_check", _CHECK)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check, mod.load_rows


def test_ecs_s5_44_completeness_gate_passes_on_recorded_matrix() -> None:
    check, load_rows = _load_check()
    summary = json.loads((_BASE / "COMPLETENESS_SUMMARY.json").read_text(encoding="utf-8"))
    rows = load_rows(_BASE / "completeness_matrix.jsonl")
    assert check(summary, rows) == ()


def test_ecs_s5_44_gate_fails_on_duplicate_finding_id() -> None:
    check, load_rows = _load_check()
    summary = json.loads((_BASE / "COMPLETENESS_SUMMARY.json").read_text(encoding="utf-8"))
    rows = load_rows(_BASE / "completeness_matrix.jsonl")
    poisoned = json.loads(json.dumps(rows))
    poisoned.append(json.loads(json.dumps(poisoned[151])))
    assert check(summary, poisoned) != ()
