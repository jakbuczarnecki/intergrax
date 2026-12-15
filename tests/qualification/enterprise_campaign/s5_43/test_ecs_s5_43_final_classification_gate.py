# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
_CHECK = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43/check_final_classification.py"
_CLASSIFICATION = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43/classification.json"


def _load_check():
    spec = importlib.util.spec_from_file_location("ecs_s5_43_check_final", _CHECK)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


def test_ecs_s5_43_final_classification_gate_passes_on_recorded_table() -> None:
    check = _load_check()
    data = json.loads(_CLASSIFICATION.read_text(encoding="utf-8"))
    assert check(data) == ()


def test_ecs_s5_43_gate_fails_when_invalidated_lacks_blocker() -> None:
    check = _load_check()
    data = json.loads(_CLASSIFICATION.read_text(encoding="utf-8"))
    poisoned = json.loads(json.dumps(data))
    for row in poisoned["items"]:
        if row["disposition"] == "INVALIDATED":
            row.pop("exact_blocker", None)
            break
    assert check(poisoned) != ()
