# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
_CHECK = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S6-01/check_joint_qualification.py"
_RECORD = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S6-01/JOINT_QUALIFICATION.json"


def _load_check():
    spec = importlib.util.spec_from_file_location("ecs_s6_01_check_joint", _CHECK)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


def test_ecs_s6_01_joint_qualification_record_structure() -> None:
    check = _load_check()
    data = json.loads(_RECORD.read_text(encoding="utf-8"))
    assert check(data) == ()


def test_ecs_s6_01_gate_fails_when_r20_missing() -> None:
    check = _load_check()
    data = json.loads(_RECORD.read_text(encoding="utf-8"))
    poisoned = json.loads(json.dumps(data))
    poisoned["requirements"] = [r for r in poisoned["requirements"] if r["id"] != "R20"]
    assert check(poisoned) != ()
