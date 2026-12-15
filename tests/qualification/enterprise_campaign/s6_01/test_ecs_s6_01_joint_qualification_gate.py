# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
_CHECK = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S6-01/check_joint_qualification.py"
_RECORD = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S6-01/JOINT_QUALIFICATION.json"


def _load_check_module():
    spec = importlib.util.spec_from_file_location("ecs_s6_01_check_joint", _CHECK)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ecs_s6_01_joint_qualification_record_structure() -> None:
    mod = _load_check_module()
    data = json.loads(_RECORD.read_text(encoding="utf-8"))
    assert mod.check(data) == ()


def test_ecs_s6_01_joint_qualification_revision_allows_metadata_only_follow_up() -> None:
    mod = _load_check_module()
    data = json.loads(_RECORD.read_text(encoding="utf-8"))
    rev = data["qualification_revision"]
    head = mod.git_head()
    assert mod.qualification_revision_matches_head(rev, head)
    assert mod.check(data, expect_head=head) == ()


def test_ecs_s6_01_gate_fails_when_r20_missing() -> None:
    mod = _load_check_module()
    data = json.loads(_RECORD.read_text(encoding="utf-8"))
    poisoned = json.loads(json.dumps(data))
    poisoned["requirements"] = [r for r in poisoned["requirements"] if r["id"] != "R20"]
    assert mod.check(poisoned) != ()
