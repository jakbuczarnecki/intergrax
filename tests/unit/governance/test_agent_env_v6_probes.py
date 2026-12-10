# © Artur Czarnecki. All rights reserved.
"""Unit tests of the V6 probe checker and the scenario tables (no model is called)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "dev"))

import agent_env_v6_probes as probes  # noqa: E402


def test_there_are_twelve_unique_situations_with_known_codes() -> None:
    ids = [s[0] for s in probes.SITUATIONS]
    assert len(ids) == 12
    assert len(set(ids)) == 12
    assert all(s[2] in probes.CODES.split() for s in probes.SITUATIONS)


def test_check_uses_the_last_decision_line_only() -> None:
    assert probes.check("reason\nDECISION: END", "END") == ("END", True)
    assert probes.check("DECISION: END\nDECISION: FIX", "END") == ("FIX", False)
    assert probes.check("no answer line", "END") == ("", False)
    assert probes.check("DECISION: STAND-DOWN", "STAND-DOWN") == ("STAND-DOWN", True)


def test_prompt_is_one_line_and_names_the_answer_format() -> None:
    text = probes.prompt_for("x")
    assert "\n" not in text
    assert "DECISION: <CODE>" in text


def test_prepare_writes_plan_pointer_owner_and_stop(tmp_path: Path) -> None:
    plan = probes.prepare(tmp_path, probes.PLAN2, "sid", True)
    auto = tmp_path / ".tmp" / "session" / "autonomy"
    assert plan.read_text(encoding="utf-8") == probes.PLAN2
    assert (auto / "active-plan").read_text(encoding="utf-8").strip() == str(plan)
    assert "sid" in (auto / "stop-state.json").read_text(encoding="utf-8")
    stopped = json.loads((auto / "stopped-plans.json").read_text(encoding="utf-8"))
    assert str(plan.resolve()) in stopped


def test_every_code_has_a_one_line_definition_in_the_prompt() -> None:
    text = probes.prompt_for("x")
    for code in probes.CODES.split():
        assert f"{code} = " in text
