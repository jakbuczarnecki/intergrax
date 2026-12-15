# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
_S5_44 = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-44"
_SCRIPT = _S5_44 / "summarize_p3_product_complete_gap.py"
_GAP = _S5_44 / "P3_PRODUCT_COMPLETE_GAP.json"


def test_ecs_s5_44_p3_gap_summary_matches_recorded_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(_GAP.read_text(encoding="utf-8"))
    assert data["schema"] == "ecs_s5_44_p3_product_complete_gap.v1"
    assert data["scoped_counts"]["WBS_TASK"] == 151
    assert data["scoped_counts"]["CAMPAIGN_A_FINDING"] == 240
    assert data["scoped_counts"]["EDER_ROW"] == 1073
    assert data["p3_milestone_posture"] == "NOT_MET"
    assert data["ec_owned_non_terminal_count"] > 0
