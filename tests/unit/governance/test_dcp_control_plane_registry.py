# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
ACP = ROOT / "governance" / "agent-control-plane"
GOV = ROOT / "scripts" / "governance"


def test_role_registry_six_roles_plus_cursor_only_integrator() -> None:
    doc = yaml.safe_load((ACP / "role_registry.yaml").read_text(encoding="utf-8"))
    assert doc["default_role"] == "orchestrator"
    assert len(doc["roles"]) == 7
    assert doc["roles"]["integrator"]["runtime"] == "cursor"
    assert doc["roles"]["integrator"]["may_commit"] is True
    assert doc["roles"]["orchestrator"]["may_commit"] is False


def test_verify_agent_control_plane_exit_zero() -> None:
    completed = subprocess.run(
        [sys.executable, str(GOV / "verify_agent_control_plane.py")],
        cwd=ROOT,
        check=False,
    )
    assert completed.returncode == 0


def test_verify_control_plane_consistency_exit_zero() -> None:
    completed = subprocess.run(
        [sys.executable, str(GOV / "verify_control_plane_consistency.py")],
        cwd=ROOT,
        check=False,
    )
    assert completed.returncode == 0


def test_verify_agent_skills_exit_zero() -> None:
    completed = subprocess.run(
        [sys.executable, str(GOV / "verify_agent_skills.py")],
        cwd=ROOT,
        check=False,
    )
    assert completed.returncode == 0
