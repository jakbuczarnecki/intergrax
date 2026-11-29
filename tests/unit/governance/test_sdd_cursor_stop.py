# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.governance.igx_gov import sdd as sdd_mod

ROOT = Path(__file__).resolve().parents[3]
HOOK = ROOT / "scripts" / "hooks" / "igx_sdd_cursor_stop.py"


def test_non_enrolled_stop_allows(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps({"status": "completed", "workspace_roots": [str(tmp_path)]}),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {}


def test_enrolled_stop_emits_continue(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / ".git").mkdir()
    handoff = sdd_mod.HandoffFields(
        delivery_method="IGX-SDD v0.2",
        session_name="S",
        ticket="t.md",
        delta_ref="p@ffffffffffffffffffffffffffffffffffffffff#K1-K5",
    )
    ledger = sdd_mod.ledger_path(repo, handoff)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(
        json.dumps(
            {
                "repo_key": str(repo),
                "session_name": "S",
                "ticket": "t.md",
                "delta_ref": "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5",
                "revision": 0,
                "tasks": {
                    "K1": {"status": "DONE", "deps": [], "requirements": ["R01"], "blocked_reason": None},
                    "K2": {"status": "NOT_STARTED", "deps": ["K1"], "requirements": ["R03"], "blocked_reason": None},
                },
                "events": {},
                "last_head": None,
                "residual": None,
                "enrolled_at": "2026-01-01T00:00:00Z",
                "simulated": True,
            }
        ),
        encoding="utf-8",
    )
    rel = ledger.relative_to(repo).as_posix()
    (ledger.parent / "enrollment.json").write_text(
        json.dumps(
            {
                "client_id": "conv-test-1",
                "session_name": "S",
                "ledger": rel,
                "continuation_budget": 5,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(
            {
                "status": "completed",
                "conversation_id": "conv-test-1",
                "workspace_roots": [str(repo)],
            }
        ),
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    out = json.loads(proc.stdout)
    assert "followup_message" in out
    assert "K2" in out["followup_message"]


def test_enrolled_stop_ignores_error_status() -> None:
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps({"status": "error", "workspace_roots": [str(ROOT)]}),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {}


def test_enrolled_stop_ignores_session_mismatch(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / ".git").mkdir()
    handoff = sdd_mod.HandoffFields(
        delivery_method="IGX-SDD v0.2",
        session_name="LEDGER-SESSION",
        ticket="t.md",
        delta_ref="p@ffffffffffffffffffffffffffffffffffffffff#K1-K5",
    )
    ledger = sdd_mod.ledger_path(repo, handoff)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    sdd_mod._atomic_write(
        ledger,
        {
            "repo_key": str(repo),
            "session_name": "LEDGER-SESSION",
            "ticket": "t.md",
            "delta_ref": handoff.delta_ref,
            "tasks": {"K1": {"status": "DONE", "deps": [], "requirements": [], "blocked_reason": None}},
        },
    )
    (ledger.parent / "enrollment.json").write_text(
        json.dumps(
            {
                "client_id": "conv-mismatch",
                "session_name": "OTHER-SESSION",
                "ledger": str(ledger.relative_to(repo)).replace("\\", "/"),
                "continuation_budget": 5,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(
            {
                "status": "completed",
                "conversation_id": "conv-mismatch",
                "workspace_roots": [str(repo)],
            }
        ),
        capture_output=True,
        text=True,
        cwd=repo,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {}
