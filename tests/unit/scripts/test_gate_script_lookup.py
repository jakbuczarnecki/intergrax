# © Artur Czarnecki. All rights reserved.

"""Gate runners must resolve their child scripts to existing files (T-IGX-226-A)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest
from intergrax.cli import doctor

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
_LITERAL_LOOKUP = re.compile(r'(?:ROOT|REPO_ROOT)\s*/\s*"scripts"((?:\s*/\s*"[\w.]+")+)')


def test_doctor_runs_every_declared_script(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_execute(cmd: list[str], cwd: Path, limit_s: float) -> doctor.ChildOutput:
        stdout = '{"l3_layers": 1, "total_layers": 1}' if "--json" in cmd else "ok"
        return doctor.ChildOutput(0, stdout, "")

    monkeypatch.setattr(doctor, "_execute", fake_execute)

    doctor.run_doctor(argparse.Namespace(root=REPO_ROOT, ci=True, doctor_command=None))

    output = capsys.readouterr().out
    assert "skip missing" not in output
    assert "harness_maturity_score" in output


def test_literal_script_lookups_point_at_existing_files() -> None:
    missing: list[str] = []
    for source in sorted((REPO_ROOT / "scripts").rglob("*.py")):
        for match in _LITERAL_LOOKUP.finditer(source.read_text(encoding="utf-8")):
            parts = re.findall(r'"([\w.]+)"', match.group(1))
            if parts[-1].endswith(".py") and not REPO_ROOT.joinpath("scripts", *parts).is_file():
                missing.append(f"{source.relative_to(REPO_ROOT).as_posix()}: {'/'.join(parts)}")

    assert missing == []
