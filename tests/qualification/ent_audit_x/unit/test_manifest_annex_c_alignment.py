from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from intergrax.platform.enterprise_audit.manifest import load_default_manifest

_DOCS = Path(__file__).resolve().parents[4] / "docs/project/maintainers/qualification/ent_audit_x"


def test_manifest_check_ids_match_annex_c() -> None:
    root = Path(__file__).resolve().parents[4]
    script = root / "scripts/enterprise_audit/check_manifest_annex_c_alignment.py"
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_annex_g2_lists_every_manifest_check_id() -> None:
    lines = (_DOCS / "ANNEX_G2_CONTROL_GATE_MAPPING.md").read_text(encoding="utf-8").splitlines()
    listed = {line.split("|")[1].strip() for line in lines if line.startswith(("| ENT-", "| TEN-", "| VBN-"))}
    assert sorted({check.check_id for check in load_default_manifest()} - listed) == []


def test_annex_c_has_no_control_characters() -> None:
    data = (_DOCS / "ANNEX_C_CONTROL_MATRIX.md").read_bytes().replace(b"\r\n", b"\n")
    damaged = [number for number, line in enumerate(data.split(b"\n"), 1) if any(byte < 32 for byte in line)]
    assert damaged == []
