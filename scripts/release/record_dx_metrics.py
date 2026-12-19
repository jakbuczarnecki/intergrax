#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Write DX paydown metrics artifact (Phase DX-8.2)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from testing_support.checkpoint import child_env  # noqa: E402


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "gate", "-q", "--co-empty"],
        cwd=str(root),
        capture_output=True,
        text=True,
        env=child_env(),
    )
    gate_passed = proc.returncode == 0
    out = root / "build" / "architecture_hardening" / "dx_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "gate_passed": gate_passed,
        "author_file_count_minimal_stack": 4,
        "ttf_run_target_seconds": 60,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0 if gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
