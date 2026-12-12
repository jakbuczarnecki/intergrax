#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Run CI smoke unit tests without collecting the full tests/unit tree."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from testing_support.checkpoint import child_env  # noqa: E402
from tests.unit.conftest import CI_SMOKE_DIR_PREFIXES, CI_SMOKE_FILES  # noqa: E402


def smoke_paths() -> list[str]:
    return [*CI_SMOKE_DIR_PREFIXES, *sorted(CI_SMOKE_FILES)]


def _base_command(extra: list[str]) -> list[str]:
    return [sys.executable, "-m", "pytest", *smoke_paths(), "-m", "ci_smoke", "-q", "--tb=line", *extra]


def _evidence_main(mode: str, extra: list[str]) -> int:
    """Prepush only (``IGX_PREPUSH_EVIDENCE``): reuse an identical passing run, else run and record it."""
    from scripts.governance.igx_gov import prepush_evidence as ev  # noqa: PLC0415

    store = ev.store_dir(_REPO)
    options = ev.run_options("smoke", ["-m", "ci_smoke", "-q", "--tb=line", *extra])
    fp = ev.igx_goal.fingerprint(_REPO, options)
    selectors = smoke_paths()
    if mode == "reuse":
        answer, rec = ev.decide(store, fp, selectors, extra)
        if answer == "reuse" and rec is not None:
            print(
                f"[evidence] smoke pytest: reused evidence {rec['id']} (tree {fp['tree']}); "
                f"NOT executed in this run ({len(rec['cases'])} cases passed in the recorded run)",
                flush=True,
            )
            return 0
    reason = "no matching evidence" if mode == "reuse" else "reuse disabled (--no-reuse)"
    print(f"[evidence] smoke pytest: ran ({reason})", flush=True)
    junit = store / f"pending-{os.getpid()}.xml"
    try:
        store.mkdir(parents=True, exist_ok=True)
    except OSError:
        return subprocess.call(_base_command(extra), cwd=_REPO, env=child_env())
    code = subprocess.call([*_base_command(extra), f"--junitxml={junit}"], cwd=_REPO, env=child_env())
    try:
        if code == 0 and ev.igx_goal.fingerprint(_REPO, options) == fp:  # same clean tree before and after
            rid = ev.record(store, fp, selectors, junit)
            print(f"[evidence] smoke pytest: recorded evidence {rid}" if rid else "[evidence] nothing recorded")
    finally:
        junit.unlink(missing_ok=True)
    return code


def main() -> int:
    mode = os.environ.get("IGX_PREPUSH_EVIDENCE", "")
    if mode in ("reuse", "record") and not os.environ.get("CI"):
        return _evidence_main(mode, sys.argv[1:])
    return subprocess.call(_base_command(sys.argv[1:]), cwd=_REPO, env=child_env())  # a launcher of its own list


if __name__ == "__main__":
    raise SystemExit(main())
