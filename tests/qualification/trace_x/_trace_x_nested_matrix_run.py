# © Artur Czarnecki. All rights reserved.

"""Run a fixed list of TRACE-X matrix nodeids in a child pytest process and report what did not pass.

The adversarial-bundle and readiness gates used to skip unless an earlier, operator-run session had written
a manifest of passed nodeids. Their matrix tests live outside ``tests/qualification/trace_x``, so a run of that
directory never executes them. This helper runs exactly those nodeids so the gate is evidence in any run.
The child process never receives a TRACE_X_*_PASS* flag, so it records no manifest and cannot recurse.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TIMEOUT_S = 900
# Matrix rows that name a helper module without test_ prefix are collected through this importing test file.
_WRAPPERS = {
    "tests/qualification/state_x/_r4_task_checkpoint_restore_qualification_tests.py": (
        "tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py"
    ),
}


def collectable_nodeid(test_module: str, test_id: str) -> str:
    module = _WRAPPERS.get(test_module.replace("\\", "/"), test_module.replace("\\", "/"))
    return f"{module}::{test_id}"


def nodeids_not_passed(nodeids: Sequence[str]) -> list[str]:
    """Return problems; empty means every nodeid ran, none was skipped and none failed."""
    env = {k: v for k, v in os.environ.items() if not (k.startswith("TRACE_X_") and "PASS" in k)}
    with tempfile.TemporaryDirectory() as tmp:
        junit = Path(tmp) / "nested.xml"
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}", *nodeids],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            check=False,
        )
        if not junit.is_file():
            return [f"nested pytest wrote no junit (exit {completed.returncode}): {completed.stdout[-400:]}"]
        cases = ET.parse(junit).getroot().iter("testcase")
        outcome: dict[str, bool] = {}
        for case in cases:
            base = case.get("classname", "").replace(".", "/") + "::" + case.get("name", "").split("[", 1)[0]
            ok = not any(child.tag in {"failure", "error", "skipped"} for child in case)
            outcome[base] = outcome.get(base, True) and ok
    problems: list[str] = []
    for nodeid in nodeids:
        key = nodeid.replace(".py::", "::").replace("\\", "/")
        if key not in outcome:
            problems.append(f"not run: {nodeid}")
        elif not outcome[key]:
            problems.append(f"not passed: {nodeid}")
    return problems
