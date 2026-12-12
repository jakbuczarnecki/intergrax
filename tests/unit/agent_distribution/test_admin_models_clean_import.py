# © Artur Czarnecki. All rights reserved.

"""Entry modules of the task / agent_distribution graph import on a clean interpreter."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.unit
@pytest.mark.parametrize(
    "module",
    [
        "intergrax.agent_distribution.admin_models",
        "intergrax.agent_distribution.bounded_multi_agent_fanout",
        "intergrax.runtime.long_running.topology_recovery_snapshot",
        "intergrax.runtime.registry",
        "intergrax.runtime.task.task",
    ],
)
def test_module_imports_from_a_clean_interpreter(module: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
