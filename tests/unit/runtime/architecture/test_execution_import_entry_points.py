# © Artur Czarnecki. All rights reserved.

"""Each entry point must import cleanly in a fresh interpreter (no import cycles)."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.mark.parametrize(
    "module",
    [
        "intergrax.runtime.execution.child",
        "intergrax.runtime.cancellation.coordinator",
        "intergrax.llm_adapters",
        "intergrax.agent_distribution.admin_models",
        "intergrax.runtime.task.task",
        "intergrax.runtime.hooks",
        "intergrax.runtime.kernel",
        "intergrax.runtime.events",
        "intergrax.agents.authoring.patterns",
    ],
)
def test_module_imports_in_clean_interpreter(module: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
