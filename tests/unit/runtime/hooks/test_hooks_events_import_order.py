# © Artur Czarnecki. All rights reserved.

"""Hooks, events and the tool invoker must import as the first module of a fresh process."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "module",
    [
        "intergrax.runtime.hooks.hook_context",
        "intergrax.runtime.nexus.tools.invoker",
        "intergrax.runtime.events.payloads.platform_families",
    ],
)
def test_module_imports_in_fresh_interpreter(module: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
