# © Artur Czarnecki. All rights reserved.

"""``Task`` is constructible when ``runtime.task.task`` is the only module imported."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.unit
def test_task_constructs_from_a_clean_interpreter() -> None:
    code = "from intergrax.runtime.task.task import Task\nTask(tenant_id='t1', user_id='u1', message='m')\n"

    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
