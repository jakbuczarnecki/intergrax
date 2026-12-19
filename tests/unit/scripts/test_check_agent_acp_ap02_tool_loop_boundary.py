# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from scripts.maintenance.check_agent_acp_ap02_tool_loop_boundary import (
    references_bounded_tool_loop,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_check_agent_acp_ap02_tool_loop_boundary_passes() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "scripts" / "maintenance" / "check_agent_acp_ap02_tool_loop_boundary.py"
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "ACP-AP-02 tool loop boundary: OK" in completed.stdout


@pytest.mark.parametrize(
    "source",
    [
        "from intergrax.runtime.nexus.tools.tool_loop import run_bounded_tool_loop\n",
        "from x.tool_loop import run_bounded_tool_loop_async as loop\n",
        "tool_loop.run_bounded_tool_loop_async(state)\n",
        "run_bounded_tool_loop(state)\n",
        "loop = getattr(tool_loop, 'run_bounded_tool_loop')\n",
        "def run_bounded_tool_loop_again() -> None: ...\n",
    ],
)
def test_ap02_detects_code_reference_to_bounded_tool_loop(source: str) -> None:
    assert references_bounded_tool_loop(source)


@pytest.mark.parametrize(
    "source",
    [
        '"""Use run_bounded_tool_loop_async with a wired ContextEngine."""\n',
        "# run_bounded_tool_loop is owned by plan_context_invocation\n",
        "raise RuntimeError('wire ContextEngine and use run_bounded_tool_loop_async.')\n",
    ],
)
def test_ap02_ignores_prose_mention_of_bounded_tool_loop(source: str) -> None:
    assert not references_bounded_tool_loop(source)
