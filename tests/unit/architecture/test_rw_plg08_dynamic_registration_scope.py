# © Artur Czarnecki. All rights reserved.

"""NT-PLG-08-1 — NOT_COMPOSED reachability gate exception narrowing (FRZ-PLG-08 fact check)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts.gates import check_not_composed_reachability as gate

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_gate_probe() -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "scripts.gates.check_not_composed_reachability", "--probe"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_nt_plg_08_1_expected_domain_refusal_passes() -> None:
    result = _run_gate_probe()
    assert result.returncode == 0, result.stderr + result.stdout


def test_nt_plg_08_1_unexpected_runtime_error_fails() -> None:
    with (
        patch.object(gate, "_probe_not_composed_raises", side_effect=RuntimeError("injected")),
        patch("sys.argv", ["check_not_composed_reachability", "--probe"]),
    ):
        assert gate.main() == 1


def test_nt_plg_08_1_unexpected_assertion_error_fails() -> None:
    with (
        patch.object(gate, "_probe_not_composed_raises", side_effect=AssertionError("injected")),
        patch("sys.argv", ["check_not_composed_reachability", "--probe"]),
    ):
        assert gate.main() == 1


def test_nt_plg_08_1_successful_pass_through_fails() -> None:
    with (
        patch.object(gate, "_probe_not_composed_raises", return_value=None),
        patch("sys.argv", ["check_not_composed_reachability", "--probe"]),
    ):
        assert gate.main() == 1
