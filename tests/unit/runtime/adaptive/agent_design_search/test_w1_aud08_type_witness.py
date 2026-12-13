# © Artur Czarnecki. All rights reserved.

"""AUD-08 executable witness: the W1 ADAS test write set type-checks with zero pyright errors.

T-IGX-135-A fixed AUD-08 by type narrowing in tests ("pyright passes on the write set"). This test makes that
statement executable: it runs pyright over the W1 witness modules named in the AHS-W1-01 witness matrix.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

_REPO_ROOT = Path(__file__).resolve().parents[5]

_W1_TYPED_WITNESS_MODULES = (
    "tests/unit/runtime/adaptive/agent_design_search/test_w1_audit_witnesses.py",
    "tests/unit/runtime/adaptive/agent_design_search/test_w1_gap_closure.py",
    "tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py",
    "tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py",
    "tests/integration/runtime/adaptive/agent_design_search/test_w1_section_530_witnesses.py",
    "tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py",
)


def test_aud08_w1_witness_modules_exist() -> None:
    missing = [path for path in _W1_TYPED_WITNESS_MODULES if not (_REPO_ROOT / path).is_file()]
    assert missing == []


def test_aud08_w1_witness_modules_pass_pyright_with_zero_errors() -> None:
    proc = subprocess.run(
        ["uv", "run", "pyright", *_W1_TYPED_WITNESS_MODULES],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 errors" in proc.stdout
