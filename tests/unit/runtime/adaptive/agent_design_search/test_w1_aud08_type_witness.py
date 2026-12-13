# © Artur Czarnecki. All rights reserved.

"""AUD-08 executable witness: the T-IGX-135-A write set is pyright-clean or explicitly baselined.

Test modules (W1 witnesses) must have zero pyright errors. The product write set
(`intergrax/runtime/adaptive/agent_design_search/` and `intergrax/contracts/evaluation_contracts.py`) carries a
recorded baseline of pre-existing errors per file (typing-only, from later waves: promotion bridge, selection);
the baseline may shrink but must not grow, and a new file may not appear with errors. The counts come from the parsed
pyright JSON summary, never from output text.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

_REPO_ROOT = Path(__file__).resolve().parents[5]

W1_TYPED_WITNESS_MODULES = (
    "tests/unit/runtime/adaptive/agent_design_search/test_w1_audit_witnesses.py",
    "tests/unit/runtime/adaptive/agent_design_search/test_w1_gap_closure.py",
    "tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py",
    "tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py",
    "tests/integration/runtime/adaptive/agent_design_search/test_w1_section_530_witnesses.py",
    "tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py",
)
PRODUCT_WRITE_SET = (
    "intergrax/runtime/adaptive/agent_design_search",
    "intergrax/contracts/evaluation_contracts.py",
)
# Pre-existing product pyright errors at the AHS-W1-01 hardening base (total 11). May shrink, must not grow.
PRODUCT_ERROR_BASELINE = {
    "intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py": 8,
    "intergrax/contracts/evaluation_contracts.py": 1,
    "intergrax/runtime/adaptive/agent_design_search/candidate_selection.py": 1,
    "intergrax/runtime/adaptive/agent_design_search/search_controller.py": 1,
}


def parse_error_counts(payload: str, root: Path) -> Counter[str]:
    """Per-file error counts from pyright `--outputjson`; the summary must agree with the diagnostics."""
    data = json.loads(payload)
    counts: Counter[str] = Counter()
    for diag in data["generalDiagnostics"]:
        if diag["severity"] == "error":
            counts[Path(diag["file"]).resolve().relative_to(root.resolve()).as_posix()] += 1
    assert data["summary"]["errorCount"] == sum(counts.values())
    return counts


def exceeds_baseline(counts: Counter[str], baseline: dict[str, int]) -> list[str]:
    return sorted(f"{path}: {n} > {baseline.get(path, 0)}" for path, n in counts.items() if n > baseline.get(path, 0))


def _run_pyright(targets: tuple[str, ...]) -> Counter[str]:
    proc = subprocess.run(
        ["uv", "run", "--offline", "pyright", "--outputjson", *targets],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if not proc.stdout.lstrip().startswith("{"):
        pytest.skip(f"pyright unavailable offline: {proc.stderr.strip()[:200]}")
    return parse_error_counts(proc.stdout, _REPO_ROOT)


def test_aud08_w1_witness_modules_exist() -> None:
    assert [p for p in W1_TYPED_WITNESS_MODULES if not (_REPO_ROOT / p).is_file()] == []
    assert [p for p in PRODUCT_ERROR_BASELINE if not (_REPO_ROOT / p).is_file()] == []


def test_aud08_w1_witness_modules_have_zero_pyright_errors() -> None:
    assert dict(_run_pyright(W1_TYPED_WITNESS_MODULES)) == {}


def test_aud08_product_write_set_does_not_exceed_recorded_baseline() -> None:
    counts = _run_pyright(PRODUCT_WRITE_SET)
    assert exceeds_baseline(counts, PRODUCT_ERROR_BASELINE) == []
    assert sum(counts.values()) <= sum(PRODUCT_ERROR_BASELINE.values())


def _payload(errors: list[str]) -> str:
    return json.dumps(
        {
            "generalDiagnostics": [{"file": str(_REPO_ROOT / p), "severity": "error"} for p in errors],
            "summary": {"errorCount": len(errors)},
        }
    )


def test_aud08_counter_detects_growth_and_new_files() -> None:
    base = {"a.py": 1}
    assert exceeds_baseline(parse_error_counts(_payload(["a.py"]), _REPO_ROOT), base) == []
    assert exceeds_baseline(parse_error_counts(_payload(["a.py", "a.py"]), _REPO_ROOT), base) == ["a.py: 2 > 1"]
    assert exceeds_baseline(parse_error_counts(_payload(["b.py"]), _REPO_ROOT), base) == ["b.py: 1 > 0"]


def test_aud08_counter_rejects_inconsistent_summary() -> None:
    bad = json.dumps({"generalDiagnostics": [], "summary": {"errorCount": 3}})
    with pytest.raises(AssertionError):
        parse_error_counts(bad, _REPO_ROOT)
