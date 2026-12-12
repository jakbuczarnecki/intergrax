# © Artur Czarnecki. All rights reserved.

"""``intergrax doctor``: bounded concurrency, per-child time limit, progress, declared order (AFS-W3-22, KR-46)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pytest
from intergrax.cli import doctor

pytestmark = pytest.mark.unit

_DECLARED = [
    "maintenance/check_agent_registry_bypass.py",
    "maintenance/check_agents_no_tier3_imports.py",
    "maintenance/check_scaffold_harness_alignment.py",
    "maintenance/check_harness_no_getattr.py",
    "maintenance/check_harness_guardrail_wiring.py",
    "maintenance/check_context_engine_wiring.py",
    "maintenance/check_llm_adapter_typed_returns.py",
    "maintenance/check_llm_profile_runtime.py",
    "maintenance/check_model_catalog_coverage.py",
    "maintenance/check_tool_injection_defense.py",
    "maintenance/check_legacy_tool_plan_booleans.py",
    "maintenance/check_runtime_event_tenant_propagation.py",
    "gates/check_audit_ideal_gates.py",
    "maintenance/check_skill_selection_hook.py",
]


def _script(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / f"{name}.py"
    path.write_text(body, encoding="utf-8")
    return path


def _fake_repo(tmp_path: Path, failing: str | None = None) -> Path:
    root = tmp_path / "repo"
    for rel in _DECLARED:
        target = root / "scripts" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        code = "import sys; sys.exit(3)" if failing and rel.endswith(f"{failing}.py") else "print('ok')"
        target.write_text(code, encoding="utf-8")
    return root


def _args(root: Path, enforce: bool) -> argparse.Namespace:
    return argparse.Namespace(root=root, ci=enforce, doctor_command=None)


def test_results_keep_declared_order_whatever_finishes_first(tmp_path: Path) -> None:
    slow = _script(tmp_path, "slow", "import time; time.sleep(1.5); print('slow')")
    fast = _script(tmp_path, "fast", "print('fast')")
    specs = [doctor.CheckSpec("a_slow", slow, 30.0), doctor.CheckSpec("b_fast", fast, 30.0)]
    done: list[str] = []
    results = doctor.run_checks(specs, tmp_path, max_workers=2, progress=lambda r, _i, _n: done.append(r.name))
    assert [r.name for r in results] == ["a_slow", "b_fast"]
    assert done == ["b_fast", "a_slow"]


def test_failing_child_fails_run_doctor_when_enforced(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _fake_repo(tmp_path, failing="check_harness_no_getattr")
    code = doctor.run_doctor(_args(root, True))
    out = capsys.readouterr().out
    assert code == 1
    assert "[FAIL] harness_no_getattr:" in out
    assert out.count("[PASS]") == 13
    names = [line.split("]")[1].split(":")[0].strip() for line in out.splitlines() if line.startswith("[")]
    assert names[0] == "agent_registry_bypass" and names[-1] == "skill_selection_hook"


def test_failing_child_without_enforcement_exits_zero(tmp_path: Path) -> None:
    root = _fake_repo(tmp_path, failing="check_harness_no_getattr")
    assert doctor.run_doctor(_args(root, False)) == 0


def test_progress_is_printed_before_the_final_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _fake_repo(tmp_path)
    doctor.run_doctor(_args(root, True))
    out = capsys.readouterr().out
    assert out.count("doctor progress ") == 14
    assert out.index("doctor progress 14/14") < out.index("[PASS] agent_registry_bypass")


def test_progress_is_emitted_while_a_slower_child_still_runs(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    fast = _script(tmp_path, "fast", "print('fast')")
    waiter = _script(
        tmp_path,
        "waiter",
        f"import pathlib, sys, time\nm = pathlib.Path({str(marker)!r})\n"
        "end = time.time() + 20\n"
        "while time.time() < end and not m.exists():\n    time.sleep(0.05)\n"
        "sys.exit(0 if m.exists() else 9)\n",
    )
    specs = [doctor.CheckSpec("waiter", waiter, 60.0), doctor.CheckSpec("fast", fast, 60.0)]

    def progress(result: doctor.CheckResult, _i: int, _n: int) -> None:
        if result.name == "fast":
            marker.write_text("x", encoding="utf-8")

    results = doctor.run_checks(specs, tmp_path, max_workers=2, progress=progress)
    assert all(r.passed for r in results)


def test_timed_out_child_is_a_fail_and_its_tree_does_not_survive(tmp_path: Path) -> None:
    beat = tmp_path / "beat"
    grandchild = (
        "import pathlib, time\n"
        f"p = pathlib.Path({str(beat)!r})\n"
        "while True:\n    p.write_text(str(time.time()), encoding='utf-8')\n    time.sleep(0.1)\n"
    )
    gc_path = _script(tmp_path, "grandchild", grandchild)
    parent = _script(
        tmp_path,
        "parent",
        f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, {str(gc_path)!r}])\ntime.sleep(300)\n",
    )
    started = time.monotonic()
    (result,) = doctor.run_checks([doctor.CheckSpec("hang", parent, 3.0)], tmp_path)
    assert time.monotonic() - started < 60
    assert not result.passed
    assert "timed out after 3 s" in result.detail
    assert beat.is_file()
    time.sleep(1.0)
    last = beat.read_text(encoding="utf-8")
    time.sleep(1.0)
    assert beat.read_text(encoding="utf-8") == last


def test_start_failure_is_a_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ok = _script(tmp_path, "ok", "print('ok')")

    def boom(argv: list[str], cwd: Path, limit_s: float) -> doctor.ChildOutput:
        raise OSError("cannot start")

    monkeypatch.setattr(doctor, "_execute", boom)
    (result,) = doctor.run_checks([doctor.CheckSpec("x", ok, 5.0)], tmp_path)
    assert not result.passed
    assert "cannot start" in result.detail
