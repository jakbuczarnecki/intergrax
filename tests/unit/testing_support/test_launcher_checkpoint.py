# © Artur Czarnecki. All rights reserved.

"""Formal launchers keep their directory runs: their pytest child carries the checkpoint marker.

One helper (``testing_support.checkpoint.child_env``) marks only the child environment. A direct directory run typed
by an agent is governed by the root pytest hook: one area such as ``tests/qualification/evol_x`` is allowed, a
whole tier or several areas in one run are refused unless Operator mode, CI or a checkpoint applies.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from testing_support import pytest_admission as adm
from testing_support.checkpoint import CHECKPOINT_ENV, child_env

_ROOT = Path(__file__).resolve().parents[3]


class _Stop(Exception):
    """Raised by a stub after it recorded the child environment."""


def _recorder(sink: list[dict[str, str]]) -> Any:
    def run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        sink.append(dict(kwargs["env"]))
        return subprocess.CompletedProcess(args[0] if args else [], 0, "1 tests collected, 1 passed in 0.01s", "")

    return run


def test_child_env_marks_the_child_only_and_keeps_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    monkeypatch.setenv("KEEP_ME", "1")
    merged = child_env({"EXTRA": "x"})
    assert merged[CHECKPOINT_ENV] and merged["KEEP_ME"] == "1" and merged["EXTRA"] == "x"
    assert CHECKPOINT_ENV not in os.environ  # nothing leaks into the launcher process itself
    assert child_env(base={"A": "b"}) == {"A": "b", CHECKPOINT_ENV: merged[CHECKPOINT_ENV]}
    assert CHECKPOINT_ENV == adm.CHECKPOINT_ENV


def test_enterprise_audit_wave_pytest_children_carry_the_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.enterprise_audit import qual_wave_lib as lib

    monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(lib.subprocess, "run", _recorder(seen))
    lib.pytest_collect_count(_ROOT, marker=None, paths=["tests/qualification/ent_audit_x"])
    lib.run_pytest_strict(_ROOT, marker=None, paths=["tests/qualification/ent_audit_x"], env={"ENT_AUDIT_X": "1"})
    assert len(seen) == 2
    assert all(env.get(CHECKPOINT_ENV) for env in seen)
    assert seen[1]["ENT_AUDIT_X"] == "1"


def test_independent_verification_replay_child_carries_the_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.qualification import evol_x_b6_independent_verification as b6

    monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(b6.subprocess, "run", _recorder(seen))
    b6._run_pytest_replay(["uv", "run", "pytest", "tests/qualification/evol_x"], _ROOT, {"A": "b"})
    assert seen[0].get(CHECKPOINT_ENV) and seen[0]["A"] == "b"


def test_release_metrics_pytest_child_carries_the_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.release import record_dx_metrics as dx

    monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    seen: list[dict[str, str]] = []

    def run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(dict(kwargs["env"]))
        raise _Stop

    monkeypatch.setattr(dx.subprocess, "run", run)
    with pytest.raises(_Stop):
        dx.main()
    assert seen[0].get(CHECKPOINT_ENV)


def test_ci_smoke_launcher_pytest_child_carries_the_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(_ROOT / "scripts" / "ci"))
    try:
        import run_ci_smoke_pytest as smoke
    finally:
        sys.path.remove(str(_ROOT / "scripts" / "ci"))
    monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    seen: list[dict[str, str]] = []

    def call(*args: Any, **kwargs: Any) -> int:
        seen.append(dict(kwargs["env"]))
        return 0

    monkeypatch.setattr(smoke.subprocess, "call", call)
    assert smoke.main() == 0
    assert seen[0].get(CHECKPOINT_ENV)


def _push_gate() -> Any:
    sys.path.insert(0, str(_ROOT / "scripts" / "ci"))
    try:
        import run_push_gate as gate
    finally:
        sys.path.remove(str(_ROOT / "scripts" / "ci"))
    return gate


def _stub_push_gate(gate: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run: Any) -> None:
    config = type(
        "C",
        (),
        {"profile": "fast", "diff_scoped_gates": False, "skip_uv_sync_on_push": False, "skip_env": "X"},
    )()
    monkeypatch.setattr(gate, "load_push_gate_config", lambda: config)
    monkeypatch.setattr(gate, "push_gate_skipped", lambda cfg: False)
    monkeypatch.setattr(gate, "_read_stdin", lambda from_hook: "")
    monkeypatch.setattr(gate, "development_ranges", lambda repo, updates: [])
    monkeypatch.setattr(gate, "file_exchange_error", lambda repo, ranges: None)
    monkeypatch.setattr(gate, "lock_path", lambda repo, shared: tmp_path / "gate.lock")
    monkeypatch.setattr(gate, "acquire_lock", lambda path, owner: None)
    monkeypatch.setattr(gate, "release_lock", lambda path, owner: None)
    monkeypatch.setattr(gate.subprocess, "run", run)


@pytest.mark.parametrize("prior", [None, "operator-value"])
def test_push_gate_child_carries_the_checkpoint_and_the_process_is_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prior: str | None
) -> None:
    gate = _push_gate()
    if prior is None:
        monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    else:
        monkeypatch.setenv(CHECKPOINT_ENV, prior)
    during: list[str | None] = []

    def run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        during.append(kwargs["env"].get(CHECKPOINT_ENV))
        return subprocess.CompletedProcess(args[0], 0)

    _stub_push_gate(gate, monkeypatch, tmp_path, run)
    assert gate.main([]) == 0
    assert during and during[0]  # set for the child
    assert os.environ.get(CHECKPOINT_ENV) == prior  # the process environment is as before

    def boom(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise _Stop

    monkeypatch.setattr(gate.subprocess, "run", boom)
    with pytest.raises(_Stop):
        gate.main([])
    assert os.environ.get(CHECKPOINT_ENV) == prior  # also after an exception


def test_direct_qualification_area_run_by_an_agent_follows_the_documented_policy() -> None:
    assert adm.heavy_run_reason(["tests/qualification/evol_x"], "", _ROOT, _ROOT, {}) is None  # one area: allowed
    assert adm.heavy_run_reason(["tests/qualification/evol_x/adapters"], "", _ROOT, _ROOT, {}) is None  # a leaf dir
    area = ["tests/qualification/evol_x", "tests/qualification/ebh_5"]
    assert adm.heavy_run_reason(area, "", _ROOT, _ROOT, {})  # two areas in one run: refused for an agent
    assert adm.heavy_run_reason(["tests/qualification"], "", _ROOT, _ROOT, {})  # a whole tier: refused
    for env in ({CHECKPOINT_ENV: "launcher"}, {adm.HEAVY_ENV: "1"}, {"CI": "true"}):
        assert adm.heavy_run_reason(area, "", _ROOT, _ROOT, env) is None, env  # launcher, Operator, CI
    assert adm.heavy_run_reason(area, "", _ROOT, _ROOT, child_env(base={})) is None
