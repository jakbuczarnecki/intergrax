# © Artur Czarnecki. All rights reserved.

"""Invariant I-7: the PostgreSQL DSN reaches child workers through the environment, never through argv."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.qualification.dist_scale_x import (
    test_dist_scale_x_p2_l3_l4_qualification as p2_l3,
)
from tests.qualification.dist_scale_x import wl_02_hot_tenant_p3, wl_05_persistence_heavy
from tests.qualification.dist_scale_x._worker_dsn import WORKER_DSN_ENV, worker_env

_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DIR.parents[2]
_PASSWORD = "dummy-pw-9f3a1c"
_DSN = f"postgresql://dummy_user:{_PASSWORD}@dummy-host.invalid:5999/dummy_db"
_WORKERS = (
    "p2_multiprocess_worker",
    "p3_multiprocess_worker",
    "p4_multiprocess_worker",
    "p4_crash_worker",
    "p4_h_crash_recovery_worker",
    "p4_restart_worker",
)


class _FakePopen:
    calls: list[tuple[list[str], dict[str, str] | None]] = []

    def __init__(self, args: list[str], **kwargs: Any) -> None:
        self.calls.append((list(args), kwargs.get("env")))


def _assert_clean(calls: list[tuple[list[str], dict[str, str] | None]]) -> None:
    assert calls
    for argv, env in calls:
        assert "--dsn" not in argv
        for arg in argv:
            assert _DSN not in arg
            assert _PASSWORD not in arg
        assert env is not None
        assert env[WORKER_DSN_ENV] == _DSN


@pytest.fixture
def fake_popen(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], dict[str, str] | None]]:
    _FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    return _FakePopen.calls


def test_p2_worker_spawns_carry_dsn_in_env_only(fake_popen) -> None:
    wl_02_hot_tenant_p3._spawn_workers(_DSN, "s", 2, 1.0)
    p2_l3._spawn_ds_workers(dsn=_DSN, schema="s", count=2)
    _assert_clean(fake_popen)


def test_p4_worker_spawns_carry_dsn_in_env_only(fake_popen, tmp_path: Path) -> None:
    wl_05_persistence_heavy._spawn_workers(
        dsn=_DSN,
        schema="s",
        gate_db=tmp_path / "g.db",
        stop_file=tmp_path / "stop",
        metrics_dir=tmp_path,
        phase_file=tmp_path / "phase",
    )
    _assert_clean(fake_popen)


def test_worker_env_does_not_mutate_the_base_mapping() -> None:
    base = {"A": "1"}
    env = worker_env(_DSN, base)
    assert env == {"A": "1", WORKER_DSN_ENV: _DSN}
    assert base == {"A": "1"}


def test_no_worker_or_caller_passes_a_dsn_flag() -> None:
    for path in sorted(_DIR.glob("*.py")):
        if path.name == Path(__file__).name:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in ("--dsn", "dsn"):
                if node.value == "--dsn":
                    pytest.fail(f"{path.name}:{node.lineno} still uses a --dsn argument")


_ARGV = {
    "p2_multiprocess_worker": ["--schema", "s"],
    "p3_multiprocess_worker": ["--schema", "s", "--effect-db", "e.db"],
    "p4_multiprocess_worker": [
        "--schema",
        "s",
        "--tenant-id",
        "t",
        "--stop-file",
        "x",
        "--metrics-file",
        "m",
        "--gate-db",
        "g",
    ],
    "p4_crash_worker": [
        "--schema",
        "s",
        "--tenant-id",
        "t",
        "--boundary",
        "G-01",
        "--sync-file",
        "x",
        "--state-file",
        "y",
    ],
    "p4_h_crash_recovery_worker": ["--schema", "s", "--mode", "write", "--sync-file", "x", "--state-file", "y"],
    "p4_restart_worker": ["--schema", "s", "--mode", "write", "--out", "o"],
}


@pytest.mark.parametrize("module", _WORKERS)
def test_worker_fails_closed_without_dsn_and_does_not_echo_values(
    module: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib

    mod = importlib.import_module(f"tests.qualification.dist_scale_x.{module}")
    monkeypatch.delenv(WORKER_DSN_ENV, raising=False)
    monkeypatch.setattr(sys, "argv", [module, *_ARGV[module]])
    with pytest.raises(SystemExit) as excinfo:
        mod.main()
    message = str(excinfo.value)
    assert WORKER_DSN_ENV in message
    assert _PASSWORD not in message
    captured = capsys.readouterr()
    assert _PASSWORD not in captured.out + captured.err
