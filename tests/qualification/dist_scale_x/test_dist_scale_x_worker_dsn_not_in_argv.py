# © Artur Czarnecki. All rights reserved.

"""Invariant I-7: the PostgreSQL DSN reaches child workers through the environment, never through argv."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.qualification.dist_scale_x import (
    test_dist_scale_x_p2_l3_l4_qualification as p2_l3,
)
from tests.qualification.dist_scale_x import wl_02_hot_tenant_p3, wl_05_persistence_heavy, wl_07_soak_mixed_load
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


def test_wl07_worker_launch_carries_the_dsn_in_the_environment_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(WORKER_DSN_ENV, "")
    specs = wl_07_soak_mixed_load.worker_launch_specs(
        dsn=_DSN,
        queue_schema="dummy_schema",
        effect_db=tmp_path / "effects.db",
        duration=60.0,
        env={"BASE": "1"},
    )
    assert len(specs) == 2 * wl_07_soak_mixed_load.WL7_WORKERS
    queue_workers = [(argv, env) for argv, env in specs if "--effect-db" in argv]
    assert len(queue_workers) == wl_07_soak_mixed_load.WL7_WORKERS
    for argv, env in queue_workers:
        assert env[WORKER_DSN_ENV] == _DSN
    for argv, env in specs:
        assert "--dsn" not in argv
        assert all(_DSN not in arg and _PASSWORD not in arg and "dummy_user" not in arg for arg in argv)
        assert all(_PASSWORD not in value for key, value in env.items() if key != WORKER_DSN_ENV)
    celery_envs = [env for argv, env in specs if argv[0] == "celery"]
    assert celery_envs
    assert all(WORKER_DSN_ENV not in env or env[WORKER_DSN_ENV] != _DSN for env in celery_envs)


def test_worker_env_does_not_mutate_the_base_mapping() -> None:
    base = {"A": "1"}
    env = worker_env(_DSN, base)
    assert env == {"A": "1", WORKER_DSN_ENV: _DSN}
    assert base == {"A": "1"}


_SECRET_WORDS = (
    "dsn",
    "database",
    "db-url",
    "db_url",
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
    "conn",
    "uri",
    "url",
)
_SECRET_NAME = re.compile(r"(dsn|password|passwd|pwd|secret|token|conn_?str|connection|database_?url|db_?url)", re.I)
_URL_WITH_CREDENTIALS = re.compile(r"[a-z][a-z0-9+.-]*://[^/\s:@]*:[^/\s@]+@", re.I)
_DB_SCHEME = re.compile(r"(postgres(ql)?|mysql|mongodb|redis|amqp)s?(\+\w+)?://", re.I)


def _is_argv_shaped(node: ast.List | ast.Tuple) -> bool:
    """A list that looks like a child command line: an interpreter, ``-m`` or at least one ``--option``."""
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            if elt.value == "-m" or elt.value.startswith("--"):
                return True
        if isinstance(elt, ast.Attribute) and elt.attr == "executable":
            return True
        if isinstance(elt, ast.Name) and elt.id in {"_PYTHON", "PYTHON"}:
            return True
    return False


def _names_in(node: ast.AST) -> list[str]:
    found: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            found.append(sub.attr)
        elif isinstance(sub, ast.keyword) and sub.arg:
            found.append(sub.arg)
    return found


def argv_dsn_offences(source: str) -> list[str]:
    """Every way a DSN or secret can enter an argv-shaped list: any flag name, ``--flag=value``, URL, positional."""
    offences: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.List, ast.Tuple)) or not _is_argv_shaped(node):
            continue
        for elt in node.elts:
            line = elt.lineno
            for sub in ast.walk(elt):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    text = sub.value
                    if text.startswith("-") and any(w in text.lower().split("=", 1)[0] for w in _SECRET_WORDS):
                        offences.append(f"{line}: secret-like option {text.split('=', 1)[0]!r}")
                    elif text.startswith("-") and "=" in text and _SECRET_NAME.search(text):
                        offences.append(f"{line}: option with an inline value {text.split('=', 1)[0]!r}")
                    elif _DB_SCHEME.search(text) or _URL_WITH_CREDENTIALS.search(text):
                        offences.append(f"{line}: connection URL in argv")
            if any(_SECRET_NAME.search(name) for name in _names_in(elt)):
                offences.append(f"{line}: positional value derived from a secret-like name")
    return offences


def test_no_worker_or_caller_passes_a_dsn_in_argv() -> None:
    offenders: list[str] = []
    for path in sorted(_DIR.glob("*.py")):
        if path.name == Path(__file__).name:
            continue
        offenders.extend(f"{path.name}:{o}" for o in argv_dsn_offences(path.read_text(encoding="utf-8")))
    assert offenders == []


@pytest.mark.parametrize(
    "source",
    [
        'cmd = [sys.executable, "-m", "w", "--dsn", dsn]',
        'cmd = [sys.executable, "-m", "w", "--database-url", value]',
        'cmd = [sys.executable, "-m", "w", "--password", value]',
        'cmd = [sys.executable, "-m", "w", "--dsn=postgresql://u:p@h/db"]',
        'cmd = [sys.executable, "-m", "w", f"--conn={value}"]',
        'cmd = [sys.executable, "-m", "w", "postgresql://u:p@h/db"]',
        'cmd = [sys.executable, "-m", "w", "--schema", "s", dsn]',
        'cmd = [sys.executable, "-m", "w", "--schema", "s", cfg.dsn]',
        'cmd = [sys.executable, "-m", "w", "--schema", "s", f"{dsn}"]',
        'cmd = [sys.executable, "-m", "w", "--schema", "s", *dsn_args]',
        'cmd = (sys.executable, "-m", "w", "--schema", "s", str(password))',
        'cmd = ["python", "--x", "amqp://u:p@h/"]',
    ],
)
def test_guard_flags_every_seeded_dsn_in_argv(source: str) -> None:
    assert argv_dsn_offences(source) != []


@pytest.mark.parametrize(
    "source",
    [
        'cmd = [sys.executable, "-m", "w", "--schema", "s", "--tenant-id", "t"]',
        'cmd = [sys.executable, "-m", "w", "--state-file", str(state), "--sync-file", str(sync)]',
        'names = ["dsn", "schema"]',
    ],
)
def test_guard_accepts_clean_argv(source: str) -> None:
    assert argv_dsn_offences(source) == []


def test_serialised_staged_handle_carries_no_dsn() -> None:
    from dataclasses import fields

    from tests.qualification.dist_scale_x.p4_staged_persistence import (
        StagedWriteHandle,
        handle_from_json,
        handle_to_json,
    )

    names = {f.name for f in fields(StagedWriteHandle)}
    assert not {n for n in names if _SECRET_NAME.search(n)}
    handle = StagedWriteHandle(
        schema="s",
        tenant_id="t",
        task_id="task",
        run_id="run",
        attempt_id="att",
        event_id="ev",
        decision_id="d",
        decision_subject="sub",
        boundary="G-01",
    )
    raw = handle_to_json(handle)
    assert _PASSWORD not in raw
    assert "dsn" not in raw.lower()
    assert handle_from_json(raw) == handle


def test_no_credential_literal_in_dist_scale_x_sources() -> None:
    offenders = []
    for path in sorted(_DIR.glob("*.py")):
        if path.name == Path(__file__).name:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if _URL_WITH_CREDENTIALS.search(line):
                offenders.append(f"{path.name}:{number}")
    assert offenders == []


def test_without_the_environment_variable_there_is_no_dsn_and_no_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.qualification.dist_scale_x import _p2_support

    monkeypatch.delenv(WORKER_DSN_ENV, raising=False)
    assert _p2_support.resolve_pg_dsn() == ""
    assert not hasattr(_p2_support, "P2_DEFAULT_PG_DSN")

    def _no_connect(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("must not connect without a configured DSN")

    import types

    fake = types.ModuleType("psycopg")
    fake.connect = _no_connect  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg", fake)

    assert _p2_support.pg_port_open() is False
    monkeypatch.setenv(WORKER_DSN_ENV, _DSN)
    assert _p2_support.resolve_pg_dsn() == _DSN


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
