# © Artur Czarnecki. All rights reserved.

"""Test environment preflight: one environment error before the first test instead of a per-test cascade.

The root ``conftest.py`` calls :func:`run_test_environment_preflight` from ``pytest_configure``, before admission
and before any test is collected, so it runs for every launcher (bare ``pytest``, ``uv run``, gate scripts, IDE),
model, agent, campaign and host. Nothing else runs it.

Source case: a run given ``--basetemp=.tmp/session/r1/<dir>`` whose parent ``.tmp/session/r1`` did not exist.
pytest creates the basetemp itself without parents, so every test using ``tmp_path`` errored (144 errors) and the
costly run had to be repeated.

Checks (all problems are reported together as one ``pytest.UsageError``, exit 4, before the first test):

- interpreter: Python >= 3.12; working directory: exists and is readable; repository root: holds ``pyproject.toml``;
- temp root (``tempfile.gettempdir()``) is a writable directory;
- default basetemp namespace ``build/pytest`` can be created and written;
- explicit ``--basetemp``: never the repository, the working directory or one of their ancestors (pytest deletes an
  existing basetemp); a missing parent is created when it lies inside the repository (the worktree) or the temp
  root, otherwise the run stops; the parent must be writable;
- parallel isolation: an explicit ``--basetemp`` is claimed with an owner file ``<basetemp>.igx-owner`` (atomic
  ``O_CREAT | O_EXCL``, pid, process creation time, token). A second live run with the same basetemp is refused
  instead of deleting the first run's directory; a claim whose owner is dead is reclaimed. Runs without an explicit
  basetemp already get a unique ``build/pytest/<pid>-<random>`` directory (``pytest_temp_root``).
"""

from __future__ import annotations

import atexit
import json
import os
import secrets
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from testing_support.pytest_admission import _owner_is_live, process_create_time
from testing_support.pytest_temp_root import PYTEST_TEMP_NAMESPACE, explicit_cli_basetemp

MIN_PYTHON = (3, 12)
OWNER_SUFFIX = ".igx-owner"
ERROR_PREFIX = "TEST ENVIRONMENT PREFLIGHT failed"
UNREADABLE_CLAIM_GRACE_S = 30.0


class TestEnvironmentPreflightError(pytest.UsageError):
    """The test environment is not usable; no test was run."""

    __test__ = False


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _probe_writable(directory: Path) -> str | None:
    try:
        fd, name = tempfile.mkstemp(prefix=".igx-preflight-", dir=directory)
        os.close(fd)
        os.unlink(name)
    except OSError as exc:
        return f"{directory} is not writable ({exc.__class__.__name__}: {exc})"
    return None


def _ensure_dir(directory: Path, *, create: bool) -> str | None:
    if directory.is_dir():
        return _probe_writable(directory)
    if directory.exists():
        return f"{directory} exists and is not a directory"
    if not create:
        return (
            f"{directory} does not exist and is outside the repository and the temp root, so it is not created "
            "automatically; create it or choose a --basetemp inside the worktree"
        )
    try:
        directory.mkdir(parents=True, exist_ok=True)  # exist_ok: parallel executors may create it at the same time
    except OSError as exc:
        return f"cannot create {directory} ({exc.__class__.__name__}: {exc})"
    return _probe_writable(directory)


def _owner_path(basetemp: Path) -> Path:
    return basetemp.with_name(basetemp.name + OWNER_SUFFIX)


def _read_owner(path: Path) -> dict[str, object] | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _claim_is_live(path: Path, record: dict[str, object] | None) -> bool:
    if record is None:  # unreadable: possibly still being written by its creator
        try:
            return time.time() - path.stat().st_mtime <= UNREADABLE_CLAIM_GRACE_S
        except OSError:
            return False
    return _owner_is_live(record)


def _in_use(basetemp: Path, record: dict[str, object] | None) -> str:
    pid = record.get("pid") if record else "unknown"
    return (
        f"--basetemp {basetemp} is in use by a running pytest (pid {pid}); pytest would delete its directory. "
        "Give every parallel executor its own --basetemp (or omit it: each run then gets a unique "
        "build/pytest/<id> directory)"
    )


def claim_basetemp(basetemp: Path) -> tuple[Callable[[], None] | None, str | None]:
    """Claim ``basetemp`` for this process; return ``(release, None)`` or ``(None, problem)``."""
    owner = _owner_path(basetemp)
    token = secrets.token_hex(8)
    record = {"pid": os.getpid(), "create_time": process_create_time(os.getpid()), "token": token}
    for _attempt in range(2):
        try:
            fd = os.open(owner, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            existing = _read_owner(owner)
            if _claim_is_live(owner, existing):
                return None, _in_use(basetemp, existing)
            # Stale claim (owner exited). Move it aside under a unique name: only one reclaimer's rename succeeds,
            # and a claim that turned out to be fresh is put back instead of deleted.
            aside = owner.with_name(f"{owner.name}.{token}.stale")
            try:
                os.rename(owner, aside)
            except FileNotFoundError:
                continue  # another reclaimer moved it first
            except OSError as exc:
                return None, f"cannot reclaim stale claim {owner} ({exc.__class__.__name__}: {exc})"
            moved = _read_owner(aside)
            if _claim_is_live(aside, moved):
                try:
                    os.rename(aside, owner)
                except OSError:
                    pass
                return None, _in_use(basetemp, moved)
            try:
                aside.unlink()
            except OSError:
                pass
            continue
        except OSError as exc:
            return None, f"cannot claim --basetemp {basetemp} ({exc.__class__.__name__}: {exc})"
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        released = False

        def _release() -> None:
            nonlocal released
            if released:
                return
            released = True
            try:
                current = json.loads(owner.read_text(encoding="utf-8"))
                if isinstance(current, dict) and current.get("token") == token:
                    owner.unlink()
            except (OSError, ValueError):
                pass

        return _release, None
    return None, f"cannot claim --basetemp {basetemp}: another run claimed it at the same moment"


def collect_environment_problems(
    *,
    repo_root: Path,
    invocation_dir: Path,
    explicit_basetemp: str | None,
    temp_root: Path | None = None,
    python_version: tuple[int, ...] | None = None,
) -> tuple[list[str], Path | None]:
    """Check (and where safe, repair) the environment; return ``(problems, basetemp_to_claim)``."""
    problems: list[str] = []
    version = tuple(sys.version_info[:2]) if python_version is None else tuple(python_version[:2])
    if version < MIN_PYTHON:
        problems.append(
            f"interpreter {sys.executable} is Python {'.'.join(map(str, version))}; "
            f"{'.'.join(map(str, MIN_PYTHON))}+ is required (run through `uv run`)"
        )
    try:
        cwd = Path(os.getcwd())
        if not os.access(cwd, os.R_OK):
            problems.append(f"working directory {cwd} is not readable")
    except OSError as exc:
        problems.append(f"working directory is not accessible ({exc.__class__.__name__}: {exc})")
    if not (repo_root / "pyproject.toml").is_file():
        problems.append(f"repository root {repo_root} has no pyproject.toml")

    temp_root = Path(tempfile.gettempdir()) if temp_root is None else temp_root
    temp_root = temp_root.resolve()
    if not temp_root.is_dir():
        problems.append(f"temp root {temp_root} (TMP/TEMP/TMPDIR) does not exist")
    elif (temp_problem := _probe_writable(temp_root)) is not None:
        problems.append(f"temp root (TMP/TEMP/TMPDIR): {temp_problem}")

    if explicit_basetemp is None:
        problem = _ensure_dir(repo_root / PYTEST_TEMP_NAMESPACE, create=True)
        if problem:
            problems.append(problem)
        return problems, None

    if not explicit_basetemp.strip():
        problems.append("--basetemp is empty")
        return problems, None
    basetemp = Path(os.path.abspath(invocation_dir / explicit_basetemp))
    resolved_repo = repo_root.resolve()
    for protected in (resolved_repo, invocation_dir.resolve()):
        if _is_within(protected, basetemp.resolve()):
            problems.append(
                f"--basetemp {basetemp} is {protected} or one of its ancestors; pytest deletes an existing basetemp"
            )
            return problems, None
    parent = basetemp.parent
    inside_scope = _is_within(parent.resolve(), resolved_repo) or _is_within(parent.resolve(), temp_root)
    problem = _ensure_dir(parent, create=inside_scope)
    if problem:
        problems.append(f"--basetemp parent: {problem}")
        return problems, None
    if basetemp.exists() and not basetemp.is_dir():
        problems.append(f"--basetemp {basetemp} exists and is not a directory")
        return problems, None
    return problems, basetemp


def _format(problems: list[str]) -> str:
    lines = "\n".join(f"  - {p}" for p in problems)
    return f"{ERROR_PREFIX}; no test was run. Fix the environment and start the run again:\n{lines}"


def run_test_environment_preflight(config: pytest.Config, repo_root: Path) -> None:
    """Called once from the root ``pytest_configure`` before admission and before collection."""
    if hasattr(config, "workerinput"):
        return
    params = config.invocation_params
    problems, basetemp = collect_environment_problems(
        repo_root=repo_root,
        invocation_dir=Path(str(params.dir)),
        explicit_basetemp=explicit_cli_basetemp(params.args),
    )
    if problems:
        raise TestEnvironmentPreflightError(_format(problems))
    if basetemp is None:
        return
    release, problem = claim_basetemp(basetemp)
    if release is None:
        raise TestEnvironmentPreflightError(_format([problem or f"cannot claim --basetemp {basetemp}"]))
    config.add_cleanup(release)
    atexit.register(release)
