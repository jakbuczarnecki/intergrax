# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Post-freeze policy gate: the held-path guard (NT-FRZ-10-1, T-IGX-052-I amendment A1)."""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from scripts.governance.held_paths import HELD_FILES, HELD_PREFIXES

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_MODULE = "scripts.governance.verify_held_path_freeze"
_QUAL = "docs/project/maintainers/qualification"
_RECORD = f"{_QUAL}/arch_freeze_program/held_path_freeze.v1.json"
_LADDER = f"{_QUAL}/ARCH_FREEZE_SHA_LADDER.md"
_DECISION = f"{_QUAL}/arch_freeze_program/operator_decisions/G2.md"
_PROTOCOL = f"{_QUAL}/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md"
_HELD = "intergrax/engine.py"
_REFERENCES = ("adr", "review", "approval", "recertification")
_ZERO = "0" * 40


def _env(tmp: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    empty = tmp / "empty.gitconfig"
    empty.touch()
    env.update(
        GIT_CONFIG_GLOBAL=str(empty),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="fixture",
        GIT_AUTHOR_EMAIL="fixture@example.invalid",
        GIT_COMMITTER_NAME="fixture",
        GIT_COMMITTER_EMAIL="fixture@example.invalid",
    )
    return env


def _record(g2: str | None, *, phase: str = "FREEZE_HOLD", exceptions: list[Any] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": "held_path_freeze.v1",
        "status": "INACTIVE" if g2 is None else "ACTIVE",
        "g2_sha": g2,
        "history": [] if g2 is None else [{"operator_decision": _DECISION}],
        "exceptions": exceptions or [],
    }
    if g2 is not None:
        record["phase"] = phase
    return record


class _Repo:
    """A repository whose first commit is G2; activation is a later docs commit."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.env = _env(tmp)
        self.root = tmp / "repo"
        self.write(_HELD, "VALUE = 1\n")
        self.write("intergrax/other.py", "OTHER = 1\n")
        self.write(_PROTOCOL, "protocol\n")
        self.write(_DECISION, "decision\n")
        for name in _REFERENCES:
            self.write(f"docs/exceptions/{name}.md", f"{name}\n")
        self.set_record(_record(None))
        self.set_ladder("NOT SET")
        self.git("init", "-q")
        self.g2 = self.commit()

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True, text=True, env=self.env
        )
        return done.stdout.strip()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "fixture")
        return self.git("rev-parse", "HEAD")

    def set_record(self, record: Any) -> None:
        self.write(_RECORD, record if isinstance(record, str) else json.dumps(record, indent=1) + "\n")

    def set_ladder(self, value: str) -> None:
        self.write(_LADDER, f"| Field | SHA | Status |\n| --- | --- | --- |\n| G2 | {value} | fixture |\n")

    def activate(self, *, phase: str = "FREEZE_HOLD", exceptions: list[Any] | None = None) -> str:
        self.set_ladder(self.g2)
        self.set_record(_record(self.g2, phase=phase, exceptions=exceptions))
        return self.commit()

    def blob(self, rel: str) -> str:
        return self.git("rev-parse", f"HEAD:{rel}")

    def run(self, *args: str, root: Path | None = None) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-m", _MODULE, "--repo-root", str(root or self.root), "--head", "HEAD", *args]
        return subprocess.run(command, cwd=_ROOT, capture_output=True, text=True, env=self.env)

    def snapshot(self) -> dict[str, bytes]:
        return {
            path.relative_to(self.root).as_posix(): path.read_bytes() for path in self.root.rglob("*") if path.is_file()
        }


@pytest.fixture
def repo(tmp_path: Path) -> _Repo:
    return _Repo(tmp_path)


def _assert_exit(done: subprocess.CompletedProcess[str], code: int, needle: str = "") -> None:
    assert done.returncode == code, done.stdout + done.stderr
    assert needle in done.stdout, done.stdout + done.stderr


def _exception(repo: _Repo, *paths: tuple[str, str], number: int = 1, **overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": f"HPX-{number:04d}",
        "paths": [{"path": path, "result": result} for path, result in paths],
        "change_class": "C",
        **{name: f"docs/exceptions/{name}.md" for name in _REFERENCES},
        "base_sha": repo.g2,
    }
    record.update(overrides)
    return record


def test_nt_frz_10_1_held_change_without_exception_is_denied(repo: _Repo) -> None:
    repo.activate()
    repo.write(_HELD, "VALUE = 2\n")
    repo.commit()
    done = repo.run()
    assert done.returncode == 1, done.stdout + done.stderr
    assert _HELD in done.stdout


def test_unchanged_held_paths_pass(repo: _Repo) -> None:
    repo.activate()
    _assert_exit(repo.run(), 0)


@pytest.mark.parametrize("kind", ["added", "deleted", "mode", "moved_out"])
def test_held_change_kinds_are_denied(repo: _Repo, kind: str) -> None:
    repo.activate()
    path = _HELD
    if kind == "added":
        path = "intergrax/new.py"
        repo.write(path, "NEW = 1\n")
    elif kind == "deleted":
        (repo.root / path).unlink()
    elif kind == "moved_out":
        repo.git("mv", path, "docs/engine.py")
    if kind == "mode":
        repo.git("update-index", "--chmod=+x", path)
        repo.git("commit", "-q", "-m", "fixture")
    else:
        repo.commit()
    _assert_exit(repo.run(), 1, path)


def test_protocol_document_edit_is_denied(repo: _Repo) -> None:
    repo.activate()
    repo.write(_PROTOCOL, "protocol changed\n")
    repo.commit()
    _assert_exit(repo.run(), 1, _PROTOCOL)


@pytest.mark.parametrize("path", [f"{prefix}added.txt" for prefix in HELD_PREFIXES] + list(HELD_FILES[:2]))
def test_each_held_prefix_is_denied(repo: _Repo, path: str) -> None:
    repo.activate()
    repo.write(path, "added\n")
    repo.commit()
    _assert_exit(repo.run(), 1, path)


def test_unheld_changes_pass(repo: _Repo) -> None:
    repo.activate()
    for path in ("docs/note.md", "tests/unit/test_note.py", "governance/tickets/T-X.md"):
        repo.write(path, "note\n")
    repo.commit()
    _assert_exit(repo.run(), 0)


def test_uncommitted_change_is_ignored(repo: _Repo) -> None:
    repo.activate()
    repo.write(_HELD, "VALUE = 2\n")
    repo.git("add", "-A")
    repo.write("intergrax/untracked.py", "NEW = 1\n")
    _assert_exit(repo.run(), 0)


def test_inactive_record_passes_with_notice(repo: _Repo) -> None:
    repo.write(_HELD, "VALUE = 2\n")
    repo.commit()
    _assert_exit(repo.run(), 0, "INACTIVE")


@pytest.mark.parametrize(
    "shape",
    ["not_json", "duplicate_key", "unknown_field", "inactive_with_sha", "short_sha", "bad_exception", "missing"],
)
def test_malformed_record_is_an_error(repo: _Repo, shape: str) -> None:
    record = _record(None)
    if shape == "unknown_field":
        record["extra"] = 1
    elif shape == "inactive_with_sha":
        record["g2_sha"] = repo.g2
    elif shape == "short_sha":
        record = _record(repo.g2[:12])
    elif shape == "bad_exception":
        # Shape is checked in every status, also while the record is inactive.
        record["exceptions"] = [_exception(repo, ("intergrax/*.py", "deleted"))]
    if shape == "missing":
        (repo.root / _RECORD).unlink()
    elif shape == "not_json":
        repo.set_record("not json\n")
    elif shape == "duplicate_key":
        repo.set_record(json.dumps(record)[:-1] + ', "status": "INACTIVE"}\n')
    else:
        repo.set_record(record)
    repo.commit()
    _assert_exit(repo.run(), 2)


@pytest.mark.parametrize(
    "override",
    [
        {"id": "HPX-1"},
        {"id": "HPX-0001\n"},
        {"change_class": "D"},
        {"base_sha": "abc"},
        {"adr": "docs/../adr.md"},
        {"paths": []},
        {"paths": [{"path": "intergrax/", "result": "deleted"}]},
        {"paths": [{"path": _HELD, "result": "deleted"}, {"path": _HELD, "result": "deleted"}]},
    ],
)
def test_malformed_exception_is_an_error(repo: _Repo, override: dict[str, Any]) -> None:
    repo.activate(phase="POST_FREEZE", exceptions=[_exception(repo, (_HELD, "deleted"), **override)])
    _assert_exit(repo.run(), 2)


def test_duplicate_exception_id_is_an_error(repo: _Repo) -> None:
    entry = _exception(repo, (_HELD, "deleted"))
    repo.activate(exceptions=[entry, entry])
    _assert_exit(repo.run(), 2, "HPX-0001")


def test_ladder_mismatch_is_an_error(repo: _Repo) -> None:
    repo.activate()
    repo.set_ladder(_ZERO)
    repo.commit()
    _assert_exit(repo.run(), 2, "ladder")


def test_non_ancestor_g2_is_an_error(repo: _Repo) -> None:
    tree = repo.git("rev-parse", "HEAD^{tree}")
    repo.g2 = repo.git("commit-tree", tree, "-m", "unrelated")
    repo.activate()
    _assert_exit(repo.run(), 2, "ancestor")


def test_missing_decision_file_is_an_error(repo: _Repo) -> None:
    repo.activate()
    (repo.root / _DECISION).unlink()
    repo.commit()
    _assert_exit(repo.run(), 2, "operator_decision")


def test_git_failure_is_an_error(repo: _Repo, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    # A dangling .git file stops discovery here, so basetemp inside a checkout cannot leak the parent repo.
    (plain / ".git").write_text("gitdir: missing-gitdir\n", encoding="utf-8")
    _assert_exit(repo.run(root=plain), 2)


def test_shallow_history_is_an_error(repo: _Repo, tmp_path: Path) -> None:
    repo.activate()
    shallow = tmp_path / "shallow"
    repo.git("clone", "-q", "--depth", "1", repo.root.as_uri(), str(shallow))
    _assert_exit(repo.run(root=shallow), 2, "shallow")


def test_empty_held_set_is_an_error(repo: _Repo) -> None:
    repo.activate()
    guard = importlib.import_module(_MODULE)
    verdict = guard.check_held_path_freeze(repo.root, "HEAD", guard.HeldSet(prefixes=(), files=()))
    assert verdict.exit_code == 2, verdict.lines


@pytest.mark.parametrize("kind", ["deactivation", "silent_repin", "dropped_history", "delete_and_recreate"])
def test_record_tampering_is_denied(repo: _Repo, kind: str) -> None:
    later = repo.activate()
    if kind == "deactivation":
        repo.set_record(_record(None))
        repo.set_ladder("NOT SET")
    elif kind == "silent_repin":
        repo.set_record(_record(later))
        repo.set_ladder(later)
    elif kind == "dropped_history":
        record = _record(repo.g2)
        record["history"] = [{"operator_decision": f"{_DECISION}.other"}]
        repo.write(f"{_DECISION}.other", "decision\n")
        repo.set_record(record)
    else:
        (repo.root / _RECORD).unlink()
        repo.commit()
        repo.set_record(_record(None))
    repo.commit()
    _assert_exit(repo.run(), 2, "tamper")


def test_repin_with_appended_entry_passes(repo: _Repo) -> None:
    later = repo.activate()
    record = _record(later)
    record["history"] = [{"operator_decision": _DECISION}, {"operator_decision": _DECISION}]
    repo.set_record(record)
    repo.set_ladder(later)
    repo.commit()
    _assert_exit(repo.run(), 0)


def _changed_with_exception(repo: _Repo, *, phase: str = "POST_FREEZE", **overrides: Any) -> None:
    repo.activate(phase=phase)
    repo.write(_HELD, "VALUE = 2\n")
    repo.commit()
    entry = _exception(repo, (_HELD, repo.blob(_HELD)), **overrides)
    repo.set_record(_record(repo.g2, phase=phase, exceptions=[entry]))
    repo.commit()


def test_valid_exception_covers_the_change(repo: _Repo) -> None:
    _changed_with_exception(repo)
    _assert_exit(repo.run(), 0, "HPX-0001")


@pytest.mark.parametrize(
    "override",
    [
        {"paths": [{"path": _HELD, "result": _ZERO}]},
        {"paths": [{"path": "intergrax/other.py", "result": "deleted"}]},
        *({name: "docs/exceptions/absent.md"} for name in _REFERENCES),
    ],
)
def test_defective_exception_covers_nothing(repo: _Repo, override: dict[str, Any]) -> None:
    _changed_with_exception(repo, **override)
    _assert_exit(repo.run(), 1, _HELD)


def test_further_change_after_exception_is_denied(repo: _Repo) -> None:
    _changed_with_exception(repo)
    repo.write(_HELD, "VALUE = 3\n")
    repo.commit()
    _assert_exit(repo.run(), 1, _HELD)


def test_last_record_governs(repo: _Repo) -> None:
    repo.activate(phase="POST_FREEZE")
    repo.write(_HELD, "VALUE = 2\n")
    repo.commit()
    good = _exception(repo, (_HELD, repo.blob(_HELD)))
    stale = _exception(repo, (_HELD, "deleted"), number=2)
    repo.set_record(_record(repo.g2, phase="POST_FREEZE", exceptions=[good, stale]))
    repo.commit()
    _assert_exit(repo.run(), 1, _HELD)


def test_deletion_is_covered_by_deleted(repo: _Repo) -> None:
    repo.activate(phase="POST_FREEZE", exceptions=[_exception(repo, (_HELD, "deleted"))])
    (repo.root / _HELD).unlink()
    repo.commit()
    _assert_exit(repo.run(), 0)


@pytest.mark.parametrize("path", [_HELD, "intergrax/tool.py"])
def test_exception_never_covers_a_mode_change(repo: _Repo, path: str) -> None:
    repo.activate(phase="POST_FREEZE")
    if path != _HELD:
        repo.write(path, "TOOL = 1\n")
    repo.git("add", "-A")
    repo.git("update-index", "--chmod=+x", path)
    repo.git("commit", "-q", "-m", "fixture")
    entry = _exception(repo, (path, repo.blob(path)))
    repo.set_record(_record(repo.g2, phase="POST_FREEZE", exceptions=[entry]))
    repo.git("add", _RECORD)
    repo.git("commit", "-q", "-m", "fixture")
    _assert_exit(repo.run(), 1, path)


def test_unknown_base_sha_is_an_error(repo: _Repo) -> None:
    _changed_with_exception(repo, base_sha=_ZERO)
    _assert_exit(repo.run(), 2, "base_sha")


def test_exception_is_ignored_in_freeze_hold(repo: _Repo) -> None:
    _changed_with_exception(repo, phase="FREEZE_HOLD")
    _assert_exit(repo.run(), 1, _HELD)


@pytest.mark.parametrize(("case", "code"), [("changed", 1), ("covered", 1), ("unchanged", 3), ("inactive", 2)])
def test_rehearsal_never_exits_zero(repo: _Repo, case: str, code: int) -> None:
    record = _record(None if case == "inactive" else repo.g2, phase="POST_FREEZE")
    record["history"] = []
    if case in ("changed", "covered"):
        repo.write(_HELD, "VALUE = 2\n")
        repo.commit()
    if case == "covered":
        record["exceptions"] = [_exception(repo, (_HELD, repo.blob(_HELD)))]
    # The committed record is inactive and the ladder is NOT SET: a rehearsal reads neither.
    local = repo.tmp / "rehearsal.json"
    local.write_text(json.dumps(record), encoding="utf-8")
    done = repo.run("--rehearsal-record", str(local))
    _assert_exit(done, code, _HELD if code == 1 else "")


def test_run_writes_nothing(repo: _Repo) -> None:
    _changed_with_exception(repo, paths=[{"path": _HELD, "result": _ZERO}])
    before = repo.snapshot()
    _assert_exit(repo.run(), 1, _HELD)
    assert repo.snapshot() == before


def test_committed_record_is_active_and_structurally_valid() -> None:
    """Structure only: a G2 re-pin edits the record and the ladder, never this test."""
    record = json.loads((_ROOT / _RECORD).read_text(encoding="utf-8"))
    assert set(record) == {"schema_version", "status", "phase", "g2_sha", "history", "exceptions"}
    assert record["schema_version"] == "held_path_freeze.v1"
    assert record["status"] == "ACTIVE"
    assert record["phase"] == "POST_FREEZE"
    assert re.fullmatch(r"[0-9a-f]{40}", record["g2_sha"])
    assert record["history"]
    decisions = f"{_QUAL}/arch_freeze_program/operator_decisions/"
    for entry in record["history"]:
        assert set(entry) == {"operator_decision"}
        assert entry["operator_decision"].startswith(decisions)
        assert (_ROOT / entry["operator_decision"]).is_file()
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", record["g2_sha"], "HEAD"], cwd=_ROOT, capture_output=True, check=False
    )
    assert ancestor.returncode == 0, "g2_sha must be an ancestor of HEAD"
    ladder = (_ROOT / _LADDER).read_text(encoding="utf-8")
    rows = [[cell.strip() for cell in line.split("|")] for line in ladder.splitlines()]
    assert [row[2].strip("`* ") for row in rows if len(row) > 3 and row[1] == "G2"] == [record["g2_sha"]]
    exceptions = record["exceptions"]
    assert isinstance(exceptions, list) and exceptions
    assert len({item["id"] for item in exceptions}) == len(exceptions)
    for item in exceptions:
        assert set(item) == {"id", "paths", "change_class", "base_sha", *_REFERENCES}
        assert re.fullmatch(r"HPX-[0-9]{4}", item["id"])
        assert item["change_class"] in {"A", "B", "C"}
        assert re.fullmatch(r"[0-9a-f]{40}", item["base_sha"])
        base = subprocess.run(
            ["git", "merge-base", "--is-ancestor", item["base_sha"], "HEAD"],
            cwd=_ROOT,
            capture_output=True,
            check=False,
        )
        assert base.returncode == 0, "base_sha must be an ancestor of HEAD"
        assert item["paths"]
        assert len({entry["path"] for entry in item["paths"]}) == len(item["paths"])
        for entry in item["paths"]:
            assert set(entry) == {"path", "result"}
            assert entry["path"] in HELD_FILES or entry["path"].startswith(HELD_PREFIXES), entry["path"]
            assert re.fullmatch(r"[0-9a-f]{40}|deleted", entry["result"])
    for item in exceptions:
        references = [item[name] for name in _REFERENCES]
        assert len(set(references)) == len(_REFERENCES), references
        for reference in references:
            assert (_ROOT / reference).is_file(), f"{item['id']}: missing reference file {reference}"
