# © Artur Czarnecki. All rights reserved.
"""Worktree lifecycle: inventory, safe reclaim and disk admission (stdlib only; shared by hooks and ``igx_gov``).

One ownership model, the one of ``igx_git_scope`` (``<git common dir>/igx-owners`` claims, native ``agent-<id>``
worktrees), widened with the desktop session registry (``claude-code-sessions/*/*/local_<uuid>.json``: ``cwd``,
``lastActivityAt``, ``isArchived``). Nothing here is a second registry; it reads those records and writes only a
reclaim ledger (``<git common dir>/igx-worktree-ledger.jsonl``).

A worktree is removed only when every proof holds, otherwise it stays and the run continues (never a gate):

* ownership is determined (claim, native name or registry session); undetermined ownership is never removed
  unless the Operator passes ``--include-unowned`` for a worktree under ``<parent>/_wt/<repo>/`` that idled 48 h;
* it is not the main checkout, not on ``development``/``main``, not locked, no rebase/merge in progress;
* no session of another owner was active in it within the activity window (6 h, ``IGX_WT_ACTIVE_HOURS``);
* its tree is clean (ignored files such as ``.venv`` do not count) and nothing was left unpublished;
* the package is integrated: HEAD is an ancestor of ``origin/development``, or a MERGED PR into ``development``
  contains HEAD (squash merge), and no open PR is stacked on the branch;
* required evidence (``.tmp/proof``, ``.tmp/session``, ``.tmp/evidence``) is archived to ``<wt-base>/_evidence``.

Removal is plain ``git worktree remove`` (no ``--force``); only when Windows leaves read-only ignored files behind
is the already proven directory cleared. Runs are idempotent, serialized by a lock file and re-verify each
worktree right before removing it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

PROTECTED_BRANCHES = ("development", "main")
BASE_REF = "origin/development"
EVIDENCE_DIRS = (".tmp/proof", ".tmp/session", ".tmp/evidence")
EVIDENCE_CAP = 256 * 1024 * 1024
UNOWNED_IDLE_HOURS = 48.0
LOCK_STALE_S = 900
EVAL_WORKERS = 8
GIB = 1024**3


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def active_window_s() -> float:
    return _env_float("IGX_WT_ACTIVE_HOURS", 6.0) * 3600


def min_free_bytes() -> float:
    return _env_float("IGX_WT_MIN_FREE_GB", 12.0) * GIB


def warn_free_bytes() -> float:
    return _env_float("IGX_WT_WARN_FREE_GB", 25.0) * GIB


def key(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def run_git(cwd: str | Path, *args: str, timeout: int = 180) -> tuple[int, str]:
    try:
        done = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""
    return done.returncode, done.stdout.strip()


def free_bytes(path: str | Path) -> int:
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def tree_size(path: str | Path) -> int:
    total, stack = 0, [str(path)]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def human(size: float) -> str:
    return f"{size / GIB:.2f} GiB" if size >= GIB / 4 else f"{size / 1024**2:.1f} MiB"


def session_roots(env: dict[str, str] | None = None) -> list[Path]:
    env = dict(os.environ) if env is None else env
    roots: list[Path] = []
    if appdata := env.get("APPDATA"):
        roots.append(Path(appdata) / "Claude" / "claude-code-sessions")
    if local := env.get("LOCALAPPDATA"):
        roots.extend(Path(local, "ClaudeDesktopProfiles").glob("*/desktop/claude-code-sessions"))
    return [r for r in roots if r.is_dir()]


def load_registry(roots: list[Path]) -> list[dict]:
    """Desktop session records that carry a working directory."""
    records: list[dict] = []
    for root in roots:
        for file in root.glob("*/*/local_*.json"):
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("cwd"):
                records.append(data)
    return records


def _inside(child: str, parent: str) -> bool:
    return child == parent or child.startswith(parent.rstrip("\\/") + os.sep)


@dataclass
class Entry:
    path: str
    head: str = ""
    branch: str = ""
    locked: bool = False
    prunable: bool = False
    is_main: bool = False
    kind: str = ""  # main | native | claimed | registry | layout | foreign
    owner_session: str = ""
    owner_agent: str = ""
    owner_label: str = ""
    idle_s: float = 0.0
    pr: str = ""
    dirty: bool = False
    unpublished: int = 0
    integrated: str = ""
    evidence_files: int = 0
    size: int = 0
    blockers: list[str] = field(default_factory=list)
    scope_match: bool = True

    @property
    def key(self) -> str:
        return key(self.path)

    @property
    def removable(self) -> bool:
        return not self.blockers

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "branch": self.branch or "(detached)",
            "head": self.head[:9],
            "kind": self.kind,
            "owner": self.owner_label or "unknown",
            "pr": self.pr or "none",
            "dirty": self.dirty,
            "unpublished_commits": self.unpublished,
            "integrated": self.integrated or "no",
            "idle_hours": round(self.idle_s / 3600, 1),
            "size_bytes": self.size,
            "removable": self.removable,
            "blockers": list(self.blockers),
        }


class Repo:
    def __init__(self, directory: str | Path, *, now: float | None = None, registry: list[dict] | None = None) -> None:
        self.now = time.time() if now is None else now
        code, out = run_git(directory, "rev-parse", "--path-format=absolute", "--git-common-dir")
        self.ok = code == 0 and bool(out)
        self.common = Path(out) if self.ok else Path(".")
        self.main = self.common.parent
        self.wt_base = self.main.parent / "_wt" / self.main.name
        self._registry = registry
        self._prs: list[dict] | None = None
        self._claims: dict[str, dict] | None = None

    # -- records ---------------------------------------------------------------------------------------------
    @property
    def registry(self) -> list[dict]:
        if self._registry is None:
            self._registry = load_registry(session_roots())
        return self._registry

    @property
    def claims(self) -> dict[str, dict]:
        if self._claims is None:
            self._claims = {}
            for file in (self.common / "igx-owners").glob("*.json"):
                try:
                    data = json.loads(file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(data, dict) and data.get("kind") and data.get("name"):
                    self._claims[f"{data['kind']}:{data['name']}"] = data
        return self._claims

    def prs(self) -> list[dict]:
        if self._prs is None:
            self._prs = []
            try:
                done = subprocess.run(  # noqa: S603
                    [
                        "gh",
                        "pr",
                        "list",
                        "--state",
                        "all",
                        "--limit",
                        "1000",
                        "--json",  # noqa: S607
                        "number,state,headRefName,headRefOid,baseRefName",
                    ],
                    cwd=str(self.main),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                    timeout=120,
                )
                if done.returncode == 0:
                    self._prs = [p for p in json.loads(done.stdout or "[]") if isinstance(p, dict)]
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self._prs = []
        return self._prs

    def session_record(self, cli_session: str) -> dict | None:
        return next((r for r in self.registry if cli_session and r.get("cliSessionId") == cli_session), None)

    def session_idle_s(self, record: dict | None) -> float | None:
        if not record:
            return None
        stamp = record.get("lastActivityAt") or record.get("lastTurnEdgeAt") or record.get("createdAt")
        try:
            return max(0.0, self.now - float(stamp) / 1000)
        except (TypeError, ValueError):
            return None

    # -- inventory -------------------------------------------------------------------------------------------
    def worktrees(self) -> list[Entry]:
        _, out = run_git(self.main, "worktree", "list", "--porcelain")
        entries: list[Entry] = []
        current: Entry | None = None
        for line in out.splitlines():
            if line.startswith("worktree "):
                current = Entry(path=line[len("worktree ") :].strip())
                entries.append(current)
            elif current is None:
                continue
            elif line.startswith("HEAD "):
                current.head = line[5:].strip()
            elif line.startswith("branch "):
                current.branch = line[len("branch ") :].strip().removeprefix("refs/heads/")
            elif line == "locked" or line.startswith("locked "):
                current.locked = True
            elif line == "prunable" or line.startswith("prunable "):
                current.prunable = True
        for entry in entries:
            entry.is_main = entry.key == key(self.main)
        return entries

    def classify(self, entry: Entry) -> None:
        """Fill ``kind`` and the owner fields from claims, native naming and the session registry."""
        path = Path(entry.path)
        if entry.is_main:
            entry.kind, entry.owner_label = "main", "main checkout"
            return
        claim = self.claims.get(f"worktree:{entry.key}")
        match = _native_match(path)
        if claim:
            entry.kind = "claimed"
            entry.owner_session, entry.owner_agent = str(claim.get("session") or ""), str(claim.get("agent") or "")
            entry.owner_label = f"session {entry.owner_session[:8]}" + (
                f"/agent {entry.owner_agent[:8]}" if entry.owner_agent else ""
            )
        elif match:
            entry.kind, entry.owner_agent = "native", match
            entry.owner_label = f"claude-native agent-{match[:8]}"
        else:
            records = [r for r in self.registry if _inside(key(r.get("cwd", "")), entry.key)]
            if records:
                latest = min(
                    records, key=lambda r: self.session_idle_s(r) if self.session_idle_s(r) is not None else 1e18
                )
                entry.kind = "registry"
                entry.owner_session = str(latest.get("cliSessionId") or "")
                entry.owner_label = f"desktop {str(latest.get('sessionId', ''))[:14]}"
            elif _inside(entry.key, key(self.wt_base)):
                entry.kind, entry.owner_label = "layout", ""
            else:
                entry.kind, entry.owner_label = "foreign", ""

    def activity(self, entry: Entry, me_session: str, me_agent: str) -> str:
        """Reason the worktree counts as in use by someone else, else ''. Own-session signals are ignored."""
        window = active_window_s()
        mine = bool(me_session) and entry.owner_session == me_session
        if entry.kind == "native" and me_agent and entry.owner_agent == me_agent:
            mine = True
        newest = _newest_mtime(entry)
        entry.idle_s = max(0.0, self.now - newest) if newest else 0.0
        if mine:
            return ""
        for record in self.registry:
            if _inside(key(record.get("cwd", "")), entry.key) and not record.get("isArchived"):
                idle = self.session_idle_s(record)
                if idle is not None and idle < window and record.get("cliSessionId") != me_session:
                    return f"session {str(record.get('sessionId', ''))[:14]} active {idle / 60:.0f} min ago"
        if entry.owner_session and entry.owner_session != me_session:
            owner = self.session_record(entry.owner_session)
            idle = self.session_idle_s(owner)
            if owner and not owner.get("isArchived") and idle is not None and idle < window:
                return f"owner session active {idle / 60:.0f} min ago"
        if newest and self.now - newest < window:
            return f"files changed {(self.now - newest) / 60:.0f} min ago"
        return ""

    # -- proofs ----------------------------------------------------------------------------------------------
    def integration(self, entry: Entry) -> tuple[str, list[str]]:
        head = entry.head
        if not head:
            return "", ["no-head"]
        if run_git(self.main, "merge-base", "--is-ancestor", head, BASE_REF)[0] == 0:
            return f"ancestor of {BASE_REF}", []
        blockers: list[str] = []
        proof = ""
        for pr in self.prs():
            if pr.get("headRefName") != entry.branch or not entry.branch:
                continue
            entry.pr = f"#{pr.get('number')} {pr.get('state')}"
            oid = str(pr.get("headRefOid") or "")
            contains = oid == head or (oid and run_git(self.main, "merge-base", "--is-ancestor", head, oid)[0] == 0)
            if pr.get("state") == "MERGED" and pr.get("baseRefName") == "development" and contains:
                proof = f"PR #{pr.get('number')} merged into development (squash-safe)"
        for pr in self.prs():
            if entry.branch and pr.get("baseRefName") == entry.branch and pr.get("state") == "OPEN":
                blockers.append(f"dependent-pr #{pr.get('number')} is stacked on this branch")
        if not proof:
            blockers.append("not-integrated" + ("" if self.prs() else " (no PR data; gh unavailable?)"))
        return proof, blockers

    def dependent_branches(self, entry: Entry, others: list[Entry]) -> list[str]:
        """Other unintegrated worktrees whose history contains this HEAD (stacked work). One git call per entry."""
        code, out = run_git(
            self.main, "for-each-ref", "--contains", entry.head, "--format=%(refname:short)", "refs/heads"
        )
        containing = set(out.split()) if code == 0 else set()
        found = []
        for other in others:
            if other.key == entry.key or other.is_main or not other.head or other.head == entry.head:
                continue
            if other.integrated:
                continue
            if other.branch:
                if other.branch in containing:
                    found.append(other.branch)
            elif run_git(self.main, "merge-base", "--is-ancestor", entry.head, other.head)[0] == 0:
                found.append(other.head[:9])
        return found

    def evaluate(
        self,
        entry: Entry,
        others: list[Entry],
        *,
        me_session: str = "",
        me_agent: str = "",
        include_unowned: bool = False,
        cwd: str = "",
    ) -> Entry:  # noqa: C901
        self.classify(entry)
        b = entry.blockers
        if entry.is_main:
            b.append("main-checkout")
            return entry
        if entry.branch in PROTECTED_BRANCHES:
            b.append("protected-branch")
        if entry.locked:
            b.append("locked")
        if entry.prunable:
            b.append("directory missing (registration pruned by git worktree prune)")
            return entry
        if entry.kind in ("layout", "foreign"):
            if not (include_unowned and entry.kind == "layout"):
                b.append("ownership-undetermined (never auto-removed)")
            else:
                entry.owner_label = "unowned (operator override)"
        if cwd and _inside(key(cwd), entry.key):
            b.append("caller-inside")
        if reason := self.activity(entry, me_session, me_agent):
            b.append(f"active: {reason}")
        elif entry.kind in ("layout",) and entry.idle_s < UNOWNED_IDLE_HOURS * 3600:
            b.append("unowned-not-idle-48h")
        gitdir = _gitdir(entry)
        for marker in ("rebase-merge", "rebase-apply", "MERGE_HEAD", "CHERRY_PICK_HEAD", "BISECT_LOG"):
            if gitdir and (gitdir / marker).exists():
                b.append(f"operation-in-progress ({marker})")
                break
        code, status = run_git(entry.path, "status", "--porcelain=v1", "--untracked-files=normal")
        entry.dirty = code != 0 or bool(status)
        if entry.dirty:
            b.append("uncommitted-changes" if code == 0 else "status-unreadable")
        code, count = run_git(entry.path, "rev-list", "--count", "HEAD", "--not", "--remotes")
        entry.unpublished = int(count) if code == 0 and count.isdigit() else -1
        entry.integrated, int_blockers = self.integration(entry)
        b.extend(int_blockers)
        if not entry.integrated and entry.unpublished != 0:
            b.append(f"unpublished-commits ({entry.unpublished})")
        if entry.integrated and (deps := self.dependent_branches(entry, others)):
            b.append(f"dependent-branch {deps[0]}")
        entry.evidence_files = sum(_count_files(Path(entry.path, rel)) for rel in EVIDENCE_DIRS)
        if entry.evidence_files and sum(tree_size(Path(entry.path, r)) for r in EVIDENCE_DIRS) > EVIDENCE_CAP:
            b.append("evidence-too-large-to-archive")
        return entry


def _native_match(path: Path) -> str:
    import re

    match = re.match(r"^(?:worktree-)?agent-([0-9a-f]+)$", path.name)
    return match.group(1) if match and path.parent.name == "worktrees" else ""


def _gitdir(entry: Entry) -> Path | None:
    pointer = Path(entry.path, ".git")
    try:
        text = pointer.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return Path(text[len("gitdir:") :].strip()) if text.startswith("gitdir:") else None


def _newest_mtime(entry: Entry) -> float:
    candidates: list[Path] = [Path(entry.path)]
    if gitdir := _gitdir(entry):
        candidates += [gitdir / "HEAD", gitdir / "index", gitdir / "logs" / "HEAD"]
    with contextlib.suppress(OSError):
        candidates += [Path(e.path) for e in os.scandir(entry.path) if e.name != ".git"]
    newest = 0.0
    for item in candidates:
        with contextlib.suppress(OSError):
            newest = max(newest, item.stat().st_mtime)
    return newest


def _count_files(path: Path) -> int:
    return sum(len(files) for _, _, files in os.walk(path)) if path.is_dir() else 0


# -- lock, ledger, removal ---------------------------------------------------------------------------------------
@contextlib.contextmanager
def reclaim_lock(repo: Repo):
    """Cross-process lock; yields False (skip, never wait) when another run holds it."""
    lock = repo.common / "igx-owners" / "reclaim.lock"
    lock.parent.mkdir(exist_ok=True)
    held = False
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time()}".encode())
            os.close(fd)
            held = True
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > LOCK_STALE_S:
                    lock.unlink()
                    continue
            break
        except OSError:
            break
    try:
        yield held
    finally:
        if held:
            with contextlib.suppress(OSError):
                lock.unlink()


def ledger(repo: Repo, **fields: object) -> None:
    line = json.dumps({"at": datetime.now(UTC).isoformat(timespec="seconds"), **fields})
    with contextlib.suppress(OSError), (repo.common / "igx-worktree-ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _clear_readonly(func, target, _exc) -> None:  # noqa: ANN001
    with contextlib.suppress(OSError):
        os.chmod(target, stat.S_IWRITE)
        func(target)


def _rmtree(path: Path) -> None:
    kwargs = {"onexc": _clear_readonly} if sys.version_info >= (3, 12) else {"onerror": _clear_readonly}
    shutil.rmtree(path, **kwargs)  # type: ignore[arg-type]


def archive_evidence(repo: Repo, entry: Entry) -> str | None:
    """Copy evidence directories to ``<wt-base>/_evidence``; None on success, else the failure."""
    if not entry.evidence_files:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = repo.wt_base / "_evidence" / f"{Path(entry.path).name}-{stamp}"
    try:
        for rel in EVIDENCE_DIRS:
            src = Path(entry.path, rel)
            if src.is_dir():
                shutil.copytree(src, dest / rel.replace("/", "_"))
        copied = _count_files(dest)
    except (OSError, shutil.Error) as exc:
        return f"evidence-archive-failed: {exc}"
    return None if copied >= entry.evidence_files else "evidence-archive-incomplete"


def remove_entry(repo: Repo, entry: Entry, others: list[Entry], **ctx: object) -> tuple[bool, str]:
    """Re-verify, archive evidence, remove the worktree, then its integrated branch and scratch. (done, note)."""
    fresh = Entry(
        path=entry.path, head=_head(entry.path), branch=entry.branch, locked=entry.locked, is_main=entry.is_main
    )
    fresh.head = fresh.head or entry.head
    repo.evaluate(fresh, others, **ctx)  # type: ignore[arg-type]
    if fresh.blockers:
        return False, "; ".join(fresh.blockers)
    main_key = key(repo.main)
    if fresh.key == main_key or _inside(main_key, fresh.key):
        return False, "refused: path contains the main checkout"
    if err := archive_evidence(repo, fresh):
        return False, err
    ledger(repo, event="intent", path=fresh.path, branch=fresh.branch, head=fresh.head, proof=fresh.integrated)
    before = free_bytes(repo.main)
    code, _ = run_git(repo.main, "worktree", "remove", fresh.path)
    if code != 0 and Path(fresh.path).exists():
        # Read-only ignored files (Windows venv/caches); the tree was proven clean and integrated above.
        again = Entry(path=fresh.path, head=fresh.head, branch=fresh.branch)
        repo.evaluate(again, others, **ctx)  # type: ignore[arg-type]
        if again.blockers:
            return False, "remove-failed; " + "; ".join(again.blockers)
        _rmtree(Path(fresh.path))
    run_git(repo.main, "worktree", "prune")
    if Path(fresh.path).exists():
        return False, "remove-failed (directory still present; retried next run)"
    scratch = repo.wt_base / "_scratch" / Path(fresh.path).name
    if scratch.is_dir():
        _rmtree(scratch)
    if (
        fresh.branch
        and fresh.branch not in PROTECTED_BRANCHES
        and fresh.integrated
        and not _checked_out(repo, fresh.branch)
    ):
        run_git(repo.main, "branch", "-D", fresh.branch)
    for kind, name in (("worktree", fresh.key), ("branch", fresh.branch)):
        record = repo.claims.get(f"{kind}:{name}")
        if record:
            _drop_claim(repo, kind, name)
    freed = max(0, free_bytes(repo.main) - before)
    ledger(repo, event="removed", path=fresh.path, branch=fresh.branch, freed_bytes=freed, proof=fresh.integrated)
    return True, f"freed {human(freed)}"


def _drop_claim(repo: Repo, kind: str, name: str) -> None:
    import hashlib

    digest = hashlib.sha256(f"{kind}:{name}".encode()).hexdigest()[:32]
    with contextlib.suppress(OSError):
        (repo.common / "igx-owners" / f"{digest}.json").unlink()


def _checked_out(repo: Repo, branch: str) -> bool:
    return any(e.branch == branch for e in repo.worktrees())


def _head(path: str) -> str:
    return run_git(path, "rev-parse", "HEAD")[1]


def leftovers(repo: Repo) -> list[Path]:
    """Unregistered directories of worktrees the ledger recorded as removing (interrupted removal)."""
    registered = {e.key for e in repo.worktrees()}
    ledger_file = repo.common / "igx-worktree-ledger.jsonl"
    seen: set[str] = set()
    try:
        for line in ledger_file.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError):
                row = json.loads(line)
                if row.get("event") == "intent" and row.get("path"):
                    seen.add(row["path"])
    except OSError:
        return []
    return [Path(p) for p in seen if Path(p).is_dir() and key(p) not in registered and key(p) != key(repo.main)]


# -- operations --------------------------------------------------------------------------------------------------
def select(entries: list[Entry], scope: str, *, session: str, agent: str, branch: str, include_unowned: bool) -> None:
    for entry in entries:
        entry.scope_match = _in_scope(entry, scope, session, agent, branch, include_unowned)


def _in_scope(entry: Entry, scope: str, session: str, agent: str, branch: str, include_unowned: bool) -> bool:
    if entry.is_main:
        return False
    if scope == "all":
        return True
    if scope == "merged":
        return bool(branch) and entry.branch == branch
    if agent:
        return entry.owner_agent == agent
    return bool(session) and entry.owner_session == session


def inventory(
    repo: Repo,
    *,
    with_size: bool = True,
    me_session: str = "",
    me_agent: str = "",
    include_unowned: bool = False,
    cwd: str = "",
    only: Callable[[Entry], bool] | None = None,
) -> list[Entry]:
    """Evaluate worktrees (all, or only those `only` accepts after the cheap ownership step) in parallel."""
    entries = repo.worktrees()
    for entry in entries:
        repo.classify(entry)

    def work(entry: Entry) -> None:
        repo.evaluate(
            entry, entries, me_session=me_session, me_agent=me_agent, include_unowned=include_unowned, cwd=cwd
        )
        if with_size and not entry.prunable and Path(entry.path).is_dir():
            entry.size = tree_size(entry.path)

    chosen = [e for e in entries if only is None or only(e)]
    if chosen:
        repo.prs()  # fetch once before the workers share it
    with ThreadPoolExecutor(max_workers=EVAL_WORKERS) as pool:
        list(pool.map(work, chosen))
    return entries


def reclaim(
    repo: Repo,
    *,
    scope: str = "session",
    session: str = "",
    agent: str = "",
    branch: str = "",
    include_unowned: bool = False,
    dry_run: bool = False,
    cwd: str = "",
) -> dict:
    """Remove every in-scope worktree whose removal is proven safe; report the rest. Never raises for safety."""
    result: dict = {"removed": [], "kept": [], "freed_bytes": 0, "skipped": "", "pruned": False, "leftovers": []}
    if not repo.ok:
        result["skipped"] = "not a git repository"
        return result
    with reclaim_lock(repo) as held:
        if not held:
            result["skipped"] = "another reclaim run holds the lock"
            return result
        if not dry_run:
            run_git(repo.main, "worktree", "prune", "--expire", "1.day.ago")
            result["pruned"] = True
        entries = inventory(
            repo,
            with_size=True,
            me_session=session,
            me_agent=agent,
            include_unowned=include_unowned,
            cwd=cwd,
            only=lambda e: _in_scope(e, scope, session, agent, branch, include_unowned),
        )
        select(entries, scope, session=session, agent=agent, branch=branch, include_unowned=include_unowned)
        before = free_bytes(repo.main)
        for entry in entries:
            if not entry.scope_match or entry.prunable:
                continue
            if not entry.removable:
                result["kept"].append({"path": entry.path, "reasons": list(entry.blockers)})
                continue
            if dry_run:
                result["removed"].append({"path": entry.path, "bytes": entry.size, "note": "dry-run"})
                result["freed_bytes"] += entry.size
                continue
            try:
                done, note = remove_entry(
                    repo, entry, entries, me_session=session, me_agent=agent, include_unowned=include_unowned, cwd=cwd
                )
            except Exception as exc:  # noqa: BLE001 - cleanup never blocks delivery
                done, note = False, f"error: {exc}"
            if done:
                result["removed"].append({"path": entry.path, "bytes": entry.size, "note": note})
                result["freed_bytes"] += entry.size
            else:
                result["kept"].append({"path": entry.path, "reasons": [note]})
        if not dry_run:
            for stray in leftovers(repo):
                with contextlib.suppress(OSError):
                    size = tree_size(stray)
                    _rmtree(stray)
                    result["leftovers"].append({"path": str(stray), "bytes": size})
                    result["freed_bytes"] += size
            result["disk_freed_bytes"] = max(0, free_bytes(repo.main) - before)
    return result


def admission(repo: Repo) -> tuple[bool, str]:
    free = free_bytes(repo.wt_base if repo.ok else Path.cwd())
    if free < min_free_bytes():
        return False, (
            f"only {human(free)} free (limit {human(min_free_bytes())}): no new worktree. Release space: "
            "uv run python -m scripts.governance.igx_gov worktrees reclaim --scope all"
        )
    note = " (low; run the reclaim)" if free < warn_free_bytes() else ""
    return True, f"{human(free)} free{note}"


# -- CLI ---------------------------------------------------------------------------------------------------------
def _print_inventory(repo: Repo, entries: list[Entry], as_json: bool) -> None:
    rows = [e.as_dict() for e in entries]
    reclaimable = sum(e.size for e in entries if e.removable and not e.is_main)
    if as_json:
        print(
            json.dumps(
                {"worktrees": rows, "reclaimable_bytes": reclaimable, "free_bytes": free_bytes(repo.main)}, indent=2
            )
        )
        return
    for e in entries:
        flag = "REMOVABLE" if e.removable else "keep"
        print(f"[{flag}] {e.path}  {e.branch or '(detached ' + e.head[:9] + ')'}  {human(e.size)}")
        print(
            f"    owner={e.owner_label or 'UNKNOWN'} kind={e.kind} pr={e.pr or 'none'} dirty={e.dirty} "
            f"unpublished={e.unpublished} integrated={e.integrated or 'no'} idle={e.idle_s / 3600:.1f}h"
        )
        if e.blockers:
            print("    blocked by: " + "; ".join(e.blockers))
    removable = [e for e in entries if e.removable and not e.is_main]
    print(
        f"worktrees: {len(entries)}, safely removable: {len(removable)}, potentially reclaimed: {human(reclaimable)}, "
        f"free now: {human(free_bytes(repo.main))}"
    )


def _print_result(result: dict, quiet: bool, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2))
        return
    if quiet and not result["removed"] and not result["kept"]:
        return
    for item in result["removed"]:
        print(f"[REMOVED] {item['path']} ({human(item['bytes'])}) {item['note']}")
    for item in result["kept"]:
        print(f"[KEPT] {item['path']}: {'; '.join(item['reasons'])}")
    for item in result["leftovers"]:
        print(f"[LEFTOVER REMOVED] {item['path']} ({human(item['bytes'])})")
    if result["skipped"]:
        print(f"[SKIP] {result['skipped']}")
    print(f"reclaimed: {human(result['freed_bytes'])}; kept: {len(result['kept'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov worktrees", description="Worktree lifecycle management")
    sub = parser.add_subparsers(dest="cmd", required=True)
    inv = sub.add_parser("inventory", help="dry run: owner, PR, local changes, removability, reclaimable space")
    inv.add_argument("--json", action="store_true")
    inv.add_argument("--no-size", action="store_true")
    inv.add_argument("--include-unowned", action="store_true")
    rec = sub.add_parser("reclaim", help="remove proven-safe, integrated worktrees")
    rec.add_argument("--scope", choices=("session", "merged", "all"), default="all")
    rec.add_argument("--session", default=os.environ.get("CLAUDE_CODE_SESSION_ID", ""))
    rec.add_argument("--agent", default="")
    rec.add_argument("--branch", default="")
    rec.add_argument("--include-unowned", action="store_true", help="Operator only: idle unowned _wt worktrees")
    rec.add_argument("--dry-run", action="store_true")
    rec.add_argument("--quiet", action="store_true")
    rec.add_argument("--json", action="store_true")
    rec.add_argument("--delay-s", type=float, default=0.0, help=argparse.SUPPRESS)
    sub.add_parser("space", help="free disk space against the limit; exit 1 when below")
    sub.add_parser("admit", help="exit 1 when a new worktree must not be created (low disk)")
    args = parser.parse_args(argv)
    repo = Repo(os.getcwd())
    if not repo.ok:
        print("[SKIP] not inside a git repository", file=sys.stderr)
        return 0 if args.cmd == "reclaim" else 1
    if args.cmd in ("space", "admit"):
        ok, message = admission(repo)
        print(("[OK] " if ok else "[LOW DISK] ") + message)
        return 0 if ok else 1
    if args.cmd == "inventory":
        entries = inventory(repo, with_size=not args.no_size, include_unowned=args.include_unowned, cwd=os.getcwd())
        _print_inventory(repo, entries, args.json)
        return 0
    if args.delay_s > 0:
        time.sleep(min(args.delay_s, 60))
    try:
        result = reclaim(
            repo,
            scope=args.scope,
            session=args.session,
            agent=args.agent,
            branch=args.branch,
            include_unowned=args.include_unowned,
            dry_run=args.dry_run,
            cwd=os.getcwd(),
        )
    except Exception as exc:  # noqa: BLE001 - cleanup never blocks delivery
        print(f"[SKIP] reclaim failed safely: {exc}", file=sys.stderr)
        return 0
    _print_result(result, args.quiet, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
