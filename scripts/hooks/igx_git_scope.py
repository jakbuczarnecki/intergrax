# © Artur Czarnecki. All rights reserved.
"""Ownership check for git operations that discard work or remove a worktree or branch (F41).

The permission rules allow ``restore``, ``checkout``, ``switch``, ``branch`` and ``worktree remove``; this module,
called by ``igx_bash_guard``, narrows them to the caller's own resources. It returns ``("", "")`` (no opinion),
``("ask", why)`` for the main checkout or ``("deny", why)`` for a resource whose ownership cannot be proven.

A linked worktree is the caller's own when it is the session's project directory, the caller's native worktree
(``agent-<agent_id>``), the unlocked native worktree of one of this session's subagents, or one recorded for this
session when ``git worktree add`` ran (``<git common dir>/igx-owners``). A branch is own when it was recorded the
same way or is the branch of such a native worktree. These are local controls, not identity proof.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

PROTECTED_BRANCHES = ("development", "main")
_DEFER = " Leave it in place and continue the task."
_DYNAMIC = re.compile(r"[$`*?]|__IGX_SUBST__")
_NATIVE = re.compile(r"^(?:worktree-)?agent-([0-9a-f]+)$")
_VALUE_OPTS = {"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--config-env"}

Verdict = tuple[str, str]
PASS: Verdict = ("", "")


def _git(cwd: str, *args: str) -> str | None:
    try:
        done = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=cwd or None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _path(raw: str, cwd: str) -> str:
    if os.name == "nt":
        raw = re.sub(r"^/([A-Za-z])(?=/|$)", r"\1:", raw)
    path = Path(raw)
    return str(path if path.is_absolute() else Path(cwd or ".") / path)


def _key(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


class Repo:
    """The repository around one directory: its worktree root, admin dirs and ownership records."""

    def __init__(self, directory: str) -> None:
        out = _git(directory, "rev-parse", "--path-format=absolute", "--show-toplevel", "--git-dir", "--git-common-dir")
        lines = out.splitlines() if out else []
        self.ok = len(lines) == 3
        self.top, self.git_dir, self.common = lines if self.ok else ("", "", "")
        self.is_main = self.ok and _key(self.git_dir) == _key(self.common)

    def worktrees(self) -> dict[str, bool]:
        """Registered worktree path key -> locked."""
        found: dict[str, bool] = {}
        current = ""
        for line in (_git(self.top, "worktree", "list", "--porcelain") or "").splitlines():
            if line.startswith("worktree "):
                current = _key(line[len("worktree ") :])
                found[current] = False
            elif line == "locked" or line.startswith("locked "):
                found[current] = True
        return found

    def _record(self, kind: str, name: str) -> Path:
        digest = hashlib.sha256(f"{kind}:{name}".encode()).hexdigest()[:32]
        return Path(self.common) / "igx-owners" / f"{digest}.json"

    def claim(self, kind: str, name: str, caller: Caller) -> None:
        record = self._record(kind, name)
        record.parent.mkdir(exist_ok=True)
        owner = {"kind": kind, "name": name, "session": caller.session, "agent": caller.agent}
        record.write_text(json.dumps(owner), encoding="utf-8")

    def claimed(self, kind: str, name: str, caller: Caller) -> bool:
        try:
            owner = json.loads(self._record(kind, name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        same_session = bool(caller.session) and owner.get("session") == caller.session
        # The session's top level also owns what its subagents created; a subagent owns only its own.
        return same_session and (not caller.agent or owner.get("agent") == caller.agent)


class Caller:
    def __init__(self, data: Mapping[str, object], project: str) -> None:
        self.session = str(data.get("session_id") or "")
        self.agent = str(data.get("agent_id") or "")
        self.transcript = str(data.get("transcript_path") or "")
        self.project = project

    def native(self, name: str) -> bool:
        """True when ``name`` is the caller's native worktree or branch, or one of its own subagents'."""
        match = _NATIVE.match(name)
        if not match:
            return False
        if self.agent:
            return match.group(1) == self.agent
        if not self.transcript.endswith(".jsonl"):
            return False
        return Path(self.transcript[: -len(".jsonl")], "subagents", f"agent-{match.group(1)}.jsonl").is_file()

    def owns_worktree(self, repo: Repo, top: str) -> bool:
        key = _key(top)
        locked = repo.worktrees().get(key, False)
        name = Path(top).name
        if self.native(name) and Path(top).parent.name == "worktrees":
            return bool(self.agent) or not locked
        if locked:
            return False
        if not self.agent and self.project and key == _key(self.project):
            return True
        return repo.claimed("worktree", key, self)


def _preserved(repo: Repo, commit: str, dropped: str) -> bool:
    """True when ``commit`` stays reachable from a ref other than ``dropped``."""
    refs = _git(repo.top, "for-each-ref", "--format=%(refname)", f"--contains={commit}")
    return any(ref != dropped for ref in (refs or "").splitlines())


def _flags(args: list[str]) -> tuple[set[str], list[str]]:
    """Option names (short clusters split) and positionals before ``--``."""
    options: set[str] = set()
    positional: list[str] = []
    for arg in args:
        if arg == "--":
            break
        if arg.startswith("--"):
            options.add(arg.split("=", 1)[0])
        elif arg.startswith("-") and len(arg) > 1:
            options.update(f"-{letter}" for letter in arg[1:])
        else:
            positional.append(arg)
    return options, positional


def _low_disk(repo: Repo) -> str:
    """Denial text when free space is below the worktree limit; empty otherwise or on error."""
    try:
        import igx_worktree_lifecycle as lifecycle  # noqa: PLC0415

        ok, message = lifecycle.admission(lifecycle.Repo(repo.top))
    except Exception:  # noqa: BLE001 - a broken probe never blocks delivery
        return ""
    return "" if ok else f"Worktree creation is limited: {message}"


def _worktree(repo: Repo, args: list[str], target: str, caller: Caller) -> Verdict:
    if not args:
        return PASS
    action, rest = args[0], args[1:]
    options, positional = _flags(rest)
    if action == "add":
        if low := _low_disk(repo):
            return "deny", low
        values = {"-b", "-B", "--reason"}
        branch = next((rest[i + 1] for i, a in enumerate(rest[:-1]) if a in ("-b", "-B")), "")
        paths = [a for i, a in enumerate(rest) if not a.startswith("-") and (i == 0 or rest[i - 1] not in values)]
        if paths and not _DYNAMIC.search(paths[0]):
            path = Path(_path(paths[0], target))
            if not path.exists() or (path.is_dir() and not any(path.iterdir())):
                repo.claim("worktree", _key(path), caller)
                name = branch or ("" if "--detach" in options or len(paths) > 1 else path.name)
                if (
                    name
                    and not _DYNAMIC.search(name)
                    and _git(repo.top, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}") is None
                ):
                    repo.claim("branch", name, caller)
        return PASS
    if action != "remove":
        return PASS
    if len(positional) != 1 or _DYNAMIC.search(positional[0]):
        return "deny", "git worktree remove needs one literal worktree path." + _DEFER
    path = _path(positional[0], target)
    registered = repo.worktrees()
    if _key(path) not in registered:
        return "deny", f"{positional[0]} is not a registered worktree path; use the full literal path." + _DEFER
    if _key(path) == _key(Path(repo.common).parent):
        return "deny", "The main checkout is never removed."
    if registered[_key(path)] or not caller.owns_worktree(repo, path):
        return "deny", f"{Path(path).name} is locked or not proven to be yours." + _DEFER
    if options & {"--force", "-f"}:
        head = _git(path, "rev-parse", "HEAD")
        if head is None or not _preserved(repo, head, ""):
            return "deny", "Forced removal would lose commits no branch holds; create a branch first." + _DEFER
    return PASS


def _branch(repo: Repo, args: list[str], caller: Caller) -> Verdict:
    options, names = _flags(args)
    delete = bool(options & {"-d", "-D", "--delete"})
    forced = bool(options & {"-D", "-f", "-M", "-C", "--force"})
    if not delete and not forced:
        if options & {"-m", "--move"} and any(n in PROTECTED_BRANCHES for n in names[:-1]):
            return "deny", "Protected branches are not renamed."
        if not options and 1 <= len(names) <= 2 and not _DYNAMIC.search(names[0]):
            if _git(repo.top, "rev-parse", "--verify", "--quiet", f"refs/heads/{names[0]}") is None:
                repo.claim("branch", names[0], caller)
        return PASS
    if not names or any(_DYNAMIC.search(n) for n in names):
        return "deny", "Deleting or forcing a branch needs literal branch names." + _DEFER
    targets = names if delete else names[:1]
    if any(n in PROTECTED_BRANCHES for n in targets):
        return "deny", "Protected branches are not deleted or forced."
    if not forced:
        return PASS  # git itself refuses to delete an unmerged branch
    for name in targets:
        if not (repo.claimed("branch", name, caller) or caller.native(name)):
            return "deny", f"Branch {name} is not proven to be yours." + _DEFER
        tip = _git(repo.top, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}")
        if tip and not _preserved(repo, tip, f"refs/heads/{name}"):
            return "deny", f"Branch {name} holds commits found nowhere else; push it first." + _DEFER
    return PASS


def _checkout(repo: Repo, sub: str, args: list[str], target: str, caller: Caller) -> Verdict:
    options, positional = _flags(args)
    if sub == "restore":
        destructive = not (options & {"--staged", "-S"}) or bool(options & {"--worktree", "-W"})
    elif sub == "switch":
        destructive = bool(options & {"-f", "-C", "--force", "--discard-changes", "--force-create"})
    else:
        destructive = (
            "--" in args
            or bool(options & {"-f", "-B", "-p", "--force", "--patch", "--ours", "--theirs"})
            or any(Path(_path(p, target)).exists() for p in positional)
        )
    if repo.is_main:
        plain = sub != "restore" and not options and "--" not in args and positional == ["development"]
        if plain or (sub == "switch" and not destructive and not options):
            return PASS
        return "ask", "This changes the main checkout (detach, new branch or discard); use your own worktree."
    if destructive and not caller.owns_worktree(repo, repo.top):
        return "deny", f"git {sub} would discard work in a worktree not proven to be yours." + _DEFER
    if options & {"-b", "-c", "--create", "--orphan"} or (sub != "restore" and options & {"-B", "-C"}):
        created = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-b", "-c", "-B", "-C", "--create")), "")
        if created and not _DYNAMIC.search(created):
            if _git(repo.top, "rev-parse", "--verify", "--quiet", f"refs/heads/{created}") is None:
                repo.claim("branch", created, caller)
    return PASS


def verdict(segments: list[list[str]], data: Mapping[str, object], cwd: str, project: str) -> Verdict:
    """Strictest verdict over the command's git segments (``deny`` beats ``ask``)."""
    caller = Caller(data, project)
    here = cwd
    worst = PASS
    for tokens in segments:
        name = tokens[0].replace("\\", "/").rsplit("/", 1)[-1].casefold().removesuffix(".exe")
        if name in ("cd", "pushd", "set-location", "sl") and len(tokens) > 1:
            here = _path(tokens[-1], here)
            continue
        if name != "git":
            continue
        target, i, opaque = here, 1, False
        while i < len(tokens) and tokens[i].startswith("-"):
            option = tokens[i].split("=", 1)[0]
            if option == "-C" and i + 1 < len(tokens):
                opaque = opaque or bool(_DYNAMIC.search(tokens[i + 1]))
                target = _path(tokens[i + 1], target)
            opaque = opaque or option in ("--git-dir", "--work-tree")
            i += 2 if tokens[i] in _VALUE_OPTS else 1
        sub, args = (tokens[i], tokens[i + 1 :]) if i < len(tokens) else ("", [])
        if sub not in ("worktree", "branch", "restore", "checkout", "switch"):
            continue
        repo = Repo(target)
        if opaque:
            found: Verdict = ("deny", "The target repository must be a literal -C path." + _DEFER)
        elif not repo.ok:
            continue  # git fails on its own outside a repository
        elif sub == "worktree":
            found = _worktree(repo, args, target, caller)
        elif sub == "branch":
            found = _branch(repo, args, caller)
        else:
            found = _checkout(repo, sub, args, target, caller)
        if found[0] == "deny":
            return found
        worst = found if found[0] else worst
    return worst
