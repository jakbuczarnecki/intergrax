# © Artur Czarnecki. All rights reserved.
"""PreToolUse guard for ``Bash`` and ``PowerShell``.

Publication checks (T-IGX-152-A; always on, before the kill switch): a ``git push`` needs an explicit refspec and
never targets ``development`` (``HEAD`` resolved in ``cwd``), never ``--no-verify``/``--all``/``--mirror``; git
``-c``/``config`` overrides of ``alias.*``, ``remote.*.push``, ``core.hooksPath`` are denied; ``gh pr merge`` and
every ``gh api`` write (non-GET method, fields without ``-X GET``, graphql mutation or uninspectable query) are
denied; any non-``gh`` command naming ``api.github.com`` is denied. ``igx_gov merge`` / ``agent_merge`` runs only
with ``--session local_<uuid>`` whose single desktop record (``%APPDATA%/Claude/claude-code-sessions/*/*/<id>.json``)
has that ``sessionId`` and the payload ``session_id`` as ``cliSessionId`` (a consistency check, not identity proof),
and when the merge-control files equal ``origin/development`` (self-check). These are local controls.

Dump checks (``IGX_HOOKS=off`` disables only these): ``cat``/``type``/``Get-Content`` on files over 80 KB and
``sed -n 'A,Bp'`` ranges over 600 lines, also inside ``powershell`` / ``pwsh`` ``-Command`` strings.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import igx_hooklib as lib  # noqa: E402

MAX_SED_RANGE = 600
_DUMP = {"cat", "type", "get-content", "gc"}
_RANGE = re.compile(r"^(\d+),(\d+)p$")
_SPLIT = re.compile(r"&&|\|\||;|\|")
_PS_INVOKE = re.compile(
    r"(?:^|[;&|]\s*)(?:[^\s;&|]*[\\/])?(?:powershell|pwsh)(?:\.exe)?\s+(.*)$", re.IGNORECASE | re.DOTALL
)
_PS_FLAGS = re.compile(r"^(?:-\w+\s+)*?-(?:command|c|commandwithargs)\s+", re.IGNORECASE)


def _segments(command: str, *, posix: bool = True) -> list[list[str]]:
    out: list[list[str]] = []
    for part in _SPLIT.split(command):
        try:
            tokens = shlex.split(part.strip(), posix=posix)
        except ValueError:
            continue
        if not posix:  # Windows paths keep their backslashes; drop the surrounding quotes by hand
            tokens = [tok[1:-1] if len(tok) > 1 and tok[0] == tok[-1] and tok[0] in "\"'" else tok for tok in tokens]
        if tokens:
            out.append(tokens)
    return out


def _powershell_script(command: str) -> str:
    """Script text of a ``powershell`` / ``pwsh`` invocation inside ``command``, else an empty string."""
    match = _PS_INVOKE.search(command)
    if not match:
        return ""
    script = _PS_FLAGS.sub("", match.group(1).strip(), count=1).strip()
    if len(script) > 1 and script[0] == script[-1] and script[0] in ('"', "'"):
        script = script[1:-1]
    return script


def _resolve(raw: str, cwd: str) -> Path:
    raw = raw.strip().strip('"').strip("'")
    if os.sep == "/":
        raw = raw.replace("\\", "/")
        while raw.startswith("./"):
            raw = raw[2:]
    path = Path(raw)
    return path if path.is_absolute() else Path(cwd or ".") / path


def check(command: str, cwd: str, *, posix: bool = True) -> str:
    if posix:
        script = _powershell_script(command)
        if script:
            inner = check(script, cwd, posix=False)
            if inner:
                return inner
    for tokens in _segments(command, posix=posix):
        name = tokens[0].lower()
        if name in _DUMP:
            for arg in tokens[1:]:
                if arg.startswith("-"):
                    continue
                try:
                    size = _resolve(arg, cwd).stat().st_size
                except OSError:
                    continue
                if size > lib.MAX_BYTES:
                    return f"{name} of {Path(arg).name} ({size} bytes) is too large. Use Read with offset/limit."
        elif name == "sed" and "-n" in tokens:
            for arg in tokens[1:]:
                m = _RANGE.match(arg)
                if m and int(m.group(2)) - int(m.group(1)) + 1 > MAX_SED_RANGE:
                    return f"sed -n range {arg} spans over {MAX_SED_RANGE} lines. Use Read with offset/limit."
    return ""


# --- T-IGX-152-A publication guard (runs before the kill switch; IGX_HOOKS=off disables only the dump checks) ---

BASE_REF = "refs/remotes/origin/development"
# Same list as scripts/governance/agent_merge.py SELF_CHECK_FILES (a unit test keeps them equal).
SELF_CHECK_FILES = (
    "scripts/governance/agent_merge.py",
    "scripts/governance/ticket_approval.py",
    "scripts/governance/plan_digest.py",
    "scripts/governance/verify_plan_approval.py",
    "scripts/governance/verify_ticket_lifecycle.py",
    "scripts/hooks/igx_bash_guard.py",
    "scripts/hooks/igx_hooklib.py",
    "governance/merge_policy/protected_paths.yaml",
    "governance/agent-control-plane/role_registry.yaml",
)
SELF_CHECK_DIR = "scripts/governance/igx_gov"
_LOCAL_SESSION = re.compile(r"^local_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_GIT_VALUE_OPTS = {"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--exec-path"}
_GIT_FLAG_OPTS = {"--no-pager", "-p", "--paginate", "--bare", "--no-replace-objects", "--literal-pathspecs"}
_PUSH_VALUE_OPTS = {"--repo", "-o", "--push-option", "--receive-pack", "--exec"}
_PUSH_DENY = {"--no-verify", "--all", "--mirror"}
_CONFIG_READ = {"--get", "--get-all", "--get-regexp", "--list", "-l", "--show-origin", "--name-only"}
_GH_FIELD = {"-f", "-F", "--field", "--raw-field"}
_PYTHON = re.compile(r"^(?:python(?:3(?:\.\d+)?)?|py)(?:\.exe)?$")


def _base(token: str) -> str:
    return re.split(r"[\\/]", token)[-1].casefold()


def _git(cwd: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["git", *args],
        cwd=cwd or None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,  # noqa: S607
    )


def _risky_git_key(key: str) -> bool:
    key = key.casefold()
    return (
        key.startswith("alias.")
        or key.startswith("core.hookspath")
        or (key.startswith("remote.") and key.endswith(".push"))
    )


def _current_branch(cwd: str) -> str:
    done = _git(cwd, "symbolic-ref", "--quiet", "--short", "HEAD")
    return done.stdout.strip() if done.returncode == 0 else ""


def _push_reason(args: list[str], cwd: str) -> str:
    positional: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        low = arg.casefold()
        if low in _PUSH_DENY:
            return f"git push {arg} is denied; push only your own branch with an explicit refspec."
        if low in _PUSH_VALUE_OPTS:
            skip = True
        elif not arg.startswith("-"):
            positional.append(arg)
    if len(positional) < 2:
        return "git push needs an explicit remote and refspec (e.g. git push -u origin <own-branch>)."
    for spec in positional[1:]:
        dest = spec.lstrip("+").split(":", 1)[-1]
        if dest.casefold() == "head":
            dest = _current_branch(cwd)
            if not dest:
                return "git push HEAD: the current branch cannot be resolved; name the branch explicitly."
        dest = dest.removeprefix("refs/heads/").casefold()
        if dest == "development":
            return "git push to development is denied; publish through a PR and igx_gov merge."
    return ""


def _git_reason(tokens: list[str], cwd: str) -> str:
    i = 1
    while i < len(tokens) and tokens[i].startswith("-"):
        opt, _, inline = tokens[i].partition("=")
        if opt in _GIT_VALUE_OPTS:
            value = inline or (tokens[i + 1] if i + 1 < len(tokens) else "")
            if opt == "-c" and _risky_git_key(value.split("=", 1)[0]):
                return f"git -c {value.split('=', 1)[0]} is denied (alias, push refspec or hooks override)."
            if opt == "-C" and value:
                cwd = str(Path(cwd or ".") / value)
            i += 1 if inline else 2
        elif opt in _GIT_FLAG_OPTS:
            i += 1
        else:
            i += 1
    if i >= len(tokens):
        return ""
    sub, rest = tokens[i].casefold(), tokens[i + 1 :]
    if sub == "config":
        keys = [t for t in rest if not t.startswith("-")]
        if keys and _risky_git_key(keys[0]) and not _CONFIG_READ.intersection(t.casefold() for t in rest):
            return f"git config {keys[0]} writes are denied (alias, push refspec or hooks override)."
        return ""
    if sub == "push":
        return _push_reason(rest, cwd)
    return ""


def _gh_reason(tokens: list[str]) -> str:
    args = tokens[1:]
    if args[:2] == ["pr", "merge"]:
        return "gh pr merge is denied; merge only through igx_gov merge."
    if not args or args[0] != "api":
        return ""
    rest = args[1:]
    method = ""
    has_field = False
    values: list[str] = []
    positional: list[str] = []
    i = 0
    while i < len(rest):
        arg = rest[i]
        nxt = rest[i + 1] if i + 1 < len(rest) else ""
        if arg in ("-X", "--method"):
            method, i = nxt, i + 2
            continue
        if arg.startswith("--method="):
            method = arg.split("=", 1)[1]
        elif arg.startswith("-X") and len(arg) > 2:
            method = arg[2:]
        elif arg in _GH_FIELD or arg == "--input":
            has_field = True
            values.append("@input" if arg == "--input" else nxt)
            i += 2
            continue
        elif not arg.startswith("-"):
            positional.append(arg)
        i += 1
    if positional[:1] == ["graphql"]:
        if any(v.startswith("@") or v == "@input" for v in values) or "--input" in rest:
            return "gh api graphql with a query from a file or --input is denied (cannot be inspected)."
        if any("mutation" in v.casefold() for v in values) or any("mutation" in a.casefold() for a in rest):
            return "gh api graphql mutations are denied."
        return ""
    method = method.upper()
    if (method and method != "GET") or (has_field and method != "GET"):
        return "gh api writes are denied (only GET reads are allowed)."
    return ""


def _merge_invocation(tokens: list[str]) -> bool:
    """``python [-opts] -m scripts.governance.igx_gov merge`` / ``... agent_merge`` or the script path form."""
    py = next((i for i, t in enumerate(tokens) if _PYTHON.match(_base(t))), -1)
    if py < 0:
        return False
    i = py + 1
    while i < len(tokens) and tokens[i].startswith("-") and tokens[i] != "-m":
        i += 2 if tokens[i] in ("-X", "-W") else 1
    if i >= len(tokens):
        return False
    target = tokens[i + 1] if tokens[i] == "-m" and i + 1 < len(tokens) else tokens[i]
    rest = tokens[i + 2 :] if tokens[i] == "-m" else tokens[i + 1 :]
    norm = target.replace("\\", "/").replace(".", "/").casefold()
    if norm.endswith(("agent_merge", "agent_merge/py")):
        return True
    if norm.endswith(("igx_gov", "igx_gov/__main__/py")):
        return "merge" in rest
    return False


def _flag(tokens: list[str], name: str) -> str:
    for idx, token in enumerate(tokens):
        if token == name and idx + 1 < len(tokens):
            return tokens[idx + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    return ""


def _self_check(cwd: str) -> list[str]:
    top = _git(cwd, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        return ["<not a git checkout>"]
    root = top.stdout.strip()
    paths: set[str] = set(SELF_CHECK_FILES)
    paths.update(p.relative_to(root).as_posix() for p in (Path(root) / SELF_CHECK_DIR).glob("*.py"))
    listed = _git(root, "ls-tree", "--name-only", f"{BASE_REF}:{SELF_CHECK_DIR}")
    if listed.returncode == 0:
        paths.update(f"{SELF_CHECK_DIR}/{n}" for n in listed.stdout.split() if n.endswith(".py"))
    differs = []
    for path in sorted(paths):
        local = _git(root, "hash-object", "--", path)
        base = _git(root, "rev-parse", "--verify", "--quiet", f"{BASE_REF}:{path}")
        if local.returncode or base.returncode or local.stdout.strip() != base.stdout.strip():
            differs.append(path)
    return differs


def _session_reason(tokens: list[str], payload_session: str) -> str:
    session = _flag(tokens, "--session")
    if not _LOCAL_SESSION.match(session):
        return "merge needs --session local_<uuid> of this session; other ids go to the Operator."
    appdata = os.environ.get("APPDATA", "")
    matches = sorted(Path(appdata).glob(f"Claude/claude-code-sessions/*/*/{session}.json")) if appdata else []
    if len(matches) != 1:
        return f"merge --session: expected one desktop session record, found {len(matches)}."
    try:
        record = json.loads(matches[0].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "merge --session: the desktop session record is unreadable."
    if not isinstance(record, dict) or record.get("sessionId") != session:
        return "merge --session: the record sessionId differs from --session."
    if not payload_session or record.get("cliSessionId") != payload_session:
        return "merge --session: the record belongs to another session (cliSessionId mismatch)."
    return ""


def publication_reason(command: str, cwd: str, payload_session: str, *, posix: bool = True) -> str:
    """Deny reason for pushes to development, GitHub writes and unbound merges, else an empty string."""
    if posix:
        script = _powershell_script(command)
        if script:
            inner = publication_reason(script, cwd, payload_session, posix=False)
            if inner:
                return inner
    for tokens in _segments(command, posix=posix):
        first = _base(tokens[0])
        if "api.github.com" in " ".join(tokens).casefold() and first not in {"gh", "gh.exe"}:
            return "direct HTTP calls to api.github.com are denied; use gh (reads only)."
        if first in {"git", "git.exe"}:
            reason = _git_reason(tokens, cwd)
        elif first in {"gh", "gh.exe"}:
            reason = _gh_reason(tokens)
        else:
            reason = ""
        if reason:
            return reason
        if _merge_invocation(tokens):
            reason = _session_reason(tokens, payload_session)
            if reason:
                return reason
            differs = _self_check(cwd)
            if differs:
                return f"merge self-check: working copy differs from origin/development: {differs[:5]}"
    return ""


def main() -> int:
    data = lib.load_input()
    tool = data.get("tool_name")
    if tool not in ("Bash", "PowerShell"):
        return 0
    command = str((data.get("tool_input") or {}).get("command", ""))
    cwd = str(data.get("cwd", ""))
    posix = tool == "Bash"
    reason = publication_reason(command, cwd, str(data.get("session_id") or ""), posix=posix)
    if reason:
        return lib.deny(reason)
    if lib.disabled():
        return 0
    reason = check(command, cwd, posix=posix)
    return lib.deny(reason) if reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
