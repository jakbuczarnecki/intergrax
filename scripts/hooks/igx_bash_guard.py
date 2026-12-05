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
Commands are split on ``;``, ``&&``, ``||``, ``|``, ``&`` and newlines (quote-aware); ``NAME=value``, ``env``,
``command``, ``time``, ``exec``, ``nohup``, ``&`` and ``uv run`` prefixes are stripped. Nested shells (``bash -c``,
``sh -c``, ``cmd /c``, ``pwsh -c``/``-Command``), ``$(...)`` and backticks are denied when their text names push, gh,
merge or api.github.com; so is any text that cannot be tokenised. Any guard error denies (never fails open).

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
    "scripts/__init__.py",
    "scripts/governance/__init__.py",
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
_KEYWORDS = re.compile(r"\bpush\b|\bgh(?:\.exe)?\b|merge|api\.github\.com", re.IGNORECASE)
_SEPARATOR = re.compile(r"^[;&|\n]+$")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAPPERS = {"env", "command", "time", "exec", "nohup", "&", "(", "{", "!"}
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh", "cmd", "pwsh", "powershell", "wsl"}
_SUBST = re.compile(r"\$\((.*?)\)|`([^`]*)`", re.DOTALL)


def _strip_quotes(token: str) -> str:
    return token[1:-1] if len(token) > 1 and token[0] == token[-1] and token[0] in "\"'" else token


def _pub_segments(command: str, *, posix: bool) -> list[list[str]] | None:
    """Quote-aware split on ``;`` ``&`` ``|`` (any run) and newlines; None when the text cannot be tokenised."""
    lexer = shlex.shlex(command, posix=posix, punctuation_chars=";&|\n()")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    out: list[list[str]] = []
    current: list[str] = []
    try:
        for token in lexer:
            if _SEPARATOR.match(token):
                if current:
                    out.append(current)
                current = []
            else:
                current.append(token if posix else _strip_quotes(token))
    except ValueError:
        return None
    if current:
        out.append(current)
    return [seg for seg in (_unwrap(t) for t in out) if seg]


def _unwrap(tokens: list[str]) -> list[str]:
    """Drop ``NAME=value``, ``env``/``command``/``time``/``exec``/``nohup``/``&`` and ``uv run [opts]`` prefixes."""
    i = 0
    while i < len(tokens):
        low = _base(tokens[i])
        if tokens[i] in (")", "}"):
            i += 1
        elif _ASSIGN.match(tokens[i]) or low in _WRAPPERS:
            i += 1
            while low == "env" and i < len(tokens) and tokens[i].startswith("-"):
                i += 1
        elif low in {"uv", "uv.exe"} and i + 1 < len(tokens) and tokens[i + 1] == "run":
            i += 2
            while i < len(tokens) and tokens[i].startswith("-") and tokens[i] not in ("-m", "--module"):
                i += 1
                if tokens[i - 1] in ("--with", "--project", "--directory", "--python", "--env-file", "--group"):
                    i += 1
        else:
            break
    return [t for t in tokens[i:] if t not in (")", "}")]


def _nested_reason(tokens: list[str], command: str) -> str:
    """Nested shell or command substitution whose text names push, gh, merge or api.github.com."""
    if _base(tokens[0]).removesuffix(".exe") in _SHELLS and _KEYWORDS.search(" ".join(tokens[1:])):
        return f"{tokens[0]} with a publication command inside is denied; run git/gh directly."
    for match in _SUBST.finditer(command):
        if _KEYWORDS.search(match.group(1) or match.group(2) or ""):
            return "command substitution ($(...) or backticks) around a publication command is denied."
    return ""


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
        if "*" in spec:
            return "git push with a wildcard refspec is denied; push one explicit branch."
        dest = spec.lstrip("+").split(":", 1)[-1]
        if dest.casefold() in ("head", "@"):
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
        elif arg.startswith("--input="):
            has_field = True
            values.append("@input")
        elif arg.startswith(("--field=", "--raw-field=")):
            has_field = True
            values.append(arg.split("=", 1)[1])
        elif len(arg) > 2 and arg[0] == "-" and arg[1] in "fF" and arg[1] != "-":
            has_field = True
            values.append(arg[2:])
        elif not arg.startswith("-"):
            positional.append(arg)
        i += 1
    if positional[:1] == ["graphql"]:
        if any(v.split("=", 1)[-1].startswith("@") or v.startswith("@") for v in values) or any(
            a == "--input" or a.startswith("--input=") for a in rest
        ):
            return "gh api graphql with a query from a file or --input is denied (cannot be inspected)."
        if any("mutation" in v.casefold() for v in values) or any("mutation" in a.casefold() for a in rest):
            return "gh api graphql mutations are denied."
        return ""
    method = method.upper()
    if (method and method != "GET") or (has_field and method != "GET"):
        return "gh api writes are denied (only GET reads are allowed)."
    return ""


def _merge_invocation(tokens: list[str]) -> bool:
    """``python``/``uv run`` ``-m``/``--module`` ``igx_gov merge`` or ``agent_merge``, or their script paths."""
    starts = [0] + [i + 1 for i, t in enumerate(tokens) if _PYTHON.match(_base(t))]
    for i in starts:
        while i < len(tokens) and tokens[i].startswith("-") and tokens[i] not in ("-m", "--module"):
            if tokens[i].startswith("--module="):
                break
            i += 2 if tokens[i] in ("-X", "-W") else 1
        if i >= len(tokens):
            continue
        token = tokens[i]
        if token in ("-m", "--module"):
            target, rest = (tokens[i + 1] if i + 1 < len(tokens) else ""), tokens[i + 2 :]
        elif token.startswith("--module="):
            target, rest = token.split("=", 1)[1], tokens[i + 1 :]
        else:
            target, rest = token, tokens[i + 1 :]
        norm = target.replace("\\", "/").replace(".", "/").casefold()
        if norm.endswith(("agent_merge", "agent_merge/py")):
            return True
        if norm.endswith(("igx_gov", "igx_gov/__main__/py", "igx_gov/cli/py")) and "merge" in rest:
            return True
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
    segments = _pub_segments(command, posix=posix)
    if segments is None:
        if _KEYWORDS.search(command):
            return "command could not be parsed and names push, gh, merge or api.github.com; denied."
        return ""
    for tokens in segments:
        first = _base(tokens[0])
        reason = _nested_reason(tokens, command)
        if reason:
            return reason
        if "api.github.com" in " ".join(tokens).casefold() and first not in {"gh", "gh.exe"}:
            return "direct HTTP calls to api.github.com are denied; use gh (reads only)."
        if first in {"git", "git.exe"}:
            reason = _git_reason(tokens, cwd)
        elif first in {"gh", "gh.exe"}:
            reason = _gh_reason(tokens)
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
    try:
        data = lib.load_input()
        tool = data.get("tool_name")
        if tool not in ("Bash", "PowerShell"):
            return 0
        command = str((data.get("tool_input") or {}).get("command", ""))
        cwd = str(data.get("cwd", ""))
        posix = tool == "Bash"
        reason = publication_reason(command, cwd, str(data.get("session_id") or ""), posix=posix)
    except Exception as exc:  # noqa: BLE001 - the publication guard never fails open
        print(f"igx_bash_guard: publication check failed ({type(exc).__name__}); denied.", file=sys.stderr)
        return 2
    if reason:
        return lib.deny(reason)
    if lib.disabled():
        return 0
    reason = check(command, cwd, posix=posix)
    return lib.deny(reason) if reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
