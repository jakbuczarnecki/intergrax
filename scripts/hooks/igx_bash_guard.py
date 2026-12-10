# © Artur Czarnecki. All rights reserved.
"""PreToolUse guard for ``Bash`` and ``PowerShell``.

Publication checks (T-IGX-152-A; always on, before the kill switch): a ``git push`` needs an explicit refspec and
never targets ``development`` (``HEAD`` resolved in ``cwd``), never ``--no-verify``/``--all``/``--mirror``; git
``-c``/``config`` overrides of ``alias.*``, ``remote.*.push``, ``core.hooksPath`` are denied; ``gh pr merge`` and
every ``gh api`` write (non-GET method, fields without ``-X GET``, graphql mutation or uninspectable query) are
denied; any non-``gh`` command naming ``api.github.com`` is denied. ``igx_gov merge`` / ``agent_merge`` and
``igx_gov review-record`` / ``review_record`` (T-IGX-178-A; it writes only the ticket review lines) run only
with ``--session local_<uuid>`` whose single desktop record has that ``sessionId`` and the payload ``session_id``
as ``cliSessionId`` (a consistency check, not identity proof). The record is looked up only in the running profile,
which must be determinable from the payload ``transcript_path`` (an existing file) and host env, else the merge is
denied (no fallback): a transcript at ``%USERPROFILE%/.claude/projects/<project>/<file>`` selects the default profile
(``%APPDATA%/Claude/claude-code-sessions/*/*/<id>.json``); one at
``%LOCALAPPDATA%/ClaudeDesktopProfiles/<p>/code/projects/<project>/<file>`` selects
``%LOCALAPPDATA%/ClaudeDesktopProfiles/<p>/desktop/claude-code-sessions/*/*/<id>.json`` (other profiles are never
searched). No symlink or junction may lie below the host base directory on the way to the transcript, the root or the
record. The merge-control files must also equal
``origin/development`` (self-check). These are local controls.
``worktree remove``, ``branch``, ``restore``, ``checkout`` and ``switch`` are scoped to the caller's own resources
by ``igx_git_scope`` (main checkout: ask; unproven ownership of a destructive operation: deny).
Commands are split on ``;``, ``&&``, ``||``, ``|``, ``&`` and newlines (quote-aware); ``NAME=value``, ``env``,
``command``, ``time``, ``exec``, ``nohup``, ``&`` and ``uv run`` prefixes are stripped. Heredoc bodies are data
unless fed to a shell; ``$(...)``, backticks, ``bash/sh -c``, ``cmd /c``, ``pwsh -Command``, ``wsl``, ``xargs``,
``iex``/``Invoke-Expression`` and ``Start-Process -ArgumentList`` are analysed recursively with the same rules.
Only text that cannot be tokenised falls back to a word-bounded keyword scan (push, gh, merge, api.github.com).
Any guard error denies (never fails open).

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

try:
    import igx_goal  # noqa: E402
except Exception:  # noqa: BLE001 - the goal helper is optional; a broken import never breaks the guard
    igx_goal = None  # type: ignore[assignment]

# A model-issued ``igx_goal resume`` clears an Operator stop: same treatment as ``igx_stop_guard.py ... --takeover``
# in the permission settings (``ask``: the Operator decides).
_GOAL_RESUME = re.compile(r"(?:^|[\s;&|(\"'])\S*igx_goal(?:\.py)?\s+(?:--\S+\s+)*resume\b")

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
    "scripts/governance/session_identity.py",
    "scripts/hooks/igx_bash_guard.py",
    "scripts/hooks/igx_hooklib.py",
    "scripts/hooks/igx_bounded.py",
    "governance/merge_policy/protected_paths.yaml",
    "governance/agent-control-plane/role_registry.yaml",
    "scripts/__init__.py",
    "scripts/governance/__init__.py",
)
SELF_CHECK_DIR = "scripts/governance/igx_gov"
_LOCAL_SESSION = re.compile(r"^local_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_HEADLESS_SESSION = re.compile(r"^cli_[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_GIT_VALUE_OPTS = {"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--config-env"}
_GIT_FLAG_OPTS = {"--no-pager", "-p", "--paginate", "--bare", "--no-replace-objects", "--literal-pathspecs"}
_PUSH_VALUE_OPTS = {"--repo", "-o", "--push-option", "--receive-pack", "--exec"}
_PUSH_DENY = {"--no-verify", "--all", "--mirror"}
_CONFIG_READ = {"--get", "--get-all", "--get-regexp", "--list", "-l", "--show-origin", "--name-only"}
_CONFIG_READ_SUB = {"get", "list", "get-regexp", "get-all"}
_CONFIG_WRITE_SUB = {"set", "unset", "unset-all", "replace-all", "add", "rename-section", "remove-section", "edit"}
_CONFIG_VALUE_OPTS = {"--file", "-f", "--blob", "--type", "--default", "--comment", "--value", "--url"}
_GH_FIELD = {"-f", "-F", "--field", "--raw-field"}
_PYTHON = re.compile(r"^(?:pythonw?(?:3(?:\.\d+)?)?|pyw?)(?:\.exe)?$")
_KEYWORDS = re.compile(r"\bpush\b|\bgh\b|\bmerge\b|review[-_]record|api\.github\.com", re.IGNORECASE)
_SEPARATOR = re.compile(r"^[;&|\n]+$")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAPPERS = {"env", "command", "time", "exec", "nohup", "&", "(", "{", "!"}
_POSIX_SHELLS = {"bash", "sh", "zsh", "dash", "ksh", "wsl"}
_HEREDOC = re.compile(r"<<(-?)[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
_SUBST_TOKEN = "__IGX_SUBST__"
_MAX_DEPTH = 8
_XARGS_VALUE_OPTS = {"-I", "-L", "-n", "-P", "-d", "-E", "-s", "-a", "--max-args", "--max-procs", "--delimiter"}
_PS_PARAM = re.compile(r"^-[A-Za-z]")
_XARGS_PROBES = ("development", "HEAD:development", "--all")
_FEED_SHELLS = {*_POSIX_SHELLS, "cmd", "pwsh", "powershell", "xargs", "source", "iex", "invoke-expression"}
_SHELL_WORD = re.compile(
    r"(?:^|[\s|;&(`])(?:bash|sh|zsh|dash|ksh|wsl|cmd|pwsh|powershell|xargs|source|iex)(?:\.exe)?(?=$|[\s|;&)`])",
    re.IGNORECASE,
)
# Git config injected through the environment (GIT_CONFIG_KEY_<n>, GIT_CONFIG_PARAMETERS), env prefix or $env:.
_GIT_ENV_CONFIG = re.compile(r"GIT_CONFIG_(?:COUNT|KEY_\d+|PARAMETERS)", re.IGNORECASE)
_PS_HERESTRING = re.compile(r"@(['\"])[ \t]*\r?\n(.*?)\r?\n\1@", re.DOTALL)
_PS_LITERALS = re.compile(r"@'.*?'@|@\".*?\"@|'(?:[^']|'')*'", re.DOTALL)


def _strip_quotes(token: str) -> str:
    return token[1:-1] if len(token) > 1 and token[0] == token[-1] and token[0] in "\"'" else token


def _heredoc_starts(text: str) -> list[int]:
    """Offsets of ``<<`` operators in code context: not inside quotes or comments (``<<<`` excluded)."""
    return _scan_code(text)[0]


def _strip_comments(text: str) -> str:
    """POSIX text with ``#`` comments removed (quote-aware); the newline that ends a comment is kept."""
    for start, end in reversed(_scan_code(text)[1]):
        text = text[:start] + text[end:]
    return text


def _scan_code(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """(``<<`` offsets, comment spans) in code context; ``$(...)`` and backticks open a fresh code context."""
    starts: list[int] = []
    comments: list[tuple[int, int]] = []
    stack, i, n = ["code"], 0, len(text)
    while i < n:
        ch, top = text[i], stack[-1]
        if top == "sq":
            if ch == "'":
                stack.pop()
            i += 1
            continue
        if ch == "\\":
            i += 2
            continue
        if top == "dq":
            if ch == '"':
                stack.pop()
            elif text.startswith("$(", i):
                stack.append("sub")
                i += 2
                continue
            elif ch == "`":
                stack.append("bt")
            i += 1
            continue
        if ch == "#" and (i == 0 or text[i - 1] in " \t\n;&|("):
            newline = text.find("\n", i)
            end = n if newline < 0 else newline
            comments.append((i, end))
            i = end
            continue
        if ch == "'":
            stack.append("sq")
        elif ch == '"':
            stack.append("dq")
        elif text.startswith("$(", i):
            stack.append("sub")
            i += 2
            continue
        elif ch == "(" and top in ("sub", "paren"):
            stack.append("paren")
        elif ch == ")" and top in ("sub", "paren"):
            stack.pop()
        elif ch == "`":
            if top == "bt":
                stack.pop()
            else:
                stack.append("bt")
        elif text.startswith("<<<", i):
            i += 3
            continue
        elif text.startswith("<<", i):
            starts.append(i)
            i += 2
            continue
        i += 1
    return starts, comments


def _split_heredocs(command: str, *, posix: bool) -> tuple[str, list[tuple[str, str, bool]]] | None:
    """Text without heredoc bodies, plus (whole command line holding ``<<``, body, quoted delimiter) per heredoc.

    Only ``<<`` in code context counts (quote- and comment-aware); an unparsed ``<<`` keeps its lines as code."""
    if not posix:
        return command, []
    out, docs, pos = command, [], 0
    while True:
        start = next((s for s in _heredoc_starts(out) if s >= pos), -1)
        if start < 0:
            return out, docs
        match = _HEREDOC.match(out, start)
        if not match:
            pos = start + 2
            continue
        newline = out.find("\n", match.end())
        if newline < 0:
            return out, docs
        delim, strip_tabs = match.group(3), match.group(1) == "-"
        lines, cursor, end = [], newline + 1, -1
        while cursor <= len(out):
            nxt = out.find("\n", cursor)
            line = out[cursor : nxt if nxt >= 0 else len(out)]
            probe = line.lstrip("\t") if strip_tabs else line
            if probe.rstrip() in (delim, delim + ")"):
                end = cursor + len(line) - (1 if probe.rstrip().endswith(")") else 0)
                break
            lines.append(line)
            if nxt < 0:
                break
            cursor = nxt + 1
        if end < 0:
            return None  # unterminated heredoc: cannot tell data from commands
        line_start = out.rfind("\n", 0, start) + 1
        docs.append((out[line_start:newline], "\n".join(lines), bool(match.group(2))))
        out = out[: newline + 1] + out[end:]
        pos = newline + 1


def _split_substitutions(command: str, *, posix: bool) -> tuple[str, list[str]] | None:
    """Text with each ``$(...)`` (and, in POSIX shells, backtick) substitution replaced; None when unbalanced."""
    out: list[str] = []
    subs: list[str] = []
    i, quote, n = 0, "", len(command)
    escape = "\\" if posix else "`"
    while i < n:
        ch = command[i]
        if ch == escape and quote != "'" and i + 1 < n:
            out.append(command[i : i + 2])
            i += 2
            continue
        if quote == "'":
            if ch == "'":
                quote = ""
            out.append(ch)
            i += 1
            continue
        if ch == "'" and not quote:
            quote = "'"
        elif ch == '"':
            quote = "" if quote == '"' else '"'
        if ch == "$" and command[i + 1 : i + 2] == "(":
            depth, j, inner_quote = 1, i + 2, ""
            while j < n and depth:
                c = command[j]
                if c == "\\" and j + 1 < n and inner_quote != "'":
                    j += 2
                    continue
                if inner_quote:
                    inner_quote = "" if c == inner_quote else inner_quote
                elif c in "'\"":
                    inner_quote = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                j += 1
            if depth:
                return None
            subs.append(command[i + 2 : j - 1])
            out.append(_SUBST_TOKEN)
            i = j
            continue
        if ch == "`" and posix:
            j = command.find("`", i + 1)
            if j < 0:
                return None
            subs.append(command[i + 1 : j])
            out.append(_SUBST_TOKEN)
            i = j + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), subs


def _pub_segments(command: str, *, posix: bool) -> list[list[str]] | None:
    """Quote-aware split on ``;`` ``&`` ``|`` (any run) and newlines; None when the text cannot be tokenised."""
    if posix:
        command = _strip_comments(command)
    lexer = shlex.shlex(command, posix=posix, punctuation_chars=";&|\n()")
    lexer.whitespace = " \t\r"
    if posix:
        lexer.commenters = ""  # comments were removed above; shlex would swallow the newline that ends them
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


_ATTACHED_MODULE = re.compile(r"^-m[^-]")
# ``uv run`` options that take a separate value (``--opt=value`` is one token and needs no entry).
_UV_VALUE_OPTIONS = frozenset(
    {
        "-p", "--python", "--with", "-w", "--with-requirements", "--with-editable", "--project", "--directory",
        "--env-file", "--group", "--only-group", "--extra", "--package", "--index", "--default-index", "--index-url",
        "--extra-index-url", "--find-links", "-f", "--python-platform", "--cache-dir", "--config-file",
        "--exclude-newer", "--resolution", "--prerelease", "--link-mode", "--color", "--reinstall-package",
        "--upgrade-package", "-P", "--refresh-package", "--keyring-provider", "--no-binary-package",
        "--no-build-package", "--offline-dir", "--script", "-s",
    }
)  # fmt: skip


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
                if _ATTACHED_MODULE.match(tokens[i]):
                    break  # ``-mpackage.module``: the module option with its value attached
                i += 1
                if tokens[i - 1] in _UV_VALUE_OPTIONS:
                    i += 1
        else:
            break
    return [t for t in tokens[i:] if t not in (")", "}")]


def _shell_inner(tokens: list[str], command: str) -> tuple[str, bool] | None:
    """(inner text, posix) of a nested shell call; ("", True) for a script file; None when not a shell."""
    name = _base(tokens[0]).removesuffix(".exe")
    args = tokens[1:]
    if name in _POSIX_SHELLS:
        if name == "wsl":
            i = 0
            while i < len(args) and args[i].startswith("-"):
                i += 2 if args[i] in ("-d", "--distribution", "-u", "--user", "--cd") else 1
            return " ".join(args[i:]), True
        herestrings: list[str] = []
        rest: list[str] = []
        i = 0
        while i < len(args):
            if args[i].startswith("<<<"):  # here-string fed to the shell's stdin
                herestrings.append(args[i][3:] or (args[i + 1] if i + 1 < len(args) else ""))
                i += 1 if args[i][3:] else 2
                continue
            rest.append(args[i])
            i += 1
        c_mode, operand, i = False, None, 0
        while i < len(rest):
            arg = rest[i]
            if arg in ("--", "-"):
                operand = rest[i + 1] if i + 1 < len(rest) else None
                break
            if arg in ("--rcfile", "--init-file"):
                i += 2
            elif arg.startswith("--"):
                i += 1
            elif len(arg) > 1 and arg[0] in "-+":
                letters = arg[1:]
                c_mode = c_mode or (arg[0] == "-" and "c" in letters)
                i += 2 if ("o" in letters or "O" in letters) else 1  # -o/+o/-O/+O take a value
            else:
                operand = arg
                break
        texts = [operand or ""] if c_mode else []
        texts += herestrings
        if c_mode or herestrings:
            return "\n".join(texts), True
        if operand is not None:
            return "", True  # script file: its content is not a command line here
        return ("__IGX_STDIN__ " + command if _KEYWORDS.search(command) else ""), True  # stdin-fed shell
    if name == "cmd":
        for idx, arg in enumerate(args):
            if arg.casefold() in ("/c", "/k", "/r"):
                return " ".join(args[idx + 1 :]), True
        return "", True
    if name in ("pwsh", "powershell"):
        for idx, arg in enumerate(args):
            low = arg.casefold()
            if low in ("-encodedcommand", "-e", "-ec", "-enc"):
                return "__IGX_ENCODED__", False
            if low in ("-c", "-command", "-com", "-comm", "-comma", "-comman", "-commandwithargs", "-cwa"):
                return " ".join(args[idx + 1 :]), False
            if low in ("-file", "-f"):
                return "", False
        return "", False
    return None


def _start_process_inner(tokens: list[str]) -> str:
    """Command line run by ``Start-Process <exe> -ArgumentList a,b``."""
    exe, words, i = "", [], 1
    while i < len(tokens):
        low = tokens[i].casefold()
        if low in ("-filepath", "-file", "-path"):
            exe, i = tokens[i + 1] if i + 1 < len(tokens) else "", i + 2
        elif low in ("-argumentlist", "-args", "-argument") or low.startswith("-argumentlist:"):
            i += 1
            while i < len(tokens) and not _PS_PARAM.match(tokens[i]):
                words.append(tokens[i])
                i += 1
        elif _PS_PARAM.match(tokens[i]):
            i += 2 if low in ("-workingdirectory", "-verb", "-windowstyle", "-credential") else 1
        else:
            exe = exe or tokens[i]
            i += 1
    pieces = [p.strip().strip("'\"") for p in ",".join(words).split(",")]
    return " ".join([exe, *[p for p in pieces if p]])


def _nested_text(tokens: list[str], command: str) -> tuple[str, bool] | None:
    """Inner command text of shells, xargs, iex/Invoke-Expression and Start-Process; None otherwise."""
    name = _base(tokens[0]).removesuffix(".exe")
    if name == "xargs":
        i, repl = 1, ""
        while i < len(tokens) and tokens[i].startswith("-"):
            opt = tokens[i]
            if opt == "-I":
                repl = tokens[i + 1] if i + 1 < len(tokens) else ""
                i += 2
                continue
            if opt.startswith("-I") or opt.startswith("--replace") or opt == "-i":
                repl = opt[2:] if opt.startswith("-I") else (opt.split("=", 1)[1] if "=" in opt else "{}")
                i += 1
                continue
            i += 2 if opt in _XARGS_VALUE_OPTS else 1
        inner = tokens[i:]
        if not inner:
            return "", True
        # The composed command is analysed with stdin arguments that would make it a publication.
        variants = [inner]
        for arg in _XARGS_PROBES:
            variants.append([t.replace(repl, arg) for t in inner] if repl else [*inner, arg])
        return "\n".join(shlex.join(v) for v in variants), True
    if name in ("iex", "invoke-expression"):
        args = [t for t in tokens[1:] if t.casefold() not in ("-command", "-c")]
        return " ".join(args), False
    if name in ("start-process", "saps", "start"):
        return _start_process_inner(tokens), False
    return _shell_inner(tokens, command)


def _line_feeds_shell(line: str, *, posix: bool) -> bool:
    """True when any command of the heredoc's pipeline line is a shell (or xargs/source/iex) reading stdin."""
    segments = _pub_segments(line, posix=posix)
    if segments is None:
        return bool(_SHELL_WORD.search(line))
    return any(_base(t[0]).removesuffix(".exe") in _FEED_SHELLS for t in segments) or bool(
        _SHELL_WORD.search(line) and "|" in line
    )


def _env_config_reason(command: str) -> str:
    """Deny any command naming GIT_CONFIG_COUNT, GIT_CONFIG_KEY_<n> or GIT_CONFIG_PARAMETERS (any assignment form)."""
    match = _GIT_ENV_CONFIG.search(command)
    if match:
        return f"{match.group(0)} is denied (git config injection through the environment)."
    return ""


try:
    sys.path.insert(1, str(Path(__file__).resolve().parents[2]))
    from testing_support.checkpoint import PROTECTED_ENV as _PROTECTED_ENV  # noqa: E402 - the one exemption table

    _ALWAYS_DENIED_VARS = frozenset(_PROTECTED_ENV)
except ImportError:  # the hook must still run if the repository layout is broken: same names, fail closed
    _ALWAYS_DENIED_VARS = frozenset(
        {"CI", "IGX_OPERATOR_HEAVY_TESTS", "IGX_TEST_CHECKPOINT", "IGX_PYTEST_ADMISSION_SLOT", "IGX_PYTEST_ADMISSION"}
    )
# Denied whatever the command runs: each one turns a refusal or the machine-wide admission off. An agent never sets
# them (real CI and the Operator set them outside the guard); a launcher marks only its child (``child_env``).
# Programs whose arguments are data: a variable name inside them is text, never an environment assignment.
_DATA_COMMANDS = frozenset(
    {"echo", "printf", "grep", "rg", "cat", "git", "gh", "write-output", "select-string", "get-content", "sed"}
)


# Not part of a longer name, a path, or a PowerShell ``$variable``: ``CI_FOO=``, ``--ci``, ``a/ci=``, ``$ci =`` pass.
_NAME_START = r"(?<![\w./\\$-])"
# The PowerShell provider drive: the name counts only when it directly follows ``Env:`` (optionally ``\`` or ``/``,
# optionally quoted), so no path-excluding lookbehind is needed for these forms.
_ENV_DRIVE = r"""\bEnv:[\\/]?['"]?"""
_PS_WRITERS = r"(?:set-item|si|new-item|ni|set-content|sc|add-content|ac)"
# One table: form label -> pattern with ``{n}`` for the escaped name. Every form has a positive test per protected
# name and case (tests/unit/governance/test_progressive_testing_guard.py). ``Set-Variable``/``sv`` is no environment
# assignment and is not listed; ``echo $env:CI`` is a read and matches nothing here.
_ASSIGNMENT_FORMS: tuple[tuple[str, str], ...] = (
    # POSIX and cmd inline: ``NAME=v cmd``, ``a; NAME=v``, ``env NAME=v cmd``, ``env -S ... NAME=v``, ``NAME+=v``
    ("posix inline NAME=", rf"{_NAME_START}{{n}}\s*[+:]?="),
    ("posix export/declare", rf"\b(?:export|declare|typeset|readonly|local)\b[^;&|\n]*?{_NAME_START}{{n}}\b"),
    # cmd: ``set NAME=v``, ``set "NAME=v"``, ``setx NAME v``
    ("cmd set", r"\bset\s+[\"']?{n}\b"),
    ("cmd setx", r"\bsetx\s+[\"']?{n}\b"),
    # PowerShell variable forms: ``$env:NAME =``, ``${{env:NAME}} =``
    ("ps $env:", r"\$env:{n}\s*[+.]?="),
    ("ps ${env:}", r"\$\{env:{n}\}\s*[+.]?="),
    # PowerShell provider cmdlets and aliases targeting ``Env:NAME`` / ``Env:\NAME`` / ``Env:/NAME``
    ("ps provider cmdlet", rf"\b{_PS_WRITERS}\b[^;&|\n]*?{_ENV_DRIVE}{{n}}\b"),
    # .NET: ``[Environment]::SetEnvironmentVariable('NAME', ...)``, ``[System.Environment]::...``
    ("dotnet SetEnvironmentVariable", r"SetEnvironmentVariable\s*\(\s*['\"]{n}['\"]"),
    # Python inline
    ("python putenv/setdefault/update", r"(?:putenv|setdefault|environ\.update)\s*\([^)]*['\"]{n}['\"]"),
    ("python environ[...] =", r"environ\s*\[\s*['\"]{n}['\"]\s*\]\s*="),
    ("python environ dict", rf"{_NAME_START}{{n}}['\"]?\s*:\s*['\"]?\d"),
)
# Fail closed: ``Env:`` followed by a protected name anywhere (not the ``$env:`` read form) is denied even when no known
# assignment form matched, e.g. a cmdlet or alias this table does not list. A read such as ``Get-Item Env:CI`` is denied
# too; the data-command skip (``echo``, ``get-content``...) keeps plain text and reads through those commands allowed.
_FAIL_CLOSED_ENV_DRIVE = rf"(?<![$\w]){_ENV_DRIVE}{{n}}\b"


def _sets_variable(text: str, name: str) -> bool:
    """True when ``text`` assigns the environment variable ``name`` in a form of ``_ASSIGNMENT_FORMS``, or names it on
    the PowerShell ``Env:`` drive (fail closed). Case-insensitive: Windows environment names are."""
    n = re.escape(name)
    for label, pattern in _ASSIGNMENT_FORMS:
        if label == "python environ dict":
            if "environ" in text.lower() and re.search(pattern.replace("{n}", n), text, re.I):
                return True
        elif re.search(pattern.replace("{n}", n), text, re.I):
            return True
    return bool(re.search(_FAIL_CLOSED_ENV_DRIVE.replace("{n}", n), text, re.I))


def _operator_env_reason(command: str, *, posix: bool = True) -> str:
    """Deny a command that sets an Operator-mode variable itself (it must come from the Operator's own environment).

    Every name of ``testing_support.checkpoint.PROTECTED_ENV`` (``CI`` included), whatever the command runs, matched
    case-insensitively and by exact name. Arguments of data programs (echo, grep, git commit messages, ...) are text
    and never count.
    """
    parts = _segments(command, posix=posix)
    texts = [" ".join(tokens) for tokens in parts if _base(tokens[0]) not in _DATA_COMMANDS]
    if re.search(r"(?:^|[\s;&|(])(?:python|py|uv|node)\w*(?:\.exe)?\s", command):
        texts.append(command)  # inline code (python -c "...; os.environ[..] = ..") holds ';' the splitter cut at
    for text in texts:
        for name in sorted(_ALWAYS_DENIED_VARS):
            if _sets_variable(text, name):
                return (
                    f"{name} is set by the Operator in the process environment; a command may not set it "
                    "(Operator mode: IGX_OPERATOR_HEAVY_TESTS=1 outside the agent session)."
                )
    return ""


def _inline_herestring(match: re.Match[str]) -> str:
    """A PowerShell here-string as an equivalent one-line string literal (same tokens, same value)."""
    quote, body = match.group(1), match.group(2).replace("\r\n", " ").replace("\n", " ")
    return "'" + body.replace("'", "''") + "'" if quote == "'" else '"' + body.replace('"', '`"') + '"'


def _keyword_fallback(command: str) -> str:
    """Unparseable text: deny on any publication keyword (word boundaries), literals included."""
    if _KEYWORDS.search(command):
        return "command could not be parsed and names push, gh, merge, review-record or api.github.com; denied."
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
        if _SUBST_TOKEN in spec or "$" in spec or "%" in spec:
            return "git push with a refspec built from a substitution or variable is denied; name the branch."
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


def _config_reason(rest: list[str]) -> str:
    """``git config`` writes of risky keys (old and ``set``/``unset`` subcommand forms, any scope or file)."""
    positional: list[str] = []
    i = 0
    while i < len(rest):
        arg = rest[i]
        low = arg.casefold()
        if low in _CONFIG_READ:
            return ""
        if low in _CONFIG_VALUE_OPTS:
            i += 2
            continue
        if not arg.startswith("-"):
            positional.append(arg)
        i += 1
    if positional and positional[0].casefold() in _CONFIG_READ_SUB:
        return ""
    if positional and positional[0].casefold() in _CONFIG_WRITE_SUB:
        positional = positional[1:]
    if positional and _risky_git_key(positional[0]):
        return f"git config {positional[0]} writes are denied (alias, push refspec or hooks override)."
    return ""


def _git_reason(tokens: list[str], cwd: str) -> str:
    i = 1
    while i < len(tokens) and tokens[i].startswith("-"):
        opt, _, inline = tokens[i].partition("=")
        if opt in _GIT_VALUE_OPTS:
            value = inline or (tokens[i + 1] if i + 1 < len(tokens) else "")
            if opt in ("-c", "--config-env") and _risky_git_key(value.split("=", 1)[0]):
                return f"git {opt} {value.split('=', 1)[0]} is denied (alias, push refspec or hooks override)."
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
        return _config_reason(rest)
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


def _entry_points(tokens: list[str]) -> list[tuple[str, list[str]]]:
    """Every ``(normalized target, remaining tokens)`` the tokens start: ``-m``/``--module`` targets and script paths
    behind ``python``/``uv run``."""
    found: list[tuple[str, list[str]]] = []
    starts = [0] + [i + 1 for i, t in enumerate(tokens) if _PYTHON.match(_base(t))]
    for i in starts:
        while i < len(tokens) and tokens[i].startswith("-") and tokens[i] not in ("-m", "--module"):
            if tokens[i].startswith("--module=") or _ATTACHED_MODULE.match(tokens[i]):
                break
            i += 2 if tokens[i] in ("-X", "-W") else 1
        if i >= len(tokens):
            continue
        token = tokens[i]
        if _ATTACHED_MODULE.match(token):
            target, rest = token[2:], tokens[i + 1 :]
        elif token in ("-m", "--module"):
            target, rest = (tokens[i + 1] if i + 1 < len(tokens) else ""), tokens[i + 2 :]
        elif token.startswith("--module="):
            target, rest = token.split("=", 1)[1], tokens[i + 1 :]
        else:
            target, rest = token, tokens[i + 1 :]
        found.append((target.replace("\\", "/").replace(".", "/").casefold(), rest))
    return found


def _first_positional(rest: list[str]) -> str:
    """The ``igx_gov`` subcommand: the token right after the module or entry point, never a substring search."""
    return next((a for a in rest if not a.startswith("-")), "")


_IGX_GOV_ENTRY = ("igx_gov", "igx_gov/__main__", "igx_gov/__main__/py", "igx_gov/cli", "igx_gov/cli/py")


def _merge_invocation(tokens: list[str]) -> bool:
    """``python``/``uv run`` ``-m``/``--module`` ``igx_gov merge``/``review-record``, ``agent_merge`` or
    ``review_record``, or their script paths (T-IGX-178-A: review-record is bound like merge)."""
    for norm, rest in _entry_points(tokens):
        if norm.endswith(("agent_merge", "agent_merge/py", "review_record", "review_record/py")):
            return True
        if norm.endswith(_IGX_GOV_ENTRY) and ("merge" in rest or "review-record" in rest):
            return True
    return False


# igx_gov submodules a sub-agent may run directly; every other ``igx_gov.<module>`` is denied (fail closed).
SUBAGENT_IGX_GOV_MODULES = frozenset({"review_record"})
# igx_gov subcommands that merge or start a review or publication session.
SUBAGENT_DENIED_SUBCOMMANDS = frozenset({"merge", "publish-run", "review-run"})
_IGX_GOV_SUBMODULE = re.compile(r"igx_gov/([^/]+?)(?:/py)?$")
_SESSION_RUNNERS = ("publish_run", "publish_run/py", "review_run", "review_run/py")


def _subagent_publication(tokens: list[str]) -> bool:
    """True when these tokens merge or start a publication or review session and are not ``review-record``.

    Decided on the parsed entry point and the subcommand right after ``igx_gov`` only. A ``review-record`` named
    elsewhere (a redirection target, an argument, another segment) never excuses a merge. Module and script-path
    forms of ``publish_run``, ``review_run`` and ``agent_merge`` are denied; an unknown ``igx_gov.<module>`` is denied
    unless it is on ``SUBAGENT_IGX_GOV_MODULES``.
    """
    for norm, rest in _entry_points(tokens):
        if norm.endswith(("review_record", "review_record/py")):
            continue
        if norm.endswith(("agent_merge", "agent_merge/py") + _SESSION_RUNNERS):
            return True
        sub = _IGX_GOV_SUBMODULE.search(norm)
        if sub and sub.group(1) not in {"__main__", "cli"}:
            if sub.group(1) not in SUBAGENT_IGX_GOV_MODULES:
                return True
            continue
        if norm.endswith(_IGX_GOV_ENTRY):
            if _first_positional(rest) != "review-record" and SUBAGENT_DENIED_SUBCOMMANDS.intersection(rest):
                return True
    return False


def _subagent_exec_option(tokens: list[str]) -> bool:
    """``git grep -O`` / ``--open-files-in-pager`` and ``rg --hostname-bin`` run a program given as the value.

    Bundled short options and abbreviated long options count. The value is a shell command, so a sub-agent may not
    use them (the entry-point names inside it would never be parsed).
    """
    if not tokens:
        return False
    first = _base(tokens[0])
    if first in {"rg", "rg.exe"}:
        for word in tokens[1:]:
            if word == "--":
                break
            opt = word[2:].split("=", 1)[0]
            if word.startswith("--") and len(opt) >= 2 and "hostname-bin".startswith(opt):
                return True
        return False
    if first not in {"git", "git.exe"} or "grep" not in tokens[1:6]:
        return False
    for word in tokens[tokens.index("grep") + 1 :]:
        if word == "--":
            break
        if word.startswith("--"):
            opt = word[2:].split("=", 1)[0]
            if opt and "open-files-in-pager".startswith(opt):
                return True
        elif word.startswith("-") and "O" in word:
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


_PROFILE_UNKNOWN = "merge --session: cannot determine the Claude Desktop profile"


def _norm(parts: tuple[str, ...]) -> list[str]:
    return [os.path.normcase(p) for p in parts]


def _below(base: Path, path: Path) -> tuple[str, ...] | None:
    """Components of ``path`` below ``base`` (case-insensitive on Windows), or None when it is not below."""
    bp, pp = base.parts, path.parts
    if len(pp) < len(bp) or _norm(pp[: len(bp)]) != _norm(bp):
        return None
    return pp[len(bp) :]


def _unredirected(base: Path, path: Path) -> bool:
    """True when every component of ``path`` below ``base`` exists and is not a symlink or junction.

    Each prefix must resolve (strictly) inside the resolved ``base`` to the same relative path as its lexical one.
    """
    rel = _below(base, path)
    if rel is None or any(part in {"", ".", ".."} for part in rel):
        return False
    base_res = base.resolve(strict=True)
    for i in range(1, len(rel) + 1):
        res_rel = _below(base_res, base.joinpath(*rel[:i]).resolve(strict=True))
        if res_rel is None or _norm(res_rel) != _norm(rel[:i]):
            return False
    return True


def _env_dir(name: str) -> Path | None:
    value = os.environ.get(name, "")
    return Path(os.path.abspath(value)) if value else None


def _records_root(transcript: object) -> tuple[Path | None, Path | None, str]:
    """``(records root, base dir, kind)`` of the running CLI's Claude Desktop profile, else ``(None, None, why)``.

    Only host data is used: the payload ``transcript_path`` and the hook process ``USERPROFILE`` / ``APPDATA`` /
    ``LOCALAPPDATA``. Default profile: transcript ``<home>/.claude/projects/<project>/<file>`` (``<home>`` =
    ``USERPROFILE`` else the user home) and ``APPDATA`` set. Named profile: transcript
    ``<LOCALAPPDATA>/ClaudeDesktopProfiles/<p>/code/projects/<project>/<file>`` with ``<p>`` one plain component.
    Anything else (missing/odd/``..`` transcript, no file, both or neither layout, missing env, redirected dirs,
    any error) yields no root: there is no fallback to the default profile.
    """
    try:
        if not isinstance(transcript, str) or not transcript.strip():
            return None, None, "no transcript_path"
        raw = Path(transcript)
        if not raw.is_absolute() or ".." in raw.parts:
            return None, None, "transcript_path is not a normalised absolute path"
        lex = Path(os.path.abspath(transcript))
        home = _env_dir("USERPROFILE") or Path(os.path.abspath(Path.home()))
        appdata, local = _env_dir("APPDATA"), _env_dir("LOCALAPPDATA")
        profiles = local / "ClaudeDesktopProfiles" if local else None
        rel = _below(home, lex)
        is_default = rel is not None and len(rel) == 4 and _norm(rel[:2]) == _norm((".claude", "projects"))
        rel = _below(profiles, lex) if profiles else None
        is_named = (
            rel is not None
            and len(rel) == 5
            and _norm(rel[1:3]) == _norm(("code", "projects"))
            and rel[0] not in {"", ".", ".."}
        )
        if is_default == is_named:
            return (
                None,
                None,
                "transcript_path matches " + ("both profile layouts" if is_default else "no profile layout"),
            )
        if is_default:
            if appdata is None:
                return None, None, "APPDATA is not set"
            tbase, base = home, appdata
            root, kind = appdata / "Claude" / "claude-code-sessions", "default profile"
        else:
            assert rel is not None and profiles is not None  # noqa: S101
            tbase = base = profiles
            root, kind = profiles / rel[0] / "desktop" / "claude-code-sessions", f"profile {rel[0]}"
        if not lex.is_file() or not _unredirected(tbase, lex):
            return None, None, "transcript_path is not a regular file below its profile directory"
        return root, base, kind
    except Exception:  # noqa: BLE001 - fail closed
        return None, None, "profile lookup failed"


def _session_reason(tokens: list[str], payload_session: str, transcript: object = "") -> str:
    session = _flag(tokens, "--session")
    if _HEADLESS_SESSION.match(session) and not any("review" in t and "record" in t for t in tokens):
        # The publication session of ``igx_gov publish-run`` names only itself; the guard checks its transcript.
        if payload_session and session == f"cli_{payload_session}":
            return ""
        return "merge --session cli_<uuid> belongs to another session; use igx_gov publish-run."
    if not _LOCAL_SESSION.match(session):
        return (
            "merge needs --session local_<uuid> of this session; if this session may not merge, delegate with "
            "igx_gov publish-run (never a request for an Operator merge)."
        )
    try:
        root, base, kind = _records_root(transcript)
        if root is None or base is None:
            return f"{_PROFILE_UNKNOWN} ({kind})."
        if root.is_dir() and not _unredirected(base, root):
            return f"merge --session: the desktop session records root is redirected ({kind})."
        matches = sorted(root.glob(f"*/*/{session}.json")) if root.is_dir() else []
        if len(matches) != 1:
            return f"merge --session: expected one desktop session record in {kind}, found {len(matches)}."
        if not _unredirected(base, matches[0]):
            return f"merge --session: the desktop session record leaves its root ({kind})."
        record = json.loads(matches[0].read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - fail closed
        return "merge --session: the desktop session record is unreadable."
    if not isinstance(record, dict) or record.get("sessionId") != session:
        return "merge --session: the record sessionId differs from --session."
    if not payload_session or record.get("cliSessionId") != payload_session:
        return "merge --session: the record belongs to another session (cliSessionId mismatch)."
    return ""


_SUBAGENT_DENY = "a sub-agent never merges (agent_id is set); end with DONE and let the parent session publish."
_NAMES = re.compile(r"igx_gov|agent_merge|publish_run|publish-run|review_run|review-run|gh\s+pr\s+merge")
_PY_RUN = r"(?:uv run )?(?:python3?|py)(?:\.exe)? "
# Exact shapes a sub-agent may run when a segment names igx_gov, agent_merge, publish/review-run or gh pr merge.
SUBAGENT_IGX_GOV_SUBCOMMANDS = (
    "prepush",
    "ticket",
    "before-push",
    "pr-ready",
    "review-record",
    "lint",
    "inventory",
    "tests",  # read-only: prints the candidate test files of the current diff
)
_SA_ALLOWED_SHAPES = (
    re.compile(
        rf"^{_PY_RUN}-m scripts\.governance\.igx_gov (?:{'|'.join(SUBAGENT_IGX_GOV_SUBCOMMANDS)})"
        r"(?: (?P<args>[^$`]*))?$"
    ),
    re.compile(rf"^{_PY_RUN}-m scripts\.governance\.igx_gov\.review_record(?: (?P<args>[^$`]*))?$"),
    re.compile(rf"^{_PY_RUN}(?:\./)?scripts/governance/igx_gov/review_record\.py(?: (?P<args>[^$`]*))?$"),
)
# Read-only programs: a name may only appear as a path argument (any word for ``git commit`` messages).
_SA_READONLY = re.compile(
    r"^(?:uv run )?(?:git (?:diff|log|show|grep|add|commit|status|ls-files|blame)|rg|grep|cat|ruff|pytest"
    r"|(?:python3?|py)(?:\.exe)? -m pytest)(?: |$)"
)


def _sa_normalise(text: str) -> str:
    return re.sub(r"[\"']", "", text.casefold().replace("\\", "/"))


def _sa_segment_allowed(segment: str) -> bool:
    segment = " ".join(segment.split())
    for shape in _SA_ALLOWED_SHAPES:
        found = shape.match(segment)
        if found:
            # Arguments may not name another publication entry point or hide a substitution.
            return not _NAMES.search(found.group("args") or "")
    if (
        not _SA_READONLY.match(segment)
        or "$" in segment
        or "`" in segment
        or any(w.startswith("--pre") for w in segment.split())
    ):
        return False
    if segment.startswith(("git commit", "git grep", "rg ", "grep ")):  # message text or search pattern
        return True
    for word in segment.split():
        if _NAMES.search(word) and not ("/" in word or ".py" in word or "::" in word):
            return False
    return True


_SA_INTERPRETER = re.compile(
    r"(?:^|\s)(?:python\w*|py|pyw|bash|sh|zsh|pwsh|powershell|node|cmd|wsl|xargs|perl|ruby|deno|bun)(?:\.exe)?(?:\s|$)"
)
_SA_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'")


def _sa_split(command: str) -> tuple[list[str], bool]:
    """Quote-aware split on ``;`` ``&`` ``|`` parentheses and newlines: ``(segments, has a pipeline)``.

    A quoted span is data and never splits; a backslash escapes the next character outside single quotes.
    """
    segments: list[str] = []
    current: list[str] = []
    pipeline = False
    quote = ""
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            current.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < len(command):
                current.append(command[i + 1])
                i += 1
            elif ch == quote:
                quote = ""
        elif ch == "\\" and i + 1 < len(command):
            current += [ch, command[i + 1]]
            i += 1
        elif ch in "'\"":
            quote = ch
            current.append(ch)
        elif ch in ";&|()\n\r":
            j = i
            while j + 1 < len(command) and command[j + 1] in ";&|()\n\r":
                j += 1
            run = command[i : j + 1]
            pipeline = pipeline or ("|" in run and run != "||")
            segments.append("".join(current))
            current = []
            i = j
        else:
            current.append(ch)
        i += 1
    segments.append("".join(current))
    return segments, pipeline


_SA_GH_PR = re.compile(r"\s*gh(?:\.exe)?\s+pr\s+(?:create|view|checks|edit)(?=\s|$)")
_SA_PR_TEXT_OPT = re.compile(r"(?:--title|--body|-t|-b)(?:\s+|=)")
_SA_BODY_LINE = re.compile(
    r"^(?P<head>[ \t]*gh[ \t]+pr[ \t]+(?:create|edit)\b.*?[ \t])(?:--body|-b)[ =]\"\$\(cat[ \t]+"
    r"<<(?P<dash>-?)'(?P<delim>\w+)'$"
)
_SA_FILE_LINE = re.compile(
    r"^[ \t]*cat[ \t]*>[ \t]*(?P<path>\.tmp/[\w./-]+)[ \t]*<<(?P<dash>-?)[ \t]*(?P<q>['\"])(?P<delim>\w+)(?P=q)[ \t]*$"
)
_SA_FILE_SEGMENTS = re.compile(
    r"^(?:cat > \.tmp/[\w./-]+|gh(?:\.exe)? pr (?:create|view|checks|edit)(?: [^`$]*)?"
    r"|(?:tail|head)(?: -n)?(?: -?\d+)?)$"
)


def _sa_blank_pr_text(command: str) -> str | None:
    """Replace the quoted values of ``gh pr create|view|checks|edit`` text options with ``X``.

    Fails closed (None) unless the quote state is exact: a backslash, backtick or ``$`` outside a single-quoted
    literal, or a quote left open at the end, means the text cannot be modelled and nothing may be removed.
    """
    out: list[str] = []
    quote = ""
    gh = False
    at_start = True
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            if ch == quote:
                quote = ""
            elif quote == '"' and ch in "\\`$":
                return None
            out.append(ch)
        elif ch in "\\`$":
            return None
        elif ch in "'\"":
            quote = ch
            out.append(ch)
            at_start = False
        elif ch in ";&|()\n":
            out.append(ch)
            gh = False
            at_start = True
        else:
            if at_start and not ch.isspace():
                gh = bool(_SA_GH_PR.match(command, i))
                at_start = False
            opt = _SA_PR_TEXT_OPT.match(command, i) if gh and (i == 0 or command[i - 1].isspace()) else None
            if opt and opt.end() < len(command) and command[opt.end()] in "'\"":
                end = command.find(command[opt.end()], opt.end() + 1)
                if end > 0 and (end + 1 == len(command) or command[end + 1] in " \t;&|()\n"):
                    value = command[opt.end() + 1 : end]
                    if command[opt.end()] == "'" or not re.search(r"[$`\\]", value):
                        out.append(command[i : opt.end()] + "X")
                        i = end + 1
                        at_start = False
                        continue
            out.append(ch)
        i += 1
    return None if quote else "".join(out)


def _sa_inert_view(command: str) -> str:
    """The command with inert descriptive text removed, for the mention scan only; unchanged unless recognised.

    Fail closed: the original command (strict scan) is returned for CRLF, more than one heredoc, a heredoc the shared
    ``_split_heredocs`` parser cannot split, a delimiter line that occurs more than once, a heredoc line that is not
    ``cat > .tmp/<file> <<'E'`` or ``gh pr create|edit ... --body "$(cat <<'E'``, any backslash, backtick or ``$``
    outside a single-quoted literal, an open quote, ``<<`` left over, or ``<``/``>`` in a ``gh pr`` segment.
    Removed: that one heredoc body and the quoted values of ``gh pr`` text options. After a file heredoc every
    remaining segment must be that ``cat >``, a ``gh pr`` call or ``head``/``tail``.
    """
    split = None if "\r" in command else _split_heredocs(command, posix=True)
    if split is None or len(split[1]) > 1:
        return command
    view, docs = split
    wrote = False
    if docs:
        line, _, quoted = docs[0]
        file_form = _SA_FILE_LINE.match(line)
        found = file_form or _SA_BODY_LINE.match(line)
        if not quoted or not found or ".." in line or view.count(line + "\n") != 1:
            return command
        delim, dash = found.group("delim"), found.group("dash") == "-"
        hits = [x for x in command.split("\n") if x.strip() == delim]
        if len(hits) != 1 or hits[0].lstrip("\t" if dash else "") != delim:
            return command
        pre, _, tail = view.partition(line + "\n")
        if file_form:
            view, wrote = f"{pre}cat > {found.group('path')}\n{tail}", True
        elif tail.startswith('\n)"') and (len(tail) == 3 or tail[3] in " \t;&|\n"):
            view = f"{pre}{found.group('head')}--body X{tail[3:]}"
        else:
            return command
    text = _sa_blank_pr_text(view)
    if text is None or "<<" in text:
        return command
    segments, _ = _sa_split(re.sub(r"(?<=\s)\d?>&\d(?=\s|$)", "", text))
    for segment in segments:
        if _SA_GH_PR.match(segment) and re.search(r"[<>]", segment):
            return command
        if wrote and segment.strip() and not _SA_FILE_SEGMENTS.match(" ".join(segment.split())):
            return command
    return text


def _subagent_mentions_denied(command: str) -> bool:
    """Fail-closed rule for a sub-agent: any mention of a publication name outside an allowed shape is denied.

    Inert descriptive text (see ``_sa_inert_view``) is not an executable position and is removed first.

    Works on the raw text (quotes removed, ``\\`` as ``/``) and every quote-aware segment, so nested ``-c`` strings,
    heredocs, env prefixes and attached ``-m`` cannot hide a name. With a mention present the command is also denied
    when it has a pipeline, a process substitution, a backtick, a redirection or output option on the mentioning
    segment, or any other interpreter or shell segment (a protected file could be fed to it).
    """
    command = _sa_inert_view(command)
    if not _NAMES.search(_sa_normalise(command)):
        return False
    if "`" in command or re.search(r"[<>]\(", command):
        return True
    segments, pipeline = _sa_split(_strip_comments(command))  # a comment holding a quote must not merge two lines
    if pipeline:
        return True
    for raw in segments:
        text = _sa_normalise(raw).strip()
        mentions = bool(_NAMES.search(text))
        allowed = _sa_segment_allowed(text)
        if mentions and not allowed:
            return True
        if mentions and re.search(r"[<>]|--output", _SA_QUOTED.sub("", raw)):
            return True
        if not allowed and _SA_INTERPRETER.search(" ".join(text.split())):
            return True
    return False


_PARENT_RISK = re.compile(r"agent_merge|publish_run|publish-run|review_run|review-run|igx_gov.*\bmerge\b")
_PARENT_EXECUTORS = re.compile(
    r"^(?:pythonw?\d*(?:\.\d+)?|pyw?|bash|sh|zsh|dash|pwsh|powershell|cmd|node|wsl)(?:\.exe)?$"
)


def _unparsed_publication(tokens: list[str]) -> bool:
    """A parent segment run by an interpreter or shell that names a publication entry point in no known form.

    Any other program (git, gh, ls, sed, mypy, ...) is untouched: it cannot execute the entry point by itself.
    """
    if not tokens or not _PARENT_EXECUTORS.match(_base(tokens[0])):
        return False
    text = _sa_normalise(" ".join(tokens))
    if not _PARENT_RISK.search(text) or _sa_segment_allowed(text):
        return False
    for norm, rest in _entry_points(tokens):
        if norm.endswith(("publish_run", "publish_run/py", "review_run", "review_run/py")):
            return False
        if norm.endswith(_IGX_GOV_ENTRY) and _first_positional(rest) in {"publish-run", "review-run", "pr-ready"}:
            return False
    return not _merge_invocation(tokens)


def publication_reason(
    command: str,
    cwd: str,
    payload_session: str,
    *,
    posix: bool = True,
    transcript: str = "",
    agent_id: str = "",
    _depth: int = 0,
) -> str:
    """Deny reason for pushes to development, GitHub writes and unbound merges, else an empty string."""
    if _depth > _MAX_DEPTH:
        return "command nesting is too deep to inspect; denied."

    def nested(text: str, inner_posix: bool) -> str:
        return publication_reason(
            text, cwd, payload_session, posix=inner_posix, transcript=transcript, agent_id=agent_id, _depth=_depth + 1
        )

    if agent_id and _depth == 0 and _subagent_mentions_denied(command):
        return (
            "a sub-agent never merges (agent_id is set); end with DONE and let the parent session publish. "
            "A publication entry-point name (igx_gov, agent_merge, publish/review-run, gh pr merge) stands in an "
            "executable position of this command; nothing was run. Only igx_gov "
            + "/".join(SUBAGENT_IGX_GOV_SUBCOMMANDS)
            + " run. Put PR or other description text in a file (cat > .tmp/... <<'E') and pass --body-file."
        )
    original = command
    reason = _env_config_reason(original) or _operator_env_reason(original, posix=posix)
    if reason:
        return reason
    if not posix:
        command = _PS_HERESTRING.sub(_inline_herestring, command)
    split = _split_heredocs(command, posix=posix)
    if split is None:
        return _keyword_fallback(original)
    command, docs = split
    for line, body, quoted in docs:
        reason = nested(body, posix) if _line_feeds_shell(line, posix=posix) else ""
        if not reason and not quoted:  # an unquoted heredoc expands $(...) and backticks
            subs = _split_substitutions(body, posix=posix)
            reason = (
                _keyword_fallback(body)
                if subs is None
                else next(filter(None, map(lambda t: nested(t, posix), subs[1])), "")
            )
        if reason:
            return reason
    subs = _split_substitutions(command, posix=posix)
    if subs is None:
        return _keyword_fallback(original)
    command, inner_texts = subs
    if not posix:
        # Conservative: a PowerShell command may be relayed to a POSIX shell, so backtick spans are analysed too,
        # except inside single-quoted strings and here-strings, which PowerShell never expands.
        inner_texts = [*inner_texts, *re.findall(r"`([^`]+)`", _PS_LITERALS.sub("", command))]
    for text in inner_texts:
        reason = nested(text, posix)
        if reason:
            return reason
    segments = _pub_segments(command, posix=posix)
    if segments is None:
        return _keyword_fallback(original)
    if agent_id and any(_subagent_exec_option(tokens) for tokens in segments):
        return "a sub-agent may not use git grep -O or rg --hostname-bin (they run a program given as the value)."
    if agent_id and any(_subagent_publication(tokens) for tokens in segments):
        # Judged over the whole chain first: an earlier review-record segment must not hide a later merge.
        return _SUBAGENT_DENY
    for tokens in segments:
        first = _base(tokens[0])
        inner = _nested_text(tokens, command)
        if inner is not None:
            text, inner_posix = inner
            if text.startswith(("__IGX_STDIN__", "__IGX_ENCODED__", "__IGX_XARGS__")):
                return f"{tokens[0]} runs text that cannot be inspected and names a publication command; denied."
            reason = nested(text, inner_posix) if text else ""
            if reason:
                return reason
            continue
        if "api.github.com" in " ".join(tokens).casefold() and first not in {"gh", "gh.exe"}:
            return "direct HTTP calls to api.github.com are denied; use gh (reads only)."
        reason = ""
        if first in {"git", "git.exe"}:
            reason = _git_reason(tokens, cwd)
        elif first in {"gh", "gh.exe"}:
            reason = _gh_reason(tokens)
        if reason:
            return reason
        if agent_id and _subagent_publication(tokens):
            return _SUBAGENT_DENY
        if not _merge_invocation(tokens) and _unparsed_publication(tokens):
            return "a command names a merge or publication entry point in a form the guard cannot parse; denied."
        if _merge_invocation(tokens):
            # A sub-agent shares its parent's session id, so the record lookup cannot tell them apart: the hook's
            # native agent_id can. A sub-agent never merges; it reports DONE and its parent publishes.
            reason = _session_reason(tokens, payload_session, transcript)
            if reason:
                return reason
            differs = _self_check(cwd)
            if differs:
                return f"merge self-check: working copy differs from origin/development: {differs[:5]}"
    return ""


def scope_verdict(data: dict, command: str, cwd: str, *, posix: bool = True) -> tuple[str, str]:
    """Ownership verdict for discarding or removing git operations (see ``igx_git_scope``)."""
    import igx_git_scope  # noqa: PLC0415 - inside main's try, so a broken module denies instead of failing open

    if posix:
        split = _split_heredocs(command, posix=True)
        text = split[0] if split else command
    else:
        text = _PS_HERESTRING.sub(" ", command)
    project = os.environ.get("CLAUDE_PROJECT_DIR") or ""
    return igx_git_scope.verdict(_pub_segments(text, posix=posix) or [], data, cwd, project)


_BOUNDED_NAME = re.compile(r"igx_bounded", re.I)
_BOUNDED_DASHES = re.compile(r"""(?<=[\s'"])--(?=[\s'"])""")


def _wrapped_commands(command: str) -> list[str]:
    """Commands handed to the bounded wrapper (``igx_bounded.py run ... -- <command>``, which requires the ``--``).

    The wrapper itself refuses any command that names ``git`` or ``gh``; this is the second, independent barrier.

    Every text that follows a ``--`` after the wrapper's name is returned, so each is judged in addition to the
    whole command: the wrapper can add a deny and can never remove one.
    """
    first = _BOUNDED_NAME.search(command)
    if not first:
        return []
    found: list[str] = []
    for match in _BOUNDED_DASHES.finditer(command, first.end()):
        inner = command[match.end() :]
        if inner[:1] in ("'", '"'):  # the closing quote of a quoted separator
            inner = inner[1:]
        found.append(inner)
        for quote in ("'", '"'):  # the wrapper call sits in a quoted shell string: drop that string's end
            if inner.count(quote) % 2:
                cut = inner.rfind(quote)
                found.append(inner[:cut] + " " + inner[cut + 1 :])
    return found


_PYTEST_RUN = re.compile(r"(?<![\w./\\-])pytest(?![\w/\\.-])")


def _test_log_hint(data: dict) -> str:
    """Advisory line for a pytest run without a log (folded in from ``igx_test_log_hint``); never raises."""
    try:
        if data.get("tool_name") != "Bash":
            return ""
        import igx_test_log_hint  # noqa: PLC0415 - only loaded for a command that mentions pytest

        if not _PYTEST_RUN.search(str((data.get("tool_input") or {}).get("command", ""))):
            return ""  # a path such as build/pytest/... is no test run
        out = igx_test_log_hint.handle(data)
        return str(out["hookSpecificOutput"]["additionalContext"]) if out else ""
    except Exception:  # noqa: BLE001 - an advisory helper must never break a session
        return ""


def _ask_with_hint(reason: str, hint: str) -> int:
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": reason,
            "additionalContext": hint,
        }
    }
    sys.stdout.write(json.dumps(out))
    return 0


def _goal_reason(data: dict) -> str | None:
    """One guarded call into the goal record: a deny reason (superseded lease) or None; never raises."""
    try:
        return igx_goal.shell_guard_hook(data) if igx_goal is not None else None
    except BaseException:  # noqa: BLE001 - never changes a decision unless it returns a deny reason
        return None


def main() -> int:
    try:
        import igx_wait_guard  # noqa: PLC0415 - inside the try, so a broken module denies instead of failing open

        data = lib.load_input()
        tool = data.get("tool_name")
        if tool not in ("Bash", "PowerShell"):
            return 0
        command = str((data.get("tool_input") or {}).get("command", ""))
        cwd = str(data.get("cwd", ""))
        posix = tool == "Bash"
        reason = publication_reason(
            command,
            cwd,
            str(data.get("session_id") or ""),
            posix=posix,
            transcript=str(data.get("transcript_path") or ""),
            agent_id=str(data.get("agent_id") or ""),
        )
        decision, why = scope_verdict(data, command, cwd, posix=posix)
        for inner in _wrapped_commands(command):
            reason = reason or publication_reason(
                inner,
                cwd,
                str(data.get("session_id") or ""),
                posix=posix,
                transcript=str(data.get("transcript_path") or ""),
                agent_id=str(data.get("agent_id") or ""),
            )
            inner_decision, inner_why = scope_verdict(data, inner, cwd, posix=posix)
            if inner_decision == "deny" and decision != "deny":
                decision, why = inner_decision, inner_why
            elif inner_decision == "ask" and decision not in ("deny", "ask"):
                decision, why = inner_decision, inner_why
        waiting = igx_wait_guard.wait_reason(command)
    except Exception as exc:  # noqa: BLE001 - the publication guard never fails open
        print(f"igx_bash_guard: publication check failed ({type(exc).__name__}); denied.", file=sys.stderr)
        return 2
    if reason or decision == "deny":
        return lib.deny(reason or why)
    if waiting:
        return lib.deny(waiting)
    goal_reason = _goal_reason(data)
    if goal_reason:
        return lib.deny(goal_reason)
    if not lib.disabled():
        reason = check(command, cwd, posix=posix)
        if reason:
            return lib.deny(reason)
    if _GOAL_RESUME.search(command):
        return lib.ask("igx_goal resume clears an Operator stop: only on an explicit Operator decision.")
    hint = _test_log_hint(data)
    if decision == "ask":
        return _ask_with_hint(why, hint) if hint else lib.ask(why)
    if hint:
        sys.stdout.write(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": hint}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
