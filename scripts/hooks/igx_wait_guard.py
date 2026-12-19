"""Wait-loop check for the Bash / PowerShell PreToolUse guard (called by ``igx_bash_guard``).

A long command is awaited through the host's completion notification, never by a loop that sleeps or tests for a
file. On this host a foreground command is moved to the background instead of being stopped, so every re-issued
wait loop becomes one more process that never ends. This check denies:

* ``while`` / ``until`` loops (shell, PowerShell, inline Python) that sleep or test for a file;
* ``for`` / ``foreach`` loops that sleep, unless the iteration count is literal, at most ``MAX_ITERATIONS``, and
  the total sleep is at most ``MAX_SLEEP_S`` (a counted retry);
* sleeps outside loops above ``MAX_SLEEP_S`` in total, or with a non-literal duration;
* followers without an end: ``tail -f``, ``Get-Content -Wait``, ``Wait-Process`` without ``-Timeout``.

It is stateless and reads only the command text. Loops are found in quoted text too (``bash -c '...'``, a
here-document that writes a runner script). Known limit of a text check: a plain long sleep hidden in a quoted
string, a here-document or a script file (``bash -c 'sleep 600'``) is not seen here; such a
command still ends, and the wait contract plus the bounded wrapper cover it.
"""

from __future__ import annotations

import re

MAX_ITERATIONS = 5
MAX_SLEEP_S = 60

ADVICE = (
    "Start the long command once with `run_in_background: true` as "
    "`python scripts/hooks/igx_bounded.py run --name <task> --limit <seconds> -- <command>`; its end arrives as a "
    "task notification with the exit code. Meanwhile take the next independent step, or end the turn with "
    "`WAITING: <task>`. Real state after a restart or a resume: `python scripts/hooks/igx_bounded.py status`."
)

_SLEEP_WORD = r"(?:sleep|start-sleep|timeout(?:\.exe)?\s+/t)"
_SH_LOOP = re.compile(
    r"(?<![\w.-])(while|until)\b(?P<cond>[^\n]*?)[;\n]\s*do\b(?P<body>.*?)(?<![\w.-])done\b", re.S | re.I
)
_SH_FOR = re.compile(r"(?<![\w.-])for\b(?P<head>[^\n;]*)[;\n]\s*do\b(?P<body>.*?)(?<![\w.-])done\b", re.S | re.I)
_PS_WHILE = re.compile(r"(?<![\w.-])(?:while|until)\s*\((?P<cond>[^{}]*)\)", re.I)
_PS_ANY_WHILE = re.compile(r"(?<![\w.-])(?:while|until)\s*\(", re.I)
_READS = re.compile(r"\s*(?:IFS=\S*\s+)?read\b")
_PS_DO = re.compile(r"(?<![\w.-])do\s*\{", re.I)
_PS_FOR = re.compile(r"(?<![\w.-])for\s*\(|\.foreach\s*\(", re.I)
_SH_FOR_HEAD = re.compile(r"(?<![\w.-])for\b[^\n;]*[;\n]\s*do\b", re.I)
_QUOTED = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'", re.S)
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2\b", re.S)
_PS_FOREACH = re.compile(
    r"(?<![\w.-])foreach\s*\(\s*\$\w+\s+in\s+(?P<seq>[^)]*)\)|(?<!\S)(?P<pipe>\S+)\s*\|\s*(?:foreach-object|foreach|%)\s*(?:-process\s+)?\{",
    re.I,
)
_PS_RANGE = re.compile(r"^\(?\s*(\d+)\s*\.\.\s*(\d+)\s*\)?$")
_PY_LOOP = re.compile(r"(?<![\w.])while\b[^\n]*:(?:.|\n)*?\bsleep\s*\(", re.I)
_FILE_TEST = re.compile(r"(?:\[\s*!?\s*-[efsdr]\s|(?<![\w.-])test\s+!?\s*-[efsdr]\s|test-path|os\.path\.exists)", re.I)
_CMD_POS = (
    r"(?:^|[;&|({}\n]|(?<![\w.-])(?:do|then|else|while|until|if|nohup|command|exec|time|sudo))"
    r"\s*(?:\w+=\S*\s+)*(?:[\w.]*/)?"
)
_SLEEP = re.compile(rf"{_CMD_POS}{_SLEEP_WORD}(?=\s|$)(?P<args>[^\n;|&)}}]*)", re.I)
_HAS_SLEEP = _SLEEP
_PROC_TEST = re.compile(r"(?<![\w.-])(?:kill\s+-0|pgrep|pidof|tasklist|get-process)\b", re.I)
_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)?|\.\d+)$")
_TAIL_F = re.compile(r"(?<![\w.-])tail\b[^\n;|&]*?\s-(?:[a-zA-Z0-9]*[fF][a-zA-Z0-9]*\b|-follow\b)")
_GC_WAIT = re.compile(r"(?<![\w.-])(?:get-content|gc|cat|type)\b[^\n;|&]*\s-wait\b", re.I)
_WAIT_PROCESS = re.compile(r"(?<![\w.-])wait-(?:process|job)\b(?P<args>[^\n;|]*)", re.I)
_BOUND = re.compile(r"(?<![\w.-])timeout\s+(?:-\S+\s+(?:\d+[smh]?\s+(?=\d))?)*\d+[smh]?\s+tail\b")


def _sleep_seconds(args: str) -> float | None:
    """Seconds of one sleep call; ``None`` when the duration is not a literal number."""
    words = args.replace("=", " ").split()
    unit = 1.0
    for word in words:
        low = word.lower().strip("'\"")
        if low in ("-milliseconds", "-m", "-ms"):
            unit = 0.001
        elif low in ("-seconds", "-s", "/t", "/nobreak"):
            continue
        elif _NUMBER.match(low):
            return float(low) * unit
        elif re.match(r"^\d+(?:\.\d+)?[smh]$", low):
            return float(low[:-1]) * {"s": 1, "m": 60, "h": 3600}[low[-1]]
        else:
            return None
    return None


def _total_sleep(text: str) -> float | None:
    total = 0.0
    for match in _SLEEP.finditer(text):
        seconds = _sleep_seconds(match.group("args"))
        if seconds is None:
            return None
        total += seconds
    return total


def _sh_iterations(head: str) -> int | None:
    """Literal iteration count of ``for x in a b c``; ``None`` when it cannot be counted from the text."""
    match = re.match(r"\s*\w+\s+in\s+(.*)$", head.strip(), re.S)
    if not match:
        return None
    words = match.group(1).split()
    if not words or any(re.search(r"[$`{*?]", word) for word in words):
        return None
    return len(words)


def _ps_iterations(seq: str) -> int | None:
    match = _PS_RANGE.match(seq.strip())
    if match:
        return abs(int(match.group(2)) - int(match.group(1))) + 1
    items = [item for item in seq.strip().strip("@()").split(",") if item.strip()]
    if len(items) > 1 and not any("$" in item or ".." in item for item in items):
        return len(items)
    return None


def _block(text: str, start: int) -> str:
    """The ``{ ... }`` block that opens at or after ``start`` (to its matching brace, else to the end)."""
    opened = text.find("{", start)
    if opened < 0:
        return text[start:]
    depth = 0
    for index in range(opened, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[opened : index + 1]
    return text[opened:]


def _counted(iterations: int | None, body: str) -> str:
    if iterations is None:
        return "a loop that sleeps without a literal iteration count"
    per_pass = _total_sleep(body)
    if per_pass is None:
        return "a loop that sleeps for a non-literal duration"
    if iterations > MAX_ITERATIONS or iterations * per_pass > MAX_SLEEP_S:
        return f"a sleeping loop above {MAX_ITERATIONS} iterations or {MAX_SLEEP_S} s in total"
    return ""


def _unquoted(text: str) -> str:
    return _QUOTED.sub('""', _HEREDOC.sub(" ", text))


def _finding(command: str) -> str:
    text = command
    for match in _SH_LOOP.finditer(text):
        reads = _READS.match(match.group("cond"))  # `while read x`: ends with its input, a file test is no wait
        if (
            _HAS_SLEEP.search(match.group(0))
            or (not reads and _FILE_TEST.search(match.group(0)))
            or _PROC_TEST.search(match.group("cond"))
        ):
            return f"a `{match.group(1).lower()}` loop that sleeps or tests for a file or a process"
    for match in _PS_WHILE.finditer(text):
        seen = match.group("cond") + _block(text, match.end())
        if _HAS_SLEEP.search(text) or _FILE_TEST.search(seen) or _PROC_TEST.search(match.group("cond")):
            return "a `while`/`until` loop that sleeps or tests for a file or a process"
    if (_PS_DO.search(text) or _PS_FOR.search(text) or _PS_ANY_WHILE.search(text)) and _HAS_SLEEP.search(text):
        return "a `while`/`do`/`for(;;)` loop that sleeps"
    if _PY_LOOP.search(text):
        return "an inline `while` loop that sleeps"
    if len(_SH_FOR_HEAD.findall(text)) + len(_PS_FOREACH.findall(text)) > 1 and _HAS_SLEEP.search(text):
        return "several counted loops with a sleep (their passes multiply)"
    counted_spans: list[tuple[int, int]] = []
    for match in _SH_FOR.finditer(text):
        if _HAS_SLEEP.search(match.group("body")):
            problem = _counted(_sh_iterations(match.group("head")), match.group("body"))
            if problem:
                return problem
            counted_spans.append(match.span())
    for match in _PS_FOREACH.finditer(text):
        opened = match.end() - 1 if match.group("pipe") else match.end()
        body = _block(text, opened)
        if _HAS_SLEEP.search(body):
            problem = _counted(_ps_iterations(match.group("seq") or match.group("pipe") or ""), body)
            if problem:
                return problem
            begin = text.find(body, match.start())
            counted_spans.append((match.start(), begin + len(body)))
    outside = text
    for start, end in sorted(counted_spans, reverse=True):
        outside = outside[:start] + outside[end:]
    # What follows is judged outside quoted text and here-documents: a pattern, a message or prose is no command.
    text = _unquoted(text)
    total = _total_sleep(_unquoted(outside))
    if total is None:
        return "a sleep with a non-literal duration"
    if total > MAX_SLEEP_S:
        return f"sleeps of more than {MAX_SLEEP_S} s in one command"
    if _TAIL_F.search(text) and not _BOUND.search(text):
        return "`tail -f` without an end"
    if _GC_WAIT.search(text):
        return "`Get-Content -Wait` without an end"
    for match in _WAIT_PROCESS.finditer(text):
        if not re.search(r"\s-timeout\b", match.group("args"), re.I):
            return "`Wait-Process`/`Wait-Job` without `-Timeout`"
    return ""


def wait_reason(command: str) -> str:
    """Deny reason for a command that waits by looping, sleeping long or following without an end; else ``""``."""
    if not command or not re.search(
        r"sleep|timeout|tail|-wait|wait-process|wait-job|\[|test|while|until", command, re.I
    ):
        return ""
    finding = _finding(command)
    return f"Wait loop denied: {finding}. {ADVICE}" if finding else ""
