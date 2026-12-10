"""Wait-loop check of the Bash / PowerShell guard: unbounded waits denied, bounded technical operations allowed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.hooks import igx_wait_guard as guard

ROOT = Path(__file__).resolve().parents[3]

# The commands of the incident that motivated the check, plus their close variants.
DENIED = [
    "until [ -f .tmp/proof/ec-q2a/alldone ]; do sleep 60; done",
    "until [ -f .tmp/proof/ec-q2a/ec17.exit ]; do sleep 20; done; cat .tmp/proof/ec-q2a/ec17.exit",
    "until [ -f .tmp/proof/ec-q2a/alldone ]; do sleep 30; done; ls .tmp/proof/ec-q2a",
    "while [ ! -f out/done ]; do sleep 5; done",
    "while [ ! -e out/done ]\ndo\n  sleep 5\ndone",
    "while true; do gh pr checks 12 && break; sleep 30; done",
    "while ! test -f x; do :; done",
    "bash -c 'until [ -f x ]; do sleep 10; done'",
    "cat > run.sh <<'X'\nuntil [ -f alldone ]; do sleep 60; done\nX",
    "for i in $(seq 1 100); do sleep 10; done",
    "for i in {1..50}; do sleep 2; done",
    "for i in 1 2 3 4 5 6; do sleep 1; done",
    "for i in 1 2 3; do sleep 30; done",
    "sleep 300; cat result.txt",
    "sleep 45 && sleep 45",
    "sleep $DELAY",
    "tail -f .tmp/session/x/pytest.log",
    "tail -n 20 -F log.txt",
    "python -c \"import time, os\nwhile not os.path.exists('done'):\n    time.sleep(5)\"",
    "while (-not (Test-Path .tmp/x/alldone)) { Start-Sleep -Seconds 60 }",
    "while ($true) { if (Test-Path done) { break }; Start-Sleep 10 }",
    "do { Start-Sleep -Seconds 5 } until (Test-Path done)",
    "for (;;) { Start-Sleep 5 }",
    "1..100 | ForEach-Object { Start-Sleep -Seconds 5 }",
    "foreach ($i in 1..10) { Start-Sleep -Seconds 10 }",
    "Start-Sleep -Seconds 600",
    "Start-Sleep -Seconds $wait",
    "Get-Content .tmp/x/log.txt -Wait",
    "Wait-Process -Id 4242",
    "timeout /t 300 /nobreak",
    "while true; do [ -f x ] && break; /bin/sleep 5; done",
    "while sleep 5; [ ! -f x ]; do :; done",
    "while kill -0 $pid; do :; done",
    "nohup sleep 600",
    "tail -fn 20 run.log",
    "Wait-Job -Id 3",
    "1..1000 | foreach { Start-Sleep 30 }",
    "1..1000 | ForEach-Object -Process { Start-Sleep 30 }",
    "(1..1000).ForEach({ Start-Sleep 30 })",
    "for a in 1 2 3; do for b in 1 2 3; do sleep 12; done; done",
    "while ($true) { if (Test-Path done) { break } }",
    "while (Get-Process -Id 5 -ErrorAction SilentlyContinue) { }",
    "time sleep 600",
    "X=1 sleep 600",
    "while ($true) { if ($job.State -eq 'Completed') { break } Start-Sleep 5 }",
    "foreach ($i in 1..500) { if ($x) { break } Start-Sleep 5 }",
    "if ($x) { 'ok' } Start-Sleep 600",
    "while (Get-Job | Where-Object { $_.State -eq 'Running' }) { Start-Sleep 5 }",
    "cat list | while read f; do sleep 30; done",
]

ALLOWED = [
    "git status --short",
    "uv run pytest -q tests/unit/governance > .tmp/session/x/pytest.log 2>&1",
    "gh pr view 12 --json state",
    "python scripts/hooks/igx_bounded.py run --name unit --limit 900 -- uv run pytest -q tests/unit",
    "python scripts/hooks/igx_bounded.py status",
    "sleep 2; curl -s http://localhost:8000/health",
    "for i in 1 2 3; do curl -sf http://localhost:8000/health && break; sleep 2; done",
    "for f in a.py b.py; do ruff check $f; done",
    'while read -r line; do echo "$line"; done < list.txt',
    'grep -n "sleep" scripts/hooks/igx_wait_guard.py',
    'git commit -m "Deny wait loops that sleep until a file appears"',
    "echo 'do not sleep here'",
    "tail -n 40 .tmp/session/x/pytest.log",
    "timeout 30 tail -f server.log",
    "timeout 600 uv run pytest -q tests/unit/hooks",
    "Start-Sleep -Seconds 3; Get-Process python",
    "Start-Sleep -Milliseconds 500",
    "1..3 | ForEach-Object { Start-Sleep -Seconds 2; Test-Path out.txt }",
    "foreach ($i in 1..3) { Start-Sleep -Seconds 5 }",
    "Get-ChildItem | ForEach-Object { $_.Name }; Start-Sleep 2",
    "Get-Content .tmp/x/log.txt -Tail 20",
    "Wait-Process -Id 4242 -Timeout 30",
    "Select-String -Path a.ps1 -Pattern 'Start-Sleep'",
    "python -c \"import time; time.sleep(1); print('ok')\"",
    "if [ -f x ]; then echo yes; fi",
    "Test-Path .tmp/x/done",
    'grep -E "foo|sleep" notes.txt',
    'rg "(sleep|poll)" src',
    'gh pr create --title t --body "Deny wait loops (sleep, Start-Sleep) in the guard"',
    "Wait-Job -Id 3 -Timeout 30",
    "tail -n 20 run.log",
    'grep -n "tail -f" scripts/hooks/igx_wait_guard.py',
    'git commit -m "Deny tail -f without an end"',
    'rg -n "Wait-Process|Wait-Job" scripts/hooks',
    'grep -En "wait|sleep [0-9]+" run.sh',
    "git commit -F - <<'EOF'\nsubject\n\nsleep loops are denied.\nEOF",
    'gh pr create --title t --body "while loops; sleep above 60 s is denied"',
    "timeout -k 5 30 tail -f run.log",
    'git diff --name-only | while read f; do [ -f "$f" ] && wc -l "$f"; done',
    "sleep .5; git status",
    "Get-Content a.log -Tail 5 && Start-Process x -Wait",
]


def test_a_long_token_is_judged_quickly() -> None:
    import time

    began = time.monotonic()
    assert guard.wait_reason("echo [" + "A" * 60000 + "] | % { $_ }") == ""
    assert time.monotonic() - began < 2


@pytest.mark.parametrize("command", DENIED)
def test_unbounded_wait_is_denied_with_the_native_path_named(command: str) -> None:
    reason = guard.wait_reason(command)
    assert reason.startswith("Wait loop denied"), command
    assert "run_in_background" in reason and "igx_bounded.py" in reason


@pytest.mark.parametrize("command", ALLOWED)
def test_bounded_technical_operation_is_allowed(command: str) -> None:
    assert guard.wait_reason(command) == "", command


@pytest.mark.parametrize(("tool", "command"), [("Bash", DENIED[0]), ("PowerShell", DENIED[19])])
def test_bash_guard_denies_a_wait_loop_even_with_the_kill_switch(tmp_path: Path, tool: str, command: str) -> None:
    payload = {"tool_name": tool, "tool_input": {"command": command, "run_in_background": True}, "cwd": str(tmp_path)}
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts" / "hooks" / "igx_bash_guard.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
        env={**__import__("os").environ, "IGX_HOOKS": "off"},
    )
    out = json.loads(done.stdout)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "Wait loop denied" in out["hookSpecificOutput"]["permissionDecisionReason"]
