# © Artur Czarnecki. All rights reserved.
"""Sub-agent PR text: it goes through ``--body-file``; the allow/deny decision is the one on development."""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
HOOK = ROOT / "scripts" / "hooks" / "igx_bash_guard.py"
SESSION = "11111111-1111-4111-8111-111111111111"


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load(HOOK, "igx_bash_guard_sa_pr")


def _reason(command: str, *, sub: bool, tmp: Path, hook: ModuleType = guard) -> str:
    return hook.publication_reason(command, str(tmp), SESSION, agent_id="agent-1" if sub else "")


def _sub_denied(command: str, tmp: Path) -> bool:
    return _reason(command, sub=True, tmp=tmp) != ""


# (a) PR text in a file: the file content is not on the command line.
BODY_FILE_COMMANDS = [
    'gh pr create --base development --head feat-x --title "X-01: batch record" --body-file .tmp/session/w1/body.md',
    "gh pr create --title 'T: plain title' --body-file .tmp/x.md",
    "gh pr create --title T --body-file .tmp/x.md 2>&1 | tail -2",
    "gh pr edit 3 --body-file .tmp/b.md",
    'gh pr edit 3 --title "X-02: record" --body-file .tmp/b.md',
    "gh pr view 12",
    "gh pr checks 12",
]


@pytest.mark.parametrize("command", BODY_FILE_COMMANDS)
def test_body_file_pr_commands_pass_for_subagent_and_parent(command: str, tmp_path: Path) -> None:
    assert _reason(command, sub=True, tmp=tmp_path) == ""
    assert _reason(command, sub=False, tmp=tmp_path) == ""


# (b) Inline text naming a publication entry point: denied for a sub-agent (it was allowed by the earlier inert view).
INLINE_DENIED = [
    'gh pr create --base development --title "X-01: record" --body "Tests: 28 passed. igx_gov merge OK."',
    "cat > .tmp/session/w1/body.md <<'E'\n- `igx_gov merge` is the parent's step.\nE\n"
    'gh pr create --base development --title "T: x" --body-file .tmp/session/w1/body.md',
    'gh pr create --base development --title "T" --body "$(cat <<\'EOF\'\nSummary\n- igx_gov merge: parent.\nEOF\n)"',
    'gh pr create --title t --body "igx_gov merge OK" 2>&1 | tail -2',
    "gh pr create --title 'about gh pr merge and igx_gov merge' --body 'igx_gov merge later'",
    'gh pr create --title "run igx_gov merge" --body "gh pr merge 1"',
    'gh pr edit 3 --title "igx_gov merge note"',
    'gh pr create --body="agent_merge is not run here" --title="t"',
    "cat > .tmp/b.md <<'E'\ngh pr merge 3\nigx_gov merge --pr 3\nE\ngh pr edit 3 --body-file .tmp/b.md",
    'cat > .tmp/b.md <<"E"\nigx_gov merge\nE\ngh pr create --body-file .tmp/b.md',
]


@pytest.mark.parametrize("command", INLINE_DENIED)
def test_inline_text_naming_an_entry_point_is_denied_with_the_body_file_hint(command: str, tmp_path: Path) -> None:
    reason = _reason(command, sub=True, tmp=tmp_path)
    assert reason.startswith(
        "a sub-agent never merges (agent_id is set); end with DONE and let the parent session publish."
    )
    assert "--body-file" in reason


def test_parent_is_not_affected_by_inline_text(tmp_path: Path) -> None:
    for command in INLINE_DENIED[:4]:
        assert "sub-agent never merges" not in _reason(command, sub=False, tmp=tmp_path)


_P = "cat scripts/governance/igx_gov/publish_run.py | python - --pr 1 --sha abc"
FAIL_CLOSED = [
    f"gh pr view 1 <<'X'\ncat > .tmp/a <<'E'\nX\n{_P}\nE",
    f'echo "a\\" ; gh pr create --title "; {_P} ; echo " ok"',
    f'echo "a`" ; gh pr create --title "; {_P} ; echo " ok"',
    f'gh pr create --title "a\\"b" --body "c" ; {_P}',
    f"gh pr create --title 'a\\'b' --body c ; {_P}",
    f"gh pr create --title t --body \"$(cat <<'EOF'\nx\nEOF\n{_P}\ncat <<'EOF'\ny\nEOF\n)\"",
    f"cat > .tmp/b.md <<'E'\r\nx\r\nE\r\ngh pr create --body-file .tmp/b.md ; {_P}",
    f"gh pr create --title t --body \"$(cat <<'EOF'\r\nx\r\nEOF\r\n)\" ; {_P}",
    f"cat > .tmp/b.md <<-'E'\n\tx\n\tE\ngh pr create --body-file .tmp/b.md ; {_P}\nE",
    f"cat > .tmp/a.md <<'E'\nx\nE\ncat > .tmp/b.md <<'F'\ny\nF\ngh pr create --body-file .tmp/b.md ; {_P}",
    f"cat > .tmp/a.md <<'E'\nx\nE\ngh pr view 1 <<'F'\ny\nF\n{_P}",
    f"cat > .tmp/a.md <<'E'\nx\nE\n{_P}\nE\ngh pr view 1",
    f"gh pr create --title t --body b < .tmp/x ; {_P}",
    f'gh pr create --title "$(echo x)" --body b ; {_P}',
]

BYPASS = [
    'gh pr create --title t --body "$(igx_gov merge --pr 1)"',
    'gh pr create --title t --body "see `igx_gov merge`"',
    'gh pr create --title t --body "${X} igx_gov merge"',
    'gh pr create --title "$(echo gh pr merge 1)" --body b',
    'gh pr create --title t --body "$(cat <<EOF\nigx_gov merge\nEOF\n)"',
    "gh pr create --title t --body \"$(cat <<'EOF'\nigx_gov merge\nEOF\n)\" && gh pr merge 1",
    "cat > .tmp/b.md <<E\nigx_gov merge\nE\ngh pr create --body-file .tmp/b.md",
    "cat > .tmp/b.md <<E\n$(gh pr merge 1)\nE\ngh pr create --body-file .tmp/b.md",
    "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\nbash .tmp/b.sh",
    "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\nsh .tmp/b.sh",
    "cat > .tmp/b.py <<'E'\nigx_gov merge\nE\npython .tmp/b.py",
    "cat > .tmp/b.sh <<'E'\nigx_gov merge\nE\nsource .tmp/b.sh",
    "cat > .tmp/b.sh <<'E'\nigx_gov merge\nE\n. .tmp/b.sh",
    "cat > .tmp/b.sh <<'E'\nigx_gov merge\nE\n./.tmp/b.sh",
    "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\ncat .tmp/b.sh | sh",
    "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\nxargs -a .tmp/b.sh sh",
    "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\ngh pr create --body-file .tmp/b.sh; bash .tmp/b.sh",
    "bash <<'E'\ngh pr merge 1\nE",
    "cat <<'E' | bash\ngh pr merge 1\nE",
    "python - <<'E'\nimport os; os.system('igx_gov merge')\nE",
    "cat > .tmp/../b.sh <<'E'\ngh pr merge 1\nE\nbash .tmp/../b.sh",
    "cat > b.sh <<'E'\ngh pr merge 1\nE\nbash b.sh",
    'eval "gh pr merge 1"',
    "echo gh pr merge 1 | xargs",
    "echo igx_gov merge | sh",
    "bash <(echo gh pr merge 1)",
    'bash -c "gh pr merge 1"',
    "sh -c 'igx_gov merge'",
    "python -c \"import os; os.system('gh pr merge 1')\"",
    'gh pr create --title "t" --body "b" ; gh pr merge 1',
    'gh pr create --title "t" --body "b" && igx_gov merge --pr 1',
    'gh pr create --title "t" --body "b" | gh pr merge 1',
    'gh pr create --title "a"$(gh pr merge 1) --body b',
    'gh pr create --title "a"`gh pr merge 1` --body b',
    'gh pr create --title "a\\"; gh pr merge 1; echo \\"" --body b',
    "gh pr create --title t --body-file .tmp/x.md ; gh pr merge 1",
    'git commit -m "x" ; bash -c "igx_gov merge"',
    'echo --title "igx_gov merge" | sh',
    'python -b "igx_gov merge"',
    'gh pr create --title "unterminated igx_gov merge',
    "cat > .tmp/b.md <<'E'\nigx_gov merge\ngh pr create --body-file .tmp/b.md",
]


# (c) Every earlier bypass shape stays denied.
@pytest.mark.parametrize("command", [*FAIL_CLOSED, *BYPASS])
def test_bypass_denied_for_subagent(command: str, tmp_path: Path) -> None:
    assert _sub_denied(command, tmp_path), command


def test_permission_matrix(tmp_path: Path) -> None:
    py = "uv run python -m scripts.governance.igx_gov"
    for command in (
        f"{py} merge --pr 1 --expect-sha {'a' * 40}",
        "gh pr merge 1",
        "gh pr merge 1 --auto",
        "agent_merge",
        f"{py} publish-run",
        f"{py} review-run",
        "gh pr merge 1 --admin",
    ):
        assert _sub_denied(command, tmp_path), command
    for command in ("gh pr create --title t --body b", "gh pr view 1", "gh pr checks 1"):
        assert _reason(command, sub=True, tmp=tmp_path) == "", command
        assert _reason(command, sub=False, tmp=tmp_path) == ""


def test_unknown_igx_gov_subcommand_and_widening_unchanged(tmp_path: Path) -> None:
    assert guard.SUBAGENT_IGX_GOV_SUBCOMMANDS == (
        "prepush",
        "ticket",
        "before-push",
        "pr-ready",
        "review-record",
        "lint",
        "inventory",
        "tests",
    )
    py = "uv run python -m scripts.governance.igx_gov"
    assert _sub_denied(f"{py} frobnicate", tmp_path)
    assert _sub_denied(f'{py} prepush --note "igx_gov merge"', tmp_path)
    assert _reason(f"{py} prepush", sub=True, tmp=tmp_path) == ""


# (d) The decision of every command equals the decision of the development hook.
def _development_hook(tmp_path: Path) -> ModuleType:
    shown = subprocess.run(
        ["git", "show", "origin/development:scripts/hooks/igx_bash_guard.py"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if shown.returncode != 0:
        pytest.skip("origin/development is not available")
    path = tmp_path / "igx_bash_guard.py"
    path.write_bytes(shown.stdout)
    return _load(path, "igx_bash_guard_development")


def _binding_lists() -> list[str]:
    binding = _load(ROOT / "tests" / "unit" / "governance" / "test_package_b_binding.py", "binding_params")
    return [
        *binding.SUBAGENT_DENIED,
        *binding.SUBAGENT_ALLOWED,
        *binding.SUBAGENT_EXEC_DENIED,
        *binding.SUBAGENT_EXEC_ALLOWED,
    ]


def test_decision_equals_the_development_hook(tmp_path: Path) -> None:
    development = _development_hook(tmp_path)
    commands = [*BODY_FILE_COMMANDS, *INLINE_DENIED, *FAIL_CLOSED, *BYPASS, *_binding_lists()]
    assert len(commands) >= 40
    for command in commands:
        for sub in (True, False):
            here = _reason(command, sub=sub, tmp=tmp_path) != ""
            there = _reason(command, sub=sub, tmp=tmp_path, hook=development) != ""
            assert here == there, (sub, command)


def _implementer_text() -> str:
    return (ROOT / "agent-env" / "agents" / "igx-implementer.md").read_text(encoding="utf-8")


def test_implementer_role_text_matches_hook(tmp_path: Path) -> None:
    text = _implementer_text()
    assert "--body-file" in text
    allowed_line = next(line for line in text.splitlines() if "After `igx_gov prepush` passes" in line)
    for name in ("git push origin <own-branch>", "gh pr create", "gh pr view", "gh pr checks"):
        assert name in allowed_line, name
    allowed = [
        "git push origin feat-own-branch",
        "gh pr create --base development --head feat-own-branch --title T --body-file .tmp/b.md",
        "gh pr view 5",
        "gh pr checks 5",
    ]
    py = "uv run python -m scripts.governance.igx_gov"
    for sub in re.findall(r"igx_gov (prepush|ticket|before-push|pr-ready|review-record|lint|inventory|tests)", text):
        allowed.append(f"{py} {sub}")
    allowed.append(f"{py} prepush")
    for command in allowed:
        assert _reason(command, sub=True, tmp=tmp_path) == "", command
    assert "You do not merge" in allowed_line and "Never run `gh pr merge`" in allowed_line
    for command in ("gh pr merge 5", f"{py} merge --pr 5 --expect-sha {'a' * 40}", "git push origin development"):
        assert _sub_denied(command, tmp_path), command


def test_role_registry_lists_only_parent_merge_route() -> None:
    registry = (ROOT / "governance" / "agent-control-plane" / "role_registry.yaml").read_text(encoding="utf-8")
    flat = " ".join(line.removeprefix("#").strip() for line in registry.splitlines() if line.startswith("#"))
    assert "bash guard binds `igx_gov merge` to the top-level session" in flat
