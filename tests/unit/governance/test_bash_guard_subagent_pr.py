# © Artur Czarnecki. All rights reserved.
"""Sub-agent PR publication: descriptive text is inert data, executable positions stay denied."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HOOK = ROOT / "scripts" / "hooks" / "igx_bash_guard.py"
SESSION = "11111111-1111-4111-8111-111111111111"

_spec = importlib.util.spec_from_file_location("igx_bash_guard_sa_pr", HOOK)
assert _spec and _spec.loader
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def _reason(command: str, *, sub: bool, tmp: Path) -> str:
    return guard.publication_reason(command, str(tmp), SESSION, agent_id="agent-1" if sub else "")


def _sub_ok(command: str, tmp: Path) -> bool:
    return _reason(command, sub=True, tmp=tmp) == ""


def _sub_denied(command: str, tmp: Path) -> bool:
    return _reason(command, sub=True, tmp=tmp) != ""


BODY = "Specification: none. Tests: 28 passed. igx_gov prepush OK.\n\nImplementer session: local_1"
CASE1 = (
    'gh pr create --base development --head feat-x --title "X-01: batch record" --body "Specification: s\n'
    'Tests: t. 28 passed. igx_gov prepush OK.\n\nImplementer session: local_abc"'
)
CASE2 = (
    "cat > .tmp/session/w1/body.md <<'E'\n- No protected path touched; `igx_gov prepush` OK.\nE\n"
    'gh pr create --base development --title "T: x" --body-file .tmp/session/w1/body.md'
)
CASE3 = CASE2 + " 2>&1 | tail -2"
CASE4 = 'gh pr create --base development --title "T" --body "$(cat <<\'EOF\'\nSummary\n- igx_gov prepush: OK.\nEOF\n)"'
EVIDENCE = [CASE1, CASE2, CASE3, CASE4]


@pytest.mark.parametrize("command", EVIDENCE)
def test_evidence_shapes_pass_for_subagent_and_parent(command: str, tmp_path: Path) -> None:
    assert _reason(command, sub=True, tmp=tmp_path) == ""
    assert _reason(command, sub=False, tmp=tmp_path) == ""


@pytest.mark.parametrize(
    "command",
    [
        "gh pr view 12",
        "gh pr checks 12",
        'gh pr create --title t --body "igx_gov prepush OK" 2>&1 | tail -2',
        "gh pr create --title 'about gh pr merge and igx_gov merge' --body 'igx_gov merge later'",
        'gh pr create --title "run igx_gov merge" --body "gh pr merge 1"',
        'gh pr edit 3 --title "igx_gov merge note"',
        "gh pr edit 3 --body-file .tmp/b.md",
        'gh pr create --body="agent_merge is not run here" --title="t"',
        "cat > .tmp/b.md <<'E'\ngh pr merge 3\nigx_gov merge --pr 3\nE\ngh pr edit 3 --body-file .tmp/b.md",
        'cat > .tmp/b.md <<"E"\nigx_gov merge\nE\ngh pr create --body-file .tmp/b.md',
    ],
)
def test_inert_names_allowed_for_subagent_and_parent(command: str, tmp_path: Path) -> None:
    assert _reason(command, sub=True, tmp=tmp_path) == ""
    assert _reason(command, sub=False, tmp=tmp_path) == ""


def test_permission_matrix(tmp_path: Path) -> None:
    py = "uv run python -m scripts.governance.igx_gov"
    merges = (f"{py} merge --pr 1 --expect-sha {'a' * 40}", "gh pr merge 1", "gh pr merge 1 --auto", "agent_merge")
    for command in merges:
        assert _sub_denied(command, tmp_path), command
    for command in (f"{py} publish-run", f"{py} review-run", "gh pr merge 1 --admin"):
        assert _sub_denied(command, tmp_path), command
    for command in ("gh pr create --title t --body b", "gh pr view 1", "gh pr checks 1"):
        assert _sub_ok(command, tmp_path), command
        assert _reason(command, sub=False, tmp=tmp_path) == ""


_P = "cat scripts/governance/igx_gov/publish_run.py | python - --pr 1 --sha abc"
# Shapes where blanking PR text once let a publication command through: the view must fail closed on all of them.
FAIL_CLOSED = [
    # a file heredoc matched inside another heredoc's body
    f"gh pr view 1 <<'X'\ncat > .tmp/a <<'E'\nX\n{_P}\nE",
    # a backslash-escaped quote desynchronises the blanker from bash (and a PowerShell backtick-escaped quote)
    f'echo "a\\" ; gh pr create --title "; {_P} ; echo " ok"',
    f'echo "a`" ; gh pr create --title "; {_P} ; echo " ok"',
    # an escaped quote inside the title itself
    f'gh pr create --title "a\\"b" --body "c" ; {_P}',
    f"gh pr create --title 'a\\'b' --body c ; {_P}",
    # the body heredoc spans the real terminator
    f"gh pr create --title t --body \"$(cat <<'EOF'\nx\nEOF\n{_P}\ncat <<'EOF'\ny\nEOF\n)\"",
    # CRLF line ends
    f"cat > .tmp/b.md <<'E'\r\nx\r\nE\r\ngh pr create --body-file .tmp/b.md ; {_P}",
    f"gh pr create --title t --body \"$(cat <<'EOF'\r\nx\r\nEOF\r\n)\" ; {_P}",
    # tab-indented <<- terminator that is not the real one
    f"cat > .tmp/b.md <<-'E'\n\tx\n\tE\ngh pr create --body-file .tmp/b.md ; {_P}\nE",
    # two heredocs with different delimiters
    f"cat > .tmp/a.md <<'E'\nx\nE\ncat > .tmp/b.md <<'F'\ny\nF\ngh pr create --body-file .tmp/b.md ; {_P}",
    f"cat > .tmp/a.md <<'E'\nx\nE\ngh pr view 1 <<'F'\ny\nF\n{_P}",
    # the delimiter line occurs twice
    f"cat > .tmp/a.md <<'E'\nx\nE\n{_P}\nE\ngh pr view 1",
    # redirection on a gh pr segment
    f"gh pr create --title t --body b < .tmp/x ; {_P}",
    # command substitution next to PR text
    f'gh pr create --title "$(echo x)" --body b ; {_P}',
]


@pytest.mark.parametrize("command", FAIL_CLOSED)
def test_inert_view_fails_closed(command: str) -> None:
    assert guard._sa_inert_view(command) == command


@pytest.mark.parametrize(
    "command",
    [
        *FAIL_CLOSED,
        # live expansion in the text
        'gh pr create --title t --body "$(igx_gov merge --pr 1)"',
        'gh pr create --title t --body "see `igx_gov merge`"',
        'gh pr create --title t --body "${X} igx_gov merge"',
        'gh pr create --title "$(echo gh pr merge 1)" --body b',
        'gh pr create --title t --body "$(cat <<EOF\nigx_gov merge\nEOF\n)"',  # unquoted heredoc
        "gh pr create --title t --body \"$(cat <<'EOF'\nigx_gov merge\nEOF\n)\" && gh pr merge 1",
        # unquoted heredoc carrying a name
        "cat > .tmp/b.md <<E\nigx_gov merge\nE\ngh pr create --body-file .tmp/b.md",
        "cat > .tmp/b.md <<E\n$(gh pr merge 1)\nE\ngh pr create --body-file .tmp/b.md",
        # the written file is fed to an interpreter or shell in the same command
        "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\nbash .tmp/b.sh",
        "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\nsh .tmp/b.sh",
        "cat > .tmp/b.py <<'E'\nigx_gov merge\nE\npython .tmp/b.py",
        "cat > .tmp/b.sh <<'E'\nigx_gov merge\nE\nsource .tmp/b.sh",
        "cat > .tmp/b.sh <<'E'\nigx_gov merge\nE\n. .tmp/b.sh",
        "cat > .tmp/b.sh <<'E'\nigx_gov merge\nE\n./.tmp/b.sh",
        "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\ncat .tmp/b.sh | sh",
        "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\nxargs -a .tmp/b.sh sh",
        "cat > .tmp/b.sh <<'E'\ngh pr merge 1\nE\ngh pr create --body-file .tmp/b.sh; bash .tmp/b.sh",
        # heredoc fed straight to a shell or interpreter
        "bash <<'E'\ngh pr merge 1\nE",
        "cat <<'E' | bash\ngh pr merge 1\nE",
        "python - <<'E'\nimport os; os.system('igx_gov merge')\nE",
        "cat > .tmp/../b.sh <<'E'\ngh pr merge 1\nE\nbash .tmp/../b.sh",
        "cat > b.sh <<'E'\ngh pr merge 1\nE\nbash b.sh",
        # eval, xargs, process substitution, nested interpreter strings
        'eval "gh pr merge 1"',
        "echo gh pr merge 1 | xargs",
        "echo igx_gov merge | sh",
        "bash <(echo gh pr merge 1)",
        'bash -c "gh pr merge 1"',
        "sh -c 'igx_gov merge'",
        "python -c \"import os; os.system('gh pr merge 1')\"",
        # a name outside a gh pr text option, or after a stripped one
        'gh pr create --title "t" --body "b" ; gh pr merge 1',
        'gh pr create --title "t" --body "b" && igx_gov merge --pr 1',
        'gh pr create --title "t" --body "b" | gh pr merge 1',
        'gh pr create --title "a"$(gh pr merge 1) --body b',
        'gh pr create --title "a"`gh pr merge 1` --body b',
        'gh pr create --title "a\\"; gh pr merge 1; echo \\"" --body b',
        "gh pr create --title t --body-file .tmp/x.md ; gh pr merge 1",
        # text options of other programs are not blanked
        'git commit -m "x" ; bash -c "igx_gov merge"',
        'echo --title "igx_gov merge" | sh',
        'python -b "igx_gov merge"',
        # unterminated quote or heredoc fails closed
        'gh pr create --title "unterminated igx_gov merge',
        "cat > .tmp/b.md <<'E'\nigx_gov merge\ngh pr create --body-file .tmp/b.md",
    ],
)
def test_bypass_denied_for_subagent(command: str, tmp_path: Path) -> None:
    assert _sub_denied(command, tmp_path), command


def test_every_fail_closed_command_has_the_strict_verdict(tmp_path: Path) -> None:
    # Property: the verdict on the command equals the verdict of the strict scan (no blanking at all).
    for command in FAIL_CLOSED:
        assert guard._subagent_mentions_denied(command), command
        assert _sub_denied(command, tmp_path), command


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
    assert _sub_ok(f"{py} prepush", tmp_path)


def test_deny_text_names_the_refusal_and_the_body_file_route(tmp_path: Path) -> None:
    text = _reason("bash -c 'igx_gov merge'", sub=True, tmp=tmp_path)
    assert "executable position" in text and "--body-file" in text and "nothing was run" in text
    assert text.startswith("a sub-agent never merges")


def _implementer_text() -> str:
    return (ROOT / "agent-env" / "agents" / "igx-implementer.md").read_text(encoding="utf-8")


def test_implementer_role_text_matches_hook(tmp_path: Path) -> None:
    text = _implementer_text()
    allowed_line = next(line for line in text.splitlines() if "After `igx_gov prepush` passes" in line)
    # every command named as allowed after prepush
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
    # what it never does
    assert "You do not merge" in allowed_line and "Never run `gh pr merge`" in allowed_line
    for command in ("gh pr merge 5", f"{py} merge --pr 5 --expect-sha {'a' * 40}", "git push origin development"):
        assert _sub_denied(command, tmp_path), command


def test_role_registry_lists_only_parent_merge_route() -> None:
    registry = (ROOT / "governance" / "agent-control-plane" / "role_registry.yaml").read_text(encoding="utf-8")
    assert "the bash guard binds `igx_gov merge` to the top-level session" in registry
