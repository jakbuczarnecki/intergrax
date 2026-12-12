# © Artur Czarnecki. All rights reserved.
"""Package B2-B4: verified review record, sub-agent denial, review reuse, publish wait, advice, single pre-push gate."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import cli, publish_run, review_run
from tests.unit.governance.test_agent_merge_guard import CLI_UUID, HEAD, IMPL, MERGER, review_body
from tests.unit.governance.test_bash_guard import MERGE_CMD, _load_guard

REVIEWER = f"cli_{CLI_UUID}"


def write_record(root: Path, *, implementers: Sequence[str] = (IMPL,), pr: int = 42, sha: str = HEAD) -> Path:
    folder = root / f"{pr}-{sha[:8]}"
    folder.mkdir(parents=True)
    result = folder / "result.json"
    result.write_text(json.dumps({"session_id": CLI_UUID, "result": f"ok\nVERDICT: PASS {sha}"}), encoding="utf-8")
    am.write_review_record(root, pr, sha, REVIEWER, implementers, result)
    return folder


# --- B2: the review record is verified, never taken from the description alone ---------------------------------------


def test_a_written_record_loads(tmp_path: Path) -> None:
    write_record(tmp_path)
    record, problem = am.load_review_record(42, HEAD, REVIEWER, tmp_path)
    assert problem is None and record is not None and record["implementer_sessions"] == [IMPL]


@pytest.mark.parametrize(
    "tamper",
    [
        lambda folder: (folder / "record.json").unlink(),
        lambda folder: (folder / "result.json").write_text("{}", encoding="utf-8"),  # result no longer matches its hash
        lambda folder: (folder / "record.json").write_text("[]", encoding="utf-8"),
        lambda folder: (folder / "record.json").write_text("{broken", encoding="utf-8"),
        lambda folder: (folder / "record.json").write_text(
            (folder / "record.json").read_text(encoding="utf-8").replace("igx_gov review-run", "someone"),
            encoding="utf-8",
        ),
        lambda folder: (folder / "record.json").write_text(
            (folder / "record.json").read_text(encoding="utf-8").replace('"pr": 42', '"pr": 43'), encoding="utf-8"
        ),
    ],
)
def test_a_tampered_or_missing_record_is_refused(tmp_path: Path, tamper) -> None:  # noqa: ANN001
    tamper(write_record(tmp_path))
    record, problem = am.load_review_record(42, HEAD, REVIEWER, tmp_path)
    assert record is None and problem


def test_a_record_for_another_reviewer_or_sha_is_refused(tmp_path: Path) -> None:
    write_record(tmp_path)
    assert am.load_review_record(42, HEAD, f"cli_{'1' * 8}-1111-4111-8111-{'1' * 12}", tmp_path)[0] is None
    assert am.load_review_record(42, "b" * 40, REVIEWER, tmp_path)[0] is None


def test_a_result_that_is_not_a_pass_at_this_sha_is_refused(tmp_path: Path) -> None:
    folder = write_record(tmp_path)
    (folder / "result.json").write_text(
        json.dumps({"session_id": CLI_UUID, "result": "VERDICT: FAIL"}), encoding="utf-8"
    )
    am.write_review_record(tmp_path, 42, HEAD, REVIEWER, (IMPL,), folder / "result.json")
    assert am.load_review_record(42, HEAD, REVIEWER, tmp_path)[0] is None


def test_the_proof_root_of_a_linked_worktree_is_the_main_checkout(tmp_path: Path) -> None:
    main = tmp_path / "main"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {(main / '.git' / 'worktrees' / 'wt').as_posix()}\n", encoding="utf-8")
    assert am.review_proof_root(wt) == main / am.REVIEW_PROOF
    assert am.review_proof_root(main) == main / am.REVIEW_PROOF


def test_the_merging_session_named_only_by_the_record_is_an_implementer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The description names another implementer; the verified record shows the merging session implemented."""
    write_record(tmp_path / "proof", implementers=(MERGER,))
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: tmp_path / "proof")
    monkeypatch.setattr(am, "headless_review_error", lambda *a, **k: None)
    verdict = am.Verdict()
    runner = lambda cmd: (0, "", "")  # noqa: E731
    am.check_review(runner, HEAD, review_body(reviewer=REVIEWER), MERGER, verdict, 42)
    assert am.C5_IMPLEMENTER in verdict.errors


def test_the_reviewer_named_as_implementer_by_the_record_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_record(tmp_path / "proof", implementers=(REVIEWER,))
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: tmp_path / "proof")
    monkeypatch.setattr(am, "headless_review_error", lambda *a, **k: None)
    verdict = am.Verdict()
    am.check_review(lambda cmd: (0, "", ""), HEAD, review_body(reviewer=REVIEWER), MERGER, verdict, 42)
    assert any("implementer session of the review record" in e for e in verdict.errors)


# --- B2: a sub-agent never merges -----------------------------------------------------------------------------------


def test_a_subagent_merge_is_denied_and_a_plain_session_is_not_changed(tmp_path: Path) -> None:
    guard = _load_guard()
    without = guard.publication_reason(MERGE_CMD, str(tmp_path), "local_x")  # type: ignore[attr-defined]
    sub = guard.publication_reason(MERGE_CMD, str(tmp_path), "local_x", agent_id="agent-1")  # type: ignore[attr-defined]
    assert "sub-agent never merges" in sub
    assert "sub-agent never merges" not in without


def test_a_subagent_may_still_record_a_review(tmp_path: Path) -> None:
    guard = _load_guard()
    command = "uv run python -m scripts.governance.igx_gov review-record --pr 1 --sha " + "a" * 40
    reason = guard.publication_reason(command, str(tmp_path), "local_x", agent_id="agent-1")  # type: ignore[attr-defined]
    assert "sub-agent never merges" not in reason


SHA40 = "a" * 40
PY = "uv run python -m scripts.governance.igx_gov"
SUBAGENT_DENIED = [
    f"{PY} merge --pr 1 --expect-sha {SHA40} --session local_x > review-record.log",
    f"{PY} merge --pr 1 --expect-sha {SHA40} --session local_x 2>&1 | tee review-record.txt",
    f"{PY} merge --pr 1 --expect-sha {SHA40} --session local_x --note review-record",
    f"{PY} merge --pr 1 --expect-sha {SHA40} --session local_x ; echo review-record",
    f"echo review record && {PY} merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"{PY} review-record --pr 1 --sha {SHA40} && {PY} merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"{PY} publish-run --pr 1 --sha {SHA40}",
    f"{PY} publish-run --pr 1 --sha {SHA40} > review-record.log",
    f"{PY} publish-run --pr 1 --sha {SHA40} && echo review-record",
    f"uv run python -m scripts.governance.agent_merge merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"uv run python scripts/governance/agent_merge.py merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"python -m scripts.governance.igx_gov --verbose merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"uv run -m scripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"uv run python -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    f"python -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    f"python3 -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40} > review-record.log",
    f"py -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    f"uv run python scripts/governance/igx_gov/publish_run.py --pr 1 --sha {SHA40}",
    f"python scripts\\governance\\igx_gov\\publish_run.py --pr 1 --sha {SHA40}",
    f"scripts/governance/igx_gov/publish_run.py --pr 1 --sha {SHA40}",
    f"uv run python -m scripts.governance.igx_gov.review_run --pr 1 --sha {SHA40}",
    f"uv run python scripts/governance/igx_gov/review_run.py --pr 1 --sha {SHA40}",
    f"{PY} review-run --pr 1 --sha {SHA40}",
    f"uv run python scripts\\governance\\agent_merge.py merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"py scripts/governance/agent_merge.py merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"python3 -m scripts.governance.agent_merge merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"python scripts/governance/igx_gov/__main__.py merge --pr 1 --expect-sha {SHA40} --session local_x",
    f"python scripts/governance/igx_gov/cli.py publish-run --pr 1 --sha {SHA40}",
    "python -m scripts.governance.igx_gov.sdd status",
    "python -m scripts.governance.igx_gov.unknown_module --x",
    f"echo hi; python -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    f"git status && uv run python -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    f"git status || python scripts/governance/igx_gov/publish_run.py --pr 1 --sha {SHA40}",
    f"echo x | python -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    # Review 3: __main__ module, attached -m, pythonw, uv value options, -c, nested shells, env prefixes.
    *[f"python -m scripts.governance.igx_gov.__main__ {sub} --pr 1" for sub in ("merge", "publish-run", "review-run")],
    *[f"uv run python -m scripts.governance.igx_gov.__main__ {sub} --pr 1" for sub in ("merge", "publish-run")],
    f"python -mscripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    f"uv run -mscripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    *[f"python -mscripts.governance.igx_gov {sub} --pr 1" for sub in ("merge", "publish-run", "review-run")],
    f"uv run -mscripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
    f"pythonw -m scripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
    f"uv run -p 3.12 -m scripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
    f"uv run --python 3.12 python -m scripts.governance.igx_gov.publish_run --pr 1 --sha {SHA40}",
    'python -c "import scripts.governance.igx_gov.publish_run as p; p.main()"',
    "python -c 'from scripts.governance.igx_gov import cli; cli.main([\"merge\"])'",
    f"bash -c '{PY} publish-run --pr 1 --sha {SHA40}'",
    'bash -c "uv run python -mscripts.governance.igx_gov merge --pr 1"',
    f'powershell -Command "{PY} merge --pr 1"',
    f"IGX_X=1 {PY} merge --pr 1 --expect-sha {SHA40}",
    f"env IGX_X=1 {PY} publish-run --pr 1 --sha {SHA40}",
    f"cat <<EOF | bash\n{PY} merge --pr 1\nEOF",
    "gh pr merge 1 --squash",
    "echo ok; gh  pr  merge 1",
    f"python scripts/governance/igx_gov/__main__.py publish-run --pr 1 --sha {SHA40}",
    f"{PY} sdd status",
    f"{PY} bootstrap",
    f"{PY} prepush merge",
    # Review 4: protected files fed to an interpreter, copied, or reached through pipelines and substitutions.
    f"cat scripts/governance/igx_gov/publish_run.py | uv run python - --pr 1 --sha {SHA40}",
    f"git show HEAD:scripts/governance/igx_gov/publish_run.py | python - --pr 1 --sha {SHA40}",
    f"cat scripts/governance/igx_gov/review_run.py | python - --pr 1 --sha {SHA40}",
    "git show HEAD:scripts/governance/igx_gov/review_run.py | python - --pr 1",
    "cat scripts/governance/igx_gov/publish_run.py |& python -",
    "git ls-files scripts/governance/igx_gov | xargs cat",
    "echo scripts/governance/igx_gov/publish_run.py | xargs python",
    "python <(cat scripts/governance/igx_gov/publish_run.py)",
    "diff <(cat scripts/governance/igx_gov/publish_run.py) x",
    "cp scripts/governance/igx_gov/publish_run.py x.py && python x.py --pr 1",
    "cp scripts/governance/igx_gov/review_run.py x.py",
    "mv scripts/governance/agent_merge.py x.py",
    "Copy-Item scripts/governance/igx_gov/publish_run.py x.py",
    "tee x.py < scripts/governance/igx_gov/publish_run.py",
    "cat scripts/governance/igx_gov/publish_run.py > x.py; python x.py",
    "cat scripts/governance/igx_gov/publish_run.py > x.py",
    "git show HEAD:scripts/governance/agent_merge.py > x.py",
    "git show --output=x.py HEAD:scripts/governance/agent_merge.py",
    "rg --pre=igx_gov x scripts",
    "rg --pre igx_gov x scripts",
    "git add scripts/governance/igx_gov/x.py && python x.py",
    'echo "$(cat scripts/governance/igx_gov/publish_run.py)" | python -',
    'git commit -m \\" ; python -mscripts.governance.igx_gov.publish_run --pr 1 ; echo \\"',
    "git commit -m 'drop igx_gov merge' && git status; uv run python -m scripts.governance.igx_gov merge",
]
SUBAGENT_ALLOWED = [
    f"{PY} review-record --pr 1 --sha {SHA40} --session cli_x",
    f"python -m scripts.governance.igx_gov review-record --pr 1 --sha {SHA40}",
    f"uv run python -m scripts.governance.review_record --pr 1 --sha {SHA40}",
    f"uv run python -m scripts.governance.igx_gov.review_record --pr 1 --sha {SHA40}",
    f"uv run python scripts/governance/igx_gov/review_record.py --pr 1 --sha {SHA40}",
    f"{PY} ticket",
    f"{PY} prepush",
    f"{PY} before-push",
    f"{PY} pr-ready --pr 1",
    "uv run python -m scripts.governance.igx_gov prepush --profile smoke",
    "git add scripts/governance/igx_gov/x.py",
    "git diff -- scripts/governance/igx_gov/cli.py",
    "git log --oneline -- scripts/governance/agent_merge.py",
    'git commit -m "tighten the igx_gov guard"',
    "rg publish_run scripts/governance",
    'git commit -m "fix(igx_gov): tighten the guard"',
    "git commit -m 'feat(igx_gov): a; b | c'",
    "git status && git add scripts/governance/igx_gov/x.py && git commit -m 'fix(agent_merge): y'",
    "git commit -m 'drop igx_gov merge; tidy'",
    "grep -n agent_merge scripts/hooks/igx_bash_guard.py",
    "cat scripts/governance/igx_gov/publish_run.py",
    "uv run ruff check scripts/governance/igx_gov/publish_run.py",
    "uv run pytest tests/unit/governance/test_publish_delegation.py",
    "uv run pytest tests/unit/governance/test_agent_merge_guard.py -q",
    f"echo hi && {PY} review-record --pr 1 --sha {SHA40}",
]


@pytest.mark.parametrize("command", SUBAGENT_DENIED)
def test_every_publication_shape_is_denied_for_a_subagent(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    reason = guard.publication_reason(command, str(tmp_path), "local_x", agent_id="agent-1")  # type: ignore[attr-defined]
    assert "sub-agent never merges" in reason


PARENT_UNPARSED = [
    'python -c "import scripts.governance.igx_gov.publish_run as p; p.main()"',
    "uv run python -c 'import scripts.governance.agent_merge as m; m.main()'",
]
PARENT_ORDINARY = [
    "git push -u origin fix/publish-run",
    "git checkout -b fix/agent_merge-proof",
    "ls scripts/governance/igx_gov/publish_run.py",
    "sed -n 1,40p scripts/governance/agent_merge.py",
    "head -n 20 scripts/governance/igx_gov/publish_run.py",
    "wc -l scripts/governance/agent_merge.py",
    "Get-Content scripts/governance/igx_gov/publish_run.py",
    "Select-String -Path scripts/governance/agent_merge.py -Pattern merge",
    "git -C /tmp/wt diff -- scripts/governance/agent_merge.py",
    "uv run mypy scripts/governance/agent_merge.py",
    'gh pr create --title "fix publish-run guard" --body x',
]
PARENT_MERGE_FORMS = [
    f"python -m scripts.governance.igx_gov.__main__ merge --pr 1 --expect-sha {SHA40}",
    f"python -mscripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
    f"uv run -mscripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
    f"pythonw -m scripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
    f"uv run -p 3.12 -m scripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
    f"uv run --python 3.12 python -m scripts.governance.igx_gov merge --pr 1 --expect-sha {SHA40}",
]


@pytest.mark.parametrize("command", PARENT_MERGE_FORMS)
def test_a_parent_merge_in_every_spelling_gets_the_session_binding(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard._merge_invocation(guard._pub_segments(command, posix=True)[0])  # type: ignore[attr-defined]
    reason = guard.publication_reason(command, str(tmp_path), "local_x")  # type: ignore[attr-defined]
    assert reason
    assert "sub-agent never merges" not in reason


@pytest.mark.parametrize("command", PARENT_ORDINARY)
def test_a_parent_ordinary_command_naming_an_entry_point_is_untouched(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard.publication_reason(command, str(tmp_path), "local_x") == ""  # type: ignore[attr-defined]


@pytest.mark.parametrize("command", PARENT_UNPARSED)
def test_a_parent_command_naming_an_unparsed_publication_entry_is_denied(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard.publication_reason(command, str(tmp_path), "local_x")  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "command",
    [f"{PY} publish-run --pr 1 --sha {SHA40}", "git add scripts/governance/igx_gov/x.py", f"{PY} prepush"],
)
def test_a_parent_publication_and_read_only_forms_still_pass(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard.publication_reason(command, str(tmp_path), "local_x") == ""  # type: ignore[attr-defined]


@pytest.mark.parametrize("command", SUBAGENT_ALLOWED)
def test_the_review_record_subcommand_is_not_a_publication_for_a_subagent(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    reason = guard.publication_reason(command, str(tmp_path), "local_x", agent_id="agent-1")  # type: ignore[attr-defined]
    assert "sub-agent never merges" not in reason


def test_publish_run_is_not_changed_for_a_session_without_agent_id(tmp_path: Path) -> None:
    guard = _load_guard()
    reason = guard.publication_reason(f"{PY} publish-run --pr 1 --sha {SHA40}", str(tmp_path), "local_x")  # type: ignore[attr-defined]
    assert "sub-agent never merges" not in reason


def test_main_passes_the_hooks_agent_id_to_the_publication_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    guard = _load_guard()
    seen: list[str] = []
    payload = {
        "tool_name": "Bash",
        "tool_input": {"command": f"{PY} merge --pr 1 --expect-sha {SHA40} --session local_x"},
        "cwd": ".",
        "session_id": "local_x",
        "agent_id": "agent-1",
    }
    monkeypatch.setattr(guard.lib, "load_input", lambda: payload)  # type: ignore[attr-defined]
    real = guard.publication_reason  # type: ignore[attr-defined]
    monkeypatch.setattr(
        guard,
        "publication_reason",
        lambda *a, **k: seen.append(k["agent_id"]) or real(*a, **k),  # type: ignore[attr-defined]
    )
    guard.main()  # type: ignore[attr-defined]
    assert seen[0] == "agent-1"
    assert "sub-agent never merges" in capsys.readouterr().out


# --- B3: reuse, bounded wait, actionable self-check -----------------------------------------------------------------


def test_reusable_pass_needs_the_verified_record_and_the_exact_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_record(tmp_path / "proof")
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: tmp_path / "proof")
    monkeypatch.setattr(am, "headless_review_error", lambda *a, **k: None)
    pr = {"body": review_body(reviewer=REVIEWER)}
    assert review_run.reusable_pass(pr, 42, HEAD) == REVIEWER
    assert review_run.reusable_pass(pr, 42, "b" * 40) is None  # another head sha
    assert review_run.reusable_pass({"body": review_body(reviewer=REVIEWER).replace(HEAD, "b" * 40)}, 42, HEAD) is None
    assert review_run.reusable_pass({"body": ""}, 42, HEAD) is None
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: tmp_path / "none")
    assert review_run.reusable_pass(pr, 42, HEAD) is None  # a description line alone is not enough


def test_the_publish_command_waits_for_checks_within_one_tool_call() -> None:
    command = am.publish_command(42, HEAD, "cli_x")
    assert f"--wait-minutes {am.PUBLISH_WAIT_MINUTES}" in command
    assert 1 < am.PUBLISH_WAIT_MINUTES < 10 and publish_run.PUBLISH_LIMIT_S > am.PUBLISH_WAIT_MINUTES * 60


def advice(results: dict[str, int]):  # noqa: ANN201
    def run(cmd: Sequence[str]) -> tuple[int, str, str]:
        if cmd[:3] == ("git", "merge-base", "--is-ancestor"):
            return results["behind"], "", ""
        if cmd[:3] == ("git", "diff", "--quiet"):
            return results["edited"], "", ""
        return 0, "", ""

    return run


def test_self_check_advice_names_the_remedy_without_relaxing_the_check() -> None:
    files = ["scripts/governance/agent_merge.py"]
    assert "git merge --ff-only" in am.self_check_advice(advice({"behind": 0, "edited": 0}), files)
    assert "modifies merge controls" in am.self_check_advice(advice({"behind": 0, "edited": 1}), files)
    assert "level checkout" in am.self_check_advice(advice({"behind": 1, "edited": 0}), files)


# --- B4: one pre-push gate ------------------------------------------------------------------------------------------


def test_prepush_and_its_ticket_alias_run_the_same_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.governance.igx_gov import ticket as ticket_mod

    calls: list[tuple[str, bool, bool]] = []

    def run_ticket(*, profile: str, skip_smoke: bool, no_reuse: bool) -> int:
        calls.append((profile, skip_smoke, no_reuse))
        return 0

    monkeypatch.setattr(ticket_mod, "run_ticket", run_ticket)
    assert cli.main(["prepush"]) == 0
    assert cli.main(["ticket", "--profile", "smoke", "--skip-smoke", "--no-reuse"]) == 0
    assert calls == [("fast", False, False), ("smoke", True, True)]
    assert cli.cmd_ticket is cli.cmd_prepush


REVIEW_C = 'python -c \'import scripts.governance.igx_gov.review_run as r; r.main(["--pr", "1"])\''
SUBAGENT_EXEC_DENIED = [
    f'git commit -m x # "\n{REVIEW_C}',  # a quote inside a comment must not join the lines
    f"git commit -m x # '\n{REVIEW_C}",
    "git grep -O'python scripts/governance/igx_gov/publish_run.py #' def",
    "git grep -O 'sh -c x' def",
    "git grep -nO'sh -c x' def",
    "git grep -iO sh def",
    "git grep --open-files-in-pager='sh -c x' def",
    "git grep --open-files-in-pager sh def",
    "git grep --open-files sh def",
    "git grep --op=sh def",
    "git grep -n foo --open-files-in-pager=sh",
    "rg --hostname-bin=sh x .",
    "rg --hostname-bin sh x .",
    "rg --hostname x .",
]
SUBAGENT_EXEC_ALLOWED = [
    "git grep -n foo -- scripts",
    "git grep -i -o foo",
    "git grep --only-matching foo",
    "git grep -e foo --and -e bar",
    "git grep -n -- -O",
    "rg -o foo scripts",
    "rg --only-matching foo",
    "rg foo -- --hostname-bin",
    "git commit -m 'note: use -O wisely'",
]


@pytest.mark.parametrize("command", SUBAGENT_EXEC_DENIED)
def test_exec_option_and_comment_shapes_are_denied_for_a_subagent(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard.publication_reason(command, str(tmp_path), "local_x", agent_id="agent-1")  # type: ignore[attr-defined]


@pytest.mark.parametrize("command", SUBAGENT_EXEC_ALLOWED)
def test_plain_search_and_commit_stay_allowed_for_a_subagent(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard.publication_reason(command, str(tmp_path), "local_x", agent_id="agent-1") == ""  # type: ignore[attr-defined]


def test_git_grep_pager_is_not_restricted_for_the_parent_session(tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard.publication_reason("git grep -O less def", str(tmp_path), "local_x") == ""  # type: ignore[attr-defined]


def test_review_run_in_an_unparsed_form_is_denied_for_the_parent(tmp_path: Path) -> None:
    guard = _load_guard()
    reason = guard.publication_reason(REVIEW_C, str(tmp_path), "local_x")  # type: ignore[attr-defined]
    assert "cannot parse" in reason


OPERATOR_ENV_DENIED = [
    "IGX_OPERATOR_HEAVY_TESTS=1 uv run pytest tests/unit/governance",
    "export IGX_OPERATOR_HEAVY_TESTS=1",
    "export IGX_OPERATOR_HEAVY_TESTS=1; uv run pytest tests/unit",
    "set IGX_OPERATOR_HEAVY_TESTS=1",
    "$env:IGX_OPERATOR_HEAVY_TESTS = '1'; uv run pytest tests",
    "$env:IGX_OPERATOR_HEAVY_TESTS='1'",
    "env IGX_OPERATOR_HEAVY_TESTS=1 uv run pytest tests/unit",
    "setx IGX_OPERATOR_HEAVY_TESTS 1",
    "docker run -e IGX_OPERATOR_HEAVY_TESTS=1 img pytest",
    "cmd /c set IGX_OPERATOR_HEAVY_TESTS=1 && uv run pytest tests",
    "python -c \"import os; os.environ['IGX_OPERATOR_HEAVY_TESTS']='1'\"",
    "IGX_PYTEST_ADMISSION=off uv run pytest tests/unit/x.py",
    "export IGX_PYTEST_ADMISSION=off; uv run pytest x",
    "$env:IGX_PYTEST_ADMISSION='off'; uv run pytest x",
    "CI=1 uv run pytest tests/unit/x.py",
    "env CI=true uv run pytest tests/unit/x.py",
    "export CI=1 && uv run python -m scripts.governance.igx_gov ticket",
    "$env:CI = '1'; uv run python -m scripts.governance.igx_gov prepush",
    "set CI=1 && uv run pytest tests/unit/x.py",
    # CI is denied in every assignment form, whatever the command runs (these SET the variable)
    "CI=1 echo hello",
    "export CI=1",
]
OPERATOR_ENV_ALLOWED = [
    "uv run pytest tests/unit/governance/test_package_b_binding.py",
    "uv run python -m scripts.governance.igx_gov prepush",
    "echo IGX_OPERATOR_HEAVY_TESTS=1",
    "grep -rn IGX_OPERATOR_HEAVY_TESTS docs",
    "rg IGX_PYTEST_ADMISSION=off agent-env",
    "git commit -m 'document IGX_OPERATOR_HEAVY_TESTS=1 as an Operator setting'",
    "ls tests/unit/governance",
    "uv run pytest tests/unit/x.py -k CI",
]


@pytest.mark.parametrize("command", OPERATOR_ENV_DENIED)
def test_a_command_may_not_set_an_operator_mode_variable(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    reason = guard.publication_reason(command, str(tmp_path), "local_x")  # type: ignore[attr-defined]
    assert "process environment" in reason
    assert "process environment" in guard.publication_reason(command, str(tmp_path), "local_x", agent_id="agent-1")  # type: ignore[attr-defined]


@pytest.mark.parametrize("command", OPERATOR_ENV_ALLOWED)
def test_reading_or_naming_an_operator_mode_variable_stays_allowed(command: str, tmp_path: Path) -> None:
    guard = _load_guard()
    assert guard.publication_reason(command, str(tmp_path), "local_x") == ""  # type: ignore[attr-defined]
