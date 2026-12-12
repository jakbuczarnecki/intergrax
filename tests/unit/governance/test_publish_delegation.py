"""Delegated publication: implementation, review PASS, C5 refusal, delegation, guarded merge, integration.

The publication session is faked only at the model: its Bash call goes through the real hook with its own session id,
and the real guard checks the transcript it leaves. GitHub and git are the guard suite's fake runner.
"""

from __future__ import annotations

import contextlib
import io
import json
import shlex
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import publish_run as pub
from tests.unit.governance.test_agent_merge_guard import (
    HEAD,
    IMPL,
    MERGED,
    POLICY,
    FakeRunner,
    make_pr,
    review_body,
    run,
)
from tests.unit.governance.test_bash_guard import _clean_checkout, _denied, _pub

REVIEWER_UUID = "0b8f6c1e-2d3a-4f5b-8c7d-9e0a1b2c3d4e"
OTHER_UUID = "1c9a7d2f-3e4b-4a6c-9d8e-0f1b2c3d4e5f"


class GitHub(FakeRunner):
    def __init__(self, root: Path, **kw: object) -> None:
        self.root = root
        pr = make_pr(state="OPEN", **kw.pop("pr", {}))  # type: ignore[arg-type]
        super().__init__(pr, **kw)  # type: ignore[arg-type]

    def merges(self) -> list[list[str]]:
        return [c for c in self.calls if c[:3] == ["gh", "pr", "merge"]]

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        if "--git-common-dir" in cmd:
            return 0, str(self.root / ".git"), ""
        if list(cmd)[:3] == ["gh", "pr", "view"] and pub.PR_FIELDS in cmd:
            merged = bool(self.merges())
            state = {"state": "MERGED" if merged else "OPEN", "headRefOid": HEAD}
            return 0, json.dumps({**state, "mergeCommit": {"oid": MERGED} if merged else None}), ""
        return super().__call__(cmd)


def write_transcript(home: Path, uuid: str, records: list[dict]) -> None:
    path = home / ".claude" / "projects" / "p" / f"{uuid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps({"sessionId": uuid, **r}) for r in records), encoding="utf-8")


def user(content: object) -> dict:
    return {"type": "user", "message": {"content": content}}


def bash(command: str) -> dict:
    block = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": command}}
    return {"type": "assistant", "message": {"content": [block]}}


def publication_session(runner: GitHub, home: Path, repo: Path, seen: list[str]) -> Callable[..., tuple[int, str, str]]:
    def claude(argv: Sequence[str], cwd: Path) -> tuple[int, str, str]:
        prompt, uuid = argv[2], argv[argv.index("--session-id") + 1]
        command = argv[argv.index("--allowedTools") + 1].removeprefix("Bash(").removesuffix(")")
        assert command in prompt and "--restricted" not in argv and "bypassPermissions" not in argv
        seen.append(uuid)
        records = [user(prompt), bash(command)]
        write_transcript(home, uuid, records)
        assert not _denied(_pub(command, repo, session=uuid, transcript=""))  # the real PreToolUse hook
        tokens = shlex.split(command)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            am.run_guard(
                "merge",
                int(tokens[tokens.index("--pr") + 1]),
                expect_sha=tokens[tokens.index("--expect-sha") + 1],
                session=tokens[tokens.index("--session") + 1],
                dry_run=False,
                run=runner,
                policy_text=POLICY,
            )
        result = {"type": "tool_result", "tool_use_id": "t1", "content": out.getvalue()}
        write_transcript(home, uuid, [*records, user([result])])
        return 0, json.dumps({"session_id": uuid}), ""

    return claude


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(am.session_identity, "account_home", lambda: tmp_path / "home")
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: tmp_path / "proof")
    return tmp_path / "home"


ELEVATED = [{"path": "tests/unit/governance/test_x.py"}]


def reviewed_body(home: Path) -> str:
    verdict = {"type": "text", "text": f"VERDICT: PASS {HEAD}"}
    records = [
        user(am.render_review_prompt(42, HEAD)),
        {"type": "assistant", "message": {"content": [verdict]}},
    ]
    write_transcript(home, REVIEWER_UUID, records)
    folder = home.parent / "proof" / f"42-{HEAD[:8]}"
    folder.mkdir(parents=True)
    result = folder / "result.json"
    result.write_text(
        json.dumps({"session_id": REVIEWER_UUID, "result": f"ok\nVERDICT: PASS {HEAD}"}), encoding="utf-8"
    )
    am.write_review_record(home.parent / "proof", 42, HEAD, f"cli_{REVIEWER_UUID}", (IMPL,), result)
    return review_body(reviewer=f"cli_{REVIEWER_UUID}")


def test_implementer_refused_then_delegated_publication_integrates(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = GitHub(tmp_path, pr={"body": reviewed_body(home), "files": ELEVATED})  # IMPL implemented, independent PASS

    assert run(runner, session=IMPL) == am.EXIT_FAIL
    assert "[FAIL] " + am.C5_IMPLEMENTER in runner.err
    assert "[BLOCK_PUBLICATION] PR 42" in runner.err and f"publish-run --pr 42 --sha {HEAD}" in runner.err
    assert "OPERATOR_MERGE_READY" not in runner.err and "HUMAN_MERGE_REQUIRED" not in runner.err
    assert not runner.merges()

    seen: list[str] = []
    claude = publication_session(runner, home, _clean_checkout(tmp_path), seen)
    assert pub.publish_run(runner, 42, HEAD, claude=claude) == am.EXIT_OK
    assert f"[PUBLISHED] PR 42 integrated into development as {MERGED} by cli_{seen[0]}" in capsys.readouterr().out
    assert len(runner.merges()) == 1 and HEAD in runner.merges()[0]
    assert seen[0] != REVIEWER_UUID and seen[0] not in IMPL

    assert pub.publish_run(runner, 42, HEAD, claude=claude) == am.EXIT_OK  # retry: no second session or merge
    assert len(seen) == 1 and len(runner.merges()) == 1


def test_delegation_keeps_every_other_condition(tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pr = {"body": reviewed_body(home), "files": ELEVATED, "mergeable": "CONFLICTING"}
    runner = GitHub(tmp_path, pr=pr)
    claude = publication_session(runner, home, _clean_checkout(tmp_path), [])
    assert pub.publish_run(runner, 42, HEAD, claude=claude) == am.EXIT_FAIL
    out = capsys.readouterr().out
    assert "[FAIL] C6: mergeable" in out and "[BLOCK_PUBLICATION] PR 42" in out
    assert not runner.merges()


def test_operator_paths_end_in_operator_merge_ready_from_any_session(tmp_path: Path, home: Path) -> None:
    # An Operator path needs no review: any session ends in OPERATOR_MERGE_READY (exit 3), never a merge.
    runner = GitHub(tmp_path, pr={"files": [{"path": "scripts/hooks/x.py"}]})
    assert run(runner, session=IMPL) == am.EXIT_HUMAN
    assert "OPERATOR_MERGE_READY" in runner.err
    assert not runner.merges()


def test_another_session_cannot_borrow_a_publication_id(tmp_path: Path) -> None:
    repo = _clean_checkout(tmp_path)
    command = am.publish_command(42, HEAD, f"cli_{OTHER_UUID}")
    assert _denied(_pub(command, repo, session=REVIEWER_UUID, transcript=""))
    record = command.replace(" merge ", " review-record ")
    assert _denied(_pub(record, repo, session=OTHER_UUID, transcript=""))


def test_guard_rejects_a_cli_merger_without_the_publication_transcript(tmp_path: Path, home: Path) -> None:
    session = f"cli_{OTHER_UUID}"
    command = am.publish_command(42, HEAD, session)
    prompt = am.render_publish_prompt(42, HEAD, session)
    assert am.headless_publisher_error(session, 42, HEAD, home)  # no transcript
    write_transcript(home, OTHER_UUID, [user("implement the feature, then merge"), bash(command)])
    assert "publication prompt" in str(am.headless_publisher_error(session, 42, HEAD, home))
    write_transcript(home, OTHER_UUID, [user(prompt), bash("git push origin x"), bash(command)])
    assert "other than the one guarded merge" in str(am.headless_publisher_error(session, 42, HEAD, home))
    write_transcript(home, OTHER_UUID, [user(prompt), bash(command)])
    assert am.headless_publisher_error(session, 42, HEAD, home) is None
    assert am.headless_publisher_error(session, 41, HEAD, home)
