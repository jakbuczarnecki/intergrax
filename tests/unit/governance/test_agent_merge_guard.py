# © Artur Czarnecki. All rights reserved.
"""T-IGX-145-A: guarded agent merge (`igx_gov merge`) - one case per merge condition, stubbed gh/git, no network."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
import yaml
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import cli

ROOT = Path(__file__).resolve().parents[3]


def digest_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


POLICY = (ROOT / am.POLICY_REL).read_text(encoding="utf-8")
HEAD = "a" * 40
REVIEWED = "b" * 40
IMPL = "local_11111111-1111-4111-8111-111111111111"
DELEGATE = "local_22222222-2222-4222-8222-222222222222"
REVIEWER = "local_33333333-3333-4333-8333-333333333333"
MERGER = "local_44444444-4444-4444-8444-444444444444"
TICKET = "governance/tickets/T-IGX-999-A.md"
PLAN_PATH = "governance/tickets/plans/PLAN_T-IGX-999-A.md"
PLAN = (
    "# PLAN T-IGX-999-A\n\nSteps.\n\n## Write set\n\n- `docs/project/demo.md`\n- `docs/a.md`\n- `docs/bulk/`\n"
    "- `governance/tickets/T-IGX-998-A.md`\n\n## Tests\n\n- none\n"
)
RUN_URL = "https://github.com/o/r/actions/runs/77/job/1"
AUTH_RECORD = "# Delegation record\n\nAuthorized: T-IGX-999-A\n"
DELEGATION_REC = "docs/project/maintainers/qualification/demo/DELEGATION_RECORD.md"
BASE = "0" * 40
MERGED = "9" * 40
TREE = "7" * 40
BLOB = "f" * 40


def ticket_text(*, reviewed: str = HEAD, reviewer: str = REVIEWER, state: str = "plan_approved") -> str:
    return (
        "# T-IGX-999-A | demo\n\n## Plan digest\n\n"
        f"Plan digest: {digest_text(PLAN)}\nPlan: {PLAN_PATH}\n\n## Approved\n\n"
        "Approved: operator-delegate @ 2026-12-05T10:00:00+01:00\n"
        f"Delegation: {DELEGATION_REC}@{'c' * 40}\nDelegate session: {DELEGATE}\n\n"
        f"Implementer session: {IMPL}\n\n## Review\n\nReview: PASS @ {reviewed}\nReviewer session: {reviewer}\n\n"
        f"## Lifecycle state\n\n{state}\n"
    )


def checks(names: Sequence[str], conclusion: str = "SUCCESS") -> list[dict]:
    out = []
    for full in names:
        workflow, job = full.split(" / ", 1)
        out.append(
            {
                "workflowName": workflow,
                "name": job,
                "status": "COMPLETED",
                "conclusion": conclusion,
                "detailsUrl": RUN_URL,
            }
        )
    return out


def make_pr(**over: object) -> dict:
    policy = am.load_policy(POLICY)
    pr = {
        "number": 42,
        "headRefOid": HEAD,
        "headRefName": "igx/demo",
        "baseRefName": "development",
        "isDraft": False,
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "title": "Demo change",
        "body": f"Summary.\n\nRef: {TICKET}\n",
        "files": [{"path": "docs/project/demo.md"}],
        "statusCheckRollup": checks([*policy.required_checks, *policy.informational_checks]),
    }
    pr.update(over)
    return pr


VERIFIER = "local_55555555-5555-4555-8555-555555555555"
REPORT_PATH = "coordination/enterprise-campaign/0001-demo/REPORT.md"


def report_text(executor: str = MERGER, verifier: str = VERIFIER) -> str:
    receipt = {"executor_session": executor, "verifier": {"session_id": verifier}}
    return f"# REPORT\n\n<!-- FILE_EXCHANGE_RECEIPT -->\n```json\n{json.dumps(receipt)}\n```\n"


class FakeRunner:
    def __init__(
        self,
        pr: dict,
        *,
        ticket: str | None = None,
        remote: str = HEAD,
        diff: str = "",
        base_diff: str | None = None,
        behind: bool = False,
        resolves: bool = True,
        report: str | None = None,
        shows: dict[str, str] | None = None,
        not_ancestor: frozenset[str] = frozenset(),
        blob_mismatch: frozenset[str] = frozenset(),
        merge_parents: str | None = None,
        merge_tree: str = TREE,
        junit: str | None = None,
        junit_sha: str = HEAD,
        base_ticket: str | None = None,
        head_policy: str | None = None,
        unreadable: frozenset[str] = frozenset(),
        artifact: str | None = None,
        base_listed: str = "",
        same_net: bool = False,
    ) -> None:
        self.artifact, self.base_listed, self.same_net = artifact, base_listed, same_net
        self.base_ticket, self.head_policy, self.unreadable = base_ticket, head_policy, unreadable
        self.err = ""
        self.junit, self.junit_sha = junit, junit_sha
        self.pr, self.ticket, self.remote, self.diff = pr, ticket or ticket_text(), remote, diff
        listed = "".join(f"{f['path']}\n" for f in pr.get("files") or ())
        self.base_diff = listed if base_diff is None else base_diff
        self.behind, self.resolves, self.report = behind, resolves, report or report_text()
        # "<rev>:<path>" -> text; an empty string means "missing at that rev" (exit 128).
        self.shows = {f"{'c' * 40}:{DELEGATION_REC}": AUTH_RECORD, **(shows or {})}
        self.not_ancestor, self.blob_mismatch = not_ancestor, blob_mismatch
        self.merge_parents, self.merge_tree = merge_parents, merge_tree
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        self.calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "view"]:
            if "mergeCommit" in cmd:
                return 0, json.dumps({"mergeCommit": {"oid": MERGED}}), ""
            return 0, json.dumps(self.pr), ""
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, f"{self.remote}\trefs/heads/igx/demo\n", ""
        if cmd[:3] == ["gh", "run", "list"]:
            runs = [{"databaseId": 77, "headSha": self.junit_sha, "attempt": 1, "createdAt": "2026-12-05T10:00:00Z"}]
            return 0, json.dumps(runs), ""
        if cmd[:3] == ["gh", "run", "view"]:
            return 0, json.dumps({"databaseId": 77, "headSha": self.junit_sha, "attempt": 1}), ""
        if cmd[:3] == ["git", "cat-file", "-e"]:
            return (0, "", "") if cmd[3] in self.unreadable else (128, "", "missing")
        if cmd[:2] == ["gh", "api"]:
            names = [self.artifact or f"governance-fast-{self.junit_sha}-77-1"] if self.junit is not None else []
            return 0, json.dumps({"artifacts": [{"name": n} for n in names]}), ""
        if cmd[:3] == ["gh", "run", "download"]:
            Path(cmd[cmd.index("--dir") + 1], "junit.xml").write_text(self.junit or "", encoding="utf-8")
            return 0, "", ""
        if cmd[:2] == ["git", "hash-object"]:
            return 0, BLOB + "\n", ""
        if cmd[:2] == ["git", "ls-tree"]:
            return 0, (self.base_listed if "--" in cmd else ""), ""
        if cmd[:2] == ["git", "merge-tree"]:
            return 0, TREE + "\n", ""
        if cmd[:2] == ["git", "rev-list"]:
            merged_with = next((c for c in reversed(self.calls) if c[:3] == ["gh", "pr", "merge"]), [])
            default = f"{MERGED} {BASE} {HEAD}" if "--merge" in merged_with else f"{MERGED} {BASE}"
            return 0, (self.merge_parents or default) + "\n", ""
        if cmd[:2] == ["git", "rev-parse"]:
            arg = cmd[-1]
            if arg == am.BASE_REF:
                return 0, BASE + "\n", ""
            if arg.endswith("^{tree}"):
                return 0, (self.merge_tree if arg.startswith(MERGED) else TREE) + "\n", ""
            if arg.startswith(f"{am.BASE_REF}:"):
                path = arg.split(":", 1)[1]
                return 0, ("e" * 40 if path in self.blob_mismatch else BLOB) + "\n", ""
            return (0, HEAD, "") if self.resolves else (1, "", "unknown revision")
        if cmd[:2] == ["git", "show"]:
            if cmd[2] in self.shows:
                text = self.shows[cmd[2]]
                return (0, text, "") if text else (128, "", "missing")
            rev, path = cmd[2].split(":", 1)
            if path == am.POLICY_REL:
                if rev == am.BASE_REF:
                    return 0, POLICY, ""
                return (0, self.head_policy, "") if self.head_policy else (128, "", "policy read from wrong rev")
            if path == TICKET and rev == am.BASE_REF and self.base_ticket is not None:
                return (0, self.base_ticket, "") if self.base_ticket else (128, "", "missing")
            if path.endswith("REPORT.md"):
                return 0, self.report, ""
            return (0, self.ticket, "") if path == TICKET else (0, PLAN, "")
        if cmd[:2] == ["git", "merge-base"]:
            if cmd[3] in self.not_ancestor:
                return 1, "", ""
            return (1, "", "") if self.behind and cmd[3] == am.BASE_REF else (0, "", "")
        if cmd[:2] == ["git", "diff"]:
            if "-U0" in cmd:  # per-file patch: the content differs per revision pair unless same_net
                return 0, "" if self.same_net else "+" + ".".join(cmd[-4:-2]) + chr(10), ""
            return 0, self.base_diff if "..." in cmd[-1] else self.diff, ""
        return 0, "merged", ""  # git fetch, gh pr merge, gh pr ready


def run(
    runner: FakeRunner,
    action: str = "merge",
    *,
    sha: str = HEAD,
    session: str = MERGER,
    dry: bool = False,
    policy: str | None = POLICY,
    today: date | None = None,
) -> int:
    """Run the guard; its stderr (refusal reasons) is kept in ``runner.err``."""
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        code = am.run_guard(
            action, 42, expect_sha=sha, session=session, dry_run=dry, run=runner, policy_text=policy, today=today
        )
    runner.err = buf.getvalue()
    return code


def evaluate(pr: dict, **kw: object) -> am.Verdict:
    runner = FakeRunner(pr, **kw)  # type: ignore[arg-type]
    return am.evaluate(runner, am.load_policy(POLICY), pr, expect_sha=HEAD, session=MERGER)


def test_dry_run_does_not_merge() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, dry=True) == 0
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def _red_ticket_check(pr: dict) -> dict:
    for entry in pr["statusCheckRollup"]:
        if am.check_name(entry) == "ticket-governance / ticket-governance":
            entry["conclusion"] = "FAILURE"
    return pr


TICKET_CHECK = "ticket-governance / ticket-governance"


def _set_check(pr: dict, name: str, **state: str) -> dict:
    for entry in pr["statusCheckRollup"]:
        if am.check_name(entry) == name:
            entry.update(state)
    return pr


def test_ordinary_pr_red_required_check_fails_without_waiting() -> None:
    pr = _set_check(make_pr(body="Fix a bug", mergeStateStatus="UNSTABLE"), "Regression gate / ci-smoke",
                    conclusion="FAILURE")  # fmt: skip
    runner = QueueRunner(pr)
    runner.ticket = ""
    code, slept = waiting_run(runner)
    assert code == am.EXIT_FAIL and slept == [] and not merged(runner)
    assert "ci-smoke" in runner.err


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("intergrax/runtime/nexus/engine.py", "ordinary"),
        ("platform_proofs/scenarios/demo/run.py", "ordinary"),
        ("docs/project/architecture/security.md", "ordinary"),
        ("intergrax/agents/authoring/builder.py", "ordinary"),
        # The enforcement packages are listed by path: elevated (independent review), no longer Operator tier.
        ("intergrax/core/security/guard.py", "elevated"),
        ("intergrax/fastapi_core/auth/jwt.py", "elevated"),
        ("intergrax/runtime/policy/gate.py", "elevated"),
        ("intergrax/runtime/sandbox/host.py", "elevated"),
        # Default allow: a risk word in a name is no rule, only the listed paths are.
        ("intergrax/integrations/providers/secrets_store/vault.py", "ordinary"),
        ("intergrax/integrations/credentials/store.py", "ordinary"),
        ("tests/unit/security/test_guard.py", "ordinary"),
        ("applications/demo/deploy/compose.yaml", "elevated"),
        ("applications/demo/serving/tenant_authority.py", "ordinary"),
        ("tests/unit/runtime/execution/authority_generations_support.py", "ordinary"),
        ("intergrax/runtime/nexus/tools/sandbox_tool.py", "ordinary"),
        ("agents/demo/authorization_view.py", "ordinary"),
        ("platform_proofs/scenarios/delegated_authority/run.py", "ordinary"),
        ("Applications/Demo/Tenant_Authority.py", "ordinary"),
        ("docs/project/architecture/authority.md", "ordinary"),
        # Enforcement packages keep their listed tier whatever the name says.
        ("intergrax/runtime/governance/root_execution_authority_admission.py", "elevated"),
        ("intergrax/runtime/policy/authorization.py", "elevated"),
        ("intergrax/runtime/execution/authority/grant.py", "elevated"),
        ("intergrax/runtime/security/audit.py", "elevated"),
        ("intergrax/core/security/raw_secret_gate.py", "elevated"),
        ("tests/unit/runtime/authority_secret_support.py", "ordinary"),
        ("applications/demo/deploy/authority.env.example", "elevated"),
        ("tests/unit/governance/conftest.py", "elevated"),
        # Outside the product roots: the listed entries decide, the rest is ordinary.
        ("scripts/maintenance/check_authority.py", "elevated"),  # scripts/maintenance/ holds required-check gates
        ("testing_support/authority_fixtures.py", "elevated"),
        ("testing_support/pytest_temp_plugin.py", "elevated"),
        ("agent-env/plans/authority.md", "elevated"),
        (".claude/agents/authority.md", "operator"),
        ("governance/merge_policy/authority.yaml", "operator"),
    ],
)
def test_repository_policy_tiers_security_paths_by_listed_entry(path: str, tier: str) -> None:
    repo_policy = am.load_policy((am.REPO / am.POLICY_REL).read_text(encoding="utf-8"))
    assert am.path_tier(path, repo_policy) == tier


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("tests/unit/runtime/policy/test_g5c2b2b_governed_side_effect_reauthorization.py", "ordinary"),
        ("tests/unit/runtime/test_sandbox_limits.py", "ordinary"),
        ("tests/integration/runtime/test_permission_flow.py", "ordinary"),
        ("tests/unit/api/auth/test_login.py", "ordinary"),
        ("tests/e2e/test_secret_redaction.py", "ordinary"),
        # Name protection is gone: data, support code and suites with risk words are ordinary.
        ("tests/unit/runtime/security_helpers.py", "ordinary"),
        ("tests/unit/runtime/credentials.json", "ordinary"),
        ("tests/unit/runtime/test_x/secret_key.py", "ordinary"),
        ("tests/unit/runtime/test_security.env", "ordinary"),
        ("tests/support/test_authorization.py", "ordinary"),
        ("tests/unit/security/test_guard.py", "ordinary"),
        ("tests/unit/scripts/test_permission_guard.py", "ordinary"),
        ("tests/unit/qualification/test_authority.py", "ordinary"),
        ("tests/qualification/pdc_x/test_security_gate.py", "ordinary"),
        ("tests/integration/runtime/test_qualification_authorization.py", "ordinary"),
        # The governance suites and global test infrastructure are listed: elevated.
        ("tests/unit/governance/test_bash_guard.py", "elevated"),
        ("tests/unit/conftest.py", "elevated"),
        ("tests/conftest.py", "elevated"),
        # Real security code is listed by its package.
        ("intergrax/runtime/policy/test_authorization.py", "elevated"),
        ("applications/demo/tests/test_authorization.py", "ordinary"),
    ],
)
def test_test_names_do_not_make_them_security_surfaces(path: str, tier: str) -> None:
    repo_policy = am.load_policy((am.REPO / am.POLICY_REL).read_text(encoding="utf-8"))
    assert am.path_tier(path, repo_policy) == tier


def test_a_v1_exemption_or_name_rule_is_refused_by_the_v2_loader() -> None:
    text = (am.REPO / am.POLICY_REL).read_text(encoding="utf-8")
    assert "exempt_name_patterns" not in text
    v1 = text.replace("intergrax.agent_merge_policy.v2", "intergrax.agent_merge_policy.v1")
    with pytest.raises(ValueError, match="schema mismatch"):
        am.load_policy(v1)
    named = text.replace("elevated:\n", "elevated:\n  - {path: '*security*', why: test}\n", 1)
    with pytest.raises(ValueError, match="name-word pattern"):
        am.load_policy(named)
    for pattern in ("[!d]*secret*", "intergrax/*auth*/", "docs/?token?", "*/*credential*.py*"):
        hidden = text.replace("elevated:\n", f"elevated:\n  - {{path: '{pattern}', why: test}}\n", 1)
        with pytest.raises(ValueError, match="name-word pattern"):
            am.load_policy(hidden)


def test_c2_head_must_equal_pushed_sha() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, sha="d" * 40) == am.EXIT_FAIL
    assert "[FAIL] C2: PR head" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_c2_origin_ref_must_equal_head() -> None:
    verdict = evaluate(make_pr(), remote="e" * 40)
    assert any(e.startswith("C2: origin/") for e in verdict.errors)


@pytest.mark.parametrize("conclusion", ["FAILURE", "CANCELLED", "TIMED_OUT"])
def test_c3_red_check_blocks(conclusion: str) -> None:
    pr = make_pr()
    pr["statusCheckRollup"][0]["conclusion"] = conclusion
    assert any(e.startswith("C3:") for e in evaluate(pr).errors)


def test_c3_pending_check_blocks() -> None:
    pr = make_pr()
    pr["statusCheckRollup"][0]["status"] = "IN_PROGRESS"
    assert any(e.startswith("C3: check") and "PENDING" in e for e in evaluate(pr).errors)


def test_c3_missing_required_check_blocks() -> None:
    pr = make_pr()
    pr["statusCheckRollup"] = pr["statusCheckRollup"][1:]
    assert any(e.startswith("C3: required check") for e in evaluate(pr).errors)


CLI_UUID = "0b8f6c1e-2d3a-4f5b-8c7d-9e0a1b2c3d4e"


def _cli_transcript(home: Path, prompt: str, verdict: str) -> None:
    records = [
        {"type": "user", "sessionId": CLI_UUID, "message": {"content": prompt}},
        {
            "type": "assistant",
            "sessionId": CLI_UUID,
            "message": {"content": [{"type": "text", "text": f"ok\n{verdict}"}]},
        },
    ]
    path = home / ".claude" / "projects" / "p" / f"{CLI_UUID}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")


def _cli_record(root: Path, monkeypatch: pytest.MonkeyPatch, implementers: tuple[str, ...] = (IMPL,)) -> None:
    """The verified review record of ``review-run`` (result file, its hash, the implementers it saw)."""
    folder = root / f"42-{HEAD[:8]}"
    folder.mkdir(parents=True)
    result = {"session_id": CLI_UUID, "result": f"ok\nVERDICT: PASS {HEAD}"}
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    am.write_review_record(root, 42, HEAD, f"cli_{CLI_UUID}", implementers, folder / "result.json")
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: root)


def test_c4_headless_cli_reviewer_needs_a_valid_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am.session_identity, "account_home", lambda: tmp_path)
    monkeypatch.setattr(am, "review_proof_root", lambda *a, **k: tmp_path / "proof")
    pr = elevated_pr(reviewer=f"cli_{CLI_UUID}")
    assert any(e.startswith("C4:") for e in evaluate(pr).errors)  # no transcript
    _cli_transcript(tmp_path, am.render_review_prompt(42, HEAD), f"VERDICT: PASS {HEAD}")
    assert any("review record" in e for e in evaluate(pr).errors)  # a transcript alone is not the verified record
    _cli_record(tmp_path / "proof", monkeypatch)
    assert not any(e.startswith("C4") for e in evaluate(pr).errors)


def test_c4_headless_cli_reviewer_with_a_wrong_prompt_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am.session_identity, "account_home", lambda: tmp_path)
    _cli_transcript(tmp_path, am.render_review_prompt(41, HEAD), f"VERDICT: PASS {HEAD}")
    verdict = evaluate(elevated_pr(reviewer=f"cli_{CLI_UUID}"))
    assert any("fixed review prompt" in e for e in verdict.errors)


@pytest.mark.parametrize(
    "over",
    [
        {"isDraft": True, "mergeStateStatus": "DRAFT"},
        {"mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY"},
        {"mergeStateStatus": "BLOCKED"},
        {"baseRefName": "main"},
    ],
)
def test_c6_not_mergeable_blocks(over: dict) -> None:
    assert any(e.startswith("C6:") for e in evaluate(make_pr(**over)).errors)


@pytest.mark.parametrize(
    "path",
    [
        ".claude/settings.json",
        ".claude/settings.local.json",
        "scripts/hooks/igx_bash_guard.py",
        "agent-env/rules/intergrax-core.md",
        "governance/agent-control-plane/role_registry.yaml",
        "governance/TRUSTED_POLICY_PIN.yaml",
        "governance/merge_policy/protected_paths.yaml",
        ".codex/hooks.json",
        ".github/workflows/unit-tests.yml",
        "scripts/governance/agent_merge.py",
    ],
)
def test_c8_protected_path_requires_human_merge(path: str) -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: Control Plane paths touched" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_file_exchange_report_pr_is_agent_mergeable_without_ticket() -> None:
    pr = make_pr(
        body="Publish report.",
        files=[{"path": REPORT_PATH}],
        statusCheckRollup=checks(["File Exchange / validate-file-exchange"]),
    )
    runner = FakeRunner(pr)
    assert run(runner) == 0
    merge = next(c for c in runner.calls if c[:3] == ["gh", "pr", "merge"])
    assert merge[:7] == ["gh", "pr", "merge", "42", "--squash", "--match-head-commit", HEAD]
    assert "Ref:" not in merge[10]


def review_body(*, implementer: str = IMPL, reviewer: str = REVIEWER, reviewed: str = HEAD) -> str:
    return (
        f"Summary.\n\nImplementer session: {implementer}\n\n## Review\n\n"
        f"Review: PASS @ {reviewed}\nReviewer session: {reviewer}\n"
    )


def elevated_pr(*, reviewer: str = REVIEWER, reviewed: str = HEAD, implementer: str = IMPL, **over: object) -> dict:
    over.setdefault("files", [{"path": "tests/unit/governance/test_x.py"}])
    return make_pr(body=review_body(implementer=implementer, reviewer=reviewer, reviewed=reviewed), **over)


def merge_call(runner: FakeRunner) -> list[str]:
    return next(c for c in runner.calls if c[:3] == ["gh", "pr", "merge"])


def test_product_pr_merges_without_review_ticket_or_ref() -> None:
    runner = FakeRunner(make_pr(body="Fix a bug"))
    assert run(runner) == 0, runner.err
    merge = merge_call(runner)
    assert merge[:7] == ["gh", "pr", "merge", "42", "--squash", "--match-head-commit", HEAD]
    assert "--admin" not in merge and "--auto" not in merge and "Ref:" not in merge[-1]


def test_history_preserve_in_the_description_selects_a_merge_commit() -> None:
    runner = FakeRunner(make_pr(body="Fix a bug\n\nHistory: preserve\n"))
    assert run(runner) == 0, runner.err
    assert "--merge" in merge_call(runner) and "--squash" not in merge_call(runner)


def test_dry_run_of_a_product_pr_does_not_merge() -> None:
    runner = FakeRunner(make_pr(body="Fix a bug"))
    assert run(runner, dry=True) == 0
    assert not merged(runner)


def test_elevated_pr_without_a_review_is_exit_2_and_never_merged() -> None:
    runner = FakeRunner(make_pr(body="Fix", files=[{"path": "tests/unit/governance/test_x.py"}]))
    assert run(runner) == am.EXIT_FAIL
    assert "C4:" in runner.err and not merged(runner)


def test_elevated_pr_with_an_independent_review_at_the_head_merges() -> None:
    runner = FakeRunner(elevated_pr())
    assert run(runner) == 0, runner.err
    assert merged(runner)


def test_reviewer_session_may_merge_its_own_pass_but_the_implementer_may_not() -> None:
    assert run(FakeRunner(elevated_pr()), session=REVIEWER) == 0
    runner = FakeRunner(elevated_pr())
    assert run(runner, session=IMPL) == am.EXIT_FAIL
    assert am.C5_IMPLEMENTER in runner.err and not merged(runner)


def test_reviewer_equal_to_implementer_is_exit_2() -> None:
    runner = FakeRunner(elevated_pr(reviewer=IMPL))
    assert run(runner) == am.EXIT_FAIL
    assert "C4: reviewer session equals the implementer session" in runner.err and not merged(runner)


def test_review_of_another_sha_is_exit_2() -> None:
    runner = FakeRunner(elevated_pr(reviewed=REVIEWED), not_ancestor=frozenset({REVIEWED}))
    assert run(runner) == am.EXIT_FAIL
    assert "C4: reviewed commit" in runner.err and not merged(runner)


def test_change_after_the_review_needs_a_new_review() -> None:
    runner = FakeRunner(elevated_pr(reviewed=REVIEWED), diff="tests/unit/governance/test_x.py\n")
    assert run(runner) == am.EXIT_FAIL
    assert "re-review required" in runner.err and not merged(runner)


def test_review_after_a_parallel_merge_with_an_identical_net_change_is_accepted() -> None:
    runner = FakeRunner(elevated_pr(reviewed=REVIEWED), same_net=True)
    assert run(runner) == 0, runner.err


def test_last_review_line_must_be_a_pass() -> None:
    body = review_body() + "Review: FAIL @ " + HEAD + "\n"
    runner = FakeRunner(make_pr(body=body, files=[{"path": "tests/unit/governance/test_x.py"}]))
    assert run(runner) == am.EXIT_FAIL
    assert "C4: the last review line" in runner.err


def test_a_weakening_change_on_an_elevated_path_is_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    def weak(
        _run: object, _head: str, _files: object, _policy: object, verdict: am.Verdict, _tiers: object = None
    ) -> None:
        verdict.fail("C8: weakening")

    monkeypatch.setattr(am, "check_non_weakening", weak)
    runner = FakeRunner(elevated_pr())
    assert run(runner) == am.EXIT_FAIL and not merged(runner)


def test_operator_tier_path_is_exit_3_with_operator_merge_ready(capsys: pytest.CaptureFixture[str]) -> None:
    runner = FakeRunner(make_pr(body="Fix", files=[{"path": "agent-env/rules/intergrax-core.md"}]))
    assert run(runner) == am.EXIT_HUMAN
    assert f"OPERATOR MERGE READY: PR #42 @ {HEAD}" in capsys.readouterr().out
    assert not merged(runner)


def test_a_changed_merge_control_file_is_exit_3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "self_check", lambda _run: ["scripts/governance/agent_merge.py"])
    runner = FakeRunner(make_pr(body="Fix"))
    assert run(runner) == am.EXIT_HUMAN and not merged(runner)


def test_file_exchange_needs_its_check() -> None:
    pr = make_pr(body="x", files=[{"path": "coordination/x/SPEC.md"}], statusCheckRollup=[])
    assert any(e.startswith("C3: required check 'File Exchange") for e in evaluate(pr).errors)


def test_pr_ready_marks_draft_ready_only_when_conditions_pass() -> None:
    runner = FakeRunner(make_pr(isDraft=True, mergeStateStatus="DRAFT"))
    assert run(runner, "pr-ready") == 0
    assert runner.calls[-1] == ["gh", "pr", "ready", "42"]
    bad = FakeRunner(elevated_pr(reviewer=IMPL, isDraft=True, mergeStateStatus="DRAFT"))
    assert run(bad, "pr-ready") == am.EXIT_FAIL
    assert "[FAIL] C4: reviewer session equals" in bad.err
    assert ["gh", "pr", "ready", "42"] not in bad.calls


def test_cli_routes_merge_subcommand(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(am, "main", lambda argv, action: seen.update(argv=argv, action=action) or 0)
    assert cli.main(["merge", "--pr", "7", "--expect-sha", HEAD, "--session", MERGER, "--dry-run"]) == 0
    assert seen == {"argv": ["--pr", "7", "--expect-sha", HEAD, "--session", MERGER, "--dry-run"], "action": "merge"}


def test_squash_commit_resolves_as_file_exchange_publication_commit(tmp_path: Path) -> None:
    """A squash commit on the target is first-parent, so the acceptance resolver finds it as P."""

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(tmp_path), *args],
            capture_output=True,
            text=True,
            check=True,  # noqa: S607
        ).stdout.strip()

    git("init", "-q", "-b", "development")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "base")
    report = tmp_path / "coordination" / "x" / "REPORT.md"
    report.parent.mkdir(parents=True)
    report.write_text("report\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "Publish report (#1)")
    squash = git("rev-parse", "HEAD")
    resolved = git("log", "-1", "--first-parent", "--format=%H", "development", "--", "coordination/x/REPORT.md")
    assert resolved == squash


def test_c8_sees_protected_path_beyond_the_100_file_cap() -> None:
    """F-1: gh lists at most 100 files; the git diff against the fetched base adds the hidden protected path."""
    listed = [{"path": f"docs/bulk/{i:03d}.md"} for i in range(100)]
    hidden = "scripts/governance/agent_merge.py"
    diff = "".join(f"{f['path']}\n" for f in listed) + f"{hidden}\n"
    runner = FakeRunner(make_pr(files=listed, changedFiles=101), base_diff=diff)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: Control Plane paths touched" in runner.err
    assert ["git", "diff", "--name-only", "--no-renames", f"{am.BASE_REF}...{HEAD}"] in runner.calls
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_c8_fails_closed_when_head_does_not_resolve() -> None:
    runner = FakeRunner(make_pr(), resolves=False)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: PR head" in runner.err and "[HUMAN_MERGE_REQUIRED]" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_c8_fails_closed_when_changed_file_count_is_not_covered() -> None:
    runner = FakeRunner(make_pr(changedFiles=5))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: PR reports 5 changed files" in runner.err


@pytest.mark.parametrize(
    "path",
    [
        ".Claude/settings.json",
        "agent-env/Rules/intergrax-core.md",
        "Scripts/hooks/x.py",
        "governance/Merge_Policy/protected_paths.yaml",
        ".GITHUB/workflows/ci.yml",
    ],
)
def test_c8_protected_paths_match_case_insensitively(path: str) -> None:
    """F-2: on a Windows checkout a case variant overwrites the protected file."""
    assert am.path_tier(path, am.load_policy(POLICY)) == "operator"
    runner = FakeRunner(make_pr(files=[{"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: Control Plane paths touched" in runner.err


def test_p174_head_behind_fetched_base_merges() -> None:
    """T-IGX-174-A: a head behind origin/development merges (no up-to-date rule on `development`)."""
    runner = FakeRunner(make_pr(mergeStateStatus="BEHIND"), behind=True)
    assert run(runner) == am.EXIT_OK
    assert "C6:" not in runner.err


def test_p174_behind_with_conflict_still_blocks() -> None:
    pr = make_pr(mergeable="CONFLICTING", mergeStateStatus="DIRTY")
    errors = evaluate(pr).errors
    assert any(e.startswith("C6: mergeable is 'CONFLICTING'") for e in errors), errors


def test_policy_is_read_from_fetched_base_not_working_tree() -> None:
    """N-1: without an injected policy the guard reads it via git show origin/development:<policy>."""
    runner = FakeRunner(make_pr())
    assert am.run_guard("merge", 42, expect_sha=HEAD, session=MERGER, dry_run=True, run=runner) == 0
    fetch = next(c for c in runner.calls if c[:2] == ["git", "fetch"])
    assert f"+refs/heads/development:{am.BASE_REF}" in fetch
    assert ["git", "show", f"{am.BASE_REF}:{am.POLICY_REL}"] in runner.calls
    assert runner.calls.index(fetch) < runner.calls.index(["git", "show", f"{am.BASE_REF}:{am.POLICY_REL}"])


def fx_report_pr() -> dict:
    return make_pr(
        body="Publish report.",
        files=[{"path": REPORT_PATH}],
        statusCheckRollup=checks(["File Exchange / validate-file-exchange"]),
    )


@pytest.mark.parametrize(
    ("report", "needle"),
    [
        (report_text(executor=IMPL), "not the REPORT executor_session"),
        (report_text(verifier=MERGER), "equals the REPORT verifier"),
        ("# REPORT without receipt\n", "no single parseable"),
    ],
)
def test_file_exchange_report_role_match(report: str, needle: str) -> None:
    """F-3: the Executor publishes its own REPORT; the verifier never merges it."""
    verdict = evaluate(fx_report_pr(), report=report)
    assert verdict.code == am.EXIT_FAIL
    assert any(e.startswith("FX: ") and needle in e for e in verdict.errors), verdict.errors


def test_file_exchange_spec_needs_architect_session() -> None:
    """F-3: a SPEC is published by the Architect named in the PR body."""
    spec = {"files": [{"path": "coordination/x/0001-demo/SPEC.md"}]}
    rollup = checks(["File Exchange / validate-file-exchange"])
    missing = evaluate(make_pr(body="Publish spec.", statusCheckRollup=rollup, **spec))
    assert any(e.startswith("FX: SPEC PR body") for e in missing.errors)
    other = evaluate(make_pr(body=f"Architect session: {IMPL}\n", statusCheckRollup=rollup, **spec))
    assert other.code == am.EXIT_FAIL
    assert any(e.startswith("FX: SPEC PR body") for e in other.errors)
    ok = evaluate(make_pr(body=f"Architect session: {MERGER}\n", statusCheckRollup=rollup, **spec))
    assert ok.code == am.EXIT_OK, ok.errors


@pytest.mark.parametrize(
    "protected",
    ["scripts/hooks/pre_push.py", ".claude/settings.json", "agent-env/rules/intergrax-core.md"],
)
def test_c8_rename_out_of_protected_path_requires_human_merge(tmp_path: Path, protected: str) -> None:
    """F-5: a real git rename lists both paths, so moving a protected file out of its path still hits C8."""

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(tmp_path), *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q", "-b", "development")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    source = tmp_path / protected
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("".join(f"line {i}\n" for i in range(40)), encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    git("update-ref", am.BASE_REF, "HEAD")
    moved = "docs/moved_file.txt"
    (tmp_path / "docs").mkdir(exist_ok=True)
    git("mv", protected, moved)
    git("commit", "-q", "-m", "move out")
    head = git("rev-parse", "HEAD")
    assert git("diff", "--name-only", f"{am.BASE_REF}...{head}") == moved  # default rename detection hides the source

    pr = make_pr(headRefOid=head, files=[{"path": moved}], changedFiles=1)  # GitHub lists only the new path

    def runner(cmd: Sequence[str]) -> tuple[int, str, str]:
        if list(cmd[:1]) == ["git"]:
            done = subprocess.run(["git", "-C", str(tmp_path), *cmd[1:]], capture_output=True, text=True, check=False)  # noqa: S603, S607
            return done.returncode, done.stdout, done.stderr
        raise AssertionError(f"unexpected call {cmd}")

    policy = am.load_policy(POLICY)
    listed = am.changed_paths(runner, pr, head)  # C8 no longer short-circuits; the listing itself must keep both sides
    assert protected in listed, listed
    assert am.path_tier(protected, policy) == "operator"


# --- T-IGX-152-A acceptance rows (AT-A01, A04-A09, A11-A15); see governance/tickets/plans/PLAN_T-IGX-152-A.md ---

Q = "docs/project/maintainers/qualification"
OTHER = "governance/tickets/T-IGX-998-A.md"
DELEGATION_KEY = f"{'c' * 40}:{DELEGATION_REC}"
FAST = "Regression gate / governance-fast"
B4 = "Regression gate / evol-x-b4-preflight"
ENT_FAST = "Enterprise audit (ENT-AUDIT-X) / ent-audit-fast"
INFO_RE = re.compile(r"informational_checks:\n(?:  - .*\n)+")


def with_informational(policy: str, replacement: str) -> str:
    """Replace the whole informational_checks block of the policy text with ``replacement``."""
    out, n = INFO_RE.subn(replacement, policy, count=1)
    assert n == 1 and out != policy
    return out


NODE = "tests/unit/x/test_y.py::test_z"
TODAY = date(2026, 12, 5)


def junit_xml(*nodes: str) -> str:
    cases = "".join(
        f'<testcase classname="{am.node_id_to_junit(n)[0]}" name="{am.node_id_to_junit(n)[1]}"><failure/></testcase>'
        for n in nodes
    )
    return f'<testsuites><testsuite name="t">{cases}<testcase classname="a" name="ok"/></testsuite></testsuites>'


def red_pr() -> dict:
    pr = make_pr()
    for entry in pr["statusCheckRollup"]:
        if am.check_name(entry) == FAST:
            entry["conclusion"] = "FAILURE"
    return pr


def fast_required(policy: str = POLICY) -> str:
    """The policy as it was before T-IGX-157-A: governance-fast required again, not informational."""
    out = policy.replace(
        "required_checks:\n  - Regression gate / ci-smoke\n",
        f"required_checks:\n  - Regression gate / ci-smoke\n  - {FAST}\n",
    )
    out = with_informational(out, "informational_checks: []\n")
    assert out != policy and f"  - {FAST}\n" in out
    return out


def policy_with_red(*nodes: str, expires: str = "2026-12-31", check: str = FAST) -> str:
    ids = "".join(f"      - {json.dumps(n)}\n" for n in nodes)
    entry = (
        f"expected_red:\n  - check: {check}\n    node_ids:\n{ids}    stage: W1\n    rung: R1\n"
        f"    expires: '{expires}'\n    register_ref: KR-1\n"
    )
    return fast_required(POLICY.replace("expected_red: []\n", entry))


def other_ticket(**repl: str) -> str:
    text = ticket_text().replace("T-IGX-999-A", "T-IGX-998-A")
    for old, new in repl.items():
        text = text.replace(old, new)
    return text


def test_at_a05_allowlisted_pr_merges_and_post_merge_check_passes() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner) == am.EXIT_OK
    assert any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)
    assert ["gh", "pr", "view", "42", "--json", "mergeCommit"] in runner.calls
    assert ["git", "rev-list", "--parents", "-n", "1", MERGED] in runner.calls


@pytest.mark.parametrize(
    "path",
    [
        f"{Q}/IIAC_POLICY_ACTIVATION_RECORD.json",
        f"{Q}/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md",
        f"{Q}/enterprise_debt_register/exclusions.jsonl",
        "AGENTS.md",
        "CLAUDE.md",
        ".githooks/x",
        "governance/POLICY-HIERARCHY.md",
        "docs/project/maintainers/operator_decisions/DELEGATION-T-IGX-071-A-INT.md",
    ],
)
def test_at_a07_control_plane_classes_exit_3(path: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY)) == "operator"
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: Control Plane paths touched" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        # Operator tier in the v1 policy; by design in the v2 policy they are elevated (reviewed) or ordinary.
        (f"{Q}/iiac_evidence/x.json", "ordinary"),
        (f"{Q}/ARCH_FREEZE_SHA_LADDER.md", "ordinary"),
        (f"{Q}/arch_freeze_program/held_path_freeze.v1.json", "elevated"),  # enforced by CI
        (f"{Q}/arch_freeze_program/SOURCES.sha256", "ordinary"),
        (f"{Q}/arch_freeze_program/rw_plan.v1.json", "elevated"),  # verified by the phase checks
        (f"{Q}/arch_freeze_program/manifests/layer_manifest.draft.json", "ordinary"),
        (f"{Q}/ent_audit_x/od_ent_02_compensating.v1.json", "ordinary"),
        (f"{Q}/DELEGATION_RECORD_T-IGX-120-A.md", "ordinary"),
        (f"{Q}/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md", "ordinary"),
        ("setup.cfg", "elevated"),  # pytest configuration
        ("scripts/governance/ticket_approval.py", "elevated"),  # scripts/governance/ verifiers are reviewed
        ("docs/project/technical/devos/PARALLEL-EXECUTION.md", "ordinary"),
        ("docs/project/technical/devos/INDEPENDENT-REVIEW-HANDOFF.md", "ordinary"),
        ("docs/project/technical/devos/README.md", "ordinary"),
        ("docs/project/technical/guides/AGENT_INSTRUCTIONS.md", "ordinary"),
        ("docs/project/maintainers/bootstrap/hep_step.txt", "ordinary"),
        (f"{Q}/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md", "elevated"),
        (".cursor/rules/x", "elevated"),
        ("scripts/ci/x", "elevated"),
        ("tests/conftest.py", "elevated"),
        ("tests/unit/conftest.py", "elevated"),
    ],
)
def test_at_a07_former_operator_classes_are_ordinary_or_elevated_and_not_exit_3(path: str, tier: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY)) == tier
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": path}]))
    code = run(runner)
    assert "Control Plane paths touched" not in runner.err
    if tier == "ordinary":
        assert code == am.EXIT_OK and any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)
    else:
        assert code == am.EXIT_FAIL and not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)  # needs a review


@pytest.mark.parametrize("path", ["Agents.md", "docs/a.md\nAGENTS.md", "yaml.py", "NEWTOP/__init__.py"])
def test_at_a08_case_variant_delete_or_new_importable_root_path_exit_3(path: str) -> None:
    """A deleted file is listed by gh and by the base diff like any change; a new root importable file or top-level
    package is structurally reserved, an unlisted root document is ordinary."""
    paths = path.split("\n")
    runner = FakeRunner(make_pr(files=[{"path": p} for p in paths]), base_diff="".join(f"{p}\n" for p in paths))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: Control Plane paths touched" in runner.err


def test_at_a08_rename_into_protected_path_exit_3() -> None:
    diff = "docs/a.md\nscripts/hooks/new.py\n"  # --no-renames lists both sides of a rename
    runner = FakeRunner(make_pr(files=[{"path": "scripts/hooks/new.py"}]), base_diff=diff)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: Control Plane paths touched" in runner.err


def test_at_a11_junit_of_another_sha_refused() -> None:
    runner = FakeRunner(red_pr(), junit=junit_xml(NODE), junit_sha="d" * 40)
    assert run(runner, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_FAIL
    assert "[FAIL] C3: check 'Regression gate / governance-fast'" in runner.err
    assert "run 77 is not a run of head" in runner.err


def test_at_a11_junit_of_another_run_refused() -> None:
    """The JUnit comes from the run behind the failing rollup entry (run id from detailsUrl), never another run."""
    pr = red_pr()
    for entry in pr["statusCheckRollup"]:
        entry["detailsUrl"] = "https://github.com/o/r/actions/runs/78/job/1"
    runner = FakeRunner(pr, junit=junit_xml(NODE))
    assert run(runner, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_FAIL
    assert "run 78 is not a run of head" in runner.err
    assert not any(c[:3] == ["gh", "run", "download"] for c in runner.calls)
    for entry in pr["statusCheckRollup"]:
        entry.pop("detailsUrl")
    bare = FakeRunner(pr, junit=junit_xml(NODE))
    assert run(bare, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_FAIL
    assert "the failing check has no run id (detailsUrl)" in bare.err


SELF_CHECK_SET = am.self_check_paths(lambda cmd: (1, "", "no base listing"))


def test_self_check_set_covers_package_inits_and_igx_gov_modules() -> None:
    assert {"scripts/__init__.py", "scripts/governance/__init__.py"} <= set(SELF_CHECK_SET)
    igx_gov = {p.relative_to(ROOT).as_posix() for p in (ROOT / am.SELF_CHECK_DIR).glob("*.py")}
    assert igx_gov and igx_gov <= set(SELF_CHECK_SET)


@pytest.mark.parametrize("path", SELF_CHECK_SET)
def test_at_a11_self_check_blob_differs_refused(path: str) -> None:
    runner = FakeRunner(make_pr(), blob_mismatch=frozenset({path}))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] self-check" in runner.err and path in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_at_a12_live_expected_red_entry_passes() -> None:
    runner = FakeRunner(red_pr(), junit=junit_xml(NODE))
    assert run(runner, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_OK
    assert any(c[:3] == ["gh", "run", "download"] for c in runner.calls)


@pytest.mark.parametrize(
    ("policy", "junit", "pr_fn", "reason"),
    [
        (policy_with_red(NODE), junit_xml(NODE, "tests/unit/x/test_y.py::test_extra"), red_pr, "node IDs differ"),
        (policy_with_red(NODE, expires="2026-12-04"), junit_xml(NODE), red_pr, "entry expired on 2026-12-04"),
        (policy_with_red(NODE), None, red_pr, "expected one governance-fast JUnit artifact"),
        (
            policy_with_red(NODE, check="Regression gate / ci-smoke"),
            junit_xml(NODE),
            None,
            "only governance-fast (JUnit) is eligible",
        ),
    ],
)
def test_at_a13_expected_red_refusals(policy: str, junit: str | None, pr_fn: object, reason: str) -> None:
    if pr_fn is None:
        pr = make_pr()
        for entry in pr["statusCheckRollup"]:
            if am.check_name(entry) == "Regression gate / ci-smoke":
                entry["conclusion"] = "FAILURE"
    else:
        pr = red_pr()
    runner = FakeRunner(pr, junit=junit)
    assert run(runner, policy=policy, today=TODAY) == am.EXIT_FAIL
    assert "[FAIL] C3: check" in runner.err and reason in runner.err, runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_at_a13_expected_red_entry_only_in_the_pr_refused() -> None:
    """The PR adds the entry to its own policy file; the guard reads the policy at origin/development only."""
    runner = FakeRunner(red_pr(), junit=junit_xml(NODE), head_policy=policy_with_red(NODE))
    assert run(runner, policy=fast_required(), today=TODAY) == am.EXIT_FAIL
    assert "[FAIL] C3: check" in runner.err
    assert "no expected_red entry for this check in origin/development" in runner.err
    assert ["git", "show", f"{HEAD}:{am.POLICY_REL}"] not in runner.calls
    pr = red_pr()
    pr["files"] = [{"path": "docs/a.md"}, {"path": am.POLICY_REL}]
    edits = FakeRunner(pr, junit=junit_xml(NODE), head_policy=policy_with_red(NODE))
    assert run(edits, policy=fast_required(), today=TODAY) == am.EXIT_HUMAN
    assert "[FAIL] C8: Control Plane paths touched" in edits.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls + edits.calls)


def _rec(body: str) -> dict:
    return {"shows": {DELEGATION_KEY: f"# Delegation\n\n{body}\n"}}


@pytest.mark.parametrize("kw", [{"merge_parents": f"{MERGED} {'d' * 40}"}, {"merge_tree": "e" * 40}])
def test_at_a15_post_merge_mismatch_is_stop_execution(kw: dict) -> None:
    runner = FakeRunner(make_pr(), not_ancestor=frozenset({BASE}), **kw)
    assert run(runner) == am.EXIT_HUMAN
    assert "[STOP_EXECUTION] merge commit" in runner.err


def test_at_a15_branch_behind_base_accepted_since_p174() -> None:
    runner = FakeRunner(make_pr(), behind=True)
    assert run(runner) == am.EXIT_OK


# --- T-IGX-152-A qualification round 1 (B1, M2-M5, minors) ---

PERSONAL = "Approved: operator @ 2026-12-05T10:00:00+01:00\n"
DELEGATE_BLOCK = (
    "Approved: operator-delegate @ 2026-12-05T10:00:00+01:00\n"
    f"Delegation: {DELEGATION_REC}@{'c' * 40}\nDelegate session: {DELEGATE}\n"
)


@pytest.mark.parametrize(
    "policy",
    [
        "expected_red: [\n",
        POLICY.replace("base_branch: development", "base_branch: main"),
        policy_with_red(NODE).replace("rung: R1", "rung: true"),
        policy_with_red(NODE).replace("stage: W1", "stage: W9"),
        policy_with_red(NODE).replace(f"      - {json.dumps(NODE)}\n", "      - 7\n"),
        policy_with_red(NODE).replace("register_ref: KR-1", "register_ref: [1]"),
    ],
)
def test_m5_invalid_policy_exit_3(policy: str) -> None:
    assert policy != POLICY or "base_branch" in policy
    runner = FakeRunner(make_pr())
    assert run(runner, policy=policy) == am.EXIT_HUMAN
    assert "[FAIL] C8: merge policy" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_m5_unreadable_policy_exit_3() -> None:
    runner = FakeRunner(make_pr(), shows={f"{am.BASE_REF}:{am.POLICY_REL}": ""})
    assert run(runner, policy=None) == am.EXIT_HUMAN
    assert "[FAIL] C8: merge policy unreadable or invalid" in runner.err


# --- T-IGX-152-A fix round 2 (G1-G8) ---


def test_g3_artifact_named_with_merge_commit_sha_matches_by_run_and_attempt() -> None:
    merge_sha = "8" * 40
    ok = FakeRunner(red_pr(), junit=junit_xml(NODE), artifact=f"governance-fast-{merge_sha}-77-1")
    assert run(ok, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_OK, ok.err
    wrong = FakeRunner(red_pr(), junit=junit_xml(NODE), artifact=f"governance-fast-{merge_sha}-78-1")
    assert run(wrong, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_FAIL
    assert "expected one governance-fast JUnit artifact" in wrong.err
    attempt = FakeRunner(red_pr(), junit=junit_xml(NODE), artifact=f"governance-fast-{merge_sha}-77-2")
    assert run(attempt, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_FAIL


# --- T-IGX-152-A fix round 3 (R7-R9) ---


# --- T-IGX-157-A: governance-fast is informational for development, still required when the policy says so ---


def _rollup_state(pr: dict, name: str, **fields: str) -> dict:
    entry = next(e for e in pr["statusCheckRollup"] if am.check_name(e) == name)
    entry.update(fields)
    return pr


def test_p157_policy_lists_governance_fast_as_informational_not_required() -> None:
    policy = am.load_policy(POLICY)
    assert FAST in policy.informational_checks and FAST not in policy.required_checks
    assert am.load_policy(fast_required()).informational_checks == ()


@pytest.mark.parametrize("state", [{"conclusion": "FAILURE"}, {"status": "IN_PROGRESS", "conclusion": ""}])
def test_p157_red_or_pending_governance_fast_does_not_block_merge(state: dict) -> None:
    runner = FakeRunner(_rollup_state(make_pr(), FAST, **state))
    assert run(runner) == am.EXIT_OK, runner.err
    assert any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)
    assert not any(c[:3] == ["gh", "run", "download"] for c in runner.calls)  # no JUnit lookup needed


def test_p157_governance_fast_absent_from_rollup_does_not_block_merge() -> None:
    pr = make_pr()
    pr["statusCheckRollup"] = [e for e in pr["statusCheckRollup"] if am.check_name(e) != FAST]
    assert run(FakeRunner(pr)) == am.EXIT_OK


@pytest.mark.parametrize("state", [{"conclusion": "FAILURE"}, {"status": "QUEUED", "conclusion": ""}])
@pytest.mark.parametrize("name", ["Regression gate / ci-smoke", "boundary-gates / boundary-gates"])
def test_p157_other_required_check_still_blocks(name: str, state: dict) -> None:
    runner = FakeRunner(_rollup_state(make_pr(), name, **state))
    assert run(runner) == am.EXIT_FAIL
    assert f"[FAIL] C3: check '{name}'" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_p157_other_non_required_red_check_still_blocks() -> None:
    pr = make_pr()
    pr["statusCheckRollup"] += checks(["Some workflow / unlisted-job"], conclusion="FAILURE")
    runner = FakeRunner(pr)
    assert run(runner) == am.EXIT_FAIL
    assert "[FAIL] C3: check 'Some workflow / unlisted-job'" in runner.err


def test_p157_required_again_governance_fast_blocks_red_and_missing() -> None:
    red = FakeRunner(red_pr())
    assert run(red, policy=fast_required()) == am.EXIT_FAIL
    assert f"[FAIL] C3: check '{FAST}'" in red.err
    pr = make_pr()
    pr["statusCheckRollup"] = [e for e in pr["statusCheckRollup"] if am.check_name(e) != FAST]
    missing = FakeRunner(pr)
    assert run(missing, policy=fast_required()) == am.EXIT_FAIL
    assert f"required check '{FAST}' has not run" in missing.err


@pytest.mark.parametrize(
    "policy",
    [
        POLICY.replace("required_checks:\n", f"required_checks:\n  - {FAST}\n", 1),  # required and informational
        POLICY.replace("required_checks:\n", f"required_checks:\n  - {B4}\n", 1),
        POLICY.replace("required_checks:\n", f"required_checks:\n  - {ENT_FAST}\n", 1),
        with_informational(POLICY, "informational_checks: nope\n"),
        with_informational(POLICY, "informational_checks:\n  - 7\n"),
    ],
)
def test_p157_invalid_informational_checks_exit_3(policy: str) -> None:
    assert policy != POLICY
    runner = FakeRunner(make_pr())
    assert run(runner, policy=policy) == am.EXIT_HUMAN
    assert "[FAIL] C8: merge policy" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


# --- T-IGX-169-A: the two slow non-required checks are informational too; every other non-green check still blocks ---


def test_p169_policy_lists_slow_checks_as_informational_not_required() -> None:
    policy = am.load_policy(POLICY)
    assert policy.informational_checks == (FAST, B4, ENT_FAST, *PROGRAMME)
    assert not set(policy.informational_checks) & set(policy.required_checks)


@pytest.mark.parametrize("name", [B4, ENT_FAST])
@pytest.mark.parametrize("state", [{"conclusion": "FAILURE"}, {"status": "IN_PROGRESS", "conclusion": ""}])
def test_p169_red_or_pending_slow_check_does_not_block_merge(name: str, state: dict) -> None:
    runner = FakeRunner(_rollup_state(make_pr(), name, **state))
    assert run(runner) == am.EXIT_OK, runner.err
    assert any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize("name", [B4, ENT_FAST])
def test_p169_slow_check_absent_from_rollup_does_not_block_merge(name: str) -> None:
    pr = make_pr()
    pr["statusCheckRollup"] = [e for e in pr["statusCheckRollup"] if am.check_name(e) != name]
    assert run(FakeRunner(pr)) == am.EXIT_OK


def test_p169_all_informational_checks_pending_together_do_not_block_merge() -> None:
    pr = make_pr()
    for name in (FAST, B4, ENT_FAST):
        _rollup_state(pr, name, status="IN_PROGRESS", conclusion="")
    assert run(FakeRunner(pr)) == am.EXIT_OK


@pytest.mark.parametrize("name", ["boundary-gates / boundary-gates", "Regression gate / ci-smoke"])
def test_p169_required_check_still_blocks_when_pending(name: str) -> None:
    runner = FakeRunner(_rollup_state(make_pr(), name, status="IN_PROGRESS", conclusion=""))
    assert run(runner) == am.EXIT_FAIL
    assert f"[FAIL] C3: check '{name}'" in runner.err


def test_p169_unlisted_pending_check_still_blocks_next_to_informational_ones() -> None:
    pr = make_pr()
    pr["statusCheckRollup"] += checks(["Regression gate / unlisted-job"], conclusion="")
    pr["statusCheckRollup"][-1]["status"] = "IN_PROGRESS"
    runner = FakeRunner(pr)
    assert run(runner) == am.EXIT_FAIL
    assert "[FAIL] C3: check 'Regression gate / unlisted-job'" in runner.err


# --- T-IGX-397-A: programme-qualification checks about global repository state do not gate development integration ---

PROGRAMME = (
    "arch-freeze-manifest-drift / arch-freeze-manifest-drift",
    "enterprise-debt-register / enterprise-debt-register",
    "Enterprise audit (ENT-AUDIT-X) / ent-audit-pr-gate",
)
OPEN_STATES = [{"conclusion": "FAILURE"}, {"status": "IN_PROGRESS", "conclusion": ""}]


def _pr_with_check(name: str, state: dict) -> dict:
    """A green PR whose rollup reports ``name`` exactly once, in ``state``."""
    pr = make_pr()
    pr["statusCheckRollup"] = [e for e in pr["statusCheckRollup"] if am.check_name(e) != name]
    pr["statusCheckRollup"] += checks([name])
    return _rollup_state(pr, name, **state)


@pytest.mark.parametrize("name", PROGRAMME)
@pytest.mark.parametrize("state", OPEN_STATES)
def test_p397_red_or_pending_programme_check_does_not_block_merge(name: str, state: dict) -> None:
    runner = FakeRunner(_pr_with_check(name, state))
    assert run(runner) == am.EXIT_OK, runner.err
    assert any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize(
    "name",
    [
        "held-path-freeze / held-path-freeze",
        "Regression gate / governance-policy-pin",
        "ticket-governance / ticket-governance",
        "unknown-workflow / unknown-job",
    ],
)
def test_p397_red_package_or_unknown_check_still_blocks(name: str) -> None:
    runner = FakeRunner(_pr_with_check(name, {"conclusion": "FAILURE"}))
    assert run(runner) == am.EXIT_FAIL
    assert f"[FAIL] C3: check '{name}'" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


# --- Publication tiers, no C8 short-circuit, non-weakening, net-change identity (T-IGX-012-A) ---

WF = ".github/workflows/boundary-gates.yml"
GOV_TEST = "tests/unit/governance/test_x_gate.py"
WF_BASE = (
    "name: g\njobs:\n  gate:\n    runs-on: x\n    steps:\n"
    "      - name: lint\n        run: |\n          a\n          b\n"
    "      - name: test\n        run: pytest\n"
)


def pol() -> am.Policy:
    return am.load_policy(POLICY)


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("intergrax/x.py", "ordinary"),
        ("docs/a.md", "ordinary"),
        (WF, "elevated"),
        (".github/workflows/rag-guard.yml", "elevated"),
        (".github/workflows/llm-adapters-guard.yml", "elevated"),
        ("scripts/qualification/ecap_section_2c_gate.py", "elevated"),
        (GOV_TEST, "elevated"),
        (
            "tests/unit/governance/test_agent_merge_guard.py",
            "elevated",
        ),  # the guard's own suite: reviewed, not reserved
        ("tests/unit/governance/test_claude_surface_unchanged.py", "elevated"),
        (".github/workflows/unit-tests.yml", "operator"),  # runs the governance gates
        (".github/workflows/ticket-governance.yml", "operator"),
        (".github/CODEOWNERS", "ordinary"),
        ("scripts/governance/agent_merge.py", "operator"),
        ("scripts/hooks/igx_stop_guard.py", "operator"),
        ("governance/mandates/M-002.yaml", "ordinary"),
        ("scripts/other.py", "ordinary"),
        ("tests/unit/governance/conftest.py", "elevated"),
        ("tests/unit/governance/sub/conftest.py", "elevated"),
    ],
)
def test_path_tier_precedence(path: str, tier: str) -> None:
    assert am.path_tier(path, pol()) == tier


def _policy_without(entry: str) -> str:
    data = yaml.safe_load(POLICY)
    data["operator_reserved"] = [e for e in data["operator_reserved"] if e["path"] != entry]
    return yaml.safe_dump(data, sort_keys=False)


def _policy_with_elevated(entry: str) -> str:
    data = yaml.safe_load(POLICY)
    data["elevated"].insert(0, {"path": entry, "why": "test"})
    return yaml.safe_dump(data, sort_keys=False)


@pytest.mark.parametrize(
    "entry",
    ["scripts/hooks/", "governance/merge_policy/", "governance/agent-control-plane/", "AGENTS.md", "CLAUDE.md"],
)
def test_dropping_a_control_plane_reservation_invalidates_the_policy(entry: str) -> None:
    bad = _policy_without(entry)
    with pytest.raises(ValueError, match="leaves Control Plane paths outside the Operator tier"):
        am.load_policy(bad)


@pytest.mark.parametrize(
    "entry",
    [
        "scripts/hooks/igx_goal.py",
        "governance/merge_policy/protected_paths.yaml",
        "governance/agent-control-plane/role_registry.yaml",
        ".githooks/pre-push",
    ],
)
def test_an_elevated_entry_on_a_control_plane_path_invalidates_the_policy(entry: str) -> None:
    with pytest.raises(ValueError, match="leaves Control Plane paths outside the Operator tier"):
        am.load_policy(_policy_with_elevated(entry))


def test_a_duplicate_path_in_the_policy_is_refused() -> None:
    with pytest.raises(ValueError, match="names a path twice"):
        am.load_policy(_policy_with_elevated("AGENTS.md"))


def test_a_policy_without_operator_reservations_is_refused() -> None:
    data = yaml.safe_load(POLICY)
    data["operator_reserved"] = []
    with pytest.raises(ValueError, match="non-empty list"):
        am.load_policy(yaml.safe_dump(data, sort_keys=False))


def test_operator_paths_only_report_operator_merge_ready_and_never_merge(capsys: pytest.CaptureFixture[str]) -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/hooks/x.py"}]))
    assert run(runner) == am.EXIT_HUMAN
    out = capsys.readouterr().out
    assert f"OPERATOR MERGE READY: PR #42 @ {HEAD}" in out and "scripts/hooks/x.py" in out
    assert "[OPERATOR_MERGE_READY] PR 42" in runner.err and "HUMAN_MERGE_REQUIRED" not in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_ordinary_pr_on_operator_paths_is_operator_merge_ready(capsys: pytest.CaptureFixture[str]) -> None:
    runner = FakeRunner(make_pr(body="Fix a bug", files=[{"path": "scripts/hooks/x.py"}]), ticket="")
    assert run(runner) == am.EXIT_HUMAN
    assert f"OPERATOR MERGE READY: PR #42 @ {HEAD}" in capsys.readouterr().out
    assert "[OPERATOR_MERGE_READY]" in runner.err and not merged(runner)


def test_ticketless_operator_pr_with_elevated_tests_is_ready_and_never_merged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = [{"path": "scripts/hooks/x.py"}, {"path": "tests/unit/governance/test_x.py"}]
    runner = FakeRunner(make_pr(body="Fix a guard defect", files=files), ticket="")
    assert run(runner) == am.EXIT_HUMAN
    assert f"OPERATOR MERGE READY: PR #42 @ {HEAD}" in capsys.readouterr().out
    assert not merged(runner)


def test_a_scripts_path_outside_the_control_plane_is_ordinary_and_merges() -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/x.py"}]))
    assert run(runner) == am.EXIT_OK and merged(runner)


def test_operator_paths_with_another_failure_are_not_ready(capsys: pytest.CaptureFixture[str]) -> None:
    pr = make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/hooks/x.py"}], statusCheckRollup=[])
    runner = FakeRunner(pr)
    assert run(runner) == am.EXIT_HUMAN
    assert "OPERATOR MERGE READY" not in capsys.readouterr().out
    assert "[FAIL] C3" in runner.err and "[FAIL] C8" in runner.err
    assert "[HUMAN_MERGE_REQUIRED] PR 42" in runner.err and "OPERATOR_MERGE_READY" not in runner.err


class GitRepo:
    """Real git in a temp dir: runner for ``check_non_weakening`` and the net-change identity."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.git("init", "-q", "-b", "development")

    def git(self, *args: str) -> str:
        done = subprocess.run(  # noqa: S603
            ["git", "-C", str(self.path), "-c", "user.name=t", "-c", "user.email=t@x.invalid", *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        done = subprocess.run(["git", "-C", str(self.path), *cmd[1:]], capture_output=True, text=True, check=False)  # noqa: S603, S607
        return done.returncode, done.stdout, done.stderr

    def write(self, rel: str, text: str) -> None:
        target = self.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)
        return self.git("rev-parse", "HEAD")


def _weak(tmp_path: Path, rel: str, before: str, after: str | None) -> list[str]:
    repo = GitRepo(tmp_path)
    repo.write(rel, before)
    repo.write("keep.txt", "k")
    repo.commit("base")
    repo.git("update-ref", am.BASE_REF, "HEAD")
    repo.git("checkout", "-q", "-b", "feature")
    if after is None:
        (tmp_path / rel).unlink()
    else:
        repo.write(rel, after)
    head = repo.commit("change")
    verdict = am.Verdict()
    am.check_non_weakening(repo, head, [rel], pol(), verdict)
    return verdict.errors


JOB = "jobs:\n  gate:\n    runs-on: x\n    steps:\n"
STEP = "      - name: test\n        run: pytest\n"
WF_ON = "name: g\non:\n  push:\n  pull_request:\n" + JOB + STEP
WF_UN = "name: g\non:\n  push:\n" + JOB + "      - uses: actions/checkout@v4\n" + STEP
TEST_BASE = "import pytest\n\n\ndef test_a():\n    assert 1\n\n\ndef test_b():\n    assert 1\n"


@pytest.mark.parametrize(
    ("rel", "before", "after", "bad"),
    [
        (WF, WF_BASE, WF_BASE + "      - name: extra\n        run: more\n", False),  # new step is free
        (WF, WF_BASE, WF_BASE.replace("          b\n", "          b\n          c\n"), False),  # run gains a line
        (WF, WF_BASE, WF_BASE.replace("      - name: test\n        run: pytest\n", ""), True),  # step removed
        (WF, WF_BASE, WF_BASE.replace("          b\n", ""), True),  # run line removed
        (WF, WF_BASE, WF_BASE.replace("        run: pytest\n", "        run: pytest\n        if: false\n"), True),
        (WF, WF_BASE, WF_BASE.replace("    steps:", "    continue-on-error: true\n    steps:"), True),
        (WF, WF_BASE, "name: g\njobs:\n  other:\n    runs-on: x\n    steps: []\n", True),  # job removed
        (WF, WF_BASE, None, True),  # deleted
        (WF, WF_ON, WF_ON.replace("  pull_request:\n", ""), True),  # trigger removed
        (WF, WF_ON, WF_ON.replace("  push:\n", "  push:\n    branches: [main]\n"), True),  # filter added
        (
            WF,
            WF_ON,
            WF_ON.replace("  pull_request:\n", "  pull_request:\n  workflow_dispatch:\n"),
            False,
        ),  # new trigger
        (WF, WF_BASE, WF_BASE.replace("runs-on: x", "runs-on: y"), True),  # existing job key changed
        (
            WF,
            WF_BASE,
            WF_BASE.replace("    runs-on: x\n", "    runs-on: x\n    timeout-minutes: 1\n"),
            True,
        ),  # new job key
        (WF, WF_BASE, WF_BASE.replace("    runs-on: x\n", "    runs-on: x\n    env:\n      A: b\n"), True),
        (WF, WF_BASE, WF_BASE.replace("        run: pytest\n", "        run: pytest\n        shell: bash\n"), True),
        (
            WF,
            WF_BASE,
            WF_BASE.replace("        run: pytest\n", "        run: pytest\n        env:\n          A: b\n"),
            True,
        ),
        (WF, WF_UN, WF_UN.replace("name: g", "name: h"), False),  # unnamed step unchanged
        (WF, WF_UN, WF_UN.replace("checkout@v4", "checkout@v3"), True),  # unnamed step changed
        (WF, WF_UN, WF_UN.replace("      - uses: actions/checkout@v4\n", ""), True),  # unnamed step removed
        (
            WF,
            WF_UN,
            WF_UN.replace(
                "      - uses: actions/checkout@v4\n", "      - uses: actions/checkout@v4\n      - run: new\n"
            ),
            False,
        ),
        (WF, WF_UN, WF_UN + "  extra:\n    runs-on: z\n    steps:\n      - run: q\n", False),  # new job is free
        (GOV_TEST, TEST_BASE, TEST_BASE + "\n\ndef test_c():\n    assert 1\n", False),
        (GOV_TEST, TEST_BASE, TEST_BASE.replace("def test_b", "def helper_b"), True),  # test removed/renamed
        (GOV_TEST, TEST_BASE, TEST_BASE.replace("def test_b", "@pytest.mark.skip\ndef test_b"), True),
        (GOV_TEST, TEST_BASE, TEST_BASE + "\n\ndef test_d():\n    pytest.skip('x')\n", True),
        ("tests/unit/governance/test_authority.py", TEST_BASE, TEST_BASE.replace("assert 1", "assert 2"), False),
        (
            "tests/unit/governance/test_authority.py",
            TEST_BASE,
            TEST_BASE.replace("    assert 1\n", "    pass\n", 1),
            True,
        ),
        ("tests/unit/governance/test_authority.py", TEST_BASE, TEST_BASE.replace("def test_b", "def helper_b"), True),
        ("tests/unit/governance/test_authority.py", TEST_BASE, None, True),  # renamed away from the risk name
        (WF.replace("boundary-gates", "rag-guard"), WF_BASE, None, True),
        ("scripts/qualification/g.py", "x = 1\n", "x = 2\n", False),
        ("scripts/qualification/g.py", "x = 1\n", None, True),
    ],
)
def test_non_weakening_check(tmp_path: Path, rel: str, before: str, after: str | None, bad: bool) -> None:
    errors = _weak(tmp_path, rel, before, after)
    assert bool(errors) == bad, errors


def test_net_change_identity_survives_parallel_development_and_catches_product_changes(tmp_path: Path) -> None:
    repo = GitRepo(tmp_path)
    lines = "".join(f"l{i}\n" for i in range(30))
    repo.write("a.txt", lines)
    repo.write("b.txt", "b\n")
    repo.commit("base")
    repo.git("update-ref", am.BASE_REF, "HEAD")
    repo.git("checkout", "-q", "-b", "feature")
    repo.write("a.txt", lines.replace("l5\n", "L5\n"))
    reviewed = repo.commit("work")
    # development moves on (another file), the feature merges it: the net change of the PR is unchanged.
    repo.git("checkout", "-q", "development")
    repo.write("b.txt", "b2\n")
    tip = repo.commit("dev moved")
    repo.git("update-ref", am.BASE_REF, tip)
    repo.git("checkout", "-q", "feature")
    repo.git("merge", "-q", "--no-edit", "development")
    head = repo.git("rev-parse", "HEAD")
    assert am.net_signature(repo, am.BASE_REF, head) == am.net_signature(repo, am.BASE_REF, reviewed)
    repo.write("a.txt", lines.replace("l5\n", "L5\n").replace("l9\n", "L9\n"))
    changed = repo.commit("product change after review")
    assert am.net_signature(repo, am.BASE_REF, changed) != am.net_signature(repo, am.BASE_REF, reviewed)


# T-IGX-285-A


def test_p1_headless_transcript_under_a_desktop_profile_is_found_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli_transcript(tmp_path, am.render_review_prompt(42, HEAD), f"VERDICT: PASS {HEAD}")
    plain = tmp_path / ".claude" / "projects" / "p" / f"{CLI_UUID}.jsonl"
    desktop = tmp_path / "AppData/Local/ClaudeDesktopProfiles/x/code/projects/p" / f"{CLI_UUID}.jsonl"
    desktop.parent.mkdir(parents=True)
    plain.replace(desktop)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "elsewhere"))
    session = f"cli_{CLI_UUID}"
    assert am.headless_review_error(session, 42, HEAD, home=tmp_path) is None
    plain.write_text(desktop.read_text(encoding="utf-8"), encoding="utf-8")
    assert "found 2" in str(am.headless_review_error(session, 42, HEAD, home=tmp_path))


class QueueRunner(FakeRunner):
    """Each ``gh pr view`` of the guard fields answers the next PR of the queue; the last one repeats."""

    def __init__(self, *prs: dict) -> None:
        super().__init__(prs[0])
        self.queue = list(prs)

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        if list(cmd[:3]) == ["gh", "pr", "view"] and am.PR_FIELDS in cmd:
            self.pr = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        return super().__call__(cmd)


def pending_pr(**over: object) -> dict:
    first, *rest = make_pr()["statusCheckRollup"]
    rollup = [{**first, "status": "IN_PROGRESS", "conclusion": ""}, *rest]
    return make_pr(**{"statusCheckRollup": rollup, "mergeStateStatus": "BLOCKED", **over})


def waiting_run(runner: FakeRunner, *, wait: float = 5, dry: bool = False) -> tuple[int, list[float]]:
    now, slept = [0.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        code = am.run_guard(
            "merge", 42, expect_sha=HEAD, session=MERGER, dry_run=dry, run=runner, policy_text=POLICY,
            wait_minutes=wait, sleep=sleep, clock=lambda: now[0],
        )  # fmt: skip
    runner.err = buf.getvalue()
    return code, slept


def merged(runner: FakeRunner) -> bool:
    return any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize(
    "first",
    [
        pending_pr(),
        make_pr(statusCheckRollup=[], mergeStateStatus="BLOCKED"),
        make_pr(mergeable="UNKNOWN", mergeStateStatus="UNKNOWN"),
    ],
)
def test_p3_transient_refusal_is_waited_for_and_then_merges(first: dict, capsys: pytest.CaptureFixture[str]) -> None:
    runner = QueueRunner(first, first, make_pr())
    code, slept = waiting_run(runner)
    assert code == am.EXIT_OK and slept == [20, 20] and merged(runner)
    assert capsys.readouterr().out.count("[WAIT]") == 1


def test_p3_wait_is_bounded() -> None:
    runner = QueueRunner(pending_pr())
    code, slept = waiting_run(runner)
    assert code == am.EXIT_FAIL and sum(slept) == 300 and not merged(runner)


@pytest.mark.parametrize(
    ("prs", "kw", "waits"),
    [
        ((make_pr(statusCheckRollup=checks(["Regression gate / ci-smoke"], "FAILURE")),), {}, 0),
        ((make_pr(mergeStateStatus="BLOCKED"),), {}, 0),
        ((pending_pr(mergeable="CONFLICTING"),), {}, 0),
        ((pending_pr(),), {"dry": True}, 0),
        ((pending_pr(),), {"wait": 0}, 0),
        ((pending_pr(), pending_pr(headRefOid="c" * 40)), {}, 1),
    ],
)
def test_p3_non_transient_refusal_dry_run_and_zero_return_at_once(prs: tuple, kw: dict, waits: int) -> None:
    runner = QueueRunner(*prs)
    code, slept = waiting_run(runner, **kw)
    assert code == am.EXIT_FAIL and len(slept) == waits and not merged(runner)


def test_p3_cli_wait_minutes_defaults_to_five(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []
    monkeypatch.setattr(am, "run_guard", lambda *a, **k: seen.append(k["wait_minutes"]) or 0)
    base = ["--pr", "1", "--expect-sha", HEAD, "--session", MERGER]
    am.main(base)
    am.main([*base, "--wait-minutes", "0"], action="pr-ready")
    assert seen == [5, 0]


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("README.md", "ordinary"),
        ("testing_support/builders.py", "elevated"),
        ("pyproject.toml", "elevated"),
        ("uv.lock", "elevated"),
        ("testing_support/conftest.py", "elevated"),
        ("scripts/pyproject.toml", "elevated"),  # a member manifest: uv resolves it (checked like the root one)
        ("scripts/uv.lock", "ordinary"),
        ("scripts/README.md", "ordinary"),
    ],
)
def test_p5_root_surfaces_have_their_v2_tier(path: str, tier: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY)) == tier


def _classified(kind: str, before: str, after: str | None) -> list[str]:
    """Non-weakening classifier of an elevated ``check:`` entry; a reason means the change goes to the Operator."""
    reason = am.classify_change(kind, before, after)
    return [reason] if reason else []


PYPROJECT = '[project]\nname = "x"\n[tool.ruff]\nline-length = 100\n'
P5_FILES = ["README.md", "pyproject.toml", "uv.lock"]


@pytest.mark.parametrize(
    ("after", "bad"),
    [
        (PYPROJECT.replace('name = "x"\n', 'name = "x"\nversion = "2"\n'), False),
        (PYPROJECT.replace("100", "200"), True),
        (PYPROJECT + '[tool.pytest.ini_options]\naddopts = "-k a"\n', True),
        (PYPROJECT + "[tool.mypy]\nignore_errors = true\n", True),
        ("[project\n", True),
        (None, True),
    ],
)
def test_p5_pyproject_tool_table_change_is_not_recognized(after: str | None, bad: bool) -> None:
    errors = _classified("pyproject", PYPROJECT, after)
    assert bool(errors) == bad, errors


FULL_PYPROJECT = (
    '[project]\nname = "x"\nversion = "1"\ndescription = "d"\ndependencies = ["a>=1"]\n'
    '[project.optional-dependencies]\ne = ["b"]\n[dependency-groups]\ndev = ["c"]\n'
)


@pytest.mark.parametrize(
    ("after", "bad"),
    [
        (FULL_PYPROJECT.replace('version = "1"', 'version = "2"').replace('"d"', '"new @ text"'), False),
        (
            FULL_PYPROJECT.replace('["a>=1"]', '["a>=2", "z"]').replace('["b"]', "[]").replace('["c"]', '["c", "y"]'),
            True,  # a dependency change installs code into the guard's own interpreter
        ),
        (FULL_PYPROJECT.replace('name = "x"', 'name = "y"'), True),
        (FULL_PYPROJECT + '[project.entry-points.pytest11]\np = "m"\n', True),
        (FULL_PYPROJECT + "[tool.uv]\noverride-dependencies = []\n", True),
        (FULL_PYPROJECT + '[tool.intergrax]\nk = "v"\n', True),
        (FULL_PYPROJECT + '[build-system]\nrequires = ["evil"]\n', True),
        (FULL_PYPROJECT.replace('["a>=1"]', '["a @ https://example.invalid/a.whl"]'), True),
        (FULL_PYPROJECT.replace('["b"]', '["b", "q@git+https://example.invalid/q"]'), True),
        (FULL_PYPROJECT.replace('["c"]', '["c @ file:///tmp/c"]'), True),
    ],
)
def test_p5_pyproject_changes_outside_the_allowlist_are_not_recognized(after: str, bad: bool) -> None:
    errors = _classified("pyproject", FULL_PYPROJECT, after)
    assert bool(errors) == bad, errors


LOCK = (
    '[[package]]\nname = "x"\nversion = "1"\nsource = { editable = "." }\n'
    '[[package]]\nname = "a"\nversion = "1"\nsource = { registry = "https://pypi.org/simple" }\n'
)


@pytest.mark.parametrize(
    ("after", "bad"),
    [
        (LOCK + '[[package]]\nname = "b"\nversion = "1"\nsource = { registry = "https://pypi.org/simple" }\n', True),
        (LOCK.replace('version = "1"\nsource = { editable', 'version = "2"\nsource = { editable'), False),
        (LOCK.replace("https://pypi.org/simple", "https://example.invalid/simple"), True),
        (LOCK + '[[package]]\nname = "b"\nsource = { git = "https://example.invalid/b" }\n', True),
        (LOCK + '[[package]]\nname = "b"\ndependencies = [{ name = "c", source = { url = "u" } }]\n', True),
        ("[[package\n", True),
    ],
)
def test_p5_uv_lock_new_source_is_not_recognized(after: str, bad: bool) -> None:
    errors = _classified("lock", LOCK, after)
    assert bool(errors) == bad, errors


LOCK_WHEELS = LOCK + (
    'sdist = { url = "https://files.pythonhosted.org/a-1.tar.gz", hash = "sha256:0" }\n'
    'wheels = [{ url = "https://files.pythonhosted.org/a-1.whl", hash = "sha256:1" }]\n'
)


@pytest.mark.parametrize(
    ("old", "new", "bad"),
    [
        ("a-1.whl", "a-2.whl", True),  # another artifact of an installed package
        ("https://files.pythonhosted.org/a-1.whl", "https://example.invalid/a-1.whl", True),
        ("https://files.pythonhosted.org/a-1.tar.gz", "https://example.invalid/a-1.tar.gz", True),
        ("https://files.pythonhosted.org/a-1.whl", "http://files.pythonhosted.org/a-1.whl", True),
        ("https://files.pythonhosted.org/a-1.whl", "https://files.pythonhosted.org@example.invalid/a-1.whl", True),
        ('url = "https://files.pythonhosted.org/a-1.whl"', "url = 1", True),
    ],
)
def test_p5_uv_lock_new_download_host_is_not_recognized(old: str, new: str, bad: bool) -> None:
    errors = _classified("lock", LOCK_WHEELS, LOCK_WHEELS.replace(old, new))
    assert bool(errors) == bad, errors


@pytest.mark.parametrize("name", ["pytest_temp_plugin.py", "pytest_temp_root.py", "PyTest_Temp_Plugin.py"])
def test_p5_the_pytest_plugin_files_are_elevated(name: str) -> None:
    assert am.path_tier(f"testing_support/{name}", am.load_policy(POLICY)) == "elevated"


def unstable_pr(**state: str) -> dict:
    """One extra informational check in ``state``; GitHub reports UNSTABLE."""
    extra = {"workflowName": "Regression gate", "name": "governance-fast", **state}
    return make_pr(statusCheckRollup=[*make_pr()["statusCheckRollup"], extra], mergeStateStatus="UNSTABLE")


RUNNING = {"status": "IN_PROGRESS", "conclusion": ""}


def test_p3_unstable_with_only_pending_checks_is_waited_for() -> None:
    runner = QueueRunner(pending_pr(mergeStateStatus="UNSTABLE"), make_pr())
    code, slept = waiting_run(runner)
    assert code == am.EXIT_OK and slept == [20] and merged(runner)


@pytest.mark.parametrize(
    "pr",
    [
        make_pr(mergeStateStatus="UNSTABLE"),
        {**pending_pr(mergeStateStatus="UNSTABLE"), "statusCheckRollup": [
            *pending_pr()["statusCheckRollup"], {"name": "extra", "status": "COMPLETED", "conclusion": "FAILURE"},
        ]},
    ],
)  # fmt: skip
def test_p3_unstable_with_a_failed_or_no_pending_check_returns_at_once(pr: dict) -> None:
    runner = QueueRunner(pr)
    code, slept = waiting_run(runner)
    assert code == am.EXIT_FAIL and slept == [] and not merged(runner)


@pytest.mark.parametrize("state", [RUNNING, {"status": "COMPLETED", "conclusion": "FAILURE"}])
def test_unstable_with_only_informational_checks_open_is_merged(state: dict) -> None:
    runner = QueueRunner(unstable_pr(**state))
    code, slept = waiting_run(runner)
    assert code == am.EXIT_OK and slept == [] and merged(runner)


def test_p6_non_cp1250_title_does_not_raise_and_non_printables_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    title = "ok 中\U0001f600 a\x1b[2Jb​c‮d\x00e"
    pr = make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/hooks/中.py"}], title=title)
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1250")
    monkeypatch.setattr(am, "merge_method", lambda *a, **k: "squash")
    monkeypatch.setattr(am.sys, "stdout", out)
    assert run(FakeRunner(pr)) == am.EXIT_HUMAN
    out.flush()
    text = out.buffer.getvalue().decode("cp1250")
    assert "OPERATOR MERGE READY" in text and "--subject 'ok ?? a[2Jbcde (#42)'" in text


@pytest.mark.parametrize("method", ["squash", "merge"])
def test_p6_operator_merge_ready_prints_one_paste_ready_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], method: str
) -> None:
    pr = make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/hooks/x.py"}], title='it\'s "x" $(y)\nRef: z')
    runner = FakeRunner(pr)
    monkeypatch.setattr(am, "merge_method", lambda *a, **k: method)
    assert run(runner) == am.EXIT_HUMAN
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("gh pr merge")]
    assert lines == [
        f"gh pr merge 42 --{method} --match-head-commit {HEAD} --subject 'it''s ''x'' $(y) Ref: z (#42)' "
        f"--body {am._ps_quote(am.merge_command(pr, am.Verdict(head=HEAD), method)[-1])}"
    ]
    assert not merged(runner)


# T-IGX-380-A

HOST = "local_11111111-1111-1111-1111-111111111111"
OTHER_HOST = "local_22222222-2222-2222-2222-222222222222"
CURRENT = "33333333-3333-3333-3333-333333333333"
PRIOR = "44444444-4444-4444-4444-444444444444"
UNNAMED = "local_55555555-5555-5555-5555-555555555555"
BROKEN = "local_66666666-6666-6666-6666-666666666666"


def _desktop_record(home: Path, stem: str, body: object) -> None:
    path = home / "AppData/Roaming/Claude/claude-code-sessions/a/b" / f"{stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")


def _host_record(home: Path) -> None:
    _desktop_record(home, HOST, {"sessionId": HOST, "cliSessionId": CURRENT, "priorCliSessionIds": [PRIOR]})


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        (HOST, f"cli_{CURRENT}", True),
        (HOST, f"local_{PRIOR}", True),
        (f"cli_{CURRENT}", f"local_{PRIOR}", True),
        (UNNAMED, UNNAMED, True),
        (HOST, OTHER_HOST, False),
        (f"cli_{CURRENT}", UNNAMED, False),
    ],
)
def test_same_session_follows_the_desktop_aliases(tmp_path: Path, left: str, right: str, same: bool) -> None:
    _host_record(tmp_path)
    assert am.same_session({left}, {right}, home=tmp_path) is same


@pytest.mark.parametrize("body", ["{", "[]", {"cliSessionId": CURRENT}])
def test_same_session_fails_closed_on_an_unusable_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], body: object
) -> None:
    _desktop_record(tmp_path, BROKEN, body)
    for left, right in ((BROKEN, UNNAMED), (f"cli_{CURRENT}", f"local_{PRIOR}")):
        with pytest.raises(am.ToolError):
            am.same_session({left}, {right}, home=tmp_path)
    assert "[WARN] unreadable session record" in capsys.readouterr().err


def test_same_session_answers_when_a_readable_record_settles_it(tmp_path: Path) -> None:
    _host_record(tmp_path)
    _desktop_record(tmp_path, BROKEN, "{")
    cloud = "cloud_77777777-7777-7777-7777-777777777777"
    assert am.same_session({HOST}, {f"cli_{CURRENT}"}, home=tmp_path)
    assert not am.same_session({UNNAMED}, {HOST}, home=tmp_path)
    assert not am.same_session({UNNAMED}, {cloud}, home=tmp_path)
    assert not am.same_session({UNNAMED}, set(), home=tmp_path)


def test_account_home_ignores_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = am.session_identity.account_home()
    for name in ("USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH"):
        monkeypatch.setenv(name, str(tmp_path))
    assert am.session_identity.account_home() == expected != tmp_path


def test_p3_a_failed_informational_check_does_not_end_the_wait() -> None:
    first = pending_pr(mergeStateStatus="UNSTABLE")
    failed = {"workflowName": "Regression gate", "name": "governance-fast", "status": "COMPLETED"}
    first["statusCheckRollup"] = [*first["statusCheckRollup"], {**failed, "conclusion": "FAILURE"}]
    runner = QueueRunner(first, make_pr())
    code, slept = waiting_run(runner)
    assert code == am.EXIT_OK and slept == [20] and merged(runner)


@pytest.mark.parametrize(("value", "minutes"), [("0", 0), ("0.5", 0.5), ("30", am.MAX_WAIT_MINUTES)])
def test_wait_minutes_accepts_the_bounds(value: str, minutes: float) -> None:
    assert am.wait_minutes_arg(value) == minutes


@pytest.mark.parametrize("value", ["-0.1", "30.1", "nan", "inf", "-inf", "1e309", "five", ""])
def test_wait_minutes_rejects_values_outside_the_bounds(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        am.wait_minutes_arg(value)


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        # Templates, and application or component fixtures: ordinary, reviewed conftests are elevated.
        (".env.example", "ordinary"),  # unlisted: ordinary
        ("applications/demo/.env.example", "ordinary"),
        ("applications/demo/config/postgres.env.example", "ordinary"),
        ("applications/demo/tests/conftest.py", "elevated"),
        ("agents/demo/tests/conftest.py", "elevated"),
        ("platform_proofs/scenarios/demo/tests/conftest.py", "elevated"),
        ("tests/unit/runtime/nexus/conftest.py", "elevated"),
        ("tests/integration/runtime/conftest.py", "elevated"),
        # Real environment files and production configuration.
        ("applications/demo/.env", "operator"),
        ("applications/demo/.ENV", "operator"),
        ("applications/demo/prod.env", "ordinary"),
        ("applications/demo/.envrc", "ordinary"),
        ("applications/demo/.env.local", "operator"),
        ("applications/demo/.env.production", "operator"),
        ("applications/demo/.env.e2e", "operator"),
        ("applications/demo/.env.exam", "operator"),
        ("applications/demo/.env.examples", "operator"),
        ("applications/demo/.env.example.local", "operator"),
        ("applications/demo/.env.local.env.example.bak", "operator"),
        ("applications/demo/deploy/prod.env.example", "elevated"),
        ("applications/demo/secrets/.env.example", "ordinary"),
        # Global, suite-wide, qualification and governance fixtures.
        ("conftest.py", "operator"),
        ("tests/conftest.py", "elevated"),
        ("tests/unit/conftest.py", "elevated"),
        ("tests/integration/conftest.py", "elevated"),
        ("tests/qualification/conftest.py", "elevated"),
        ("tests/qualification/pdc_x/d3/conftest.py", "elevated"),
        ("tests/unit/qualification/conftest.py", "elevated"),
        ("tests/unit/testing_support/execution_qualification/conftest.py", "elevated"),
        ("tests/unit/governance/conftest.py", "elevated"),
        ("scripts/qualification/conftest.py", "elevated"),
        ("testing_support/conftest.py", "elevated"),
    ],
)
def test_repository_policy_separates_templates_and_local_fixtures(path: str, tier: str) -> None:
    repo_policy = am.load_policy((am.REPO / am.POLICY_REL).read_text(encoding="utf-8"))
    assert am.path_tier(path, repo_policy) == tier
