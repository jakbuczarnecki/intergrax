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
from types import SimpleNamespace

import pytest
from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import cli
from scripts.governance.plan_digest import digest_text

ROOT = Path(__file__).resolve().parents[3]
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


def test_all_conditions_pass_runs_exact_guarded_merge() -> None:
    # The default ticket's own Delegation record names it by exact ID, so C7 picks --merge (T-IGX-154-A).
    runner = FakeRunner(make_pr())
    assert run(runner) == 0
    merge = next(c for c in runner.calls if c[:3] == ["gh", "pr", "merge"])
    assert merge[:8] == ["gh", "pr", "merge", "42", "--merge", "--match-head-commit", HEAD, "--subject"]
    assert merge[8] == "Demo change (#42)"
    assert merge[10].endswith(f"Ref: {TICKET}")
    assert "--admin" not in merge and "--auto" not in merge


def test_dry_run_does_not_merge() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, dry=True) == 0
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize(
    ("ticket", "needle"),
    [
        (ticket_text(state="plan_pending"), "C1: ticket state"),
        (ticket_text().replace(digest_text(PLAN), "0" * 64), "C1: plan digest mismatch"),
        (ticket_text().replace("Approved: operator-delegate @ 2026-12-05T10:00:00+01:00\n", ""), "C1:"),
        (ticket_text().replace(f"Delegate session: {DELEGATE}", f"Delegate session: {IMPL}"), "C1: delegate"),
    ],
)
def test_c1_ticket_not_approved_blocks(ticket: str, needle: str) -> None:
    verdict = evaluate(make_pr(), ticket=ticket)
    assert verdict.code == am.EXIT_FAIL
    assert any(e.startswith(needle) for e in verdict.errors), verdict.errors


def test_c1_pr_body_with_two_refs_blocks() -> None:
    verdict = evaluate(make_pr(body=f"Ref: {TICKET}\nRef: governance/tickets/T-IGX-999-Z.md"))
    assert any(e.startswith("C1: PR body needs exactly one 'Ref:") for e in verdict.errors)


def test_ordinary_pr_without_ref_needs_no_ticket_or_review() -> None:
    runner = FakeRunner(make_pr(body="Fix a bug"), ticket="")
    assert run(runner) == 0, runner.err
    merge = next(c for c in runner.calls if c[:3] == ["gh", "pr", "merge"])
    assert "--squash" in merge and "Ref:" not in merge[-1]


def _red_ticket_check(pr: dict) -> dict:
    for entry in pr["statusCheckRollup"]:
        if am.check_name(entry) == "ticket-governance / ticket-governance":
            entry["conclusion"] = "FAILURE"
    return pr


def test_repository_policy_ticket_checks_gate_only_ticket_prs() -> None:
    repo_policy = am.load_policy((am.REPO / am.POLICY_REL).read_text(encoding="utf-8"))
    assert repo_policy.ticket_checks == ("ticket-governance / ticket-governance",)
    assert set(repo_policy.ticket_checks) <= set(repo_policy.required_checks)


def test_ordinary_pr_is_not_blocked_by_a_red_ticket_check() -> None:
    runner = FakeRunner(_red_ticket_check(make_pr(body="Fix a bug")), ticket="")
    assert run(runner) == 0, runner.err


def test_ticket_checks_still_gate_ticket_prs() -> None:
    verdict = evaluate(_red_ticket_check(make_pr()))
    assert any("ticket-governance" in e for e in verdict.errors), verdict.errors


TICKET_CHECK = "ticket-governance / ticket-governance"


def _set_check(pr: dict, name: str, **state: str) -> dict:
    for entry in pr["statusCheckRollup"]:
        if am.check_name(entry) == name:
            entry.update(state)
    return pr


def test_ordinary_pr_red_ticket_check_and_unstable_merges() -> None:
    # C6 uses the same effective checks as C3: the red ticket check is informational for an ordinary PR.
    pr = _red_ticket_check(make_pr(body="Fix a bug", mergeStateStatus="UNSTABLE"))
    runner = FakeRunner(pr, ticket="")
    assert run(runner) == 0, runner.err
    assert merged(runner)


def test_ordinary_pr_missing_ticket_check_merges() -> None:
    pr = make_pr(body="Fix a bug")
    pr["statusCheckRollup"] = [e for e in pr["statusCheckRollup"] if am.check_name(e) != TICKET_CHECK]
    runner = FakeRunner(pr, ticket="")
    assert run(runner) == 0, runner.err


def test_ordinary_pr_red_ticket_check_waits_for_a_pending_required_check() -> None:
    def pr(pending: bool) -> dict:
        out = _red_ticket_check(make_pr(body="Fix a bug", mergeStateStatus="UNSTABLE"))
        if pending:
            _set_check(out, "Regression gate / ci-smoke", status="IN_PROGRESS", conclusion="")
        return out

    runner = QueueRunner(pr(True), pr(True), pr(False))
    runner.ticket = ""
    code, slept = waiting_run(runner)
    assert code == am.EXIT_OK and slept == [20, 20] and merged(runner), runner.err


def test_ticket_pr_red_ticket_check_and_unstable_fails_without_waiting() -> None:
    runner = QueueRunner(_red_ticket_check(make_pr(mergeStateStatus="UNSTABLE")))
    code, slept = waiting_run(runner)
    assert code == am.EXIT_FAIL and slept == [] and not merged(runner)
    assert TICKET_CHECK in runner.err and am.UNSTABLE_STATE_ERROR in runner.err


def test_ordinary_pr_red_required_check_fails_without_waiting() -> None:
    pr = _set_check(make_pr(body="Fix a bug", mergeStateStatus="UNSTABLE"), "Regression gate / ci-smoke",
                    conclusion="FAILURE")  # fmt: skip
    runner = QueueRunner(pr)
    runner.ticket = ""
    code, slept = waiting_run(runner)
    assert code == am.EXIT_FAIL and slept == [] and not merged(runner)
    assert "ci-smoke" in runner.err


@pytest.mark.parametrize(
    ("over", "sha", "needle"),
    [
        ({"files": [{"path": "scripts/governance/agent_merge.py"}]}, HEAD, "C8:"),
        ({}, "c" * 40, "C2:"),
    ],
)
def test_ordinary_pr_with_red_ticket_check_still_blocks_on_protected_path_or_sha(
    over: dict, sha: str, needle: str
) -> None:
    pr = _red_ticket_check(make_pr(body="Fix a bug", mergeStateStatus="UNSTABLE", **over))
    runner = FakeRunner(pr, ticket="")
    assert run(runner, sha=sha) != 0
    assert needle in runner.err and not merged(runner)


def test_file_exchange_keeps_its_own_checks_and_no_informational() -> None:
    policy = am.load_policy(POLICY)
    assert am.effective_checks(policy, {"body": ""}, [REPORT_PATH], True) == (tuple(policy.fx_required_checks), ())
    required, informational = am.effective_checks(policy, {"body": ""}, ["docs/a.md"], False)
    assert TICKET_CHECK not in required and TICKET_CHECK in informational
    required, _ = am.effective_checks(policy, {"body": ""}, ["governance/tickets/T-IGX-001-A.md"], False)
    assert TICKET_CHECK in required


def test_ticket_checks_must_be_required_checks() -> None:
    text = (am.REPO / am.POLICY_REL).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="ticket_checks"):
        am.load_policy(text.replace("ticket_checks:\n", "ticket_checks:\n  - unknown / job\n"))


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("intergrax/runtime/nexus/engine.py", "product"),
        ("platform_proofs/scenarios/demo/run.py", "product"),
        ("docs/project/architecture/security.md", "product"),
        ("intergrax/agents/authoring/builder.py", "product"),
        ("intergrax/core/security/guard.py", "operator"),
        ("intergrax/integrations/providers/secrets_store/vault.py", "operator"),
        ("intergrax/integrations/credentials/store.py", "operator"),
        ("intergrax/fastapi_core/auth/jwt.py", "operator"),
        ("intergrax/runtime/policy/gate.py", "operator"),
        ("intergrax/runtime/sandbox/host.py", "operator"),
        ("tests/unit/security/test_guard.py", "elevated"),
        ("applications/demo/deploy/compose.yaml", "operator"),
        # Risk words outside the enforcement packages: elevated, never product.
        ("applications/demo/serving/tenant_authority.py", "elevated"),
        ("tests/unit/runtime/execution/authority_generations_support.py", "elevated"),
        ("intergrax/runtime/nexus/tools/sandbox_tool.py", "elevated"),
        ("agents/demo/authorization_view.py", "elevated"),
        ("platform_proofs/scenarios/delegated_authority/run.py", "elevated"),
        ("Applications/Demo/Tenant_Authority.py", "elevated"),
        ("docs/project/architecture/authority.md", "product"),
        # Enforcement packages and stronger name matches win over the elevated name match.
        ("intergrax/runtime/governance/root_execution_authority_admission.py", "operator"),
        ("intergrax/runtime/policy/authorization.py", "operator"),
        ("intergrax/runtime/execution/authority/grant.py", "operator"),
        ("intergrax/runtime/security/audit.py", "operator"),
        ("intergrax/core/security/raw_secret_gate.py", "operator"),
        ("tests/unit/runtime/authority_secret_support.py", "operator"),
        ("applications/demo/deploy/authority.env.example", "operator"),
        ("tests/unit/governance/conftest.py", "operator"),
        # Outside the product roots nothing changes: default deny and the protected entries.
        ("scripts/maintenance/check_authority.py", "operator"),
        ("testing_support/authority_fixtures.py", "operator"),
        ("testing_support/pytest_temp_plugin.py", "operator"),
        ("agent-env/plans/authority.md", "operator"),
        (".claude/agents/authority.md", "operator"),
        ("governance/mandates/authority.yaml", "operator"),
    ],
)
def test_repository_policy_keeps_security_paths_operator_merged(path: str, tier: str) -> None:
    repo_policy = am.load_policy((am.REPO / am.POLICY_REL).read_text(encoding="utf-8"))
    assert am.path_tier(path, repo_policy) == tier


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("tests/unit/runtime/policy/test_g5c2b2b_governed_side_effect_reauthorization.py", "product"),
        ("tests/unit/runtime/test_sandbox_limits.py", "product"),
        ("tests/integration/runtime/test_permission_flow.py", "product"),
        ("tests/unit/api/auth/test_login.py", "product"),
        ("tests/e2e/test_secret_redaction.py", "product"),
        # Not a test module: data, support code and local configuration keep the name protection.
        ("tests/unit/runtime/security_helpers.py", "elevated"),
        ("tests/unit/runtime/credentials.json", "operator"),
        ("tests/unit/runtime/test_x/secret_key.py", "operator"),
        ("tests/unit/runtime/test_security.env", "operator"),
        ("tests/support/test_authorization.py", "elevated"),
        # Guard, security and qualification suites and global test infrastructure.
        ("tests/unit/security/test_guard.py", "elevated"),
        ("tests/unit/scripts/test_permission_guard.py", "operator"),
        ("tests/unit/qualification/test_authority.py", "elevated"),
        ("tests/qualification/pdc_x/test_security_gate.py", "elevated"),
        ("tests/integration/runtime/test_qualification_authorization.py", "elevated"),
        ("tests/unit/governance/test_bash_guard.py", "elevated"),
        ("tests/unit/conftest.py", "operator"),
        # Real security code is unchanged.
        ("intergrax/runtime/policy/test_authorization.py", "operator"),
        ("applications/demo/tests/test_authorization.py", "elevated"),
    ],
)
def test_product_test_names_do_not_make_them_security_surfaces(path: str, tier: str) -> None:
    repo_policy = am.load_policy((am.REPO / am.POLICY_REL).read_text(encoding="utf-8"))
    assert am.path_tier(path, repo_policy) == tier


def test_name_exemption_must_reference_a_never_glob() -> None:
    text = (am.REPO / am.POLICY_REL).read_text(encoding="utf-8")
    header = "  exempt_name_patterns:"
    assert header in text
    broken = text.replace(header, header + chr(10) + '    - "tests/unit/governance/"')
    with pytest.raises(ValueError, match="exempt_name_patterns"):
        am.load_policy(broken)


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


def test_c4_reviewer_equal_implementer_blocks() -> None:
    verdict = evaluate(make_pr(), ticket=ticket_text(reviewer=IMPL))
    assert any(e.startswith("C4: reviewer session equals") for e in verdict.errors)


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


def test_c4_headless_cli_reviewer_needs_a_valid_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am.ticket_approval_mod, "account_home", lambda: tmp_path)
    text = ticket_text(reviewer=f"cli_{CLI_UUID}")
    assert any(e.startswith("C4:") for e in evaluate(make_pr(), ticket=text).errors)  # no transcript
    _cli_transcript(tmp_path, am.render_review_prompt(42, HEAD, TICKET), f"VERDICT: PASS {HEAD}")
    assert not any(e.startswith("C4") for e in evaluate(make_pr(), ticket=text).errors)


def test_c4_headless_cli_reviewer_with_a_wrong_prompt_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am.ticket_approval_mod, "account_home", lambda: tmp_path)
    _cli_transcript(tmp_path, am.render_review_prompt(41, HEAD, TICKET), f"VERDICT: PASS {HEAD}")
    verdict = evaluate(make_pr(), ticket=ticket_text(reviewer=f"cli_{CLI_UUID}"))
    assert any("fixed review prompt" in e for e in verdict.errors)


def test_c4_missing_review_blocks() -> None:
    text = ticket_text().split("## Review")[0] + "## Lifecycle state\n\nplan_approved\n"
    assert any(e.startswith("C4:") for e in evaluate(make_pr(), ticket=text).errors)


def test_c4_review_of_ancestor_allowed_when_only_ticket_changed() -> None:
    verdict = evaluate(make_pr(), ticket=ticket_text(reviewed=REVIEWED), diff=f"{TICKET}\n")
    assert verdict.code == am.EXIT_OK, verdict.errors


def test_c4_review_of_ancestor_blocks_when_code_changed_after() -> None:
    verdict = evaluate(make_pr(), ticket=ticket_text(reviewed=REVIEWED), diff=f"{TICKET}\nscripts/x.py\n")
    assert any(e.startswith("C4: product change after") for e in verdict.errors)


def test_c5_merging_session_equal_implementer_blocks() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, session=IMPL) == am.EXIT_FAIL
    assert "[FAIL] C5: merging session equals the implementer session" in runner.err


def test_c5_merging_session_equal_reviewer_blocks() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner, session=REVIEWER) == am.EXIT_FAIL
    assert "[FAIL] C5: merging session equals the reviewer session" in runner.err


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
        "tests/unit/governance/test_claude_surface_unchanged.py",
        ".github/workflows/unit-tests.yml",
        "scripts/governance/agent_merge.py",
    ],
)
def test_c8_protected_path_requires_human_merge(path: str) -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: paths outside agent_mergeable" in runner.err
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


def test_file_exchange_needs_its_check() -> None:
    pr = make_pr(body="x", files=[{"path": "coordination/x/SPEC.md"}], statusCheckRollup=[])
    assert any(e.startswith("C3: required check 'File Exchange") for e in evaluate(pr).errors)


def test_pr_ready_marks_draft_ready_only_when_conditions_pass() -> None:
    runner = FakeRunner(make_pr(isDraft=True, mergeStateStatus="DRAFT"))
    assert run(runner, "pr-ready") == 0
    assert runner.calls[-1] == ["gh", "pr", "ready", "42"]
    bad = FakeRunner(make_pr(isDraft=True, mergeStateStatus="DRAFT"), ticket=ticket_text(reviewer=IMPL))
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
    assert "[FAIL] C8: paths outside agent_mergeable" in runner.err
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
    assert am.is_protected(path, am.load_policy(POLICY).protected)
    runner = FakeRunner(make_pr(files=[{"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: paths outside agent_mergeable" in runner.err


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
        "required_checks:\n  - ticket-governance / ticket-governance\n",
        f"required_checks:\n  - ticket-governance / ticket-governance\n  - {FAST}\n",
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


def test_at_a01_valid_delegation_accepted_and_unnamed_or_outside_write_set_refused() -> None:
    assert evaluate(make_pr()).code == am.EXIT_OK
    unnamed = evaluate(make_pr(), shows={DELEGATION_KEY: "# Delegation\n\nT-IGX-998-A\n"})
    assert any(e.startswith("C1: delegation record") for e in unnamed.errors), unnamed.errors
    outside = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/x.py"}]))
    assert run(outside) == am.EXIT_HUMAN
    assert "[FAIL] C8: paths outside agent_mergeable" in outside.err


def test_at_a04_review_at_head_passes_and_stale_review_refused() -> None:
    assert evaluate(make_pr()).code == am.EXIT_OK
    stale = evaluate(make_pr(), ticket=ticket_text(reviewed=REVIEWED), diff=f"{TICKET}\ndocs/project/demo.md\n")
    assert any(e.startswith("C4: product change after") for e in stale.errors)


def test_at_a05_allowlisted_pr_merges_and_post_merge_check_passes() -> None:
    runner = FakeRunner(make_pr())
    assert run(runner) == am.EXIT_OK
    assert any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)
    assert ["gh", "pr", "view", "42", "--json", "mergeCommit"] in runner.calls
    assert ["git", "rev-list", "--parents", "-n", "1", MERGED] in runner.calls


@pytest.mark.parametrize(
    ("kw", "session", "over", "prefix"),
    [
        ({}, IMPL, {}, "C5: merging session equals the implementer"),
        ({}, REVIEWER, {}, "C5: merging session equals the reviewer"),
        ({}, MERGER, {"isDraft": True, "mergeStateStatus": "DRAFT"}, "C6: PR is a draft"),
    ],
)
def test_at_a06_unnamed_ticket_or_conflicted_merger_or_draft_refused(
    kw: dict, session: str, over: dict, prefix: str
) -> None:
    runner = FakeRunner(make_pr(**over), **kw)
    assert run(runner, session=session) == am.EXIT_FAIL
    assert f"[FAIL] {prefix}" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize(
    "path",
    [
        f"{Q}/IIAC_POLICY_ACTIVATION_RECORD.json",
        f"{Q}/iiac_evidence/x.json",
        f"{Q}/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md",
        f"{Q}/ARCH_FREEZE_SHA_LADDER.md",
        f"{Q}/arch_freeze_program/held_path_freeze.v1.json",
        f"{Q}/arch_freeze_program/SOURCES.sha256",
        f"{Q}/arch_freeze_program/rw_plan.v1.json",
        f"{Q}/arch_freeze_program/known_red_register.v1.json",
        f"{Q}/arch_freeze_program/manifests/layer_manifest.draft.json",
        f"{Q}/enterprise_debt_register/exclusions.jsonl",
        f"{Q}/ent_audit_x/od_ent_02_compensating.v1.json",
        "AGENTS.md",
        "CLAUDE.md",
        ".cursor/rules/x",
        ".githooks/x",
        "scripts/ci/x",
        "setup.cfg",
        "scripts/governance/ticket_approval.py",
        "governance/POLICY-HIERARCHY.md",
        f"{Q}/DELEGATION_RECORD_T-IGX-120-A.md",
        f"{Q}/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md",
        f"{Q}/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md",
        "docs/project/maintainers/operator_decisions/DELEGATION-T-IGX-071-A-INT.md",
        "tests/conftest.py",
        "tests/unit/conftest.py",
        "docs/project/technical/devos/PARALLEL-EXECUTION.md",
        "docs/project/technical/devos/INDEPENDENT-REVIEW-HANDOFF.md",
        "docs/project/technical/devos/README.md",
        "docs/project/technical/guides/AGENT_INSTRUCTIONS.md",
        "docs/project/maintainers/bootstrap/hep_step.txt",
    ],
)
def test_at_a07_never_agent_mergeable_classes_exit_3(path: str) -> None:
    assert not am.is_agent_mergeable(path, am.load_policy(POLICY))
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: paths outside agent_mergeable" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@pytest.mark.parametrize("path", ["Agents.md", "docs/a.md\nAGENTS.md", "SECURITY.md"])
def test_at_a08_case_variant_delete_or_unlisted_root_path_exit_3(path: str) -> None:
    """A deleted file is listed by gh and by the base diff like any change; root files are default-deny."""
    paths = path.split("\n")
    runner = FakeRunner(make_pr(files=[{"path": p} for p in paths]), base_diff="".join(f"{p}\n" for p in paths))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: paths outside agent_mergeable" in runner.err


def test_at_a08_rename_into_protected_path_exit_3() -> None:
    diff = "docs/a.md\nscripts/hooks/new.py\n"  # --no-renames lists both sides of a rename
    runner = FakeRunner(make_pr(files=[{"path": "scripts/hooks/new.py"}]), base_diff=diff)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: paths outside agent_mergeable" in runner.err


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Approved: operator-delegate @ 2026-12-05T10:00:00+01:00", "Approved: operator @ 2026-12-05T10:00:00+01:00"),
        (f"Delegation: {DELEGATION_REC}@{'c' * 40}", f"Delegation: x.md@{'d' * 40}"),
        (f"Delegate session: {DELEGATE}", f"Delegate session: {MERGER}"),
        (f"Implementer session: {IMPL}", f"Implementer session: {MERGER}"),
        (f"Review: PASS @ {HEAD}", f"Review: PASS @ {REVIEWED}"),
        (f"Reviewer session: {REVIEWER}", f"Reviewer session: {MERGER}"),
        ("Plan: governance/tickets/plans/PLAN_T-IGX-998-A.md", "Plan: governance/tickets/plans/PLAN_OTHER.md"),
        (f"Plan digest: {digest_text(PLAN)}", f"Plan digest: {'1' * 64}"),
    ],
)
def test_at_a09_other_ticket_protected_field_change_exit_3(old: str, new: str) -> None:
    base, head = other_ticket(), other_ticket(**{old: new})
    assert base != head
    shows = {f"{am.BASE_REF}:{OTHER}": base, f"{HEAD}:{OTHER}": head}
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": OTHER}]), shows=shows)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: approval or review fields of another ticket changed" in runner.err


def test_at_a09_other_ticket_unchanged_fields_and_own_ticket() -> None:
    base = other_ticket()
    shows = {f"{am.BASE_REF}:{OTHER}": base, f"{HEAD}:{OTHER}": base + "\nNote.\n"}
    files = [{"path": "docs/a.md"}, {"path": OTHER}, {"path": TICKET}]
    assert evaluate(make_pr(files=files), shows=shows).code == am.EXIT_OK
    own_bad = evaluate(make_pr(files=[{"path": TICKET}]), ticket=ticket_text(reviewer=IMPL))
    assert own_bad.code == am.EXIT_FAIL
    assert any(e.startswith("C4: reviewer session equals") for e in own_bad.errors), own_bad.errors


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
    assert "[FAIL] C8: paths outside agent_mergeable" in edits.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls + edits.calls)


def _rec(body: str) -> dict:
    return {"shows": {DELEGATION_KEY: f"# Delegation\n\n{body}\n"}}


@pytest.mark.parametrize(
    ("kw", "code"),
    [
        ({"not_ancestor": frozenset({"c" * 40})}, am.EXIT_FAIL),
        # R9: excluded, unnamed or malformed -> Operator (exit 3), whatever the formatting
        (_rec("Authorized: T-IGX-998-A"), am.EXIT_HUMAN),
        (_rec("T-IGX-999-B..C; 999-A (excluded)"), am.EXIT_HUMAN),
        (_rec("Authorized: T-IGX-999-AB"), am.EXIT_HUMAN),
        (_rec("## Annex A\n\n| T-IGX-999-A | excluded |"), am.EXIT_HUMAN),
        (_rec("**Excluded:** T-IGX-999-A"), am.EXIT_HUMAN),
        # G8: a record naming the ticket only by range, wildcard or prose -> Operator merge (exit 3)
        (_rec("T-IGX-999-B; T-IGX-999-A (excluded)"), am.EXIT_HUMAN),
        (_rec("Tickets T-IGX-999-A..C"), am.EXIT_HUMAN),
        (_rec("Tickets T-IGX-999-*"), am.EXIT_HUMAN),
        (_rec("T-IGX-999-A is not delegated"), am.EXIT_HUMAN),
        (_rec("Predecessor: T-IGX-999-A"), am.EXIT_HUMAN),
        (_rec("T-IGX-999-A reserved"), am.EXIT_HUMAN),
        (_rec("The Operator delegates T-IGX-999-A to the delegate session."), am.EXIT_HUMAN),
    ],
)
def test_at_a14_delegation_record_refusals(kw: dict, code: int) -> None:
    verdict = evaluate(make_pr(), **kw)
    assert verdict.code == code, verdict.errors
    assert any(e.startswith("C1: delegation record") for e in verdict.errors), verdict.errors
    if code == am.EXIT_HUMAN:
        assert any("Operator merge or exact-ID addendum" in e for e in verdict.errors), verdict.errors


def test_p4_c7_own_delegation_record_by_exact_id_gets_merge_commit() -> None:
    named = FakeRunner(make_pr())
    assert run(named) == am.EXIT_OK
    merge = next(c for c in named.calls if c[:3] == ["gh", "pr", "merge"])
    assert merge[4] == "--merge" and merge[-1].endswith(f"Ref: {TICKET}")
    assert ["git", "rev-list", "--parents", "-n", "1", MERGED] in named.calls  # parents (base, head) verified
    assert not any(c[:2] == ["git", "show"] and "AUTHORIZATION_RECORD" in c[2] for c in named.calls)


def test_n7_c7_personal_form_ticket_gets_squash() -> None:
    other = FakeRunner(make_pr(), ticket=ticket_text().replace(DELEGATE_BLOCK, PERSONAL))
    assert run(other) == am.EXIT_OK
    squash = next(c for c in other.calls if c[:3] == ["gh", "pr", "merge"])
    assert squash[4] == "--squash" and squash[-1].endswith(f"Ref: {TICKET}")


def test_n8_c7_record_naming_by_range_only_is_exit_3_and_never_merged() -> None:
    runner = FakeRunner(make_pr(), shows={DELEGATION_KEY: "# Delegation\n\nTickets T-IGX-999-A..C\n"})
    assert run(runner) == am.EXIT_HUMAN
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)
    assert am.merge_method(runner, TICKET, HEAD) == "squash"


def test_n9_historical_exception_entry_is_never_honoured_by_c1() -> None:
    bad = ticket_text().replace(DELEGATE_BLOCK, "Approved: by mandate @ 2026-11-24\n")
    digest = hashlib.sha256(bad.encode("utf-8")).hexdigest()  # a matching entry: C1 must still ignore it
    entry = {"ticket": TICKET, "kind": "historical_approval_evidence", "reason": "r", "ticket_sha256": digest}
    exceptions = json.dumps({"schema": "intergrax.ticket_legacy_approval_exceptions.v1", "entries": [entry]})
    runner = FakeRunner(
        make_pr(), ticket=bad, shows={f"{am.BASE_REF}:governance/tickets/legacy_approval_exceptions.json": exceptions}
    )
    assert run(runner) != am.EXIT_OK
    assert "[FAIL] C1: approval line does not match" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_n10_no_roadmap_record_constant_and_no_exceptions_loader() -> None:
    source = (ROOT / "scripts/governance/agent_merge.py").read_text(encoding="utf-8")
    assert not hasattr(am, "AUTH_RECORD_REL") and "AUTH_RECORD_REL" not in source
    assert "load_exceptions" not in source and "arch_freeze" not in source
    assert "legacy_approval_exceptions" not in source


@pytest.mark.parametrize("kw", [{"merge_parents": f"{MERGED} {'d' * 40}"}, {"merge_tree": "e" * 40}])
def test_at_a15_post_merge_mismatch_is_stop_execution(kw: dict) -> None:
    runner = FakeRunner(make_pr(), **kw)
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
    ("record", "named"),
    [
        ("Authorized: T-IGX-999-A", True),
        ("- **Authorized:** T-IGX-998-A, `T-IGX-999-A`", True),
        ("Authorised: T-IGX-999-A T-IGX-998-B", True),
        ("Authorised: governance/tickets/T-IGX-999-A.md", False),  # R8: only exact full IDs on the line
        ("## Annex A\n\n| Ticket | Scope |\n|---|---|\n| T-IGX-999-A | demo |", True),
        ("## Authorized tickets\n\n| `T-IGX-999-A` | demo |", True),
        ("## Annex A\n\n| T-IGX-998-A | x |\n| T-IGX-999-A | y |", True),
        ("T-IGX-999-A", False),  # prose
        ("The Operator delegates T-IGX-999-A.", False),
        ("Tickets: T-IGX-998-A, T-IGX-999-A.", False),
        ("## Excluded\n\n| T-IGX-999-A | demo |", False),
        ("## Annex A (excluded)\n\n| T-IGX-999-A | demo |", False),
        ("## Annex B\n\n| T-IGX-999-A | demo |", False),
        ("## Annex A\n\n| T-IGX-999-A | except this one |", False),
        ("Authorized: T-IGX-999-A (excluded)", False),
        ("Authorized: all except T-IGX-999-A", False),
        ("Authorized: T-IGX-999-A revoked", False),
        ("Authorized: T-IGX-999-A withdrawn", False),
        ("Authorized: T-IGX-999-A deferred", False),
        ("Authorized: T-IGX-999-A is out of scope", False),
        ("Authorized: T-IGX-999-A..C", False),
        ("Authorized: T-IGX-999-*", False),
        ("Authorized: T-IGX-999-AB", False),
        ("Authorized: XT-IGX-999-A", False),
        ("Authorized: superseded by T-IGX-999-A", False),
        # R8 strict grammar
        ("Authorized: T-IGX-999-A.", False),
        ("Authorized: T-IGX-999-A and T-IGX-998-A", False),
        ("Authorized: T-IGX-999-A (only after P6)", False),
        ("## Annex A (draft)\n\n| T-IGX-999-A | demo |", False),
        ("### Annex A\n\n| T-IGX-999-A | demo |", False),
        ("## Annex A\n\n### Rejected\n\n| T-IGX-999-A | demo |", False),
        ("## Annex A\n\nprose\n\n# Other\n\n| T-IGX-999-A | demo |", False),
        ("## Annex A\n\n| demo | T-IGX-999-A |", False),
        ("## Annex A\n\n| T-IGX-999-A | demo | rejected |", False),
        ("## Annex A\n\n| T-IGX-999-A | denied |", False),
        ("## Annex A\n\n| T-IGX-999-A | cancelled |", False),
        ("## Annex A\n\n| T-IGX-999-A | blocked |", False),
        ("## Annex A\n\n| T-IGX-999-A | removed |", False),
        ("## Annex A\n\n| T-IGX-999-A | expired |", False),
        ("## Annex A\n\n| T-IGX-999-A | revoked |", False),
        ("## Annex A\n\n| T-IGX-999-A | withdrawn |", False),
        ("## Annex A\n\n| T-IGX-999-A | deferred |", False),
        ("## Annex A\n\n| T-IGX-999-A | excluded |", False),
        ("## Annex A\n\n| T-IGX-999-A | only after P6 |", False),
        ("## Annex A\n\n| T-IGX-999-A | out of scope |", False),
        ("## Annex A\n\n| T-IGX-999-A | if CI is green |", False),
        ("```\nAuthorized: T-IGX-999-A\n```", False),
        ("~~~md\n## Annex A\n\n| T-IGX-999-A | demo |\n~~~", False),
        ("<!-- Authorized: T-IGX-999-A -->", False),
        ("<!--\nAuthorized: T-IGX-999-A\n-->", False),
        ("<!--\n## Annex A\n\n| T-IGX-999-A | demo |\n-->", False),
        ("````\n```\nAuthorized: T-IGX-999-A\n```\n````", False),
    ],
)
def test_g2_record_authorizes_positive_grammar(record: str, named: bool) -> None:
    assert am.record_authorizes(f"# Delegation\n\n{record}\n", TICKET) is named


def test_b1_plan_digest_or_plan_path_changed_against_base_exit_3() -> None:
    base = ticket_text().replace(digest_text(PLAN), "1" * 64)
    runner = FakeRunner(make_pr(), base_ticket=base)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C1: 'Plan digest:' differs from the approved value" in runner.err
    moved = FakeRunner(make_pr(), base_ticket=ticket_text().replace(PLAN_PATH, "governance/tickets/plans/OLD.md"))
    assert run(moved) == am.EXIT_HUMAN
    assert "[FAIL] C1: 'Plan:' differs from the approved value" in moved.err


def test_b1_approval_block_changed_against_base_exit_3() -> None:
    base = ticket_text().replace(f"Delegate session: {DELEGATE}", f"Delegate session: {VERIFIER}")
    runner = FakeRunner(make_pr(), base_ticket=base)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C1: approval block differs from origin/development" in runner.err


def test_b1_new_delegate_approved_ticket_without_mandate_exit_3() -> None:
    # T-IGX-177-A (intentional): a ticket new in the PR cannot start on the legacy approval path.
    new = FakeRunner(make_pr(), base_ticket="")
    assert run(new) == am.EXIT_HUMAN
    assert "new package without a mandate" in new.err
    assert run(FakeRunner(make_pr())) == am.EXIT_OK  # the same ticket already on the base still merges
    bad = FakeRunner(make_pr(), shows={DELEGATION_KEY: "# Delegation\n\nT-IGX-999-A..C\n"})
    assert run(bad) == am.EXIT_HUMAN
    assert "[FAIL] C1: delegation record" in bad.err


def test_new_delegate_approval_on_existing_ticket_exit_3() -> None:
    # T-IGX-177-A review: an existing ticket cannot gain a delegate approval block either.
    runner = FakeRunner(make_pr(), base_ticket=ticket_text().replace(DELEGATE_BLOCK, ""))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C1: new per-package approval: use a mandate or Operator merge" in runner.err


def test_ticket_with_mandate_on_base_cannot_switch_to_an_approval_block() -> None:
    base = ticket_text().replace(DELEGATE_BLOCK, "Mandate: governance/mandates/M-001.yaml")
    runner = FakeRunner(make_pr(), base_ticket=base)
    assert run(runner) == am.EXIT_HUMAN
    assert "no approval block replaces it" in runner.err


def test_m2_new_personal_form_approval_exit_3_and_existing_one_accepted() -> None:
    personal = ticket_text().replace(DELEGATE_BLOCK, PERSONAL)
    assert personal != ticket_text()
    new = FakeRunner(make_pr(), ticket=personal, base_ticket=ticket_text().replace(DELEGATE_BLOCK, ""))
    assert run(new) == am.EXIT_HUMAN
    # T-IGX-177-A review (intentional): no per-package approval route besides the mandate.
    assert "[FAIL] C1: new per-package approval: use a mandate or Operator merge" in new.err
    absent = FakeRunner(make_pr(), ticket=personal, base_ticket="")
    assert run(absent) == am.EXIT_HUMAN
    assert "[FAIL] C1: new package without a mandate" in absent.err  # T-IGX-177-A (intentional)
    existing = FakeRunner(make_pr(), ticket=personal)  # identical line and digest at the base
    assert run(existing) == am.EXIT_OK, existing.err


def test_m4_allowlisted_path_outside_plan_write_set_exit_3() -> None:
    path = "docs/project/other.md"
    assert am.is_agent_mergeable(path, am.load_policy(POLICY))
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": path}]))
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C8: paths outside the plan write set" in runner.err and path in runner.err


@pytest.mark.parametrize("plan", ["# PLAN\n\nSteps.\n", "# PLAN\n\n## Write set\n\nnothing listed\n", ""])
def test_m4_missing_or_unparseable_write_set_exit_3(plan: str) -> None:
    runner = FakeRunner(make_pr(), shows={f"{am.BASE_REF}:{PLAN_PATH}": plan})
    assert run(runner) == am.EXIT_HUMAN
    assert "has no parseable '## Write set' on origin/development" in runner.err


def test_m4_write_set_prefix_and_own_ticket() -> None:
    files = [{"path": "docs/bulk/x/y.md"}, {"path": TICKET}]
    assert run(FakeRunner(make_pr(files=files))) == am.EXIT_OK
    assert am.plan_write_set(PLAN) == [
        "docs/project/demo.md", "docs/a.md", "docs/bulk/", "governance/tickets/T-IGX-998-A.md",
    ]  # fmt: skip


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


def test_last_review_line_must_be_pass_at_head() -> None:
    text = ticket_text().replace(
        f"Reviewer session: {REVIEWER}\n", f"Reviewer session: {REVIEWER}\nReview: FAIL @ {HEAD}\n"
    )
    verdict = evaluate(make_pr(), ticket=text)
    assert verdict.code == am.EXIT_FAIL
    assert any(e.startswith("C4: the last review line is not") for e in verdict.errors), verdict.errors


def test_lifecycle_validator_is_called(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    monkeypatch.setattr(am.verify_ticket_lifecycle, "main", lambda argv: seen.append(argv) or 1)
    verdict = evaluate(make_pr())
    assert seen and seen[0][1] == "--plan"
    assert any(e.startswith("C1: verify_ticket_lifecycle rejected") for e in verdict.errors)


@pytest.mark.parametrize(
    ("shows", "unreadable", "prefix"),
    [
        ({f"{am.BASE_REF}:{OTHER}": ""}, frozenset({f"{am.BASE_REF}:{OTHER}"}), "C8: cannot read"),
        ({f"{am.BASE_REF}:{OTHER}": "", f"{HEAD}:{OTHER}": ""}, frozenset(), "C8: governance/tickets/T-IGX-998-A.md"),
    ],
)
def test_other_ticket_show_failure_exit_3(shows: dict, unreadable: frozenset[str], prefix: str) -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": OTHER}]), shows=shows, unreadable=unreadable)
    assert run(runner) == am.EXIT_HUMAN
    assert f"[FAIL] {prefix}" in runner.err


def test_other_ticket_absent_on_one_side_compares_fields() -> None:
    new = FakeRunner(
        make_pr(files=[{"path": "docs/a.md"}, {"path": OTHER}]),
        shows={f"{am.BASE_REF}:{OTHER}": "", f"{HEAD}:{OTHER}": "# T-IGX-998-A\n\nNo fields.\n"},
    )
    assert run(new) == am.EXIT_OK, new.err


# --- T-IGX-152-A fix round 2 (G1-G8) ---


def test_g1_implementer_session_rewritten_after_approval_exit_3() -> None:
    base = ticket_text().replace(f"Implementer session: {IMPL}", f"Implementer session: {VERIFIER}")
    runner = FakeRunner(make_pr(), base_ticket=base)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C1: 'Implementer session:' differs from the approved value" in runner.err
    removed = FakeRunner(make_pr(), ticket=ticket_text().replace(f"Implementer session: {IMPL}\n", ""))
    removed.base_ticket = ticket_text()
    assert run(removed) == am.EXIT_HUMAN
    assert "[FAIL] C1: 'Implementer session:' differs" in removed.err


def test_t_igx_178_a_legacy_ticket_handover_needs_a_mandate_exit_3() -> None:
    """A recorded handover is valid only on the mandate path; a legacy approval names no new implementer."""
    base = ticket_text().replace(f"Implementer session: {IMPL}", f"Implementer session: {VERIFIER}")
    head = ticket_text().replace(
        f"Implementer session: {IMPL}", f"Implementer session: {IMPL}\nPrevious implementer sessions: {VERIFIER}"
    )
    runner = FakeRunner(make_pr(), base_ticket=base, ticket=head)
    assert run(runner) == am.EXIT_HUMAN
    assert "migrate the ticket to a mandate before a handover" in runner.err


def test_g3_artifact_named_with_merge_commit_sha_matches_by_run_and_attempt() -> None:
    merge_sha = "8" * 40
    ok = FakeRunner(red_pr(), junit=junit_xml(NODE), artifact=f"governance-fast-{merge_sha}-77-1")
    assert run(ok, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_OK, ok.err
    wrong = FakeRunner(red_pr(), junit=junit_xml(NODE), artifact=f"governance-fast-{merge_sha}-78-1")
    assert run(wrong, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_FAIL
    assert "expected one governance-fast JUnit artifact" in wrong.err
    attempt = FakeRunner(red_pr(), junit=junit_xml(NODE), artifact=f"governance-fast-{merge_sha}-77-2")
    assert run(attempt, policy=policy_with_red(NODE), today=TODAY) == am.EXIT_FAIL


def test_g4_ticket_only_change_after_review_limited_to_review_and_state() -> None:
    head_text = ticket_text(reviewed=REVIEWED, state="in_review")
    reviewed_text = head_text.split("## Review")[0] + "## Lifecycle state\n\nplan_approved\n"
    ok = evaluate(make_pr(), ticket=head_text, diff=f"{TICKET}\n", shows={f"{REVIEWED}:{TICKET}": reviewed_text})
    assert not any(e.startswith("C4") for e in ok.errors), ok.errors
    scope = reviewed_text.replace("# T-IGX-999-A | demo", "# T-IGX-999-A | other scope")
    bad = evaluate(make_pr(), ticket=head_text, diff=f"{TICKET}\n", shows={f"{REVIEWED}:{TICKET}": scope})
    assert any(e.startswith("C4: ticket edits after the reviewed") for e in bad.errors), bad.errors


def test_g5_plan_path_must_be_own_plan() -> None:
    text = ticket_text().replace(PLAN_PATH, "governance/tickets/plans/PLAN_T-IGX-998-A.md")
    runner = FakeRunner(make_pr(), ticket=text)
    assert run(runner) == am.EXIT_HUMAN
    assert "[FAIL] C1: 'Plan:' must be governance/tickets/plans/PLAN_T-IGX-999-A.md" in runner.err


def test_g5_write_set_takes_list_items_only() -> None:
    plan = (
        "# PLAN\n\n## Write set\n\nProse names `docs/prose.md` and `scripts/x.py`.\n\n"
        "1. `docs/a.md`; 2. `docs/b/`\n    `docs/cont.md` (continuation)\n- `docs/c.md`\n\n"
        "Trailing prose `docs/after.md`.\n\n## Tests\n\n- `docs/not.md`\n"
    )
    assert am.plan_write_set(plan) == ["docs/a.md", "docs/b/", "docs/cont.md", "docs/c.md"]
    assert am.plan_write_set("# PLAN\n\n## Write set\n\nOnly prose `docs/a.md`.\n") is None


def test_g5_write_set_of_this_ticket_parses() -> None:
    items = am.plan_write_set((ROOT / "governance/tickets/plans/PLAN_T-IGX-152-A.md").read_text(encoding="utf-8"))
    assert items and "scripts/governance/agent_merge.py" in items and ".claude/settings.json" in items


@pytest.mark.parametrize(("kw", "needle"), [
    ({"unreadable": frozenset({f"{am.BASE_REF}:{TICKET}"})}, "cannot read"),
    ({"base_listed": f"{TICKET}\n"}, "cannot decide"),
])  # fmt: skip
def test_g6_own_ticket_base_read_failure_is_tool_error_not_new_approval(kw: dict, needle: str) -> None:
    runner = FakeRunner(make_pr(), base_ticket="", **kw)
    assert run(runner) == am.EXIT_TOOL
    assert "[ERROR]" in runner.err and needle in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_g7_self_check_covers_lifecycle_validator_and_state_machine() -> None:
    assert {
        "scripts/governance/verify_ticket_lifecycle.py",
        "governance/agent-control-plane/task_lifecycle.yaml",
    } <= set(am.SELF_CHECK_FILES)
    assert "verify_ticket_lifecycle" in am.__dict__


# --- T-IGX-152-A fix round 3 (R7-R9) ---


@pytest.mark.parametrize(
    "path",
    [
        "governance/tickets/T-IGX-999-A.md",
        "docs/project/maintainers/plans/X.md",
        ".tmp/session/cert-campaign/SIGNING/R.md",
        "docs/project/maintainers/qualification/../../../governance/tickets/T-IGX-999-A.md",
        "docs/project/maintainers/qualification/./x.md",
        "/docs/project/maintainers/qualification/x.md",
        "docs/project/maintainers/qualification/x.txt",
        "docs/project/maintainers/qualification\\x.md",
    ],
)
def test_r7_delegation_record_outside_allowlisted_tree_exit_3(path: str) -> None:
    text = ticket_text().replace(f"Delegation: {DELEGATION_REC}@", f"Delegation: {path}@")
    runner = FakeRunner(make_pr(), ticket=text, shows={f"{'c' * 40}:{path}": AUTH_RECORD})
    assert run(runner) == am.EXIT_HUMAN
    assert "outside the allowlisted record directories" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_r7_allowlist_matches_existing_record_tree() -> None:
    assert am.delegation_path_allowed(
        "docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md"
    )
    assert am.delegation_path_allowed(DELEGATION_REC)
    assert all((ROOT / d).is_dir() for d in am.DELEGATION_RECORD_DIRS)


def test_r9_unnamed_ticket_exits_3() -> None:
    runner = FakeRunner(make_pr(), shows={DELEGATION_KEY: "# Delegation\n\nAuthorized: T-IGX-001-A\n"})
    assert run(runner) == am.EXIT_HUMAN
    assert "does not authorize T-IGX-999-A (Operator merge or exact-ID addendum)" in runner.err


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
@pytest.mark.parametrize(
    "name", ["Regression gate / ci-smoke", "ticket-governance / ticket-governance", "boundary-gates / boundary-gates"]
)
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
        ("intergrax/x.py", "product"),
        ("docs/a.md", "product"),
        (WF, "elevated"),
        (".github/workflows/rag-guard.yml", "elevated"),
        (".github/workflows/llm-adapters-guard.yml", "elevated"),
        ("scripts/qualification/ecap_section_2c_gate.py", "elevated"),
        (GOV_TEST, "elevated"),
        ("tests/unit/governance/test_agent_merge_guard.py", "operator"),  # explicit protected file wins
        ("tests/unit/governance/test_claude_surface_unchanged.py", "operator"),
        (".github/workflows/unit-tests.yml", "operator"),  # runs the governance gates
        (".github/workflows/ticket-governance.yml", "operator"),
        (".github/CODEOWNERS", "operator"),
        ("scripts/governance/agent_merge.py", "operator"),
        ("scripts/hooks/igx_stop_guard.py", "operator"),
        ("governance/mandates/M-002.yaml", "operator"),
        ("scripts/other.py", "operator"),
        ("tests/unit/governance/conftest.py", "operator"),  # never glob beats the elevated directory
        ("tests/unit/governance/sub/conftest.py", "operator"),
    ],
)
def test_path_tier_precedence(path: str, tier: str) -> None:
    assert am.path_tier(path, pol()) == tier
    assert am.is_agent_mergeable(path, pol()) == (tier == "product")


@pytest.mark.parametrize(
    "entry",
    ["scripts/hooks/", "agent-env/", "governance/mandates/", "scripts/governance/igx_gov/x.py", ".claude/", "scripts/"],
)
def test_mandate_mergeable_entry_on_an_authority_path_invalidates_the_policy(entry: str) -> None:
    bad = POLICY.replace("mandate_mergeable:\n", f"mandate_mergeable:\n  - {entry}\n")
    with pytest.raises(ValueError, match="authority path"):
        am.load_policy(bad)


def test_elevated_path_with_a_legacy_ticket_needs_the_operator_and_c8_does_not_short_circuit() -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": GOV_TEST}]))
    verdict = am.evaluate(runner, am.load_policy(POLICY), runner.pr, expect_sha=HEAD, session=MERGER)
    assert verdict.code == am.EXIT_HUMAN
    assert any("need a mandate ticket" in e for e in verdict.errors)
    # C1-C7 still ran: the ticket was read and the review checked.
    assert any(c[:2] == ["git", "show"] and c[2].endswith(TICKET) for c in runner.calls)


def test_operator_paths_only_report_operator_merge_ready_and_never_merge(capsys: pytest.CaptureFixture[str]) -> None:
    runner = FakeRunner(make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/x.py"}]))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(am, "check_ticket", lambda *a, **k: None)  # everything else (C1, C4, C5) is fine
        assert run(runner) == am.EXIT_HUMAN
    out = capsys.readouterr().out
    assert f"OPERATOR MERGE READY: PR #42 @ {HEAD}" in out and "scripts/x.py" in out
    assert "[OPERATOR_MERGE_READY] PR 42" in runner.err and "HUMAN_MERGE_REQUIRED" not in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


def test_ordinary_pr_on_operator_paths_is_operator_merge_ready(capsys: pytest.CaptureFixture[str]) -> None:
    runner = FakeRunner(make_pr(body="Fix a bug", files=[{"path": "scripts/x.py"}]), ticket="")
    assert run(runner) == am.EXIT_HUMAN
    assert f"OPERATOR MERGE READY: PR #42 @ {HEAD}" in capsys.readouterr().out
    assert "[OPERATOR_MERGE_READY]" in runner.err and not merged(runner)


def test_ticketless_operator_pr_with_elevated_tests_is_ready_and_never_merged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = [{"path": "scripts/x.py"}, {"path": "tests/unit/governance/test_x.py"}]
    runner = FakeRunner(make_pr(body="Fix a guard defect", files=files), ticket="")
    assert run(runner) == am.EXIT_HUMAN
    assert f"OPERATOR MERGE READY: PR #42 @ {HEAD}" in capsys.readouterr().out
    assert not merged(runner)


def test_ticketless_elevated_pr_without_operator_paths_still_needs_a_ticket() -> None:
    files = [{"path": "tests/unit/governance/test_x.py"}]
    runner = FakeRunner(make_pr(body="Change a gate test", files=files), ticket="")
    assert run(runner) != 0 and not merged(runner)
    assert "[FAIL] C1" in runner.err


def test_operator_paths_with_another_failure_are_not_ready(capsys: pytest.CaptureFixture[str]) -> None:
    pr = make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/x.py"}], statusCheckRollup=[])
    runner = FakeRunner(pr)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(am, "check_ticket", lambda *a, **k: None)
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
        ("tests/support/test_authority.py", TEST_BASE, TEST_BASE.replace("assert 1", "assert 2"), False),
        ("tests/support/test_authority.py", TEST_BASE, TEST_BASE.replace("    assert 1\n", "    pass\n", 1), True),
        ("tests/support/test_authority.py", TEST_BASE, TEST_BASE.replace("def test_b", "def helper_b"), True),
        ("tests/support/test_authority.py", TEST_BASE, None, True),  # renamed away from the risk name
        ("applications/demo/tenant_authority.py", "x = 1\n", None, True),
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


def test_c4_accepts_an_identical_net_change_after_a_parallel_merge_and_refuses_a_different_one() -> None:
    same = evaluate(make_pr(), ticket=ticket_text(reviewed=REVIEWED), diff=f"{TICKET}\nscripts/x.py\n", same_net=True)
    assert not any(e.startswith("C4") for e in same.errors), same.errors
    other = evaluate(make_pr(), ticket=ticket_text(reviewed=REVIEWED), diff=f"{TICKET}\nscripts/x.py\n")
    assert any("re-review required" in e for e in other.errors)


def test_review_record_kind_needs_ticket_only_and_a_reviewed_pr_line(tmp_path: Path) -> None:
    repo = GitRepo(tmp_path)
    base = "# T\n\n## Scope\n\nx\n\n## Lifecycle state\n\nin_progress\n\n## Review\n\npending\n"
    repo.write(TICKET, base)
    repo.write("code.py", "x\n")
    repo.commit("base")
    repo.git("update-ref", am.BASE_REF, "HEAD")
    sha, merged = "a" * 40, "b" * 40
    block = f"Review: PASS @ {sha}\nReviewer session: {REVIEWER}\nReviewed PR: #7 merged as {merged}\n"
    repo.write(TICKET, base.replace("pending\n", block))
    head = repo.commit("record")
    assert am.is_review_record(repo, [TICKET], head, TICKET)
    assert not am.is_review_record(repo, [TICKET, "code.py"], head, TICKET)
    repo.write(TICKET, base.replace("pending\n", block).replace("## Scope\n\nx", "## Scope\n\ny"))
    assert not am.is_review_record(repo, [TICKET], repo.commit("scope edit"), TICKET)
    repo.write(TICKET, base.replace("pending\n", block.replace(f"Reviewed PR: #7 merged as {merged}\n", "")))
    assert not am.is_review_record(repo, [TICKET], repo.commit("no pr line"), TICKET)


def test_weakened_workflow_under_a_mandate_ticket_is_exit_3_and_never_merges(monkeypatch: pytest.MonkeyPatch) -> None:
    weak = WF_BASE.replace("          b\n", "")
    monkeypatch.setattr(am, "check_ticket", lambda *a, **k: None)  # C1/C4/C5 are covered elsewhere
    monkeypatch.setattr(am.mandate_mod, "has_mandate_line", lambda text: True)
    runner = FakeRunner(make_pr(files=[{"path": WF}]), shows={f":{WF}": WF_BASE, f"{HEAD}:{WF}": weak})
    assert run(runner) == am.EXIT_HUMAN
    assert "elevated path weakened" in runner.err
    assert not any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)
    grown = WF_BASE + "      - name: x\n        run: y\n"
    ok = FakeRunner(make_pr(files=[{"path": WF}]), shows={f":{WF}": WF_BASE, f"{HEAD}:{WF}": grown})
    assert run(ok, dry=True) == am.EXIT_OK


# T-IGX-285-A


def test_p1_headless_transcript_under_a_desktop_profile_is_found_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli_transcript(tmp_path, am.render_review_prompt(42, HEAD, TICKET), f"VERDICT: PASS {HEAD}")
    plain = tmp_path / ".claude" / "projects" / "p" / f"{CLI_UUID}.jsonl"
    desktop = tmp_path / "AppData/Local/ClaudeDesktopProfiles/x/code/projects/p" / f"{CLI_UUID}.jsonl"
    desktop.parent.mkdir(parents=True)
    plain.replace(desktop)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "elsewhere"))
    session = f"cli_{CLI_UUID}"
    assert am.headless_review_error(session, 42, HEAD, TICKET, home=tmp_path) is None
    plain.write_text(desktop.read_text(encoding="utf-8"), encoding="utf-8")
    assert "found 2" in str(am.headless_review_error(session, 42, HEAD, TICKET, home=tmp_path))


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
        ("README.md", "elevated"),
        ("testing_support/builders.py", "operator"),
        ("pyproject.toml", "elevated"),
        ("uv.lock", "elevated"),
        ("testing_support/conftest.py", "operator"),
        ("scripts/pyproject.toml", "operator"),
        ("scripts/uv.lock", "operator"),
        ("scripts/README.md", "operator"),
    ],
)
def test_p5_root_surfaces_are_mandate_mergeable(path: str, tier: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY)) == tier


PYPROJECT = '[project]\nname = "x"\n[tool.ruff]\nline-length = 100\n'
P5_FILES = ["README.md", "pyproject.toml", "uv.lock"]


@pytest.mark.parametrize(("mandate", "code"), [(True, am.EXIT_OK), (False, am.EXIT_HUMAN)])
def test_p5_only_a_mandate_ticket_may_merge_the_root_surfaces(
    monkeypatch: pytest.MonkeyPatch, mandate: bool, code: int
) -> None:
    monkeypatch.setattr(am, "check_ticket", lambda *a, **k: None)
    monkeypatch.setattr(am.mandate_mod, "has_mandate_line", lambda text: mandate)
    shows = {":pyproject.toml": PYPROJECT, f"{HEAD}:pyproject.toml": PYPROJECT}
    shows |= {":uv.lock": "version = 1\n", f"{HEAD}:uv.lock": "version = 1\n"}
    runner = FakeRunner(make_pr(files=[{"path": p} for p in P5_FILES]), shows=shows)
    assert run(runner, dry=True) == code, runner.err


def test_p5_a_surface_outside_the_mandate_is_still_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am.mandate_mod, "check_trusted", lambda *a: (SimpleNamespace(id="M-999"), []))
    monkeypatch.setattr(am.mandate_mod, "path_in_mandate", lambda mandate, path: path == "uv.lock")
    verdict = am.Verdict()
    am.check_mandate_ticket(FakeRunner(make_pr()), TICKET, ticket_text(), verdict, ["README.md", "uv.lock"], TODAY)
    assert "C8: paths outside mandate M-999: ['README.md']" in verdict.errors and verdict.code == am.EXIT_HUMAN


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
def test_p5_pyproject_tool_table_change_is_a_weakening(tmp_path: Path, after: str | None, bad: bool) -> None:
    errors = _weak(tmp_path, "pyproject.toml", PYPROJECT, after)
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
            False,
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
def test_p5_pyproject_changes_outside_the_allowlist_are_a_weakening(tmp_path: Path, after: str, bad: bool) -> None:
    errors = _weak(tmp_path, "pyproject.toml", FULL_PYPROJECT, after)
    assert bool(errors) == bad, errors


LOCK = (
    '[[package]]\nname = "x"\nversion = "1"\nsource = { editable = "." }\n'
    '[[package]]\nname = "a"\nversion = "1"\nsource = { registry = "https://pypi.org/simple" }\n'
)


@pytest.mark.parametrize(
    ("after", "bad"),
    [
        (LOCK + '[[package]]\nname = "b"\nversion = "1"\nsource = { registry = "https://pypi.org/simple" }\n', False),
        (LOCK.replace("https://pypi.org/simple", "https://example.invalid/simple"), True),
        (LOCK + '[[package]]\nname = "b"\nsource = { git = "https://example.invalid/b" }\n', True),
        (LOCK + '[[package]]\nname = "b"\ndependencies = [{ name = "c", source = { url = "u" } }]\n', True),
        ("[[package\n", True),
    ],
)
def test_p5_uv_lock_new_source_is_a_weakening(tmp_path: Path, after: str, bad: bool) -> None:
    errors = _weak(tmp_path, "uv.lock", LOCK, after)
    assert bool(errors) == bad, errors


LOCK_WHEELS = LOCK + (
    'sdist = { url = "https://files.pythonhosted.org/a-1.tar.gz", hash = "sha256:0" }\n'
    'wheels = [{ url = "https://files.pythonhosted.org/a-1.whl", hash = "sha256:1" }]\n'
)


@pytest.mark.parametrize(
    ("old", "new", "bad"),
    [
        ("a-1.whl", "a-2.whl", False),
        ("https://files.pythonhosted.org/a-1.whl", "https://example.invalid/a-1.whl", True),
        ("https://files.pythonhosted.org/a-1.tar.gz", "https://example.invalid/a-1.tar.gz", True),
        ("https://files.pythonhosted.org/a-1.whl", "http://files.pythonhosted.org/a-1.whl", True),
        ("https://files.pythonhosted.org/a-1.whl", "https://files.pythonhosted.org@example.invalid/a-1.whl", True),
        ('url = "https://files.pythonhosted.org/a-1.whl"', "url = 1", True),
    ],
)
def test_p5_uv_lock_new_download_host_is_a_weakening(tmp_path: Path, old: str, new: str, bad: bool) -> None:
    errors = _weak(tmp_path, "uv.lock", LOCK_WHEELS, LOCK_WHEELS.replace(old, new))
    assert bool(errors) == bad, errors


@pytest.mark.parametrize("name", ["pytest_temp_plugin.py", "pytest_temp_root.py", "PyTest_Temp_Plugin.py"])
def test_p5_the_pytest_plugin_files_stay_with_the_operator(name: str) -> None:
    assert am.path_tier(f"testing_support/{name}", am.load_policy(POLICY)) == "operator"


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
    pr = make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/中.py"}], title=title)
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1250")
    monkeypatch.setattr(am, "check_ticket", lambda *a, **k: None)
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
    pr = make_pr(files=[{"path": "docs/a.md"}, {"path": "scripts/x.py"}], title='it\'s "x" $(y)\nRef: z')
    runner = FakeRunner(pr)
    monkeypatch.setattr(am, "check_ticket", lambda *a, **k: None)
    monkeypatch.setattr(am, "merge_method", lambda *a, **k: method)
    assert run(runner) == am.EXIT_HUMAN
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("gh pr merge")]
    assert lines == [
        f"gh pr merge 42 --{method} --match-head-commit {HEAD} --subject 'it''s ''x'' $(y) Ref: z (#42)' "
        f"--body 'Ref: {TICKET}'"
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
    expected = am.ticket_approval_mod.account_home()
    for name in ("USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH"):
        monkeypatch.setenv(name, str(tmp_path))
    assert am.ticket_approval_mod.account_home() == expected != tmp_path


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
        # Templates, and application or component fixtures: ordinary product changes.
        (".env.example", "operator"),  # root: not agent_mergeable
        ("applications/demo/.env.example", "product"),
        ("applications/demo/config/postgres.env.example", "product"),
        ("applications/demo/tests/conftest.py", "product"),
        ("agents/demo/tests/conftest.py", "product"),
        ("platform_proofs/scenarios/demo/tests/conftest.py", "product"),
        ("tests/unit/runtime/nexus/conftest.py", "product"),
        ("tests/integration/runtime/conftest.py", "product"),
        # Real environment files and production configuration.
        ("applications/demo/.env", "operator"),
        ("applications/demo/.ENV", "operator"),
        ("applications/demo/prod.env", "operator"),
        ("applications/demo/.envrc", "operator"),
        ("applications/demo/.env.local", "operator"),
        ("applications/demo/.env.production", "operator"),
        ("applications/demo/.env.e2e", "operator"),
        ("applications/demo/.env.exam", "operator"),
        ("applications/demo/.env.examples", "operator"),
        ("applications/demo/.env.example.local", "operator"),
        ("applications/demo/.env.local.env.example.bak", "operator"),
        ("applications/demo/deploy/prod.env.example", "operator"),
        ("applications/demo/secrets/.env.example", "operator"),
        # Global, suite-wide, qualification and governance fixtures.
        ("conftest.py", "operator"),
        ("tests/conftest.py", "operator"),
        ("tests/unit/conftest.py", "operator"),
        ("tests/integration/conftest.py", "operator"),
        ("tests/qualification/conftest.py", "operator"),
        ("tests/qualification/pdc_x/d3/conftest.py", "operator"),
        ("tests/unit/qualification/conftest.py", "operator"),
        ("tests/unit/testing_support/execution_qualification/conftest.py", "operator"),
        ("tests/unit/governance/conftest.py", "operator"),
        ("scripts/qualification/conftest.py", "operator"),
        ("testing_support/conftest.py", "operator"),
    ],
)
def test_repository_policy_separates_templates_and_local_fixtures(path: str, tier: str) -> None:
    repo_policy = am.load_policy((am.REPO / am.POLICY_REL).read_text(encoding="utf-8"))
    assert am.path_tier(path, repo_policy) == tier
