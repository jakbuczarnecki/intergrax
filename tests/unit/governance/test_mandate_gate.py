"""Mandate-level authorization (T-IGX-177-A): shared mandate contract, merge guard, CI approval and lifecycle gates.

Merge-guard behaviour runs ``agent_merge.evaluate`` against real git objects in a tmp repository whose
``refs/remotes/origin/development`` is the trusted base; only ``gh``/``ls-remote``/``fetch`` are answered locally.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am
from scripts.governance import mandate as md
from scripts.governance import ticket_approval as ta
from scripts.governance import verify_ticket_approvals as vta
from scripts.governance import verify_ticket_lifecycle as vtl

REPO = Path(__file__).resolve().parents[3]
TODAY = date(2026, 12, 6)
IMPL = "local_11111111-1111-4111-8111-111111111111"
REVIEWER = "local_22222222-2222-4222-8222-222222222222"
OTHER = "local_33333333-3333-4333-8333-333333333333"
TICKET = "governance/tickets/T-IGX-900-A.md"
MANDATE_REL = "governance/mandates/M-001.yaml"
BRANCH = "igx/t-igx-900-a"

MANDATE = """schema: intergrax.mandate.v1
id: M-001
requirements:
  - path: docs/product/requirements.md
    version: "1.0"
product_scope: Routine product packages for the sample application.
allowed_paths:
  - applications/sample/
  - tests/unit/sample/
excluded_paths:
  - applications/sample/secrets/
operations: [implement, test, push, open_pr, guarded_merge]
budget:
  policy: governance/resource_policy.md
  limits: null
valid_from: "2026-12-01"
valid_until: "2026-12-31"
authorization:
  by: Operator
  decided_at: "2026-12-01T10:00:00+01:00"
  statement: Routine sample-app packages may be implemented and merged through igx_gov merge.
"""

ORCHESTRATION = """
DELIVERY_METHOD: IGX-SDD v0.2
Require Operator approval per package. Use three sessions (implementer, delegate, reviewer).
"""


def _ticket(write_set: Sequence[str], *, extra: str = "", review: str = "", legacy: bool = False) -> str:
    items = "\n".join(f"- `{p}`" for p in write_set)
    mandate = "" if legacy else f"Mandate: {MANDATE_REL}\n"
    return (
        "# T-IGX-900-A - sample package\n\n"
        f"{mandate}Implementer session: {IMPL}\n{extra}\n"
        f"## Lifecycle state\n\nin_progress\n\n## Write set\n\n{items}\n\n## Review\n\n{review}"
    )


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)  # noqa: S603,S607
    return done.stdout.strip()


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c")


class GitRunner:
    def __init__(self, repo: Path, head: str) -> None:
        self.repo, self.head = repo, head

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, f"{self.head}\trefs/heads/{BRANCH}\n", ""
        if cmd[:2] == ["git", "fetch"]:
            return 0, "", ""
        if cmd[0] == "git":
            done = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True, check=False)  # noqa: S603
            return done.returncode, done.stdout, done.stderr
        raise AssertionError(f"unexpected command {cmd}")


POLICY = am.load_policy((REPO / am.POLICY_REL).read_text(encoding="utf-8"))


def _scenario(
    tmp_path: Path,
    *,
    base_files: dict[str, str] | None = None,
    changes: dict[str, str] | None = None,
    write_set: Sequence[str] = ("applications/sample/app.py",),
    extra: str = "",
    reviewer: str = REVIEWER,
    session: str = REVIEWER,
    head_files: dict[str, str] | None = None,
    legacy: bool = False,
) -> tuple[am.Verdict, str]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "development")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")
    _write(repo, {"README.md": "base\n", **({MANDATE_REL: MANDATE} if base_files is None else base_files)})
    _git(repo, "update-ref", am.BASE_REF, "HEAD")
    _git(repo, "checkout", "-q", "-b", BRANCH)
    work = {"applications/sample/app.py": "print('x')\n"} if changes is None else changes
    _write(repo, {**work, TICKET: _ticket(write_set, extra=extra, legacy=legacy), **(head_files or {})})
    reviewed = _git(repo, "rev-parse", "HEAD")
    review = f"Review: PASS @ {reviewed}\nReviewer session: {reviewer}\n"
    _write(repo, {TICKET: _ticket(write_set, extra=extra, review=review, legacy=legacy)})
    head = _git(repo, "rev-parse", "HEAD")
    pr = {
        "number": 7, "headRefOid": head, "headRefName": BRANCH, "baseRefName": "development", "isDraft": False,
        "mergeable": "MERGEABLE", "mergeStateStatus": "CLEAN", "body": f"Ref: {TICKET}\n", "files": [],
        "statusCheckRollup": [
            {"workflowName": c.split(" / ")[0], "name": c.split(" / ")[1], "status": "COMPLETED",
             "conclusion": "SUCCESS"}
            for c in POLICY.required_checks
        ],
    }  # fmt: skip
    run = GitRunner(repo, head)
    verdict = am.evaluate(run, POLICY, pr, expect_sha=head, session=session, today=TODAY)
    return verdict, am.merge_method(run, verdict.ticket, verdict.head)


# --- T1 / T4: routine mandate package -------------------------------------------------------------------------------


def test_t1_t4_mandate_ticket_passes_without_approval_plan_or_delegate(tmp_path: Path) -> None:
    verdict, method = _scenario(tmp_path)
    assert verdict.code == am.EXIT_OK, verdict.errors
    assert method == "squash"


# --- T2: fail closed ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "write_set"),
    [
        ("applications/other/x.py", ("applications/other/x.py",)),  # outside allowed_paths
        ("applications/sample/secrets/k.py", ("applications/sample/",)),  # excluded wins
        ("applications/sample/b.py", ("applications/sample/app.py",)),  # outside the ticket write set
    ],
)
def test_t2_paths_outside_mandate_or_write_set_need_operator(tmp_path: Path, path: str, write_set: tuple) -> None:
    verdict, _ = _scenario(tmp_path, changes={path: "x\n"}, write_set=write_set)
    assert verdict.code == am.EXIT_HUMAN and any(e.startswith("C8") for e in verdict.errors)


@pytest.mark.parametrize(
    "mandate_text",
    [
        None,  # missing on base
        MANDATE.replace('valid_until: "2026-12-31"', 'valid_until: "2026-12-05"'),  # expired
        MANDATE.replace('valid_from: "2026-12-01"', 'valid_from: "2026-12-07"'),  # not yet valid
        MANDATE.replace(", guarded_merge]", "]"),  # no guarded_merge
        MANDATE.replace("schema: intergrax.mandate.v1\n", "schema: intergrax.mandate.v1\nextra: 1\n"),  # unknown key
        MANDATE.replace("id: M-001", "id: M-002"),  # id != stem
        "not: [valid",  # malformed
    ],
)
def test_t2_invalid_mandate_on_base_needs_operator(tmp_path: Path, mandate_text: str | None) -> None:
    base = {} if mandate_text is None else {MANDATE_REL: mandate_text}
    verdict, _ = _scenario(tmp_path, base_files=base)
    assert verdict.code == am.EXIT_HUMAN and any(e.startswith("C1") for e in verdict.errors), verdict.errors


def test_t2_mandate_only_in_pr_head_is_not_trusted(tmp_path: Path) -> None:
    verdict, _ = _scenario(tmp_path, base_files={}, head_files={"docs/x.md": "x\n"}, changes={MANDATE_REL: MANDATE})
    assert verdict.code == am.EXIT_HUMAN


@pytest.mark.parametrize("path", [MANDATE_REL, "scripts/governance/agent_merge.py", "scripts/governance/mandate.py"])
def test_t2_protected_path_in_diff_needs_operator(tmp_path: Path, path: str) -> None:
    verdict, _ = _scenario(tmp_path, changes={path: "x\n"}, write_set=(path,))
    assert verdict.code == am.EXIT_HUMAN and verdict.errors[0].startswith("C8: paths outside agent_mergeable")


def test_t2_mandate_and_approved_is_an_error(tmp_path: Path) -> None:
    verdict, _ = _scenario(tmp_path, extra="Approved: operator @ 2026-12-01T10:00:00+01:00")
    assert verdict.code == am.EXIT_HUMAN and any("ambiguous" in e for e in verdict.errors)


def test_t2_implementer_may_neither_merge_nor_review(tmp_path: Path) -> None:
    verdict, _ = _scenario(tmp_path, session=IMPL)
    assert any(e.startswith("C5: merging session equals the implementer") for e in verdict.errors)
    verdict, _ = _scenario(tmp_path / "b", reviewer=IMPL, session=OTHER)
    assert any(e.startswith("C4: reviewer session equals the implementer") for e in verdict.errors)


def test_c5_third_session_may_also_merge(tmp_path: Path) -> None:
    verdict, _ = _scenario(tmp_path, session=OTHER)
    assert verdict.code == am.EXIT_OK, verdict.errors


# --- T3: orchestration text never changes the gate ------------------------------------------------------------------


def test_t3_orchestration_text_in_requirement_or_ticket_is_ignored(tmp_path: Path) -> None:
    base = {MANDATE_REL: MANDATE, "docs/product/requirements.md": f"# Requirements\n{ORCHESTRATION}"}
    verdict, _ = _scenario(tmp_path, base_files=base, extra=ORCHESTRATION)
    assert verdict.code == am.EXIT_OK, verdict.errors


# --- shared contract ------------------------------------------------------------------------------------------------


def test_contract_parse_and_paths() -> None:
    mandate, errors = md.parse_mandate(MANDATE, "M-001")
    assert mandate is not None and not errors
    assert md.path_in_mandate(mandate, "Applications/Sample/App.py")
    assert not md.path_in_mandate(mandate, "applications/sample/secrets/a.py")
    assert md.mandate_errors(mandate, TODAY, "guarded_merge") == []
    assert md.ticket_mandate_ref(f"Mandate: {MANDATE_REL}\nMandate: {MANDATE_REL}\n")[1]
    assert md.ticket_mandate_ref("Mandate: governance/mandates/m1.yaml\n")[1]
    assert md.ticket_mandate_ref("no mandate\n") == (None, None)


# --- CI strict approvals (verify_ticket_approvals) and lifecycle ----------------------------------------------------


def _strict(text: str, reader: object) -> ta.TicketResult:
    return ta.check_ticket(
        ta.Git(REPO), TICKET, text, "HEAD", {}, allow_exceptions=False, mandate_reader=reader, today=TODAY
    )


def test_ticket_approval_strict_mandate_cases() -> None:
    text = _ticket(("applications/sample/app.py",))
    assert _strict(text, {MANDATE_REL: MANDATE}.get).ok
    assert not _strict(text, {}.get).ok  # not on the trusted ref
    assert not _strict(text, None).ok  # no trusted reader: fail closed
    expired = MANDATE.replace('valid_until: "2026-12-31"', 'valid_until: "2026-12-01"')
    assert not _strict(text, {MANDATE_REL: expired}.get).ok
    both = _ticket(("a/b.py",), extra="Approved: operator @ 2026-12-01T10:00:00+01:00")
    assert any("ambiguous" in e for e in _strict(both, {MANDATE_REL: MANDATE}.get).errors)
    legacy = "# T\n\n## Lifecycle state\n\nin_progress\n"
    assert _strict(legacy, None).errors == ["state 'in_progress' requires an approval line and none is present"]


def test_lifecycle_mandate_line_satisfies_approved(tmp_path: Path) -> None:
    ticket = tmp_path / "t.md"
    ticket.write_text(_ticket(("a/b.py",)), encoding="utf-8")
    assert vtl.main([str(ticket)]) == 0
    ticket.write_text(_ticket(("a/b.py",), extra="Approved: operator @ 2026-12-01T10:00:00+01:00"), encoding="utf-8")
    assert vtl.main([str(ticket)]) == 1
    ticket.write_text(_ticket(("a/b.py",)).replace("M-001.yaml", "M-1.yaml"), encoding="utf-8")
    assert vtl.main([str(ticket)]) == 1
    ticket.write_text("# T\n\n## Lifecycle state\n\nin_progress\n", encoding="utf-8")
    assert vtl.main([str(ticket)]) == 1  # legacy: still needs Approved:


# --- T8: legacy paths unchanged -------------------------------------------------------------------------------------


def test_t8_legacy_ticket_does_not_take_the_mandate_branch() -> None:
    legacy = (
        "Approved: operator @ 2026-12-01T10:00:00+01:00\nImplementer session: x\n## Lifecycle state\n\nin_progress\n"
    )
    assert not md.has_mandate_line(legacy)
    assert "Mandate:" in am.TICKET_FIELD_PREFIXES
    assert "scripts/governance/mandate.py" in am.SELF_CHECK_FILES


def test_new_legacy_approved_ticket_without_mandate_needs_operator(tmp_path: Path) -> None:
    # Addendum: a ticket new in the PR cannot start on the legacy approval path; an existing one keeps only the
    # approval block it already has on the base (T-IGX-177-A review, test_agent_merge_guard.py).
    approved = (
        "Approved: operator-delegate @ 2026-12-01T10:00:00+01:00\n"
        "Delegation: docs/project/maintainers/qualification/x.md@" + "c" * 40 + "\n"
        f"Delegate session: {OTHER}\n"
    )
    verdict, _ = _scenario(tmp_path, extra=approved, legacy=True)
    assert verdict.code == am.EXIT_HUMAN
    assert "C1: new package without a mandate: Operator merge or a valid mandate" in verdict.errors


# --- CI ticket-governance (verify_ticket_approvals --since): new tickets need a mandate ------------------------------

LONG_MANDATE = MANDATE.replace('valid_until: "2026-12-31"', 'valid_until: "2099-12-31"')


def _since(
    tmp_path: Path, ticket_text: str, *, base_files: dict[str, str] | None = None, trusted: bool = True
) -> list[ta.TicketResult]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "development")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")
    _write(repo, {"README.md": "base\n", MANDATE_REL: LONG_MANDATE, **(base_files or {})})
    if trusted:
        _git(repo, "update-ref", vta.TRUSTED_REF, "HEAD")
    _git(repo, "checkout", "-q", "-b", BRANCH)
    _write(repo, {TICKET: ticket_text})
    return vta.run_since(ta.Git(repo), "development")


def test_ci_new_mandate_ticket_passes(tmp_path: Path) -> None:
    results = _since(tmp_path, _ticket(("applications/sample/app.py",)))
    assert [r.ok for r in results] == [True], [r.errors for r in results]


def test_ci_new_ticket_with_legacy_approval_fails(tmp_path: Path) -> None:
    approved = _ticket(("a/b.py",), extra="Approved: operator @ 2026-12-01T10:00:00+01:00", legacy=True)
    (res,) = _since(tmp_path, approved)
    assert not res.ok and "new ticket without 'Mandate:'" in res.errors[0]


def test_ci_new_post_plan_ticket_without_mandate_fails(tmp_path: Path) -> None:
    (res,) = _since(tmp_path, _ticket(("a/b.py",), legacy=True))
    assert not res.ok and "new ticket without 'Mandate:'" in res.errors[0]


def test_ci_new_pre_plan_record_without_mandate_authorizes_nothing_but_passes(tmp_path: Path) -> None:
    (res,) = _since(tmp_path, "# T-IGX-900-A\n\n## Lifecycle state\n\nplan_pending\n")
    assert res.ok


def test_ci_existing_legacy_ticket_without_approval_cannot_advance(tmp_path: Path) -> None:
    base = {TICKET: "# T-IGX-900-A\n\n## Lifecycle state\n\nplan_pending\n"}
    (res,) = _since(tmp_path, "# T-IGX-900-A\n\n## Lifecycle state\n\nin_progress\n", base_files=base)
    assert not res.ok and "requires an approval line" in res.errors[0]


def test_ci_existing_ticket_cannot_gain_a_new_approval(tmp_path: Path) -> None:
    # T-IGX-177-A review: no per-package approval route besides the mandate, also for existing tickets.
    base = {TICKET: "# T-IGX-900-A\n\n## Lifecycle state\n\nplan_pending\n"}
    approved = "# T-IGX-900-A\n\nApproved: operator @ 2026-12-01T10:00:00+01:00\n\n## Lifecycle state\n\nin_progress\n"
    (res,) = _since(tmp_path, approved, base_files=base)
    assert not res.ok and "new per-package approval" in res.errors[0]


def test_ci_existing_ticket_keeps_its_base_approval_block(tmp_path: Path) -> None:
    approved = "# T-IGX-900-A\n\nApproved: operator @ 2026-12-01T10:00:00+01:00\n\n## Lifecycle state\n\n"
    (res,) = _since(tmp_path, approved + "in_progress\n", base_files={TICKET: approved + "plan_pending\n"})
    assert not any("new per-package approval" in e for e in res.errors), res.errors


def test_ci_mandate_ticket_cannot_drop_its_mandate_for_an_approval(tmp_path: Path) -> None:
    switched = _ticket(("a/b.py",)).replace(
        "Mandate: governance/mandates/M-001.yaml", "Approved: operator @ 2026-12-01T10:00:00+01:00"
    )
    (res,) = _since(tmp_path, switched, base_files={TICKET: _ticket(("a/b.py",))})
    assert not res.ok and "no approval block replaces it" in res.errors[0]


def test_ci_mandates_are_read_only_at_the_trusted_ref(tmp_path: Path) -> None:
    # T-IGX-177-A review: without origin/development the mandate cannot be read (fail closed, no merge-base).
    (res,) = _since(tmp_path, _ticket(("applications/sample/app.py",)), trusted=False)
    assert not res.ok


def test_malformed_mandate_line_is_an_error_not_an_exemption(tmp_path: Path) -> None:
    from scripts.governance import verify_plan_approval as vpa

    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n", encoding="utf-8")
    ticket = tmp_path / "t.md"
    ticket.write_text(_ticket(("a/b.py",)).replace("M-001.yaml", "M-1.yaml"), encoding="utf-8")
    assert vpa.main([str(ticket), "--plan", str(plan)]) == 1
    assert vtl.main([str(ticket), "--plan", str(plan)]) == 1


def test_excluded_paths_accept_exact_files_allowed_paths_do_not() -> None:
    exact = MANDATE.replace("  - applications/sample/secrets/", "  - applications/sample/config.py")
    mandate, errors = md.parse_mandate(exact, "M-001")
    assert errors == [] and mandate is not None
    assert not md.path_in_mandate(mandate, "applications/sample/config.py")
    assert md.path_in_mandate(mandate, "applications/sample/app.py")
    allowed = MANDATE.replace("  - applications/sample/\n", "  - applications/sample/app.py\n", 1)
    assert md.parse_mandate(allowed, "M-001")[1]


def test_plan_approval_verifier_exempts_mandate_tickets(tmp_path: Path) -> None:
    from scripts.governance import verify_plan_approval as vpa

    plan = tmp_path / "plan.md"
    plan.write_text("# plan\n", encoding="utf-8")
    ticket = tmp_path / "t.md"
    ticket.write_text(_ticket(("a/b.py",)), encoding="utf-8")
    assert vpa.main([str(ticket), "--plan", str(plan)]) == 0
    ticket.write_text(_ticket(("a/b.py",), extra="Approved: operator @ 2026-12-01T10:00:00+01:00"), encoding="utf-8")
    assert vpa.main([str(ticket), "--plan", str(plan)]) == 1
    ticket.write_text("# T\n\n## Lifecycle state\n\nin_progress\n", encoding="utf-8")
    assert vpa.main([str(ticket), "--plan", str(plan)]) == 1  # legacy: digest still required
