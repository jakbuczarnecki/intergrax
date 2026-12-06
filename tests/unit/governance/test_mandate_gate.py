"""Mandate-level authorization (T-IGX-177-A, T-IGX-178-A): shared mandate contract, merge guard, CI approval and
lifecycle gates; T-IGX-178-A adds source reachability, migration, implementer handover and ``History: preserve``.

Merge-guard behaviour runs ``agent_merge.evaluate`` against real git objects in a tmp repository whose
``refs/remotes/origin/development`` is the trusted base; only ``gh``/``ls-remote``/``fetch`` are answered locally.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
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
NEXT = "local_44444444-4444-4444-8444-444444444444"
REQ_REL = "docs/product/requirements.md"
POLICY_DOC = "governance/resource_policy.md"
REQ_SHA = "__REQ_SHA__"  # replaced by the base commit that holds REQ_REL (T-IGX-178-A: version = full commit sha)
FAKE_SHA = "a" * 40

MANDATE = """schema: intergrax.mandate.v1
id: M-001
requirements:
  - path: docs/product/requirements.md
    version: __REQ_SHA__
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


def _ticket(
    write_set: Sequence[str], *, extra: str = "", review: str = "", legacy: bool = False, impl: str = IMPL
) -> str:
    items = "\n".join(f"- `{p}`" for p in write_set)
    mandate = "" if legacy else f"Mandate: {MANDATE_REL}\n"
    return (
        "# T-IGX-900-A - sample package\n\n"
        f"{mandate}Implementer session: {impl}\n{extra}\n"
        f"## Lifecycle state\n\nin_progress\n\n## Write set\n\n{items}\n\n## Review\n\n{review}"
    )


def _fixed(text: str, sha: str = FAKE_SHA) -> str:
    return text.replace(REQ_SHA, sha)


def _trusted(files: dict[str, str]) -> md.TrustedRef:
    """In-memory trusted ref: every rev shows ``files``; every sha is an ancestor."""
    return md.TrustedRef("BASE", lambda _rev, path: files.get(path), lambda _a, _d: True)


SOURCES = {REQ_REL: "# Requirements\n", POLICY_DOC: "# Resource policy\n"}


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)  # noqa: S603,S607
    return done.stdout.strip()


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "c")


def _seed(repo: Path, files: dict[str, str], *, sources: dict[str, str] | None = None) -> str:
    """Base history: a first commit with the requirement and policy sources, then ``files`` with ``__REQ_SHA__``
    replaced by that first commit (the requirement version). Returns the version sha."""
    _write(repo, {"README.md": "base\n", **(SOURCES if sources is None else sources)})
    version = _git(repo, "rev-parse", "HEAD")
    _write(repo, {rel: text.replace(REQ_SHA, version) for rel, text in files.items()})
    return version


class GitRunner:
    def __init__(self, repo: Path, head: str, merge_commit: str = "") -> None:
        self.repo, self.head, self.merge_commit = repo, head, merge_commit

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        if cmd[:3] == ["gh", "pr", "view"] and "mergeCommit" in cmd:
            return 0, f'{{"mergeCommit": {{"oid": "{self.merge_commit}"}}}}', ""
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, f"{self.head}\trefs/heads/{BRANCH}\n", ""
        if cmd[:2] == ["git", "fetch"]:
            return 0, "", ""
        if cmd[0] == "git":
            done = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True, check=False)  # noqa: S603
            return done.returncode, done.stdout, done.stderr
        raise AssertionError(f"unexpected command {cmd}")


POLICY = am.load_policy((REPO / am.POLICY_REL).read_text(encoding="utf-8"))


def _init(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "development")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")
    return repo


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
    impl: str = IMPL,
    base_ticket: str | None = None,
    sources: dict[str, str] | None = None,
    head_ticket: Callable[[str], str] | None = None,
) -> tuple[am.Verdict, str]:
    repo = _init(tmp_path)
    base = {MANDATE_REL: MANDATE} if base_files is None else dict(base_files)
    if base_ticket is not None:
        base[TICKET] = base_ticket
    _seed(repo, base, sources=sources)
    _git(repo, "update-ref", am.BASE_REF, "HEAD")
    _git(repo, "checkout", "-q", "-b", BRANCH)
    work = {"applications/sample/app.py": "print('x')\n"} if changes is None else changes

    def ticket(review: str) -> str:
        if head_ticket is not None:
            return head_ticket(review)
        return _ticket(write_set, extra=extra, review=review, legacy=legacy, impl=impl)

    _write(repo, {**work, TICKET: ticket(""), **(head_files or {})})
    reviewed = _git(repo, "rev-parse", "HEAD")
    _write(repo, {TICKET: ticket(f"Review: PASS @ {reviewed}\nReviewer session: {reviewer}\n")})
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
    # T-IGX-178-A: a write-set item outside the mandate is already refused at C1 (the ticket itself is invalid).
    assert verdict.code == am.EXIT_HUMAN and any(e.startswith(("C8", "C1: write set")) for e in verdict.errors)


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
    mandate, errors = md.parse_mandate(_fixed(MANDATE), "M-001")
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
    assert _strict(text, _trusted({MANDATE_REL: _fixed(MANDATE), **SOURCES})).ok
    assert not _strict(text, _trusted({})).ok  # not on the trusted ref
    assert not _strict(text, None).ok  # no trusted reader: fail closed
    expired = _fixed(MANDATE).replace('valid_until: "2026-12-31"', 'valid_until: "2026-12-01"')
    assert not _strict(text, _trusted({MANDATE_REL: expired, **SOURCES})).ok
    both = _ticket(("a/b.py",), extra="Approved: operator @ 2026-12-01T10:00:00+01:00")
    assert any("ambiguous" in e for e in _strict(both, _trusted({MANDATE_REL: _fixed(MANDATE), **SOURCES})).errors)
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
    repo = _init(tmp_path)
    _seed(repo, {MANDATE_REL: LONG_MANDATE, **(base_files or {})})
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
    exact = _fixed(MANDATE).replace("  - applications/sample/secrets/", "  - applications/sample/config.py")
    mandate, errors = md.parse_mandate(exact, "M-001")
    assert errors == [] and mandate is not None
    assert not md.path_in_mandate(mandate, "applications/sample/config.py")
    assert md.path_in_mandate(mandate, "applications/sample/app.py")
    allowed = _fixed(MANDATE).replace("  - applications/sample/\n", "  - applications/sample/app.py\n", 1)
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


# --- T-IGX-178-A item 4: requirement sources and budget policy are reachable at the trusted ref --------------------


def test_version_must_be_a_full_commit_sha() -> None:
    errors = md.parse_mandate(MANDATE.replace(REQ_SHA, '"1.0"'), "M-001")[1]
    assert any("40-hex" in e for e in errors)
    assert md.parse_mandate(_fixed(MANDATE), "M-001")[1] == []


@pytest.mark.parametrize(
    ("sources", "base_extra", "fragment"),
    [
        ({POLICY_DOC: "p\n"}, {}, "does not exist at the trusted ref"),  # requirement path missing
        ({REQ_REL: "r\n"}, {}, "budget.policy"),  # budget policy missing
        (None, {"MANDATE_SHA": "b" * 40}, "not an ancestor"),  # version not in the base history
        ({POLICY_DOC: "p\n"}, {REQ_REL: "r\n"}, "does not exist at its version"),  # added after the version
    ],
)
def test_unreachable_sources_need_operator(
    tmp_path: Path, sources: dict[str, str] | None, base_extra: dict[str, str], fragment: str
) -> None:
    mandate = MANDATE.replace(REQ_SHA, base_extra.pop("MANDATE_SHA")) if "MANDATE_SHA" in base_extra else MANDATE
    verdict, _ = _scenario(tmp_path, base_files={MANDATE_REL: mandate, **base_extra}, sources=sources)
    assert verdict.code == am.EXIT_HUMAN and any(fragment in e for e in verdict.errors), verdict.errors


def test_strict_gate_checks_sources_and_write_set_coverage() -> None:
    files = {MANDATE_REL: _fixed(MANDATE), **SOURCES}
    no_policy = {MANDATE_REL: _fixed(MANDATE), REQ_REL: "r\n"}
    assert any(
        "budget.policy" in e for e in _strict(_ticket(("applications/sample/app.py",)), _trusted(no_policy)).errors
    )
    outside = _strict(_ticket(("applications/other/x.py",)), _trusted(files))
    assert any("outside mandate" in e for e in outside.errors)


# --- T-IGX-178-A item 2: migration of a base ticket to a mandate ----------------------------------------------------

LEGACY_BLOCK = (
    "Approved: operator-delegate @ 2026-12-01T10:00:00+01:00\n"
    "Delegation: docs/project/maintainers/qualification/x.md@" + "c" * 40 + "\n"
    f"Delegate session: {OTHER}\n"
)


def test_base_legacy_ticket_may_migrate_to_a_mandate(tmp_path: Path) -> None:
    base_ticket = _ticket(("applications/sample/app.py",), extra=LEGACY_BLOCK, legacy=True)
    verdict, method = _scenario(tmp_path, base_ticket=base_ticket)
    assert verdict.code == am.EXIT_OK, verdict.errors
    assert method == "squash"


def test_migration_keeping_the_delegation_lines_is_ambiguous(tmp_path: Path) -> None:
    base_ticket = _ticket(("applications/sample/app.py",), extra=LEGACY_BLOCK, legacy=True)
    delegation = "".join(LEGACY_BLOCK.splitlines(keepends=True)[1:])
    verdict, _ = _scenario(tmp_path, base_ticket=base_ticket, extra=delegation)
    assert verdict.code == am.EXIT_HUMAN and any("ambiguous" in e for e in verdict.errors), verdict.errors


def test_migration_needs_write_set_inside_the_mandate(tmp_path: Path) -> None:
    base_ticket = _ticket(("applications/other/x.py",), extra=LEGACY_BLOCK, legacy=True)
    verdict, _ = _scenario(
        tmp_path,
        base_ticket=base_ticket,
        write_set=("applications/other/x.py",),
        changes={"applications/other/x.py": "x\n"},
    )
    assert verdict.code == am.EXIT_HUMAN and any("outside mandate" in e for e in verdict.errors), verdict.errors


def test_base_mandate_line_cannot_change(tmp_path: Path) -> None:
    other = _fixed(MANDATE).replace("id: M-001", "id: M-002")
    base_ticket = _ticket(("applications/sample/app.py",)).replace("M-001", "M-002")
    verdict, _ = _scenario(
        tmp_path, base_files={MANDATE_REL: MANDATE, "governance/mandates/M-002.yaml": other}, base_ticket=base_ticket
    )
    assert any(e.startswith("C1: 'Mandate:' differs") for e in verdict.errors), verdict.errors


def test_ci_migration_passes_and_mandate_cannot_change(tmp_path: Path) -> None:
    base = {TICKET: _ticket(("applications/sample/app.py",), extra=LEGACY_BLOCK, legacy=True)}
    (res,) = _since(tmp_path / "a", _ticket(("applications/sample/app.py",)), base_files=base)
    assert res.ok, res.errors
    changed = _ticket(("applications/sample/app.py",)).replace("M-001", "M-002")
    (res,) = _since(tmp_path / "b", changed, base_files={TICKET: _ticket(("applications/sample/app.py",))})
    assert not res.ok and "may not change" in res.errors[0]


# --- T-IGX-178-A item 2: implementer handover; C4/C5 against every implementer --------------------------------------

HANDOVER = f"Previous implementer sessions: {IMPL}"


def test_recorded_handover_passes(tmp_path: Path) -> None:
    verdict, _ = _scenario(tmp_path, base_ticket=_ticket(("applications/sample/app.py",)), impl=NEXT, extra=HANDOVER)
    assert verdict.code == am.EXIT_OK, verdict.errors


def test_unrecorded_handover_fails(tmp_path: Path) -> None:
    verdict, _ = _scenario(tmp_path, base_ticket=_ticket(("applications/sample/app.py",)), impl=NEXT)
    assert verdict.code == am.EXIT_HUMAN
    assert any(e.startswith("C1: 'Implementer session:' differs") for e in verdict.errors), verdict.errors


@pytest.mark.parametrize(("reviewer", "session", "prefix"), [(IMPL, OTHER, "C4"), (REVIEWER, IMPL, "C5")])
def test_previous_implementer_may_neither_review_nor_merge(
    tmp_path: Path, reviewer: str, session: str, prefix: str
) -> None:
    verdict, _ = _scenario(
        tmp_path,
        base_ticket=_ticket(("applications/sample/app.py",)),
        impl=NEXT,
        extra=HANDOVER,
        reviewer=reviewer,
        session=session,
    )
    assert any(e.startswith(prefix) and "implementer" in e for e in verdict.errors), verdict.errors


def test_handover_rules() -> None:
    base = _ticket(("a/b.py",))
    assert ta.handover_error(base, base) is None
    assert ta.handover_error(base, _ticket(("a/b.py",), impl=NEXT, extra=HANDOVER)) is None
    assert ta.handover_error(base, _ticket(("a/b.py",), impl=NEXT))
    back = _ticket(("a/b.py",), impl=IMPL, extra=f"Previous implementer sessions: {IMPL}, {NEXT}")
    second = _ticket(("a/b.py",), impl=NEXT, extra=HANDOVER)
    assert "earlier implementer" in (ta.handover_error(second, back) or "")
    assert ta.all_implementer_sessions(base, second) == {IMPL, NEXT}


def test_ci_handover_must_be_recorded(tmp_path: Path) -> None:
    base = {TICKET: _ticket(("applications/sample/app.py",))}
    (res,) = _since(
        tmp_path / "a", _ticket(("applications/sample/app.py",), impl=NEXT, extra=HANDOVER), base_files=base
    )
    assert res.ok, res.errors
    (res,) = _since(tmp_path / "b", _ticket(("applications/sample/app.py",), impl=NEXT), base_files=base)
    assert not res.ok and "handover" in res.errors[0]


# --- T-IGX-178-A item 3: C7 squash by default, merge with History: preserve ------------------------------------------


def test_history_preserve_merges_and_other_values_fail(tmp_path: Path) -> None:
    verdict, method = _scenario(tmp_path / "a", extra="History: preserve")
    assert verdict.code == am.EXIT_OK and method == "merge", verdict.errors
    verdict, method = _scenario(tmp_path / "b", extra="History: keep")
    assert method == "squash" and any("History:" in e for e in verdict.errors), verdict.errors
    assert md.history_mode("x\n") == ("squash", None)


@pytest.mark.parametrize("method", ["squash", "merge"])
def test_both_merge_methods_verify_on_a_real_repository(tmp_path: Path, method: str) -> None:
    repo = _init(tmp_path)
    _seed(repo, {MANDATE_REL: MANDATE})
    _git(repo, "update-ref", am.BASE_REF, "HEAD")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", BRANCH)
    _write(repo, {"applications/sample/app.py": "print('x')\n"})
    _write(repo, {"applications/sample/app.py": "print('y')\n"})
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "development")
    if method == "merge":
        _git(repo, "merge", "-q", "--no-ff", "-m", "m", BRANCH)
    else:
        _git(repo, "merge", "-q", "--squash", BRANCH)
        _git(repo, "commit", "-q", "-m", "s")
    target = _git(repo, "rev-parse", "HEAD")
    run = GitRunner(repo, head, merge_commit=target)
    assert am.verify_merge_commit(run, 7, method, base, head) == []
    wrong = "squash" if method == "merge" else "merge"
    assert am.verify_merge_commit(run, 7, wrong, base, head)
    cmd = am.merge_command({"number": 7, "title": "t"}, am.Verdict(head=head, ticket=TICKET), method)
    assert f"--{method}" in cmd and f"Ref: {TICKET}" in cmd[-1]


# --- T-IGX-178-A review round: History only outside Review/Lifecycle; implementers across the PR history -----------


def test_history_line_inside_review_is_ignored(tmp_path: Path) -> None:
    items = ("applications/sample/app.py",)
    verdict, method = _scenario(tmp_path, head_ticket=lambda review: _ticket(items, review=review + "History: keep\n"))
    assert verdict.code == am.EXIT_OK and method == "squash", verdict.errors
    assert md.history_mode(_ticket(items, review="History: preserve\n")) == ("squash", None)
    assert md.history_mode(_ticket(items, extra="History: preserve")) == ("merge", None)


def test_implementer_renamed_inside_the_pr_still_counts(tmp_path: Path) -> None:
    repo = _init(tmp_path)
    _seed(repo, {MANDATE_REL: MANDATE})
    _git(repo, "update-ref", am.BASE_REF, "HEAD")
    _git(repo, "checkout", "-q", "-b", BRANCH)
    _write(repo, {"applications/sample/app.py": "x\n", TICKET: _ticket(("applications/sample/app.py",), impl=OTHER)})
    _write(repo, {TICKET: _ticket(("applications/sample/app.py",), impl=NEXT)})
    head = _git(repo, "rev-parse", "HEAD")
    run = GitRunner(repo, head)
    assert am.history_implementers(run, head, TICKET) == {OTHER, NEXT}
    text = _ticket(
        ("applications/sample/app.py",), impl=NEXT, review=f"Review: PASS @ {head}\nReviewer session: {OTHER}\n"
    )
    verdict = am.Verdict()
    implementers = ta.all_implementer_sessions(text) | am.history_implementers(run, head, TICKET)
    am.check_review(run, head, TICKET, text, implementers, REVIEWER, verdict, mandate=True)
    assert any(e.startswith("C4: reviewer session equals the implementer") for e in verdict.errors), verdict.errors


def test_ci_legacy_ticket_cannot_hand_over() -> None:
    base = _ticket(("a/b.py",), legacy=True)
    moved = _ticket(("a/b.py",), legacy=True, impl=NEXT, extra=HANDOVER)
    assert "migrate the ticket to a mandate" in (vta.implementer_change_error(base, moved) or "")
    assert vta.implementer_change_error(base, _ticket(("a/b.py",), impl=NEXT, extra=HANDOVER)) is None
