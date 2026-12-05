# © Artur Czarnecki. All rights reserved.
"""Guarded agent merge of a PR into ``development`` (T-IGX-145-A, T-IGX-152-A).

An agent merges only through ``igx_gov merge``; ``gh pr merge`` stays denied in the harness. Every condition below
must hold, otherwise nothing is merged:

- C1 the ``Ref:`` ticket at the head SHA is approved: plan digest matches, valid approval block, state post-plan; a
  delegation is valid only when its record ``@sha`` is an ancestor of the fetched ``origin/development`` and the
  record at that sha names the ticket (``record_names_ticket``);
- C2 the PR head equals the SHA the agent pushed (local expectation and ``origin`` ref), merge pins it with
  ``--match-head-commit``;
- C3 every required check is green on that head SHA and no check is pending; a failed ``governance-fast`` passes only
  through an ``expected_red`` entry of the base policy that equals the failing JUnit node IDs of the exact head SHA
  and has not expired;
- C4 the ticket ``## Review`` records ``Review: PASS @ <sha>`` from a session other than the implementer, for the head
  or for an ancestor whose later commits touch only the ticket file;
- C5 the merging session is neither the implementer nor the reviewer;
- C6 not a draft, mergeable, clean merge state, base ``development``, head contains the fetched base tip (up to date,
  else BLOCK_PUBLICATION: update the branch);
- C7 ``--merge`` when the ticket is named in ``AF_EXECUTION_AUTHORIZATION_RECORD.md`` at ``origin/development``,
  ``--squash`` otherwise; both bodies end with the ``Ref:`` trailer; never ``--admin`` or ``--auto``;
- C8 default deny: every changed path (old and new side of a rename, case-folded) must match ``agent_mergeable`` and
  no ``never_agent_mergeable`` / ``protected_paths`` entry, and no other ticket's approval or review fields change;
  else exit 3 (human merge). The changed paths are the union of ``gh pr view`` files (capped at 100) and
  ``git diff --name-only origin/development...<head>``; an unresolvable head or incomplete list fails closed.

Before evaluating, a self-check compares the working-copy blobs of the merge-control files with ``origin/development``
(exit 3 on any difference). After the merge the merge commit is verified: merge parents (base, head), squash parent
base, tree equal to the head tree; a mismatch is STOP_EXECUTION (exit 3, escalate). These are local controls.

The policy is read from the freshly fetched ``origin/development``, never from the working tree. File Exchange PRs
(one SPEC.md or REPORT.md under ``coordination/``, D-4) skip C1/C4/C5 and need the File Exchange check plus the role
match: a SPEC PR body names ``Architect session: <merging session>``; a REPORT receipt names the merging session as
``executor_session`` and a different ``verifier.session_id``. Exit codes: 0 ok, 2 condition failed, 3 human merge
required or STOP_EXECUTION, 125 tool failure.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET  # noqa: S405 - JUnit from our own CI artifact
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from scripts.governance.plan_digest import digest_text
from scripts.governance.ticket_approval import (
    POST_PLAN_STATES,
    implementer_session,
    parse_approval_block,
    parse_state,
    record_names_ticket,
)

REPO = Path(__file__).resolve().parents[2]
POLICY_REL = "governance/merge_policy/protected_paths.yaml"
BASE_BRANCH = "development"
BASE_REF = f"refs/remotes/origin/{BASE_BRANCH}"

EXIT_OK = 0
EXIT_FAIL = 2
EXIT_HUMAN = 3
EXIT_TOOL = 125

AUTH_RECORD_REL = "docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md"
# Merge-control files whose working-copy blob must equal origin/development (self-check; same list in the bash guard).
SELF_CHECK_FILES = (
    "scripts/governance/agent_merge.py",
    "scripts/governance/ticket_approval.py",
    "scripts/governance/plan_digest.py",
    "scripts/governance/verify_plan_approval.py",
    "scripts/governance/verify_ticket_lifecycle.py",
    "scripts/hooks/igx_bash_guard.py",
    "scripts/hooks/igx_hooklib.py",
    "governance/merge_policy/protected_paths.yaml",
    "governance/agent-control-plane/role_registry.yaml",
)
SELF_CHECK_DIR = "scripts/governance/igx_gov"
EXPECTED_RED_CHECK = "Regression gate / governance-fast"
EXPECTED_RED_WORKFLOW = "unit-tests.yml"
ARTIFACT_RE = re.compile(r"^governance-fast-[0-9a-f]{40}-([0-9]+)-([0-9]+)$")
TICKET_PATH_RE = re.compile(r"^governance/tickets/t-igx-[0-9]{3}-[a-z]\.md$")
TICKET_FIELD_PREFIXES = ("Approved:", "Delegation:", "Delegate session:", "Implementer session:")

SESSION_RE = re.compile(r"^(?:local|cloud|remote)_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
REF_RE = re.compile(r"^Ref:\s*(governance/tickets/T-IGX-[0-9]{3}-[A-Z]\.md)\s*$", re.MULTILINE)
PLAN_RE = re.compile(r"^Plan:\s*(\S+)\s*$", re.MULTILINE)
DIGEST_RE = re.compile(r"^Plan digest:\s*([0-9a-f]{64})\s*$", re.MULTILINE | re.IGNORECASE)
REVIEW_RE = re.compile(r"^Review:\s*PASS\s*@\s*([0-9a-f]{40})\s*$", re.MULTILINE)
REVIEWER_RE = re.compile(r"^Reviewer session:\s*(\S+)\s*$", re.MULTILINE)
REVIEW_SECTION_RE = re.compile(r"^##\s+Review\s*$(.*?)(?=^##\s|\Z)", re.MULTILINE | re.DOTALL)
ARCHITECT_RE = re.compile(r"^Architect session:\s*(\S+)\s*$", re.MULTILINE)
RECEIPT_RE = re.compile(r"<!-- FILE_EXCHANGE_RECEIPT -->\s*```json\s*(.*?)\s*```", re.DOTALL)

GREEN = frozenset({"SUCCESS", "SKIPPED", "NEUTRAL"})
PR_FIELDS = (
    "number,headRefOid,headRefName,baseRefName,isDraft,mergeable,mergeStateStatus,title,body,files,changedFiles,"
    "statusCheckRollup"
)

Runner = Callable[[Sequence[str]], "tuple[int, str, str]"]


class ToolError(RuntimeError):
    """A git or gh call failed; the guard cannot decide."""


def default_runner(cmd: Sequence[str]) -> tuple[int, str, str]:
    done = subprocess.run(  # noqa: S603
        list(cmd), cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=False
    )
    return done.returncode, done.stdout, done.stderr


def _call(run: Runner, *cmd: str) -> str:
    code, out, err = run(cmd)
    if code != 0:
        raise ToolError(f"{' '.join(cmd[:4])} ... failed ({code}): {err.strip()[:300]}")
    return out


@dataclass(frozen=True)
class Policy:
    base_branch: str
    protected: tuple[str, ...]
    required_checks: tuple[str, ...]
    fx_prefix: str
    fx_required_checks: tuple[str, ...]
    mergeable: tuple[str, ...] = ()
    never: tuple[str, ...] = ()
    expected_red: tuple[dict[str, Any], ...] = ()


def load_policy(text: str) -> Policy:
    data = yaml.safe_load(text) or {}
    if data.get("schema") != "intergrax.agent_merge_policy.v1":
        raise ValueError("merge policy schema mismatch")
    fx = data.get("file_exchange") or {}
    protected = tuple(str(p) for p in data.get("protected_paths") or ())
    required = tuple(str(c) for c in data.get("required_checks") or ())
    mergeable = tuple(str(p) for p in data.get("agent_mergeable") or ())
    never = tuple(str(p) for p in data.get("never_agent_mergeable") or ())
    if not protected or not required or not mergeable:
        raise ValueError("merge policy needs protected_paths, required_checks and agent_mergeable")
    expected = data.get("expected_red") or []
    if not isinstance(expected, list) or not all(isinstance(e, dict) for e in expected):
        raise ValueError("merge policy expected_red must be a list of mappings")
    return Policy(
        base_branch=str(data.get("base_branch") or "development"),
        protected=protected,
        required_checks=required,
        fx_prefix=str(fx.get("path_prefix") or "coordination/"),
        fx_required_checks=tuple(str(c) for c in fx.get("required_checks") or ()),
        mergeable=mergeable,
        never=never,
        expected_red=tuple(expected),
    )


def is_protected(path: str, patterns: Sequence[str]) -> bool:
    # Case-insensitive: on a Windows checkout (core.ignorecase) `.Claude/settings.json` overwrites the real file.
    path = path.replace("\\", "/").casefold()
    for raw in patterns:
        pattern = raw.casefold()
        if pattern.endswith("/"):
            if path.startswith(pattern):
                return True
        elif path == pattern or fnmatch.fnmatchcase(path, pattern):
            return True
    return False


def is_agent_mergeable(path: str, policy: Policy) -> bool:
    """Default deny: allowlisted and hit by no ``never_agent_mergeable`` or ``protected_paths`` entry."""
    return (
        is_protected(path, policy.mergeable)
        and not is_protected(path, policy.never)
        and not is_protected(path, policy.protected)
    )


def is_file_exchange(files: Sequence[str], policy: Policy) -> bool:
    if len(files) != 1:
        return False
    only = files[0].replace("\\", "/")
    return only.startswith(policy.fx_prefix) and PurePosixPath(only).name in {"SPEC.md", "REPORT.md"}


def changed_paths(run: Runner, pr: dict[str, Any], head: str) -> list[str]:
    """Union of the (capped) PR file list and the git diff against the fetched base; fail closed."""
    if not SHA_RE.match(head):
        raise ToolError(f"PR head {head!r} is not a 40-hex SHA")
    code, _, err = run(("git", "rev-parse", "--verify", "--quiet", f"{head}^{{commit}}"))
    if code != 0:
        raise ToolError(f"PR head {head[:12]} does not resolve after the fetch: {err.strip()[:200]}")
    listed = [str(f.get("path")) for f in pr.get("files") or ()]
    diffed = _call(run, "git", "diff", "--name-only", "--no-renames", f"{BASE_REF}...{head}").splitlines()
    paths = sorted({p.replace("\\", "/") for p in [*listed, *diffed] if p})
    expected = pr.get("changedFiles")
    if isinstance(expected, int) and expected > len(paths):
        raise ToolError(f"PR reports {expected} changed files but only {len(paths)} were resolved")
    return paths


def check_file_exchange_role(
    run: Runner, head: str, path: str, pr: dict[str, Any], session: str, verdict: Verdict
) -> None:
    """D-4 role match: Architect publishes a SPEC, the Executor its own REPORT; the verifier never merges it."""
    if PurePosixPath(path).name == "SPEC.md":
        named = ARCHITECT_RE.findall(str(pr.get("body") or ""))
        if named != [session]:
            verdict.fail("FX: SPEC PR body needs exactly one 'Architect session: <merging session>' line")
        return
    blocks = RECEIPT_RE.findall(_show(run, head, path))
    try:
        receipt = json.loads(blocks[-1]) if len(blocks) == 1 else None
    except json.JSONDecodeError:
        receipt = None
    if not isinstance(receipt, dict):
        verdict.fail("FX: REPORT has no single parseable FILE_EXCHANGE_RECEIPT JSON block")
        return
    if receipt.get("executor_session") != session:
        verdict.fail("FX: merging session is not the REPORT executor_session (Executor publishes its own REPORT)")
    verifier = receipt.get("verifier")
    if isinstance(verifier, dict) and verifier.get("session_id") == session:
        verdict.fail("FX: merging session equals the REPORT verifier session")


def check_name(entry: dict[str, Any]) -> str:
    workflow = entry.get("workflowName") or ""
    name = entry.get("name") or entry.get("context") or ""
    return f"{workflow} / {name}" if workflow else name


def check_state(entry: dict[str, Any]) -> str:
    if entry.get("__typename") == "StatusContext" or ("state" in entry and "conclusion" not in entry):
        return str(entry.get("state") or "").upper()
    if (entry.get("status") or "COMPLETED").upper() != "COMPLETED":
        return "PENDING"
    return str(entry.get("conclusion") or "").upper()


def check_rollup(
    rollup: Sequence[dict[str, Any]],
    required: Sequence[str],
    red_ok: Callable[[str], str | None] | None = None,
) -> list[str]:
    """``red_ok(name)`` returns None when a FAILURE of ``name`` is an accepted expected-red, else the reason."""
    errors: list[str] = []
    seen: dict[str, str] = {}
    for entry in rollup:
        name, state = check_name(entry), check_state(entry)
        seen[name] = state
        if state in GREEN:
            continue
        reason = red_ok(name) if state == "FAILURE" and red_ok is not None else ""
        if reason is None:
            continue
        suffix = f" and not expected-red: {reason}" if reason else ""
        errors.append(f"C3: check '{name}' is {state or 'UNKNOWN'} on the head{suffix}")
    for name in required:
        if name not in seen:
            errors.append(f"C3: required check '{name}' has not run on the head")
    return errors


def node_id_to_junit(node_id: str) -> tuple[str, str]:
    """``tests/a/test_b.py::TestC::test_d[x]`` -> (``tests.a.test_b.TestC``, ``test_d[x]``) as pytest writes JUnit."""
    parts = node_id.split("::")
    module = parts[0].replace("\\", "/").removesuffix(".py").replace("/", ".")
    return ".".join([module, *parts[1:-1]]), parts[-1]


def junit_failures(xml_text: str) -> set[tuple[str, str]]:
    root = ET.fromstring(xml_text)  # noqa: S314
    failed: set[tuple[str, str]] = set()
    for case in root.iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            failed.add((str(case.get("classname") or ""), str(case.get("name") or "")))
    return failed


def fetch_head_junit(run: Runner, head: str) -> str:
    """JUnit of the ``Regression gate`` run whose ``head_sha`` is the PR head; raises ToolError when unavailable."""
    listing_cmd = ["gh", "run", "list", "--workflow", EXPECTED_RED_WORKFLOW, "--commit", head]
    listing_cmd += ["--json", "databaseId,headSha,attempt,createdAt", "--limit", "20"]
    runs = json.loads(_call(run, *listing_cmd) or "[]")
    runs = [r for r in runs if r.get("headSha") == head]
    if not runs:
        raise ToolError(f"no Regression gate run for head {head[:12]}")
    latest = max(runs, key=lambda r: str(r.get("createdAt") or ""))
    run_id, attempt = str(latest.get("databaseId")), str(latest.get("attempt") or 1)
    listing = json.loads(_call(run, "gh", "api", f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/artifacts") or "{}")
    names = [
        str(a.get("name"))
        for a in listing.get("artifacts") or ()
        if (m := ARTIFACT_RE.match(str(a.get("name") or ""))) and m.groups() == (run_id, attempt)
    ]
    if len(names) != 1:
        raise ToolError(f"run {run_id}: expected one governance-fast JUnit artifact, found {names}")
    with tempfile.TemporaryDirectory(prefix="igx-expected-red-") as tmp:
        _call(run, "gh", "run", "download", run_id, "--name", names[0], "--dir", tmp)
        junit = Path(tmp) / "junit.xml"
        if not junit.is_file():
            raise ToolError(f"artifact {names[0]} has no junit.xml")
        return junit.read_text(encoding="utf-8")


def expected_red_reason(run: Runner, policy: Policy, check: str, head: str, *, today: date | None = None) -> str | None:
    """None when the red ``check`` equals one live base-policy entry for the exact head JUnit, else the reason."""
    if check != EXPECTED_RED_CHECK:
        return "only governance-fast (JUnit) is eligible for expected-red"
    entries = [e for e in policy.expected_red if str(e.get("check")) == check]
    if not entries:
        return "no expected_red entry for this check in origin/development"
    try:
        failing = junit_failures(fetch_head_junit(run, head))
    except (ToolError, ET.ParseError, json.JSONDecodeError) as exc:
        return f"JUnit of the head is unavailable ({exc})"
    if not failing:
        return "JUnit of the head reports no failing node"
    now = today or datetime.now(UTC).date()
    reasons = []
    for entry in entries:
        try:
            expires = date.fromisoformat(str(entry.get("expires")))
        except ValueError:
            reasons.append("entry has no valid 'expires' date")
            continue
        if now > expires:
            reasons.append(f"entry expired on {expires.isoformat()}")
            continue
        if {node_id_to_junit(str(n)) for n in entry.get("node_ids") or ()} == failing:
            return None
        reasons.append("failing node IDs differ from the entry")
    return "; ".join(reasons)


@dataclass
class Verdict:
    code: int = EXIT_OK
    kind: str = "ticket"
    ticket: str | None = None
    head: str | None = None
    errors: list[str] = field(default_factory=list)

    def fail(self, message: str, code: int = EXIT_FAIL) -> None:
        self.errors.append(message)
        self.code = max(self.code, code)  # EXIT_HUMAN (3) outranks EXIT_FAIL (2)


def _show(run: Runner, sha: str, path: str) -> str:
    return _call(run, "git", "show", f"{sha}:{path}")


def ticket_id(ticket: str) -> str:
    return PurePosixPath(ticket).stem


def check_delegation(run: Runner, path: str, sha: str, ticket: str, verdict: Verdict) -> None:
    """The record ``@sha`` is an ancestor of the fetched base and the record at that sha names the ticket."""
    if not path or not SHA_RE.match(sha):
        verdict.fail("C1: delegation reference is not '<path>@<sha40>'")
        return
    code, _, _ = run(("git", "merge-base", "--is-ancestor", sha, BASE_REF))
    if code != 0:
        verdict.fail(f"C1: delegation record sha {sha[:12]} is not an ancestor of origin/{BASE_BRANCH}")
        return
    code, text, _ = run(("git", "show", f"{sha}:{path}"))
    if code != 0 or not record_names_ticket(text, ticket_id(ticket)):
        verdict.fail(f"C1: delegation record {path}@{sha[:12]} does not name {ticket_id(ticket)}")


def ticket_protected_fields(text: str) -> tuple[list[str], str]:
    """Approval/session lines and the whole ``## Review`` section of a ticket text."""
    text = text.replace("\r\n", "\n")
    lines = [ln.rstrip() for ln in text.split("\n") if ln.startswith(TICKET_FIELD_PREFIXES)]
    section = REVIEW_SECTION_RE.search(text)
    return lines, (section.group(1).strip() if section else "")


def check_other_tickets(run: Runner, files: Sequence[str], head: str, own: str | None, verdict: Verdict) -> None:
    """Approval-block rule: no PR changes another ticket's approval, session or review fields (exit 3)."""
    for path in files:
        norm = path.replace("\\", "/")
        if not TICKET_PATH_RE.match(norm.casefold()) or (own and norm.casefold() == own.casefold()):
            continue
        texts = []
        for rev in (BASE_REF, head):
            code, out, _ = run(("git", "show", f"{rev}:{norm}"))
            texts.append(ticket_protected_fields(out if code == 0 else ""))
        if texts[0] != texts[1]:
            verdict.fail(f"C8: approval or review fields of another ticket changed: {norm}", EXIT_HUMAN)


def check_ticket(run: Runner, head: str, ticket: str, session: str, verdict: Verdict) -> None:
    text = _show(run, head, ticket).replace("\r\n", "\n")
    state = parse_state(text)
    if state not in POST_PLAN_STATES:
        verdict.fail(f"C1: ticket state is {state!r}, not an approved state")
    digest = DIGEST_RE.search(text)
    plan = PLAN_RE.search(text)
    if not digest or not plan:
        verdict.fail("C1: ticket has no 'Plan digest:' or 'Plan:' line")
    else:
        actual = digest_text(_show(run, head, plan.group(1)))
        if actual != digest.group(1).lower():
            verdict.fail(f"C1: plan digest mismatch ({actual} != {digest.group(1)})")
    block, errors = parse_approval_block(text)
    for err in errors:
        verdict.fail(f"C1: {err}")
    if block is None and not errors:
        verdict.fail("C1: ticket has no 'Approved:' line")
    impl, impl_err = implementer_session(text)
    if impl_err:
        verdict.fail(f"C1: {impl_err}")
    if block is not None and block.kind == "delegate" and impl == block.delegate_session:
        verdict.fail("C1: delegate session equals the implementer session")
    if block is not None and block.kind == "delegate":
        check_delegation(run, block.delegation_path or "", block.delegation_sha or "", ticket, verdict)

    section = REVIEW_SECTION_RE.search(text)
    body = section.group(1) if section else ""
    reviews = REVIEW_RE.findall(body)
    reviewers = REVIEWER_RE.findall(body)
    if not reviews or not reviewers:
        verdict.fail("C4: ticket '## Review' has no 'Review: PASS @ <sha>' with 'Reviewer session:'")
        return
    reviewed, reviewer = reviews[-1], reviewers[-1]
    if not SESSION_RE.match(reviewer):
        verdict.fail("C4: 'Reviewer session:' is not a host session id")
    if impl and reviewer == impl:
        verdict.fail("C4: reviewer session equals the implementer session")
    if reviewer == session:
        verdict.fail("C5: merging session equals the reviewer session")
    if impl and session == impl:
        verdict.fail("C5: merging session equals the implementer session")
    if reviewed != head:
        code, _, _ = run(("git", "merge-base", "--is-ancestor", reviewed, head))
        if code != 0:
            verdict.fail(f"C4: reviewed commit {reviewed[:12]} is not an ancestor of the head")
            return
        changed = [
            p for p in _call(run, "git", "diff", "--name-only", "--no-renames", reviewed, head).splitlines() if p
        ]
        extra = [p for p in changed if p != ticket]
        if extra:
            verdict.fail(f"C4: commits after the reviewed {reviewed[:12]} change more than the ticket: {extra[:5]}")


def evaluate(
    run: Runner,
    policy: Policy,
    pr: dict[str, Any],
    *,
    expect_sha: str,
    session: str,
    allow_draft: bool = False,
    today: date | None = None,
) -> Verdict:
    verdict = Verdict(head=str(pr.get("headRefOid") or ""))
    head = verdict.head or ""
    files = changed_paths(run, pr, head)

    # C8 first, default deny: only allowlisted paths outside never_agent_mergeable are agent-merged.
    hits = [p for p in files if not is_agent_mergeable(p, policy)]
    if hits:
        verdict.fail(f"C8: paths outside agent_mergeable touched, Operator merge required: {hits[:8]}", EXIT_HUMAN)
        return verdict

    if not SESSION_RE.match(session):
        verdict.fail("C5: --session is not a host session id (local_/cloud_/remote_<uuid>)")
    if not SHA_RE.match(expect_sha):
        verdict.fail("C2: --expect-sha is not a 40-hex SHA")
    if head != expect_sha:
        verdict.fail(f"C2: PR head {head[:12]} differs from the pushed SHA {expect_sha[:12]}")
    branch = str(pr.get("headRefName") or "")
    remote = _call(run, "git", "ls-remote", "origin", f"refs/heads/{branch}").split()
    if not remote or remote[0] != head:
        verdict.fail(f"C2: origin/{branch} is {remote[0][:12] if remote else 'missing'}, not the PR head")

    if pr.get("baseRefName") != policy.base_branch:
        verdict.fail(f"C6: base is {pr.get('baseRefName')!r}, not {policy.base_branch!r}")
    if pr.get("isDraft") and not allow_draft:
        verdict.fail("C6: PR is a draft")
    if pr.get("mergeable") != "MERGEABLE":
        verdict.fail(f"C6: mergeable is {pr.get('mergeable')!r}")
    merge_state = str(pr.get("mergeStateStatus") or "")
    if merge_state not in {"CLEAN", "HAS_HOOKS"} and not (allow_draft and merge_state == "DRAFT"):
        verdict.fail(f"C6: merge state is {merge_state!r}, not CLEAN")
    # Up to date in code, not only by the ruleset: the head must contain the fetched base tip.
    code, _, err = run(("git", "merge-base", "--is-ancestor", BASE_REF, head))
    if code == 1:
        verdict.fail(
            f"C6: head is behind origin/{policy.base_branch}; BLOCK_PUBLICATION: update the branch and rerun the checks"
        )
    elif code != 0:
        raise ToolError(f"git merge-base --is-ancestor {BASE_REF} failed ({code}): {err.strip()[:200]}")

    rollup = pr.get("statusCheckRollup") or []
    if is_file_exchange(files, policy):
        verdict.kind = "file_exchange"
        for err in check_rollup(rollup, policy.fx_required_checks):
            verdict.fail(err)
        if not SESSION_RE.match(session):
            return verdict
        check_file_exchange_role(run, head, files[0], pr, session, verdict)
        return verdict

    def red_ok(name: str) -> str | None:
        return expected_red_reason(run, policy, name, head, today=today)

    for err in check_rollup(rollup, policy.required_checks, red_ok):
        verdict.fail(err)
    refs = sorted(set(REF_RE.findall(str(pr.get("body") or ""))))
    check_other_tickets(run, files, head, refs[0] if len(refs) == 1 else None, verdict)
    if len(refs) != 1:
        verdict.fail(f"C1: PR body needs exactly one 'Ref: governance/tickets/T-IGX-<NNN>-<L>.md' line, found {refs}")
        return verdict
    verdict.ticket = refs[0]
    if verdict.errors and any(e.startswith("C2") for e in verdict.errors):
        return verdict
    check_ticket(run, head, refs[0], session, verdict)
    return verdict


def merge_method(run: Runner, ticket: str | None) -> str:
    """C7: ``merge`` when the ticket is named in the authorization record at the fetched base, else ``squash``."""
    if not ticket:
        return "squash"
    code, text, _ = run(("git", "show", f"{BASE_REF}:{AUTH_RECORD_REL}"))
    return "merge" if code == 0 and record_names_ticket(text, ticket_id(ticket)) else "squash"


def merge_command(pr: dict[str, Any], verdict: Verdict, method: str = "squash") -> list[str]:
    number = str(pr["number"])
    subject = f"{pr.get('title') or 'PR'} (#{number})"
    if method == "merge":
        body = "Merged through igx_gov merge (T-IGX-152-A guard, authorization-record ticket)."
    else:
        body = "Squash-merged through igx_gov merge (T-IGX-145-A guard)."
    if verdict.ticket:
        body += f"\n\nRef: {verdict.ticket}"
    return [
        "gh", "pr", "merge", number, f"--{method}", "--match-head-commit", str(verdict.head),
        "--subject", subject, "--body", body,
    ]  # fmt: skip


def self_check(run: Runner, root: Path = REPO) -> list[str]:
    """Merge-control files whose working-copy blob differs from (or is missing on) ``origin/development``."""
    paths: set[str] = set(SELF_CHECK_FILES)
    paths.update(p.relative_to(root).as_posix() for p in (root / SELF_CHECK_DIR).glob("*.py"))
    code, listed, _ = run(("git", "ls-tree", "--name-only", f"{BASE_REF}:{SELF_CHECK_DIR}"))
    if code == 0:
        paths.update(f"{SELF_CHECK_DIR}/{n}" for n in listed.split() if n.endswith(".py"))
    differs = []
    for path in sorted(paths):
        local = run(("git", "hash-object", "--", path))
        base = run(("git", "rev-parse", "--verify", "--quiet", f"{BASE_REF}:{path}"))
        if local[0] != 0 or base[0] != 0 or local[1].strip() != base[1].strip():
            differs.append(path)
    return differs


def verify_merge_commit(run: Runner, number: int, method: str, base: str, head: str) -> list[str]:
    """Post-merge: parents (base, head) for a merge, (base) for a squash; tree equals the head tree."""
    _call(run, "git", "fetch", "--quiet", "origin", f"+refs/heads/{BASE_BRANCH}:{BASE_REF}")
    data = json.loads(_call(run, "gh", "pr", "view", str(number), "--json", "mergeCommit") or "{}")
    target = str((data.get("mergeCommit") or {}).get("oid") or "")
    if not SHA_RE.match(target):
        return [f"no merge commit recorded for PR {number}"]
    parents = _call(run, "git", "rev-list", "--parents", "-n", "1", target).split()[1:]
    expected = [base, head] if method == "merge" else [base]
    errors = []
    if parents != expected:
        errors.append(f"merge commit {target} parents {parents} != expected {expected}")
    trees = [_call(run, "git", "rev-parse", f"{sha}^{{tree}}").strip() for sha in (target, head)]
    if trees[0] != trees[1]:
        errors.append(f"merge commit {target} tree {trees[0][:12]} != head tree {trees[1][:12]}")
    return errors


def run_guard(
    action: str,
    number: int,
    *,
    expect_sha: str,
    session: str,
    dry_run: bool,
    run: Runner = default_runner,
    policy_text: str | None = None,
    today: date | None = None,
) -> int:
    try:
        pr = json.loads(_call(run, "gh", "pr", "view", str(number), "--json", PR_FIELDS))
        branch = str(pr.get("headRefName") or "")
        _call(run, "git", "fetch", "--quiet", "origin", f"+refs/heads/{BASE_BRANCH}:{BASE_REF}", f"refs/heads/{branch}")
        differs = self_check(run)
        if differs:
            print(f"[FAIL] self-check: working copy differs from origin/{BASE_BRANCH}: {differs[:8]}", file=sys.stderr)
            print(f"[HUMAN_MERGE_REQUIRED] PR {number}: not merged (modified merge controls)", file=sys.stderr)
            return EXIT_HUMAN
        base_sha = _call(run, "git", "rev-parse", "--verify", BASE_REF).strip()
        # The policy comes from the fetched base, never from a (possibly edited) working tree.
        policy = load_policy(policy_text if policy_text is not None else _show(run, BASE_REF, POLICY_REL))
        if policy.base_branch != BASE_BRANCH:
            raise ValueError(f"merge policy base_branch must be {BASE_BRANCH!r}")
        verdict = evaluate(
            run, policy, pr, expect_sha=expect_sha, session=session, allow_draft=action == "pr-ready", today=today
        )
        method = merge_method(run, verdict.ticket) if verdict.kind == "ticket" else "squash"
    except (ToolError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"[ERROR] igx_gov {action}: {exc}", file=sys.stderr)
        return EXIT_TOOL
    for err in verdict.errors:
        print(f"[FAIL] {err}", file=sys.stderr)
    if verdict.code != EXIT_OK:
        label = "HUMAN_MERGE_REQUIRED" if verdict.code == EXIT_HUMAN else "BLOCKED"
        print(f"[{label}] PR {number}: not {'merged' if action == 'merge' else 'marked ready'}", file=sys.stderr)
        return verdict.code
    if action == "pr-ready":
        cmd = ["gh", "pr", "ready", str(number)] if pr.get("isDraft") else []
    else:
        cmd = merge_command(pr, verdict, method)
    print(f"[OK] PR {number} ({verdict.kind}) passes C1-C8 at {verdict.head}")
    if dry_run or not cmd:
        print(f"[DRY-RUN] would run: {cmd}" if cmd else "[INFO] PR is already ready for review")
        return EXIT_OK
    code, out, err = run(cmd)
    print(out.strip())
    if code != 0:
        print(f"[ERROR] {' '.join(cmd[:4])} failed ({code}): {err.strip()[:300]}", file=sys.stderr)
        return EXIT_TOOL
    if action != "merge":
        return EXIT_OK
    try:
        problems = verify_merge_commit(run, number, method, base_sha, str(verdict.head))
    except (ToolError, json.JSONDecodeError) as exc:
        problems = [f"post-merge check failed: {exc}"]
    for problem in problems:
        print(f"[STOP_EXECUTION] {problem}", file=sys.stderr)
    return EXIT_HUMAN if problems else EXIT_OK


def main(argv: list[str] | None = None, *, action: str = "merge") -> int:
    parser = argparse.ArgumentParser(prog=f"igx_gov {action}", description=(__doc__ or "igx_gov merge").splitlines()[0])
    parser.add_argument("--pr", type=int, required=True, help="PR number")
    parser.add_argument("--expect-sha", required=True, help="the 40-hex SHA you pushed (git rev-parse HEAD)")
    parser.add_argument("--session", required=True, help="host session id of the merging session")
    parser.add_argument("--dry-run", action="store_true", help="check only, change nothing on GitHub")
    args = parser.parse_args(argv)
    return run_guard(action, args.pr, expect_sha=args.expect_sha, session=args.session, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
