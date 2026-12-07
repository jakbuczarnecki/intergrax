#!/usr/bin/env python3
"""Cursor-only candidate publication. No merge or certification operation.

The local checkout is not an authorization source. Read the per-wave record
from canonical development and the approved ticket from the immutable base.
Server-side permissions and Git hooks continue to apply.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from igx_integrator import (
    REPO,
    SHA,
    TICKET,
    Blocked,
    command,
    gh_api,
    list_pr_files,
    local_worktree,
    valid_path,
)

WAVE = re.compile(r"^[A-Z0-9][A-Z0-9-]{0,63}$")
WORKER = re.compile(r"^(?:ec-v[0-9]+|af2|feat|fix)/[A-Za-z0-9][A-Za-z0-9._/-]{0,100}$")
INTEGRATE = re.compile(r"^integrate/[A-Za-z0-9][A-Za-z0-9._/-]{0,100}$")
DEFAULT_TARGET = "development"
REFUSED_TARGETS = frozenset({"main", "master"})
_INTEGRATION_TARGET = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*){0,3}$")


def _target_allowed(target: object) -> bool:
    """development, or a non-protected integration branch named by the trusted Operator record."""
    if not isinstance(target, str) or target in REFUSED_TARGETS or not _INTEGRATION_TARGET.fullmatch(target):
        return False
    return ".." not in target and not target.endswith((".lock", "/", "."))


PLAN_DIGEST = re.compile(r"^[0-9a-f]{64}$")
OPERATOR_DECISION_ID = re.compile(r"^OD-[A-Z0-9][A-Z0-9-]*$")
_TICKET_PLAN_DIGEST = re.compile(r"^Plan digest:\s*([0-9a-f]{64})\s*$", re.MULTILINE | re.IGNORECASE)
_TICKET_APPROVED_DIGEST = re.compile(
    r"^Approved plan digest:\s*([0-9a-f]{64})\s*$",
    re.MULTILINE | re.IGNORECASE,
)
REMOTE = re.compile(
    r"^(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
    r"jakbuczarnecki/intergrax(?:\.git)?/?$",
    re.IGNORECASE,
)
SCHEMA1_OPTIONAL = frozenset({"head_sha"})
SCHEMA2_OPTIONAL = frozenset({"head_sha"})
SCHEMA2_REQUIRED = frozenset(
    {
        "schema",
        "mode",
        "wave",
        "operator_decision",
        "target",
        "branch",
        "pr_number",
        "target_base_sha",
        "integration_base_sha",
        "integration_base_tree_sha",
        "ticket",
        "approved_plan_digest",
        "write_set",
        "prior_pr_write_set",
        "prior_pr_blob_manifest",
    }
)
GOVERNANCE_PREFIXES = ("governance/", ".github/", ".cursor/publication/")


def _normalize_plan_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    return normalized.strip() + "\n"


def _plan_digest(text: str) -> str:
    return hashlib.sha256(_normalize_plan_text(text).encode("utf-8")).hexdigest()


def _path_kind(path: str) -> str:
    if path.startswith(("docs/", "governance/")):
        return "docs"
    return "product"


def _ref_components_invalid(branch: str) -> bool:
    return (
        any(x in {"", ".", ".."} or x.startswith(".") or x.endswith(".lock") for x in branch.split("/"))
        or ".." in branch
        or branch.endswith(".")
    )


def _validate_write_paths(paths: list[str], *, auth_kind: str | None = None) -> None:
    if not paths or len(paths) != len({x.casefold() for x in paths}):
        raise Blocked("missing or duplicate write-set path")
    for path in paths:
        kind = auth_kind if auth_kind is not None else _path_kind(path)
        if auth_kind is not None and _path_kind(path) != auth_kind:
            raise Blocked("write-set path kind does not match authorization kind")
        if not valid_path(path, kind):
            raise Blocked("duplicate or protected write-set path")
        if (
            not valid_path(path.casefold(), kind)
            or path.casefold().startswith(GOVERNANCE_PREFIXES)
            or any(part.endswith((".", " ")) or ":" in part for part in path.split("/"))
        ):
            raise Blocked("candidate publication cannot change governance or workflows")


def validate_authorization_schema1(p: dict[str, Any], wave: str) -> None:
    unknown = (
        set(p)
        - SCHEMA1_OPTIONAL
        - {
            "schema",
            "wave",
            "mode",
            "target",
            "kind",
            "branch",
            "base_sha",
            "ticket",
            "write_set",
            "pr_title",
        }
    )
    if unknown:
        raise Blocked("unknown schema-1 fields")
    if p.get("mode") != "CHATGPT_DIRECT_IMPLEMENTATION":
        raise Blocked("candidate publication not authorized")
    if not _target_allowed(p.get("target")):
        raise Blocked("target outside candidate publication scope")
    kind = p.get("kind")
    if kind not in {"product", "docs"} or (p["target"] != DEFAULT_TARGET and kind != "product"):
        raise Blocked("target/kind outside candidate publication scope")
    branch = p.get("branch")
    if not isinstance(branch, str) or not WORKER.fullmatch(branch):
        raise Blocked("invalid candidate branch")
    if _ref_components_invalid(branch):
        raise Blocked("invalid candidate ref component")
    if not isinstance(p.get("base_sha"), str) or not SHA.fullmatch(p["base_sha"]):
        raise Blocked("invalid base_sha")
    if "head_sha" in p and (not isinstance(p["head_sha"], str) or not SHA.fullmatch(p["head_sha"])):
        raise Blocked("invalid optional candidate head")
    if not isinstance(p.get("ticket"), str) or not TICKET.fullmatch(p["ticket"]):
        raise Blocked("invalid canonical ticket")
    paths = p.get("write_set")
    if not isinstance(paths, list) or not all(isinstance(x, str) for x in paths):
        raise Blocked("missing exact write set")
    _validate_write_paths(paths, auth_kind=kind)
    title = p.get("pr_title")
    if not isinstance(title, str) or not 8 <= len(title) <= 160 or "\n" in title or "\r" in title:
        raise Blocked("invalid PR title")


def validate_authorization_schema2(p: dict[str, Any], wave: str) -> None:
    unknown = set(p) - SCHEMA2_REQUIRED - SCHEMA2_OPTIONAL
    if unknown:
        raise Blocked("unknown schema-2 fields")
    for field in SCHEMA2_REQUIRED:
        if field not in p:
            raise Blocked(f"missing schema-2 field: {field}")
    if p["schema"] != 2 or p.get("wave") != wave:
        raise Blocked("invalid candidate authorization schema or wave")
    if p.get("mode") != "AUTHORIZED_INTEGRATION":
        raise Blocked("candidate publication not authorized")
    if p.get("target") != "development":
        raise Blocked("schema-2 target must be development")
    branch = p.get("branch")
    if not isinstance(branch, str) or not INTEGRATE.fullmatch(branch):
        raise Blocked("invalid integration branch")
    if _ref_components_invalid(branch):
        raise Blocked("invalid candidate ref component")
    if not isinstance(p.get("operator_decision"), str) or not p["operator_decision"].strip():
        raise Blocked("missing operator decision")
    number = p.get("pr_number")
    if type(number) is not int or number <= 0:
        raise Blocked("invalid PR number")
    for field in ("target_base_sha", "integration_base_sha", "integration_base_tree_sha"):
        if not isinstance(p.get(field), str) or not SHA.fullmatch(p[field]):
            raise Blocked("invalid " + field)
    if "head_sha" in p and (not isinstance(p["head_sha"], str) or not SHA.fullmatch(p["head_sha"])):
        raise Blocked("invalid optional candidate head")
    if not isinstance(p.get("ticket"), str) or not TICKET.fullmatch(p["ticket"]):
        raise Blocked("invalid canonical ticket")
    if not isinstance(p.get("approved_plan_digest"), str) or not PLAN_DIGEST.fullmatch(p["approved_plan_digest"]):
        raise Blocked("invalid approved plan digest")
    for key in ("write_set", "prior_pr_write_set"):
        paths = p.get(key)
        if not isinstance(paths, list) or not all(isinstance(x, str) for x in paths):
            raise Blocked(f"missing {key}")
        _validate_write_paths(paths)
    manifest = p.get("prior_pr_blob_manifest")
    if not isinstance(manifest, dict) or not manifest:
        raise Blocked("incomplete prior PR manifest")
    prior = set(p["prior_pr_write_set"])
    if set(manifest) != prior:
        raise Blocked("incomplete prior PR manifest")
    for path, blob in manifest.items():
        if not isinstance(path, str) or path not in prior:
            raise Blocked("incomplete prior PR manifest")
        if blob == "":
            continue
        if not isinstance(blob, str) or not SHA.fullmatch(blob):
            raise Blocked("incomplete prior PR manifest")


def validate_authorization(p: Any, wave: str) -> None:
    if not isinstance(p, dict) or type(p.get("schema")) is not int or p.get("wave") != wave:
        raise Blocked("invalid candidate authorization schema or wave")
    schema = p["schema"]
    if schema == 1:
        validate_authorization_schema1(p, wave)
    elif schema == 2:
        validate_authorization_schema2(p, wave)
    else:
        raise Blocked("unsupported authorization schema")


def canonical_development_sha(checkout: Path) -> str:
    git(checkout, "fetch", "origin", "refs/heads/development")
    sha = remote_sha(checkout, "development")
    if sha is None or not SHA.fullmatch(sha):
        raise Blocked("canonical development ref missing")
    return sha


def gh_file_at_ref(path: str, ref: str) -> str:
    data = gh_api(f"contents/{path}?ref={ref}")
    if not isinstance(data, dict) or data.get("type") != "file" or data.get("encoding") != "base64":
        raise Blocked("canonical file missing at development snapshot")
    return base64.b64decode("".join(data["content"].split()), validate=True).decode("utf-8")


def _load_authorization(wave: str, ref: str) -> dict[str, Any]:
    data = gh_api(f"contents/.cursor/publication/{wave}.json?ref={ref}")
    if not isinstance(data, dict) or data.get("type") != "file" or data.get("encoding") != "base64":
        raise Blocked("canonical candidate authorization missing")
    try:
        parsed = json.loads(base64.b64decode("".join(data["content"].split()), validate=True).decode("utf-8"))
    except (KeyError, ValueError, UnicodeError) as exc:
        raise Blocked("invalid canonical candidate authorization") from exc
    validate_authorization(parsed, wave)
    return parsed


def read_authorization(wave: str, checkout: Path | None = None) -> dict[str, Any]:
    if not WAVE.fullmatch(wave):
        raise Blocked("invalid wave id")
    if checkout is None:
        return _load_authorization(wave, "development")
    probe = _load_authorization(wave, "development")
    if probe["schema"] != 2:
        return probe
    dev_sha = canonical_development_sha(checkout)
    pinned = dict(_load_authorization(wave, dev_sha))
    pinned["_canonical_development_sha"] = dev_sha
    return pinned


def git(checkout: Path, *args: str) -> str:
    return command(["git", *args], cwd=checkout)


def integration_base(p: dict[str, Any]) -> str:
    return p["integration_base_sha"] if p.get("schema") == 2 else p["base_sha"]


def target_anchor(p: dict[str, Any]) -> str:
    return p["target_base_sha"] if p.get("schema") == 2 else p["base_sha"]


def assert_scoped(paths: set[str], p: dict[str, Any]) -> None:
    if not paths or not paths.issubset(set(p["write_set"])):
        raise Blocked("candidate changes outside exact authorized write set")


def diff_paths(checkout: Path, base: str, head: str) -> set[str]:
    return set(filter(None, git(checkout, "diff", "--name-only", "--no-renames", "-z", base, head).split("\0")))


def blob_at(checkout: Path, commit: str, path: str) -> str | None:
    try:
        out = git(checkout, "rev-parse", f"{commit}:{path}")
    except Blocked:
        return None
    return out if SHA.fullmatch(out) else None


def tree_at(checkout: Path, commit: str) -> str:
    tree = git(checkout, "rev-parse", f"{commit}^{{tree}}")
    if not SHA.fullmatch(tree):
        raise Blocked("invalid integration base tree")
    return tree


def _operator_decision_section(ticket: str, decision_id: str) -> str | None:
    pattern = rf"(?ms)^## {re.escape(decision_id)}\s*\n(.*?)(?=^## |\Z)"
    match = re.search(pattern, ticket)
    return match.group(1) if match else None


def verify_operator_decision_binding(ticket: str, decision_id: str) -> None:
    if not OPERATOR_DECISION_ID.fullmatch(decision_id):
        raise Blocked("invalid operator decision identifier")
    section = _operator_decision_section(ticket, decision_id)
    if section is None:
        raise Blocked("operator decision section missing from canonical ticket")
    statuses: list[str] = []
    for match in re.finditer(r"(?m)^Status:\s*(.+)$", section):
        normalized = match.group(1).strip().rstrip(".")
        token = normalized.split()[0].upper() if normalized else ""
        if not token:
            raise Blocked("operator decision not approved")
        statuses.append(token)
    if not statuses:
        raise Blocked("operator decision not approved")
    if len(statuses) > 1:
        raise Blocked("contradictory operator decision status")
    if any(status in {"PENDING", "REJECTED", "DENIED", "REVOKED"} for status in statuses):
        raise Blocked("contradictory operator decision status")
    if statuses[0] != "APPROVED":
        raise Blocked("operator decision not approved")


def _ticket_recorded_digests(ticket: str) -> tuple[str | None, list[str]]:
    plan_match = _TICKET_PLAN_DIGEST.search(ticket)
    plan_digest = plan_match.group(1).lower() if plan_match else None
    approved = [m.group(1).lower() for m in _TICKET_APPROVED_DIGEST.finditer(ticket)]
    return plan_digest, approved


def verify_ticket_on_development(p: dict[str, Any], checkout: Path, dev_sha: str) -> None:
    ticket = gh_file_at_ref(p["ticket"], dev_sha)
    if not re.search(r"(?m)^Approved: (?!PENDING\b).+", ticket):
        raise Blocked("canonical ticket lacks approval")
    if not re.search(
        r"(?m)^## Lifecycle state\s*\n\s*(plan_approved|in_progress|quality_gate|ready_for_audit)\s*$",
        ticket,
    ):
        raise Blocked("canonical ticket does not authorize implementation")
    if p.get("schema") == 2:
        verify_operator_decision_binding(ticket, p["operator_decision"].strip())
    plan_path = f"governance/tickets/plans/PLAN_{Path(p['ticket']).stem}.md"  # neutrality-allow: ticket plan lookup
    try:
        plan_text = gh_file_at_ref(plan_path, dev_sha)
    except Blocked as exc:
        raise Blocked("approved plan missing on canonical development") from exc
    auth_digest = p["approved_plan_digest"].lower()
    actual_digest = _plan_digest(plan_text).lower()
    ticket_plan_digest, ticket_approved_digests = _ticket_recorded_digests(ticket)
    if ticket_plan_digest is None:
        raise Blocked("ticket plan digest missing")
    if actual_digest != auth_digest or ticket_plan_digest != auth_digest:
        raise Blocked("approved plan digest mismatch")
    for recorded in ticket_approved_digests:
        if recorded != auth_digest:
            raise Blocked("approved plan digest mismatch")


def verify_prior_pr_topology(p: dict[str, Any], checkout: Path) -> None:
    target = p["target_base_sha"]
    integration = p["integration_base_sha"]
    git(checkout, "merge-base", "--is-ancestor", target, integration)
    prior_paths = diff_paths(checkout, target, integration)
    authorized = set(p["prior_pr_write_set"])
    if prior_paths != authorized:
        if prior_paths - authorized:
            raise Blocked("unauthorized prior PR path")
        raise Blocked("incomplete prior PR manifest")


def verify_prior_blob_manifest(p: dict[str, Any], checkout: Path) -> None:
    base = p["integration_base_sha"]
    if tree_at(checkout, base) != p["integration_base_tree_sha"]:
        raise Blocked("incorrect integration base tree")
    manifest = p["prior_pr_blob_manifest"]
    for path, expected in manifest.items():
        actual = blob_at(checkout, base, path)
        if expected == "":
            if actual is not None:
                raise Blocked("incomplete prior PR manifest")
            continue
        if actual != expected:
            raise Blocked("modification of preserved prior PR blobs")


def verify_governance_conflicts(checkout: Path, base: str, head: str) -> None:
    parent = base
    for commit in git(checkout, "rev-list", "--reverse", f"{base}..{head}").splitlines():
        for path in diff_paths(checkout, parent, commit):
            if path.startswith(GOVERNANCE_PREFIXES):
                raise Blocked(f"governance history conflict on {path}")
        parent = commit


def verify_cumulative_pr_scope(p: dict[str, Any], checkout: Path, head: str) -> None:
    target = p["target"]
    git(checkout, "fetch", "origin", f"refs/heads/{target}")
    target_head = remote_sha(checkout, target)
    if target_head is None:
        raise Blocked("authorized target does not exist")
    git(checkout, "merge-base", "--is-ancestor", p["target_base_sha"], target_head)
    merge_base = git(checkout, "merge-base", target_head, head)
    cumulative = diff_paths(checkout, merge_base, head)
    allowed = set(p["prior_pr_write_set"]) | set(p["write_set"])
    extra = cumulative - allowed
    if extra:
        raise Blocked("unexpected cumulative PR paths: " + ", ".join(sorted(extra)))
    for path in p["prior_pr_write_set"]:
        if path in p["write_set"]:
            continue
        expected = p["prior_pr_blob_manifest"][path]
        if expected == "":
            if blob_at(checkout, head, path) is not None:
                raise Blocked("modification of preserved prior PR blobs")
            continue
        current = blob_at(checkout, head, path)
        if current != expected:
            raise Blocked("modification of preserved prior PR blobs")


def verify_checkout(p: dict[str, Any], checkout: Path) -> str:
    """Check the authorized starting or resumed worktree without requiring new commits."""
    local_worktree(checkout)
    if Path(git(checkout, "rev-parse", "--show-toplevel")).resolve() != checkout.resolve():
        raise Blocked("run from the assigned worktree root")
    for flags in (("--all",), ("--push", "--all")):
        urls = git(checkout, "remote", "get-url", *flags, "origin").splitlines()
        if len(urls) != 1 or not REMOTE.fullmatch(urls[0]):
            raise Blocked("unexpected origin fetch or push URL")
    if git(checkout, "branch", "--show-current") != p["branch"]:
        raise Blocked("candidate branch differs from authorization")
    git(checkout, "check-ref-format", f"refs/heads/{p['branch']}")
    head = git(checkout, "rev-parse", "HEAD")
    if not SHA.fullmatch(head):
        raise Blocked("invalid local head")
    if git(checkout, "status", "--porcelain"):
        raise Blocked("candidate worktree must be clean")
    base = integration_base(p)
    git(checkout, "merge-base", "--is-ancestor", base, head)
    if p.get("schema") == 2:
        dev_sha = p.get("_canonical_development_sha") or canonical_development_sha(checkout)
        if "_canonical_development_sha" not in p:
            p["_canonical_development_sha"] = dev_sha
        verify_ticket_on_development(p, checkout, dev_sha)
        verify_prior_blob_manifest(p, checkout)
        verify_prior_pr_topology(p, checkout)
        return head
    ticket = git(checkout, "show", f"{base}:{p['ticket']}")
    if not re.search(r"(?m)^Approved: (?!PENDING\b).+", ticket):
        raise Blocked("base ticket lacks approval")
    if not re.search(
        r"(?m)^## Lifecycle state\s*\n\s*(plan_approved|in_progress|quality_gate|ready_for_audit)\s*$",
        ticket,
    ):
        raise Blocked("base ticket does not authorize implementation")
    return head


def verify_local(p: dict[str, Any], checkout: Path) -> str:
    head = verify_checkout(p, checkout)
    if p.get("head_sha") is not None and p["head_sha"] != head:
        raise Blocked("candidate head differs from authorization")
    base = integration_base(p)
    if head == base:
        return head
    incremental_paths = diff_paths(checkout, base, head)
    assert_scoped(incremental_paths, p)
    commits = git(checkout, "rev-list", "--reverse", f"{base}..{head}").splitlines()
    if not commits or len(commits) > 100:
        raise Blocked("candidate commit range empty or exceeds bounded publication")
    parent = base
    for commit in commits:
        if git(checkout, "show", "-s", "--format=%P", commit) != parent:
            raise Blocked("candidate must be a linear isolated implementation history")
        assert_scoped(diff_paths(checkout, parent, commit), p)
        message = git(checkout, "show", "-s", "--format=%B", commit)
        refs = [line.strip() for line in message.splitlines() if line.strip().startswith("Ref: governance/tickets/")]
        if refs != [f"Ref: {p['ticket']}"]:
            raise Blocked("candidate commit must contain exactly one canonical ticket trailer")
        parent = commit
    if p.get("schema") == 2:
        verify_governance_conflicts(checkout, base, head)
        verify_cumulative_pr_scope(p, checkout, head)
    return head


def remote_sha(checkout: Path, branch: str) -> str | None:
    ref = f"refs/heads/{branch}"
    rows = git(checkout, "ls-remote", "--heads", "origin", ref).splitlines()
    if not rows:
        return None
    if len(rows) != 1:
        raise Blocked("ambiguous remote ref")
    sha, sep, name = rows[0].partition("\t")
    if not sep or name != ref or not SHA.fullmatch(sha):
        raise Blocked("invalid remote ref response")
    return sha


def verify_target(p: dict[str, Any], checkout: Path) -> None:
    target = p["target"]
    target_head = remote_sha(checkout, target)
    if target_head is None:
        raise Blocked("authorized target does not exist")
    git(checkout, "fetch", "origin", f"refs/heads/{target}")
    git(checkout, "merge-base", "--is-ancestor", target_anchor(p), target_head)


def open_prs(p: dict[str, Any]) -> list[dict[str, Any]]:
    result = json.loads(
        command(
            [
                "gh",
                "pr",
                "list",
                "-R",
                REPO,
                "--head",
                p["branch"],
                "--state",
                "open",
                "--json",
                "number",
                "--limit",
                "100",
            ]
        )
    )
    if not isinstance(result, list) or len(result) > 1 or any(not isinstance(x, dict) for x in result):
        raise Blocked("ambiguous open candidate PR")
    return result


def verify_draft(
    p: dict[str, Any],
    number: int,
    head: str | None = None,
    checkout: Path | None = None,
) -> dict[str, Any]:
    pr = gh_api(f"pulls/{number}")
    if (
        not isinstance(pr, dict)
        or pr.get("state") != "open"
        or pr.get("draft") is not True
        or pr.get("merged")
        or pr.get("head", {}).get("ref") != p["branch"]
        or pr.get("base", {}).get("ref") != p["target"]
        or pr.get("head", {}).get("repo", {}).get("full_name") != REPO
        or pr.get("base", {}).get("repo", {}).get("full_name") != REPO
    ):
        raise Blocked("existing PR is not the authorized same-repository draft")
    if head is not None:
        if pr.get("head", {}).get("sha") != head:
            raise Blocked("published PR head differs from candidate")
        if p.get("schema") == 2 and checkout is not None:
            verify_cumulative_pr_scope(p, checkout, head)
        elif p.get("schema") != 2:
            changed = set()
            for item in list_pr_files(number):
                changed.add(item.get("filename"))
                if item.get("previous_filename"):
                    changed.add(item["previous_filename"])
            assert_scoped(changed, p)
    return pr


def verify_remote_candidate(p: dict[str, Any], checkout: Path, head: str) -> tuple[int | None, str | None]:
    """Read-only remote qualification: check ancestry, existing draft identity and divergence."""
    verify_target(p, checkout)
    if p.get("schema") == 2:
        number = p["pr_number"]
        verify_draft(p, number)
        existing = open_prs(p)
        if not existing or existing[0].get("number") != number:
            raise Blocked("incorrect PR number")
    else:
        existing = open_prs(p)
        number = None
        if existing:
            number = existing[0].get("number")
            if type(number) is not int or number <= 0:
                raise Blocked("invalid existing PR number")
            verify_draft(p, number)
    remote = remote_sha(checkout, p["branch"])
    if remote and remote != head:
        git(checkout, "fetch", "origin", f"refs/heads/{p['branch']}")
        git(checkout, "merge-base", "--is-ancestor", remote, head)
    return number, remote


def assert_sdd_publication_binding(
    checkout: Path, ticket: str, *, phase: str = "preflight", base_sha: str | None = None
) -> None:
    """When SDD is enrolled, candidate publication must use the same ticket (R07)."""
    try:
        from scripts.governance.igx_gov import sdd

        ok, detail = sdd.verify_publication_alignment(
            checkout,
            ticket=ticket,
            read_remote=True,
            route="AUTHORIZED_INTEGRATION",
            phase=phase,
            base_sha=base_sha,
        )
    except Exception as exc:  # noqa: BLE001
        raise Blocked(f"SDD publication binding failed: {exc}") from exc
    if not detail.get("enrolled"):
        return
    if not ok:
        raise Blocked(str(detail.get("error", "SDD publication binding rejected")))


def preflight(p: dict[str, Any], checkout: Path) -> dict[str, Any]:
    """Qualify the publication route before implementation; do not push or create a PR."""
    assert_sdd_publication_binding(checkout, p["ticket"])
    if p.get("schema") == 2 and "_canonical_development_sha" not in p:
        p = dict(p)
        p["_canonical_development_sha"] = canonical_development_sha(checkout)
    head = verify_checkout(p, checkout)
    base = integration_base(p)
    if head != base:
        head = verify_local(p, checkout)
    number, remote = verify_remote_candidate(p, checkout, head)
    return {
        "result": "PREFLIGHT_OK",
        "state": "BASE_READY" if head == base else "CANDIDATE_PRESENT",
        "wave": p["wave"],
        "mode": p.get("mode"),
        "schema": p.get("schema"),
        "base_sha": base,
        "head_sha": head,
        "remote_sha": remote,
        "pr": number,
    }


def _authorization_unchanged(before: dict[str, Any], after: dict[str, Any]) -> bool:
    keys = {k for k in before if not k.startswith("_")}
    return keys == {k for k in after if not k.startswith("_")} and all(before[k] == after[k] for k in keys)


def publish(p: dict[str, Any], checkout: Path) -> dict[str, Any]:
    assert_sdd_publication_binding(checkout, p["ticket"])
    snapshot = {k: v for k, v in p.items() if not k.startswith("_")}
    fresh = read_authorization(p["wave"], checkout)
    if not _authorization_unchanged(snapshot, fresh):
        raise Blocked("authorization changed before mutation")
    p = fresh
    head = verify_local(p, checkout)
    assert_sdd_publication_binding(checkout, p["ticket"], phase="publish", base_sha=integration_base(p))
    if head == integration_base(p):
        raise Blocked("no implementation candidate beyond integration base")
    number, remote = verify_remote_candidate(p, checkout, head)
    if remote != head:
        git(
            checkout,
            "push",
            "--no-follow-tags",
            "--recurse-submodules=no",
            "origin",
            f"{head}:refs/heads/{p['branch']}",
        )
    if remote_sha(checkout, p["branch"]) != head:
        raise Blocked("remote candidate head not confirmed")
    if p.get("schema") == 2:
        number = p["pr_number"]
    elif number is None:
        command(
            [
                "gh",
                "pr",
                "create",
                "-R",
                REPO,
                "--draft",
                "--base",
                p["target"],
                "--head",
                p["branch"],
                "--title",
                p["pr_title"],
                "--body",
                f"Candidate for external acceptance. Wave: {p['wave']}. Ref: {p['ticket']}.",
            ],
            cwd=checkout,
        )
        created = open_prs(p)
        if len(created) != 1 or type(created[0].get("number")) is not int or created[0]["number"] <= 0:
            raise Blocked("candidate draft PR creation not confirmed")
        number = created[0]["number"]
    pr = verify_draft(p, number, head, checkout)
    return {"result": "PUBLISHED_DRAFT", "pr": number, "url": pr["html_url"], "head_sha": head}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--preflight", action="store_true", help="Validate the publication route without publishing")
    args = parser.parse_args()
    checkout = Path.cwd()
    try:
        p = read_authorization(args.wave, checkout)
        result = preflight(p, checkout) if args.preflight else publish(p, checkout)
        print(json.dumps(result))
        return 0
    except (Blocked, ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        stage = "PREFLIGHT_FAILED" if args.preflight else "PUBLICATION_FAILED"
        print(f"{stage}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
