#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Fail-closed verifier: product-path commits must include a ticket Ref: trailer."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _REPO / "governance" / "dcp-commit-ref-config.yaml"

# Historical Ref-trailer evidence (T-IGX-172-A, EXEC-ENV wave 1 D-2 option A): exact full SHAs of past commits that
# the gate skips. Evidence only, no authority. Read from a trusted ref only, never from the working tree or the PR head.
HISTORICAL_EVIDENCE_PATH = "governance/tickets/historical_ref_evidence.json"
HISTORICAL_EVIDENCE_SCHEMA = "intergrax.historical_ref_evidence.v1"
HISTORICAL_EVIDENCE_KIND = "historical_ref_evidence"
TRUSTED_EVIDENCE_REF = "refs/remotes/origin/development"  # full ref: a tag named origin/development cannot shadow it
_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
# Push mode (T-IGX-396-A): history already published on this remote branch is not re-checked. The SHA is read from the
# remote itself, never from a local ref (a tracking ref can be moved with update-ref).
PUBLISHED_REMOTE = "origin"
PUBLISHED_BRANCH_REF = "refs/heads/development"
_LS_REMOTE_TIMEOUT_S = 30


class HistoricalEvidenceError(RuntimeError):
    """The historical Ref evidence list at the trusted ref is unreadable or malformed (fail-closed in --ci mode)."""


def _truthy_env(name: str) -> bool:
    value = os.environ.get(name)
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _git_env() -> dict[str, str]:
    """Replace refs and grafts are local rewrites of history and content: the gate never honours them."""

    return {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1", "GIT_GRAFT_FILE": os.devnull, "GIT_TERMINAL_PROMPT": "0"}


def _run_git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=_REPO,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_git_env(),
    )


@dataclass(frozen=True)
class CommitRefConfig:
    product_path_prefixes: tuple[str, ...]
    ref_line_prefix: str
    ref_id_pattern: str
    skip_env: str

    @property
    def ref_line_regex(self) -> re.Pattern[str]:
        return re.compile(
            rf"^{re.escape(self.ref_line_prefix)}{self.ref_id_pattern}$",
            re.MULTILINE,
        )


def load_config(path: Path = _CONFIG_PATH) -> CommitRefConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid config at {path}")
    prefixes = raw.get("product_path_prefixes")
    if not isinstance(prefixes, list) or not prefixes:
        raise ValueError(f"Invalid product_path_prefixes in {path}")
    return CommitRefConfig(
        product_path_prefixes=tuple(str(p) for p in prefixes),
        ref_line_prefix=str(raw.get("ref_line_prefix", "Ref: governance/tickets/")),
        ref_id_pattern=str(raw.get("ref_id_pattern", r"T-IGX-[0-9]{3}-[A-Z]\.md")),
        skip_env=str(raw.get("skip_env", "INTERGRAX_SKIP_TICKET_REF_GATE")),
    )


def path_touches_product(path: str, prefixes: tuple[str, ...]) -> bool:
    normalized = path.replace("\\", "/")
    return any(normalized.startswith(prefix) for prefix in prefixes)


def extract_ref_lines(message: str, config: CommitRefConfig) -> list[str]:
    return [line.strip() for line in message.splitlines() if line.strip().startswith(config.ref_line_prefix.strip())]


def message_has_valid_ref(message: str, config: CommitRefConfig) -> bool:
    refs = extract_ref_lines(message, config)
    if len(refs) != 1:
        return False
    return config.ref_line_regex.match(refs[0]) is not None


def commit_touches_product(commit: str, config: CommitRefConfig, *, strict: bool = False) -> bool:
    show = _run_git("show", "--name-only", "--format=%H", commit)
    if show.returncode != 0:
        if strict:
            raise RuntimeError(f"git show failed for {commit[:12]}")
        return False
    lines = [ln.strip() for ln in show.stdout.splitlines() if ln.strip()]
    paths = [ln for ln in lines if not re.fullmatch(r"[0-9a-f]{40}", ln, flags=re.IGNORECASE)]
    return any(path_touches_product(p, config.product_path_prefixes) for p in paths)


def published_base_sha() -> str | None:
    """SHA of the integration branch at the push destination if its commit exists locally; else ``None`` with the reason
    on stderr (push mode then fails closed). URLs are never printed: they may carry credentials."""

    def refuse(reason: str) -> None:
        print(f"[ERROR] ticket-ref: {reason}; fetch and retry.", file=sys.stderr)

    urls = _run_git("remote", "get-url", "--push", "--all", PUBLISHED_REMOTE)
    destinations = urls.stdout.splitlines()
    if urls.returncode != 0 or len(destinations) != 1:
        return refuse(f"{PUBLISHED_REMOTE} does not have exactly one push URL")
    destination = destinations[0]
    if os.environ.get("PRE_COMMIT_REMOTE_URL", destination) != destination:
        return refuse(f"PRE_COMMIT_REMOTE_URL is not the push URL of {PUBLISHED_REMOTE}")
    target = f"{PUBLISHED_REMOTE} {PUBLISHED_BRANCH_REF}"
    try:
        listed = subprocess.run(
            ["git", "ls-remote", "--", destination, PUBLISHED_BRANCH_REF],
            cwd=_REPO,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_LS_REMOTE_TIMEOUT_S,
            env=_git_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return refuse(f"git ls-remote {target} did not complete ({type(exc).__name__})")
    if listed.returncode != 0:
        return refuse(f"git ls-remote {target} failed (exit {listed.returncode})")
    rows = [line.split("\t") for line in listed.stdout.splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) != 2 or rows[0][1] != PUBLISHED_BRANCH_REF:
        return refuse(f"git ls-remote {target} did not return exactly one matching ref")
    sha = rows[0][0]
    if _FULL_SHA_RE.fullmatch(sha) is None:
        return refuse(f"git ls-remote {target} returned no 40-hex SHA")
    if _run_git("cat-file", "-e", f"{sha}^{{commit}}").returncode != 0:
        return refuse(f"commit {sha} of {target} is not available locally")
    return sha


def list_commits_in_range(rev_range: str, *, strict: bool = False, published: str | None = None) -> list[str]:
    command = ["log", "--format=%H", rev_range]
    if published:
        command += ["--not", published]
    log = _run_git(*command)
    if log.returncode != 0:
        if strict or published:
            raise RuntimeError(f"git log failed for range '{rev_range}' (is the base fetched?)")
        return []
    return [line.strip() for line in log.stdout.splitlines() if line.strip()]


def _ref_ticket_path(message: str, config: CommitRefConfig) -> str:
    refs = extract_ref_lines(message, config)
    return refs[0][len("Ref: ") :] if refs else ""


def _range_base(rev_range: str) -> str:
    """Return the left side of ``A..B`` / ``A...B`` (empty when the range has no explicit base)."""

    sep = "..." if "..." in rev_range else ".."
    if sep not in rev_range:
        return ""
    return rev_range.split(sep, 1)[0].strip()


def trusted_evidence_ref(rev_range: str) -> str | None:
    """Commit to read the evidence list from: ``origin/development`` when it is an ancestor of (or equal to) HEAD,
    else ``merge-base(<range base>, HEAD)``; ``None`` when neither resolves. Never the PR head itself."""

    dev = _run_git("rev-parse", "--verify", "--quiet", f"{TRUSTED_EVIDENCE_REF}^{{commit}}")
    dev_sha = dev.stdout.strip() if dev.returncode == 0 else ""
    if dev_sha and _run_git("merge-base", "--is-ancestor", dev_sha, "HEAD").returncode == 0:
        return dev_sha
    base = _range_base(rev_range)
    if not base:
        return None
    mb = _run_git("merge-base", base, "HEAD")
    if mb.returncode != 0 or not mb.stdout.strip():
        return None
    return mb.stdout.strip()


def parse_historical_evidence(text: str) -> frozenset[str]:
    """Parse the evidence list. Any entry that is not an exact 40-hex lowercase SHA invalidates the whole file."""

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HistoricalEvidenceError(f"{HISTORICAL_EVIDENCE_PATH}: invalid JSON ({exc.msg})") from exc
    if not isinstance(raw, dict):
        raise HistoricalEvidenceError(f"{HISTORICAL_EVIDENCE_PATH}: top level must be an object")
    if raw.get("schema") != HISTORICAL_EVIDENCE_SCHEMA:
        raise HistoricalEvidenceError(f"{HISTORICAL_EVIDENCE_PATH}: schema must be {HISTORICAL_EVIDENCE_SCHEMA}")
    if raw.get("kind") != HISTORICAL_EVIDENCE_KIND:
        raise HistoricalEvidenceError(f"{HISTORICAL_EVIDENCE_PATH}: kind must be {HISTORICAL_EVIDENCE_KIND}")
    entries = raw.get("entries")
    if not isinstance(entries, list):
        raise HistoricalEvidenceError(f"{HISTORICAL_EVIDENCE_PATH}: entries must be a list")
    shas: set[str] = set()
    for index, entry in enumerate(entries):
        sha = entry.get("sha") if isinstance(entry, dict) else None
        if not isinstance(sha, str) or _FULL_SHA_RE.fullmatch(sha) is None:
            raise HistoricalEvidenceError(
                f"{HISTORICAL_EVIDENCE_PATH}: entry {index} is not an exact full SHA "
                "(prefixes, ranges and wildcards are not allowed)"
            )
        shas.add(sha)
    return frozenset(shas)


def load_historical_evidence(rev_range: str, *, verified: str | None = None) -> frozenset[str]:
    """Load the exact-SHA evidence list from the trusted ref; a missing file (or no trusted ref) is an empty list.

    ``verified`` (push mode): the SHA the remote reports for the integration branch; no local ref is consulted."""

    if verified is None:
        ref = trusted_evidence_ref(rev_range)
    else:
        mb = _run_git("merge-base", verified, "HEAD")
        ref = mb.stdout.strip() if mb.returncode == 0 else None
    if not ref:
        return frozenset()
    spec = f"{ref}:{HISTORICAL_EVIDENCE_PATH}"
    if _run_git("cat-file", "-e", spec).returncode != 0:
        return frozenset()
    shown = _run_git("show", spec)
    if shown.returncode != 0:
        raise HistoricalEvidenceError(f"unable to read {spec}")
    return parse_historical_evidence(shown.stdout)


def verify_range(
    rev_range: str,
    config: CommitRefConfig,
    *,
    strict: bool = False,
    historical: frozenset[str] = frozenset(),
    published: str | None = None,
) -> list[str]:
    """Verify Ref trailers. ``strict`` (CI mode): git failures raise; the Ref must name a ticket tracked at HEAD.

    ``historical``: exact full SHAs from the trusted evidence list; only those commits are skipped."""

    errors: list[str] = []
    for commit in list_commits_in_range(rev_range, strict=strict, published=published):
        if commit in historical:
            print(f"[INFO] historical Ref evidence: {commit}")
            continue
        if not commit_touches_product(commit, config, strict=strict or bool(published)):
            continue
        msg = _run_git("log", "-1", "--format=%B", commit)
        if msg.returncode != 0 or not msg.stdout:
            errors.append(f"{commit[:12]}: unable to read commit message")
            continue
        if not message_has_valid_ref(msg.stdout, config):
            errors.append(
                f"{commit[:12]}: missing or invalid ticket Ref line "
                f"(expected exactly one line matching {config.ref_line_prefix}<T-IGX-NNN-L.md>)"
            )
        elif strict:
            ticket = _ref_ticket_path(msg.stdout, config)
            if _run_git("cat-file", "-e", f"HEAD:{ticket}").returncode != 0:
                errors.append(f"{commit[:12]}: Ref points to {ticket}, which is not a tracked ticket at HEAD")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify ticket Ref trailers on product-path commits.")
    parser.add_argument(
        "--mode",
        choices=("push", "range"),
        default="push",
        help="push=HEAD minus origin development at the push URL (fails if unverifiable); range=use --rev-range",
    )
    parser.add_argument("--rev-range", default="", help="Git rev range, e.g. abc..HEAD")
    parser.add_argument(
        "--ci",
        action="store_true",
        help=(
            "CI mode (EQO-A PT-E02): the skip env variable is IGNORED, an empty or unreadable range is an error, and "
            "every Ref must point to a ticket tracked at HEAD. Default behaviour (without --ci) is unchanged."
        ),
    )
    args = parser.parse_args(argv)

    config = load_config()
    if _truthy_env(config.skip_env):
        if not args.ci:
            print(f"[WARN] Ticket ref gate skipped ({config.skip_env}).", file=sys.stderr)
            return 0
        print(f"[WARN] {config.skip_env} is set but IGNORED in --ci mode.", file=sys.stderr)

    published: str | None = None
    if args.mode == "push":
        published = published_base_sha()
        if published is None:
            return 1
        print(f"[INFO] ticket-ref: excluding history published on origin development: {published}")
    # Push mode takes no base from a local tracking ref: all of HEAD minus the verified remote SHA.
    rev_range = "HEAD" if published else args.rev_range
    if not rev_range:
        if args.ci:
            print(
                "[ERROR] ticket-ref --ci: no revision range given (use --mode range --rev-range <base>..HEAD).",
                file=sys.stderr,
            )
            return 1
        print("[INFO] ticket-ref: no commits to verify.")
        return 0

    try:
        historical = load_historical_evidence(rev_range, verified=published)
    except HistoricalEvidenceError as exc:
        if args.ci:
            print(f"[ERROR] ticket-ref --ci: {exc}", file=sys.stderr)
            return 1
        print(f"[WARN] ticket-ref: {exc}; historical Ref evidence not applied.", file=sys.stderr)
        historical = frozenset()

    try:
        errors = verify_range(rev_range, config, strict=args.ci, historical=historical, published=published)
    except RuntimeError as exc:
        print(f"[ERROR] ticket-ref: {exc}", file=sys.stderr)
        return 1
    if errors:
        print("[ERROR] Ticket Ref verification failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"[INFO] ticket-ref: OK ({rev_range})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
