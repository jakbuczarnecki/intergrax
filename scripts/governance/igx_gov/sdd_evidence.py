# © Artur Czarnecki. All rights reserved.
"""IGX-SDD evidence, scope staging checks, EVC and DMC generation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

ResultKind = Literal["PASS", "FAIL", "BLOCKED", "NOT_RUN", "PARTIAL"]

AXIS_IMPL = ("NOT_STARTED", "IMPLEMENTED", "DEFECT")
AXIS_EVIDENCE = ("MISSING", "VALID", "INVALIDATED")
AXIS_ACCEPT = ("PENDING", "ACCEPTED", "REJECTED")
AXIS_GOV = ("PENDING", "PASSED", "FAILED", "BLOCKED")


@dataclass
class RequirementWitness:
    requirement_id: str
    oracle: str
    locator: str
    command: str | None
    exit_code: int | None
    result: ResultKind
    tree_sha: str | None
    artifact: str | None
    evidence_digest: str | None
    axes: dict[str, str] = field(default_factory=dict)


@dataclass
class DeliveryMetrics:
    methodology: str
    session_name: str
    harness: str
    baseline_sha: str
    candidate_sha: str | None
    started_at: str
    ended_at: str | None
    elapsed_seconds: float | None
    command_intervals: list[dict[str, Any]]
    unavailable: list[str]
    simulated: bool
    publication_status: str


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_status_paths(status_text: str) -> dict[str, set[str]]:
    buckets = {"staged": set(), "unstaged": set(), "untracked": set()}
    for line in status_text.splitlines():
        if not line.strip():
            continue
        if line.startswith("??"):
            buckets["untracked"].add(line[3:].strip().replace("\\", "/"))
            continue
        if len(line) < 4:
            continue
        path = line[3:].strip().replace("\\", "/")
        index, work = line[0], line[1]
        if index != " ":
            buckets["staged"].add(path)
        if work != " ":
            buckets["unstaged"].add(path)
    return buckets


def validate_staged_write_set(
    repo: Path,
    write_set: list[str],
    *,
    allow_missing: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Check staged owner paths; preserve foreign changes (R05)."""
    status = _git(repo, "status", "--porcelain")
    buckets = _parse_status_paths(status.stdout)
    staged = buckets["staged"]
    owned_staged = {p for p in staged if any(p == w or p.startswith(w.rstrip("/") + "/") for w in write_set)}
    unauthorized_staged = staged - owned_staged
    missing_owner = [w for w in write_set if not any(s == w or s.startswith(w.rstrip("/") + "/") for s in staged)]
    ok = not unauthorized_staged and (allow_missing or not missing_owner)
    detail = {
        "owned_staged": sorted(owned_staged),
        "foreign_staged": sorted(unauthorized_staged),
        "foreign_unstaged": sorted(buckets["unstaged"] - owned_staged),
        "foreign_untracked": sorted(buckets["untracked"]),
        "missing_owner_staged": missing_owner,
    }
    return ok, detail


def commit_incremental_paths(repo: Path, base: str, head: str) -> list[dict[str, str]]:
    proc = _git(repo, "diff", "--name-status", f"{base}..{head}")
    out: list[dict[str, str]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        code = parts[0]
        if code.startswith("R") and len(parts) >= 3:
            out.append({"status": "R", "from": parts[1].replace("\\", "/"), "to": parts[2].replace("\\", "/")})
        elif len(parts) >= 2:
            out.append({"status": code[0], "path": parts[-1].replace("\\", "/")})
    return out


def bind_witness(
    *,
    requirement_id: str,
    oracle: str,
    locator: str,
    command: str | None,
    exit_code: int | None,
    result: ResultKind,
    tree_sha: str | None,
    artifact: Path | None,
    implementation: str = "IMPLEMENTED",
    evidence: str = "VALID",
    acceptance: str = "PENDING",
    governance: str = "PENDING",
) -> RequirementWitness:
    digest = None
    if artifact and artifact.is_file():
        digest = digest_bytes(artifact.read_bytes())
    return RequirementWitness(
        requirement_id=requirement_id,
        oracle=oracle,
        locator=locator,
        command=command,
        exit_code=exit_code,
        result=result,
        tree_sha=tree_sha,
        artifact=str(artifact).replace("\\", "/") if artifact else None,
        evidence_digest=digest,
        axes={
            "implementation": implementation,
            "evidence": evidence,
            "acceptance": acceptance,
            "governance": governance,
        },
    )


def reject_oracle_substitution(witness: RequirementWitness, *, expected_oracle: str) -> tuple[int, str]:
    """Distinct exit semantics when oracle or acceptance axes are mislabeled (R06)."""
    if witness.oracle != expected_oracle:
        return 22, "oracle mismatch"
    if witness.axes.get("acceptance") == "ACCEPTED" and witness.axes.get("governance") != "PASSED":
        return 23, "acceptance without governance"
    if witness.axes.get("evidence") == "VALID" and witness.result == "FAIL":
        return 17, "valid evidence label with fail result"
    return 0, "ok"


def build_evc(
    witnesses: list[RequirementWitness],
    *,
    session_name: str,
    feature: str,
    plan_digest: str,
    simulated: bool,
) -> dict[str, Any]:
    return {
        "evc_version": "IGX-SDD-v0.2",
        "feature": feature,
        "plan_digest": plan_digest,
        "session_name": session_name,
        "simulated": simulated,
        "requirements": [asdict(w) for w in witnesses],
    }


def build_dmc(
    *,
    session_name: str,
    started_at: str,
    ended_at: str | None,
    command_intervals: list[dict[str, Any]],
    baseline_sha: str,
    candidate_sha: str | None,
    publication_status: str,
    simulated: bool,
    unavailable: list[str] | None = None,
) -> dict[str, Any]:
    elapsed = None
    if ended_at:
        try:
            start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            end = datetime.fromisoformat(ended_at.replace("Z", "+00:00"))
            elapsed = (end - start).total_seconds()
        except ValueError:
            unavailable = (unavailable or []) + ["elapsed_seconds"]
    return asdict(
        DeliveryMetrics(
            methodology="IGX-SDD v0.2",
            session_name=session_name,
            harness="cursor",
            baseline_sha=baseline_sha,
            candidate_sha=candidate_sha,
            started_at=started_at,
            ended_at=ended_at,
            elapsed_seconds=elapsed,
            command_intervals=command_intervals,
            unavailable=unavailable or [],
            simulated=simulated,
            publication_status=publication_status,
        )
    )


def build_session_report(repo: Path, ledger: Any) -> dict[str, Any]:
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    tree = _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    witnesses = [
        bind_witness(
            requirement_id=req,
            oracle=f"oracle-{req}",
            locator="scripts/governance/igx_gov/sdd.py",
            command=None,
            exit_code=None,
            result="NOT_RUN",
            tree_sha=tree,
            artifact=None,
        )
        for task in ledger.tasks.values()
        for req in task.get("requirements", [])
    ]
    evc = build_evc(
        witnesses,
        session_name=ledger.session_name,
        feature="IGX-SDD-v0.2",
        plan_digest="UNAVAILABLE",
        simulated=ledger.simulated,
    )
    dmc = build_dmc(
        session_name=ledger.session_name,
        started_at=ledger.enrolled_at or datetime.now(UTC).replace(microsecond=0).isoformat(),
        ended_at=None,
        command_intervals=[],
        baseline_sha=head,
        candidate_sha=head,
        publication_status="PENDING",
        simulated=ledger.simulated,
        unavailable=["token_accounting", "ci_recovery"],
    )
    return {"evc": evc, "dmc": dmc, "residual": ledger.residual}


def verify_publication_remote(repo: Path) -> dict[str, Any]:
    """Read remote before retrying push (R07)."""
    fetch = _git(repo, "fetch", "origin", "development")
    remote = _git(repo, "rev-parse", "origin/development")
    local = _git(repo, "rev-parse", "HEAD")
    ancestry_ok = _git(repo, "merge-base", "--is-ancestor", local.stdout.strip(), remote.stdout.strip())
    return {
        "fetch_exit": fetch.returncode,
        "remote_sha": remote.stdout.strip() if remote.returncode == 0 else None,
        "local_sha": local.stdout.strip() if local.returncode == 0 else None,
        "local_is_ancestor_of_remote": ancestry_ok.returncode == 0,
    }


def persist_report(repo: Path, session_key: str, payload: dict[str, Any]) -> Path:
    out = repo / ".tmp" / "session" / "sdd" / session_key / "report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out
