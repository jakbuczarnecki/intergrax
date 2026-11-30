# © Artur Czarnecki. All rights reserved.
"""IGX-SDD evidence, scope staging checks, EVC and DMC generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

ResultKind = Literal["PASS", "FAIL", "BLOCKED", "NOT_RUN", "PARTIAL"]
PlannedTestDisposition = Literal["EXISTING", "TO_CREATE", "MISSING"]
TrialDisposition = Literal["SUCCESS", "FAILED", "BLOCKED", "PARTIAL", "INTERRUPTED", "BUDGET_EXHAUSTED", "IN_PROGRESS"]


EXIT_EVIDENCE = 17
EXIT_SCOPE = 14
EXIT_ORACLE = 22
EXIT_GOVERNANCE = 23
EXIT_STALE_DELTA = 15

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
    harness: str | None
    baseline_sha: str
    candidate_sha: str | None
    started_at: str
    ended_at: str | None
    elapsed_seconds: float | None
    command_intervals: list[dict[str, Any]]
    unavailable: list[str]
    simulated: bool
    publication_status: str
    union_command_seconds: float | None = None
    classified_command_seconds: float | None = None
    unclassified_seconds: float | None = None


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


def _require_checkout_root(repo: Path) -> None:
    try:
        top = _git(repo, "rev-parse", "--show-toplevel")
        if top.returncode or not top.stdout.strip():
            raise ValueError("git checkout root unavailable")
        if Path(top.stdout.strip()).resolve() != repo.resolve():
            raise ValueError("git resolved a different checkout root")
    except OSError as exc:
        raise ValueError("git checkout inspection unavailable") from exc


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def path_in_write_set(path: str, write_set: list[str]) -> bool:
    norm = path.replace("\\", "/")
    for entry in write_set:
        ent = entry.replace("\\", "/").rstrip("/")
        if not ent or ent.startswith("#"):
            continue
        if norm == ent or norm.startswith(ent + "/"):
            return True
    return False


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


def _parse_status_paths_z(status_text: str) -> dict[str, set[str]]:
    buckets: dict[str, set[str]] = {"staged": set(), "unstaged": set(), "untracked": set()}
    if not status_text:
        return buckets
    if not status_text.endswith("\0"):
        raise ValueError("truncated git status")
    entries = iter(status_text[:-1].split("\0"))
    try:
        for line in entries:
            if len(line) < 4 or line[2] != " ":
                raise ValueError("invalid git status entry")
            index, work, path = line[0], line[1], line[3:]
            paths = [path]
            if index in "RC" or work in "RC":
                paths.append(next(entries))
            if any(not p or "\ufffd" in p for p in paths):
                raise ValueError("unreadable git status path")
            if index == work == "?":
                buckets["untracked"].update(paths)
                continue
            if index != " ":
                buckets["staged"].update(paths)
            if work != " ":
                buckets["unstaged"].update(paths)
    except StopIteration as exc:
        raise ValueError("truncated rename/copy status") from exc
    return buckets


def validate_staged_write_set(
    repo: Path,
    write_set: list[str],
    *,
    allow_missing: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Check staged owner paths; preserve foreign changes (R05)."""
    try:
        _require_checkout_root(repo)
        status = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
        if status.returncode:
            return False, {"error": f"git status failed: {status.stderr.strip()}"}
        buckets = _parse_status_paths_z(status.stdout)
    except (ValueError, OSError) as exc:
        return False, {"error": str(exc)}
    staged = buckets["staged"]
    owned_staged = {p for p in staged if path_in_write_set(p, write_set)}
    unauthorized_staged = staged - owned_staged
    missing_owner = [
        w
        for w in write_set
        if not w.startswith("#") and not any(s == w or s.startswith(w.rstrip("/") + "/") for s in staged)
    ]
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
    _require_checkout_root(repo)
    proc = _git(repo, "diff", "--name-status", "-z", "--find-renames", base, head, "--")
    if proc.returncode:
        raise ValueError(f"git diff failed: {proc.stderr.strip()}")
    if not proc.stdout:
        return []
    if not proc.stdout.endswith("\0"):
        raise ValueError("truncated git name-status output")
    fields = iter(proc.stdout[:-1].split("\0"))
    out: list[dict[str, str]] = []
    try:
        for code in fields:
            if not re.fullmatch(r"[ACDMRTUXB][0-9]*", code):
                raise ValueError("invalid git name-status record")
            first = next(fields)
            if code[0] in {"R", "C"}:
                second = next(fields)
                out.append({"status": code[0], "from": first, "to": second})
            else:
                out.append({"status": code[0], "path": first})
    except StopIteration as exc:
        raise ValueError("incomplete git name-status record") from exc
    if any(not p or "\ufffd" in p for change in out for k, p in change.items() if k != "status"):
        raise ValueError("unreadable git path")
    return out


def validate_incremental_commit(
    repo: Path,
    base: str,
    head: str,
    write_set: list[str],
) -> tuple[bool, dict[str, Any]]:
    """Every path touched between base and head must stay inside the write set (R05)."""
    try:
        changes = commit_incremental_paths(repo, base, head)
    except (ValueError, OSError) as exc:
        return False, {"error": str(exc), "changes": [], "unauthorized": []}
    unauthorized: list[dict[str, str]] = []
    for change in changes:
        paths = [change.get("path"), change.get("from"), change.get("to")]
        for raw in paths:
            if raw and not path_in_write_set(raw, write_set):
                unauthorized.append(change)
                break
    return not unauthorized, {"changes": changes, "unauthorized": unauthorized}


def planned_test_disposition(repo: Path, test_path: str) -> PlannedTestDisposition:
    rel = test_path.replace("\\", "/")
    at_head = _git(repo, "cat-file", "-e", f"HEAD:{rel}").returncode == 0
    if at_head:
        return "EXISTING"
    if (repo / rel).is_file():
        return "TO_CREATE"
    return "MISSING"


def validate_planned_tests(repo: Path, test_paths: list[str]) -> tuple[bool, dict[str, PlannedTestDisposition]]:
    """Authorized planned tests must exist on disk before collection is assessed (R05)."""
    detail: dict[str, PlannedTestDisposition] = {}
    for path in test_paths:
        disp = planned_test_disposition(repo, path)
        detail[path] = disp
    ok = all(v != "MISSING" for v in detail.values())
    return ok, detail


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
        return EXIT_ORACLE, "oracle mismatch"
    if witness.axes.get("acceptance") == "ACCEPTED" and witness.axes.get("governance") != "PASSED":
        return EXIT_GOVERNANCE, "acceptance without governance"
    if witness.axes.get("evidence") == "VALID" and witness.result == "FAIL":
        return EXIT_EVIDENCE, "valid evidence label with fail result"
    return 0, "ok"


def reject_witness_binding(
    witness: RequirementWitness,
    *,
    requirement_id: str,
    expected_oracle: str,
    expected_tree_sha: str | None = None,
) -> tuple[int, str]:
    """Reject evidence bound to the wrong requirement, oracle or candidate tree (R05)."""
    if witness.requirement_id != requirement_id:
        return EXIT_SCOPE, "requirement mismatch"
    code, msg = reject_oracle_substitution(witness, expected_oracle=expected_oracle)
    if code:
        return code, msg
    if expected_tree_sha and witness.tree_sha and witness.tree_sha != expected_tree_sha:
        return EXIT_STALE_DELTA, "candidate tree mismatch"
    if witness.result in {"PASS", "PARTIAL"}:
        if not witness.command:
            return EXIT_EVIDENCE, "pass without command"
        if witness.exit_code is None:
            return EXIT_EVIDENCE, "pass without exit code"
    if witness.result == "PASS" and witness.exit_code not in (0, None):
        return EXIT_EVIDENCE, "pass with non-zero exit code"
    if witness.result == "PASS" and not witness.tree_sha:
        return EXIT_EVIDENCE, "pass without candidate tree"
    if witness.result == "PASS" and witness.evidence_digest is None and witness.artifact is None:
        return EXIT_EVIDENCE, "pass without accessible digest"
    return 0, "ok"


def reject_axis_substitution(witness: RequirementWitness) -> tuple[int, str]:
    """Keep implementation, evidence, acceptance and governance axes separate (R06)."""
    if witness.axes.get("acceptance") == "ACCEPTED" and witness.result in {"FAIL", "BLOCKED"}:
        return EXIT_ORACLE, "historical fail counted as acceptance"
    if witness.oracle.startswith("P2C") and "ec04" in witness.locator.lower():
        return EXIT_ORACLE, "EC04 witness relabelled as P2C"
    if witness.axes.get("governance") == "PASSED" and witness.axes.get("acceptance") != "ACCEPTED":
        return EXIT_GOVERNANCE, "governance pass without acceptance"
    if witness.axes.get("implementation") == "IMPLEMENTED" and witness.axes.get("evidence") == "MISSING":
        return EXIT_EVIDENCE, "implemented without evidence"
    return 0, "ok"


def assess_ec_r6_trace(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Check observable order for R6; never manufacture independent acceptance."""
    required = (
        "lifespan_enter",
        "first_writer_acquired",
        "second_writer_denied",
        "lifespan_exit",
        "release_observed",
    )
    if not events or any(not isinstance(event, dict) for event in events):
        return {"result": "FAIL", "reason": "missing lifecycle trace"}
    indices: dict[str, int] = {}
    lease = events[0].get("lease_id")
    if not isinstance(lease, str) or not lease:
        return {"result": "FAIL", "reason": "unbound lease identity"}
    for index, event in enumerate(events):
        if event.get("lease_id") != lease:
            return {"result": "FAIL", "reason": "trace mixes leases"}
        kind = event.get("event")
        if kind in required:
            if kind in indices:
                return {"result": "FAIL", "reason": "duplicate lifecycle observation"}
            indices[kind] = index
    if set(indices) != set(required) or [indices[key] for key in required] != sorted(indices.values()):
        return {"result": "FAIL", "reason": "missing or misordered lifecycle/denial/release"}
    if any(event.get("event") == "manual_cleanup" for event in events[: indices["release_observed"] + 1]):
        return {"result": "FAIL", "reason": "manual cleanup before observing automatic release"}
    first = events[indices["first_writer_acquired"]].get("writer_id")
    second = events[indices["second_writer_denied"]].get("writer_id")
    if not first or not second or first == second:
        return {"result": "FAIL", "reason": "second writer identity not distinct"}
    return {"result": "PENDING_REVIEW", "reason": "ordered trace requires independent semantic inspection"}


def assess_named_population(expected_ids: list[str], observations: dict[str, Any]) -> dict[str, Any]:
    """An aggregate pass cannot stand in for the frozen named requirement set."""
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        return {"result": "FAIL", "reason": "invalid frozen denominator"}
    if set(observations) != set(expected_ids):
        return {
            "result": "FAIL",
            "reason": "named population differs from frozen denominator",
            "missing": sorted(set(expected_ids) - set(observations)),
            "unexpected": sorted(set(observations) - set(expected_ids)),
        }
    return {
        "result": "PENDING_REVIEW",
        "denominator": len(expected_ids),
        "reported_pass": sum(value == "PASS" for value in observations.values()),
    }


def equivalent_failure_cause(baseline: dict[str, Any], candidate: dict[str, Any]) -> bool:
    """Conservative exact identity/cause comparison, not equality of exit codes."""
    keys = (
        "node",
        "failure_type",
        "failure_message",
        "failure_frame",
        "fixture_identity",
        "environment_identity",
        "oracle",
    )
    if any(not isinstance(baseline.get(k), str) or not baseline[k] for k in keys):
        return False
    if type(baseline.get("exit_code")) is not int or baseline["exit_code"] == 0:
        return False
    return baseline["exit_code"] == candidate.get("exit_code") and all(baseline[k] == candidate.get(k) for k in keys)


def assess_af_landing_inputs(
    repo: Path,
    expected_tree: str,
    expected_ids: list[str],
    observations: dict[str, Any],
    evidence: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Validate the atomic evidence population before an independent AF review."""
    population = assess_named_population(expected_ids, observations)
    if population["result"] == "FAIL":
        return population
    required = {"owner_record", "reviewed_bindings", "generator_output", "validation", "remote"}
    if set(evidence) != required:
        return {
            "result": "FAIL",
            "reason": "missing atomic landing evidence",
            "missing": sorted(required - set(evidence)),
        }
    if not re.fullmatch(r"[0-9a-f]{40}", expected_tree):
        return {"result": "FAIL", "reason": "invalid candidate tree"}
    root = repo.resolve()
    for kind in sorted(required):
        item = evidence[kind]
        if not isinstance(item, dict) or item.get("tree_sha") != expected_tree:
            return {"result": "FAIL", "reason": f"candidate identity mismatch: {kind}"}
        try:
            path = (root / item["locator"]).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file() or digest_bytes(path.read_bytes()) != item["digest"]:
                return {"result": "FAIL", "reason": f"unverified evidence bytes: {kind}"}
        except (KeyError, OSError, TypeError, ValueError):
            return {"result": "FAIL", "reason": f"missing evidence bytes: {kind}"}
    # Local bytes alone do not prove review, generator semantics, or a live remote.
    return {
        **population,
        "reason": "atomic inputs available; independent domain and remote review required",
        "landed": False,
    }


def trial_disposition_from_ledger(ledger: Any) -> TrialDisposition:
    tasks = ledger.tasks or {}
    statuses = {v.get("status") for v in tasks.values()}
    if not tasks:
        return "IN_PROGRESS"
    if "FAILED" in statuses:
        return "FAILED"
    if "INTERRUPTED" in statuses:
        return "INTERRUPTED"
    if "BLOCKED" in statuses:
        if (ledger.recovery_attempts or 0) >= 2 and ledger.residual:
            return "BUDGET_EXHAUSTED"
        return "PARTIAL" if "DONE" in statuses else "BLOCKED"
    if statuses == {"DONE"}:
        if not ledger.simulated and any(not v.get("witnesses") for v in tasks.values()):
            return "PARTIAL"
        return "SUCCESS"
    return "IN_PROGRESS"


def _witness_result_for_task(task_status: str, disposition: TrialDisposition) -> ResultKind:
    if task_status == "DONE":
        return "PASS"
    if task_status == "BLOCKED":
        return "BLOCKED"
    if disposition == "BUDGET_EXHAUSTED":
        return "BLOCKED"
    if task_status == "IN_PROGRESS":
        return "PARTIAL"
    return "NOT_RUN"


def intervals_from_ledger_events(events: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    for key, evt in sorted(events.items()):
        op = str(evt.get("op", "unknown"))
        explicit_kind = evt.get("kind")
        kind = (
            explicit_kind
            if isinstance(explicit_kind, str)
            and explicit_kind
            in {"planning", "implementation", "validation", "recovery", "publication", "acceptance", "wait"}
            else {
                "next": "implementation",
                "record": "validation",
                "preflight": "planning",
                "qualify": "validation",
                "recover": "recovery",
            }.get(op, "unclassified")
        )
        at = evt.get("at")
        intervals.append(
            {
                "kind": kind,
                "event_key": key,
                "started_at": evt.get("started_at"),
                "ended_at": evt.get("ended_at"),
                "observed_at": at,
                "monotonic_start": evt.get("monotonic_start"),
                "monotonic_end": evt.get("monotonic_end"),
                "monotonic_seconds": evt.get("monotonic_seconds"),
                "execution_identity": evt.get("execution_identity"),
                "command": evt.get("command") or f"igx_gov sdd {op}",
                "exit_code": evt.get("exit_code"),
                "status": evt.get("status"),
                "source": evt.get("source", "ledger"),
                "checkpoint_locator": evt.get("checkpoint_locator"),
                "witness_dispositions": evt.get("witness_dispositions"),
            }
        )
    return intervals


def recover_execution_events(
    repo: Path,
    evidence_root: Path,
    events: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Include digest-verified session attempts lost before a ledger mutation.

    Checkpoints contribute observed timing and disposition only, never acceptance.
    An interrupted RUNNING record has no invented end or exit. Recovered successful
    attempts are deduplicated against their already committed ledger event.
    """
    repo = repo.resolve()
    evidence_root = evidence_root.resolve()
    if not evidence_root.is_relative_to((repo / ".tmp" / "session" / "sdd").resolve()):
        raise ValueError("execution checkpoints outside SDD evidence root")
    merged = dict(events)
    rejected: list[str] = []

    def attempt_key(record: dict[str, Any]) -> tuple[str, str, str] | None:
        identity, start, command = (record.get(k) for k in ("execution_identity", "started_at", "command"))
        if all(isinstance(v, str) and v for v in (identity, start, command)):
            return identity, start, command
        return None

    known = {attempt_key(event) for event in events.values()}
    for path in sorted(evidence_root.glob("*.execution.json")):
        locator = path.relative_to(repo).as_posix()
        try:
            if not path.resolve(strict=True).is_relative_to(evidence_root):
                raise ValueError("checkpoint outside session root")
            wrapper = json.loads(path.read_text(encoding="utf-8"))
            record = wrapper["record"]
            body = json.dumps(record, sort_keys=True) + "\n"
            if wrapper["digest"] != digest_bytes(body.encode("utf-8")):
                raise ValueError("checkpoint digest mismatch")
            if not isinstance(record, dict) or record.get("op") != "command":
                raise ValueError("invalid command checkpoint")
            key = attempt_key(record)
            if key is None:
                raise ValueError("missing command attempt identity")
            if record.get("status") not in {"RUNNING", "SUCCESS", "FAILED", "INTERRUPTED", "BUDGET_EXHAUSTED"}:
                raise ValueError("unknown attempt status")
            if record.get("status") in {"RUNNING", "INTERRUPTED"} and (
                record.get("ended_at") is not None
                or record.get("monotonic_end") is not None
                or record.get("monotonic_seconds") is not None
                or record.get("exit_code") is not None
            ):
                raise ValueError("unobserved end on interrupted attempt")
            if key in known:
                continue
            known.add(key)
            merged["checkpoint:" + path.name] = {
                **record,
                "kind": "validation",
                "source": "execution_checkpoint",
                "checkpoint_locator": locator,
            }
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            rejected.append(locator)
    return merged, rejected


def build_evc(
    witnesses: list[RequirementWitness],
    *,
    session_name: str,
    feature: str,
    plan_digest: str,
    simulated: bool,
    trial_disposition: TrialDisposition | None = None,
) -> dict[str, Any]:
    return {
        "evc_version": "IGX-SDD-v0.2",
        "feature": feature,
        "plan_digest": plan_digest,
        "session_name": session_name,
        "simulated": simulated,
        "requirements": [asdict(w) for w in witnesses],
        "trial_disposition": trial_disposition,
    }


def union_monotonic_seconds(intervals: list[dict[str, Any]]) -> float:
    """Union observed intervals only; never invent their endpoints."""
    spans: list[tuple[float, float]] = []
    for itv in intervals:
        start, end = itv.get("monotonic_start"), itv.get("monotonic_end")
        if type(start) not in (int, float) or type(end) not in (int, float):
            continue
        if math.isfinite(start) and math.isfinite(end) and 0 <= start <= end:
            spans.append((float(start), float(end)))
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)


def classified_monotonic_seconds(intervals: list[dict[str, Any]]) -> float:
    return union_monotonic_seconds(intervals)


def unclassified_wall_seconds(wall_seconds: float | None, classified: float) -> float | None:
    if wall_seconds is None:
        return None
    return max(0.0, wall_seconds - classified)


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
    harness: str | None = None,
) -> dict[str, Any]:
    unavailable = list(unavailable or [])
    if not harness and "harness" not in unavailable:
        unavailable.append("harness")
    elapsed = None
    if ended_at:
        try:
            start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            end = datetime.fromisoformat(ended_at.replace("Z", "+00:00"))
            elapsed = (end - start).total_seconds()
        except ValueError:
            unavailable.append("elapsed_seconds")
    union_cmd = union_monotonic_seconds(command_intervals)
    classified = classified_monotonic_seconds(command_intervals)
    unclassified = unclassified_wall_seconds(elapsed, union_cmd)
    if "token_accounting" not in unavailable:
        unavailable.append("token_accounting")
    if not any(itv.get("monotonic_seconds") is not None for itv in command_intervals):
        if "monotonic_command_duration" not in unavailable:
            unavailable.append("monotonic_command_duration")
    return asdict(
        DeliveryMetrics(
            methodology="IGX-SDD v0.2",
            session_name=session_name,
            harness=harness or None,
            baseline_sha=baseline_sha,
            candidate_sha=candidate_sha,
            started_at=started_at,
            ended_at=ended_at,
            elapsed_seconds=elapsed,
            command_intervals=command_intervals,
            unavailable=unavailable,
            simulated=simulated,
            publication_status=publication_status,
            union_command_seconds=union_cmd,
            classified_command_seconds=classified,
            unclassified_seconds=unclassified,
        )
    )


def build_session_report(
    repo: Path,
    ledger: Any,
    *,
    plan_digest: str = "UNAVAILABLE",
    ended_at: str | None = None,
    validated_task_ids: set[str] | None = None,
    execution_root: Path | None = None,
) -> dict[str, Any]:
    """Inline EVC/DMC for the enrolled session (R09)."""
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    disposition = trial_disposition_from_ledger(ledger)
    witnesses: list[RequirementWitness] = []
    validated = validated_task_ids or set()
    for task_id, task in ledger.tasks.items():
        task_status = str(task.get("status", "NOT_STARTED"))
        stored_task = task.get("witnesses") or []
        if stored_task and (ledger.simulated or task_id in validated):
            for raw in stored_task:
                witnesses.append(RequirementWitness(**raw))
            continue
        for req in task.get("requirements", []):
            result = "NOT_RUN" if task_status == "DONE" else _witness_result_for_task(task_status, disposition)
            witnesses.append(
                bind_witness(
                    requirement_id=req,
                    oracle="UNBOUND",
                    locator="MISSING",
                    command=None,
                    exit_code=None,
                    result=result,
                    tree_sha=None,
                    artifact=None,
                    implementation="IMPLEMENTED" if task_status == "DONE" else "NOT_STARTED",
                    evidence="INVALIDATED" if stored_task else "MISSING",
                )
            )
    if not ledger.simulated and disposition == "SUCCESS" and set(ledger.tasks) != validated:
        disposition = "PARTIAL"
    events = getattr(ledger, "events", {}) or {}
    rejected_checkpoints: list[str] = []
    if execution_root is not None and not ledger.simulated:
        events, rejected_checkpoints = recover_execution_events(repo, execution_root, events)
    intervals = intervals_from_ledger_events(events)
    publication = {
        "SUCCESS": "LOCAL",
        "BLOCKED": "BLOCKED",
        "PARTIAL": "PENDING",
        "BUDGET_EXHAUSTED": "BLOCKED",
        "INTERRUPTED": "INTERRUPTED",
        "FAILED": "FAILED",
        "IN_PROGRESS": "PENDING",
    }[disposition]
    unavailable = ["token_accounting"]
    if rejected_checkpoints:
        unavailable.append("rejected_execution_checkpoints")
    if ended_at is None:
        unavailable.append("session_end_time")
    evc = build_evc(
        witnesses,
        session_name=ledger.session_name,
        feature="IGX-SDD-v0.2",
        plan_digest=plan_digest,
        simulated=ledger.simulated,
        trial_disposition=disposition,
    )
    dmc = build_dmc(
        session_name=ledger.session_name,
        started_at=ledger.enrolled_at or datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        ended_at=ended_at,
        command_intervals=intervals,
        baseline_sha=getattr(ledger, "baseline_sha", None) or "UNAVAILABLE",
        candidate_sha=head or None,
        publication_status=publication,
        simulated=ledger.simulated,
        unavailable=unavailable,
        harness="cursor"
        if (not ledger.simulated and getattr(ledger, "client_id", None) and getattr(ledger, "generation_id", None))
        else None,
    )
    return {
        "evc": evc,
        "dmc": dmc,
        "residual": ledger.residual,
        "trial_disposition": disposition,
        "rejected_execution_checkpoints": rejected_checkpoints,
    }


def verify_publication_remote(
    repo: Path,
    *,
    owner_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Reconcile direct-development publication against a fresh remote ref.

    Remote ancestry alone does not establish that the authorized owner paths
    remain intact after another delivery advances development. This witness
    establishes Git identity only; it is not CI or independent acceptance.
    """
    remote_ref = "refs/remotes/origin/development"
    fetch = _git(repo, "fetch", "origin", f"refs/heads/development:{remote_ref}")
    payload: dict[str, Any] = {
        "fetch_exit": fetch.returncode,
        "remote_sha": None,
        "local_sha": None,
        "local_is_ancestor_of_remote": False,
        "owner_paths_verified": False,
        "owner_path_mismatches": [],
        "status": "UNVERIFIED",
    }
    if fetch.returncode:
        return payload
    remote = _git(repo, "rev-parse", "--verify", f"{remote_ref}^{{commit}}")
    local = _git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    if remote.returncode or local.returncode:
        return payload
    remote_sha, local_sha = remote.stdout.strip(), local.stdout.strip()
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (remote_sha, local_sha)):
        return payload
    payload.update(remote_sha=remote_sha, local_sha=local_sha)
    ancestry = _git(repo, "merge-base", "--is-ancestor", local_sha, remote_sha)
    if ancestry.returncode == 1:
        ahead = _git(repo, "merge-base", "--is-ancestor", remote_sha, local_sha)
        payload["status"] = {0: "NOT_PUBLISHED", 1: "DIVERGED"}.get(ahead.returncode, "UNVERIFIED")
        return payload
    if ancestry.returncode:
        return payload
    payload["local_is_ancestor_of_remote"] = True
    if remote_sha == local_sha:
        payload.update(owner_paths_verified=True, status="EXACT_REMOTE")
        return payload
    if not owner_paths:
        payload["status"] = "ANCESTOR_OWNER_SCOPE_REQUIRED"
        return payload
    # Compare mode, type, blob/tree identities and absence for every approved
    # owner path. A literal pathspec avoids wildcard expansion.
    mismatches = []
    for path in sorted(set(owner_paths)):
        if (
            not isinstance(path, str)
            or not path
            or path.startswith(("/", "\\"))
            or ".." in path.replace("\\", "/").split("/")
        ):
            return payload
        path = path.rstrip("/")
        if not path:
            return payload
        local_entry = _git(repo, "ls-tree", "-r", "-z", local_sha, "--", f":(literal){path}")
        remote_entry = _git(repo, "ls-tree", "-r", "-z", remote_sha, "--", f":(literal){path}")
        if local_entry.returncode or remote_entry.returncode:
            return payload
        if local_entry.stdout != remote_entry.stdout:
            mismatches.append(path)
    payload["owner_path_mismatches"] = mismatches
    payload["owner_paths_verified"] = not mismatches
    payload["status"] = "ANCESTOR_OWNER_DRIFT" if mismatches else "ANCESTOR_OWNER_VERIFIED"
    return payload


def _report_path(repo: Path, session_key: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_key):
        raise ValueError("invalid report session key")
    root = (repo / ".tmp" / "session" / "sdd").resolve()
    out = root / session_key / "report.json"
    if not out.resolve().is_relative_to(root):
        raise ValueError("report outside trusted root")
    return out


def persist_report(repo: Path, session_key: str, payload: dict[str, Any]) -> Path:
    out = _report_path(repo, session_key)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.pop("report_digest", None)
    payload["report_digest"] = digest_bytes((json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=".report-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, out)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return out


def load_persisted_report(
    repo: Path,
    session_key: str,
    *,
    plan_digest: str | None = None,
    candidate_sha: str | None = None,
) -> dict[str, Any] | None:
    out = _report_path(repo, session_key)
    if not out.is_file():
        return None
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        stored = data.get("report_digest")
        unsigned = {k: v for k, v in data.items() if k != "report_digest"}
        actual = digest_bytes((json.dumps(unsigned, sort_keys=True) + "\n").encode("utf-8"))
        if stored != actual:
            return None
        evc, dmc = data.get("evc"), data.get("dmc")
        if not isinstance(evc, dict) or not isinstance(dmc, dict):
            return None
        if plan_digest is not None and evc.get("plan_digest") != plan_digest:
            return None
        if candidate_sha is not None and dmc.get("candidate_sha") != candidate_sha:
            return None
        return data
    except (ValueError, OSError, TypeError):
        return None


def finalize_session_report(
    repo: Path,
    ledger: Any,
    session_key: str,
    *,
    plan_digest: str,
    ended_at: str | None = None,
    validated_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    report = build_session_report(
        repo,
        ledger,
        plan_digest=plan_digest,
        ended_at=ended_at,
        validated_task_ids=validated_task_ids,
        execution_root=_report_path(repo, session_key).parent,
    )
    path = persist_report(repo, session_key, report)
    stored = load_persisted_report(repo, session_key)
    if stored is None:
        raise OSError("failed to persist session report")
    stored["evidence_locator"] = path.relative_to(repo).as_posix()
    return stored


def commit_lineage(repo: Path, base: str, head: str) -> list[str]:
    proc = _git(repo, "rev-list", f"{base}..{head}", "--reverse")
    if proc.returncode != 0:
        raise ValueError(proc.stderr.strip() or "rev-list failed")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def validate_owner_commit_history(
    repo: Path,
    base: str,
    head: str,
    write_set: list[str],
) -> tuple[bool, dict[str, Any]]:
    """Validate every commit from the trusted base, including all merge parents.

    Callers must supply the actual trusted integration base, not an arbitrary
    candidate-selected revision. Unclassified merge changes fail conservatively.
    """
    try:
        _require_checkout_root(repo)
        ancestry = _git(repo, "merge-base", "--is-ancestor", base, head)
        if ancestry.returncode:
            return False, {"error": "base is not a verified ancestor", "unauthorized": []}
        commits = commit_lineage(repo, base, head)
    except (ValueError, OSError) as exc:
        return False, {"error": str(exc), "unauthorized": []}
    violations: list[dict[str, Any]] = []
    for commit in commits:
        try:
            parents_proc = _git(repo, "rev-list", "--parents", "-n", "1", commit)
        except OSError as exc:
            return False, {"error": str(exc), "commit": commit}
        if parents_proc.returncode:
            return False, {"error": "git parents failed", "commit": commit}
        parts = parents_proc.stdout.strip().split()
        if len(parts) < 2 or parts[0] != commit:
            return False, {"error": "invalid commit parents", "commit": commit}
        for parent in parts[1:]:
            ok, detail = validate_incremental_commit(repo, parent, commit, write_set)
            if not ok:
                if detail.get("error"):
                    return False, {"error": detail["error"], "commit": commit, "parent": parent}
                violations.extend(
                    {"commit": commit, "parent": parent, **change} for change in detail.get("unauthorized", [])
                )
                if not detail.get("unauthorized"):
                    return False, {"error": "unclassified history failure", "commit": commit}
    return not violations, {"commits": commits, "unauthorized": violations}


def validate_witness_pass(
    witness: RequirementWitness,
    *,
    requirement_id: str,
    expected_oracle: str,
    expected_tree_sha: str,
    expected_command: str,
    expected_node: str,
    artifact_repo: Path,
    fixture_identity: str,
    environment_identity: str,
    dependency_identity: str,
) -> tuple[int, str]:
    """Check a PASS against independently resolved expectations and real bytes.

    This is an evidence validator, not independent acceptance. The caller must
    resolve expectations from the approved contract and verified execution.
    """
    expected = (
        requirement_id,
        expected_oracle,
        expected_tree_sha,
        expected_command,
        expected_node,
        fixture_identity,
        environment_identity,
        dependency_identity,
    )
    if any(not isinstance(value, str) or not value.strip() for value in expected):
        return EXIT_EVIDENCE, "incomplete trusted witness expectations"
    if len(expected_tree_sha) != 40 or any(c not in "0123456789abcdef" for c in expected_tree_sha):
        return EXIT_EVIDENCE, "invalid expected candidate tree"
    code, msg = reject_witness_binding(
        witness,
        requirement_id=requirement_id,
        expected_oracle=expected_oracle,
        expected_tree_sha=expected_tree_sha,
    )
    if code:
        return code, msg
    if witness.result != "PASS" or type(witness.exit_code) is not int or witness.exit_code != 0:
        return EXIT_EVIDENCE, "pass requires an actual exit 0"
    if witness.tree_sha != expected_tree_sha:
        return EXIT_STALE_DELTA, "candidate tree mismatch"
    if witness.command != expected_command or witness.locator != expected_node:
        return EXIT_EVIDENCE, "execution command or collected node mismatch"
    if witness.axes.get("acceptance") != "PENDING" or witness.axes.get("governance") != "PENDING":
        return EXIT_GOVERNANCE, "executor witness cannot assign acceptance or governance"
    for key, value in (
        ("fixture_identity", fixture_identity),
        ("environment_identity", environment_identity),
        ("dependency_identity", dependency_identity),
    ):
        if witness.axes.get(key) != value:
            return EXIT_EVIDENCE, f"{key} missing or mismatched"
    digest = witness.evidence_digest
    if (
        not witness.artifact
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        return EXIT_EVIDENCE, "pass without verifiable artifact digest"
    try:
        root = artifact_repo.resolve(strict=True)
        art = (root / witness.artifact).resolve(strict=True)
        if not art.is_relative_to(root) or not art.is_file():
            return EXIT_EVIDENCE, "artifact outside trusted root or not a file"
        actual_digest = digest_bytes(art.read_bytes())
    except (OSError, RuntimeError, ValueError):
        return EXIT_EVIDENCE, "unverifiable artifact"
    if actual_digest != digest:
        return EXIT_EVIDENCE, "artifact digest mismatch"
    return 0, "ok"


def _witness_environment(repo: Path) -> str:
    import importlib.metadata
    import platform
    import sys

    lock = repo / "uv.lock"
    if not lock.is_file():
        raise ValueError("missing lockfile for witness execution")
    packages = sorted(
        (str(dist.metadata.get("Name", "")).lower(), dist.version) for dist in importlib.metadata.distributions()
    )
    return digest_bytes(
        json.dumps(
            {
                "lock": digest_bytes(lock.read_bytes()),
                "python": sys.version,
                "platform": platform.platform(),
                "packages": packages,
                "pytest_environment": {
                    name: digest_bytes(os.environ[name].encode("utf-8"))
                    for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "PYTHONPATH")
                    if name in os.environ
                },
            },
            sort_keys=True,
        ).encode("utf-8")
    )


def _witness_argv(repo: Path, node: str, artifact: Path) -> list[str]:
    import sys

    # --rootdir alone does not stop pytest inheriting an ancestor's ini or conftest.
    # Require the candidate's own tracked configuration; retain all its settings.
    repo = repo.resolve()
    config = next(
        (
            repo / name
            for name in (
                "pytest.ini",
                ".pytest.ini",
                "pyproject.toml",
                "tox.ini",
                "setup.cfg",
            )
            if (repo / name).is_file()
        ),
        None,
    )
    if config is None:
        raise ValueError("candidate has no local pytest configuration; ancestor configuration is not authorized")
    if not config.resolve().is_relative_to(repo):
        raise ValueError("pytest configuration outside candidate checkout")
    tracked = _git(repo, "ls-files", "--error-unmatch", "--", config.name)
    if tracked.returncode:
        raise ValueError("candidate pytest configuration must be tracked")
    return [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        f"--rootdir={repo}",
        f"--confcutdir={repo}",
        "-c",
        str(config),
        "-o",
        "junit_family=xunit1",
        node,
        f"--junitxml={artifact}",
    ]


def _check_exact_junit(junit: Path, node: str) -> None:
    import xml.etree.ElementTree as ET

    try:
        cases = list(ET.parse(junit).getroot().iter("testcase"))
    except (ET.ParseError, OSError) as exc:
        raise ValueError("invalid pytest JUnit artifact") from exc
    # Match pytest's own address mangling, preserving :: in parametrization IDs.
    address, bracket, params = node.partition("[")
    parts = address.split("::")
    expected_file = parts[0].replace("\\", "/")
    expected_class = expected_file.removesuffix(".py").replace("/", ".")
    if len(parts) > 2:
        expected_class += "." + ".".join(parts[1:-1])
    expected_name = parts[-1] + bracket + params
    if (
        len(parts) < 2
        or len(cases) != 1
        or cases[0].get("name") != expected_name
        or (cases[0].get("file") or "").replace("\\", "/") != expected_file
        or (cases[0].get("classname") or "").replace("\\", ".").replace("/", ".") != expected_class
        or any(cases[0].find(tag) is not None for tag in ("failure", "error", "skipped"))
    ):
        raise ValueError(f"JUnit does not prove exact passing collected node: {node}")


def validate_stored_task_witnesses(
    repo: Path, contract: Any, task_id: str, witnesses: list[dict[str, Any]], evidence_root: Path
) -> None:
    """Revalidate all stored nodes against the current tree, environment and actual artifacts."""

    repo = repo.resolve()
    evidence_root = evidence_root.resolve()
    if not evidence_root.is_relative_to((repo / ".tmp" / "session" / "sdd").resolve()):
        raise ValueError("invalid witness root")
    _require_checkout_root(repo)
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    status = _git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    if tree.returncode or status.returncode or status.stdout:
        raise ValueError("cannot verify current clean witness candidate")
    sha = tree.stdout.strip()
    env = _witness_environment(repo)
    expected = {
        (req, node) for req in contract.task_requirements[task_id] for node in contract.witness_nodes.get(req, ())
    }
    if not expected or any(not contract.witness_nodes.get(req) for req in contract.task_requirements[task_id]):
        raise ValueError("missing bound requirement witnesses")
    seen: set[tuple[str, str]] = set()
    for raw in witnesses:
        try:
            w = RequirementWitness(**raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid stored witness schema") from exc
        identity = (w.requirement_id, w.locator)
        if identity not in expected or identity in seen:
            raise ValueError("unexpected or duplicate stored witness")
        seen.add(identity)
        req, node = identity
        if not w.artifact:
            raise ValueError("missing witness artifact")
        artifact = (repo / w.artifact).resolve()
        if not artifact.is_relative_to(evidence_root):
            raise ValueError("stored witness artifact outside session root")
        fixture = _git(repo, "rev-parse", f"HEAD:{node.partition('::')[0]}")
        if fixture.returncode:
            raise ValueError("cannot verify witness fixture")
        argv = _witness_argv(repo, node, artifact)
        code, msg = validate_witness_pass(
            w,
            requirement_id=req,
            expected_oracle=contract.requirement_oracles[req],
            expected_tree_sha=sha,
            expected_command=json.dumps(argv, ensure_ascii=False),
            expected_node=node,
            artifact_repo=repo,
            fixture_identity=fixture.stdout.strip(),
            environment_identity=env,
            dependency_identity=sha,
        )
        if code:
            raise ValueError(msg)
        _check_exact_junit(artifact, node)
    if seen != expected:
        raise ValueError("incomplete exact-node witness population")


def find_reusable_execution(
    evidence_root: Path, execution_identity: str, node: str, *, repo: Path
) -> tuple[Path, dict[str, Any]] | None:
    """Recover a completed exact-input test from an intact local checkpoint."""

    for checkpoint in sorted(evidence_root.glob("*.execution.json")):
        try:
            wrapper = json.loads(checkpoint.read_text(encoding="utf-8"))
            record = wrapper["record"]
            body = json.dumps(record, sort_keys=True) + "\n"
            if wrapper["digest"] != digest_bytes(body.encode("utf-8")):
                continue
            if (
                record.get("execution_identity") != execution_identity
                or record.get("status") != "SUCCESS"
                or record.get("exit_code") != 0
            ):
                continue
            artifact = Path(record["artifact"]).resolve(strict=True)
            if (
                not artifact.is_relative_to(evidence_root.resolve())
                or digest_bytes(artifact.read_bytes()) != record["artifact_digest"]
            ):
                continue
            argv = _witness_argv(repo, node, artifact)
            if record.get("command_argv") != argv:
                continue
            _check_exact_junit(artifact, node)
            return artifact, record
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def execute_task_witnesses(
    repo: Path,
    contract: Any,
    task_id: str,
    evidence_root: Path,
    *,
    force_rerun: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run digest-approved exact pytest nodes; never accept caller-supplied PASS.

    Deliberately conservative: require a clean isolated checkout and rerun
    every mapped node. CI gates and semantic independent acceptance remain
    separate. Missing machine bindings cannot be replaced by aggregate tests.
    """

    repo = repo.resolve()
    evidence_root = evidence_root.resolve()
    allowed_root = (repo / ".tmp" / "session" / "sdd").resolve()
    if not evidence_root.is_relative_to(allowed_root):
        raise ValueError("witness artifact outside SDD evidence root")

    def git_value(*args: str) -> str:
        p = _git(repo, *args)
        if p.returncode:
            raise ValueError(f"git inspection failed: {args[0]}")
        return p.stdout.strip()

    def require_clean() -> None:
        if git_value("status", "--porcelain=v1", "--untracked-files=all"):
            raise ValueError("witness execution requires an isolated clean checkout")

    _require_checkout_root(repo)
    require_clean()
    tree = git_value("rev-parse", "HEAD^{tree}")
    env = _witness_environment(repo)
    evidence_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    reqs = contract.task_requirements.get(task_id)
    if not reqs:
        raise ValueError("unknown or empty witness task")
    for req in reqs:
        nodes = contract.witness_nodes.get(req)
        if not nodes:
            raise ValueError(f"no approved witness nodes for {req}")
        for node in nodes:
            path, sep, _ = node.partition("::")
            if not sep or not path.startswith("tests/") or ".." in path.split("/"):
                raise ValueError("invalid approved pytest node")
            fixture = git_value("rev-parse", f"HEAD:{path}")
            input_identity = digest_bytes(
                json.dumps(
                    {
                        "req": req,
                        "oracle": contract.requirement_oracles[req],
                        "tree": tree,
                        "fixture": fixture,
                        "environment": env,
                        "node": node,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            )
            recovered = None if force_rerun else find_reusable_execution(evidence_root, input_identity, node, repo=repo)
            if recovered:
                junit, recorded = recovered
            else:
                fd, raw = tempfile.mkstemp(dir=evidence_root, prefix=f"{req}-", suffix=".xml")
                os.close(fd)
                junit = Path(raw)
                junit.unlink()
                argv = _witness_argv(repo, node, junit)
                recorded = CommandIntervalRecorder().run(
                    argv,
                    cwd=repo,
                    execution_identity=input_identity,
                    checkpoint_path=junit.with_suffix(".execution.json"),
                    artifact_path=junit,
                )
                recorded["kind"] = "validation"
                intervals.append(recorded)
            argv = _witness_argv(repo, node, junit)
            identity = json.dumps(argv, ensure_ascii=False)
            if recorded["exit_code"] != 0 or not junit.is_file():
                raise ValueError(
                    f"required witness failed: {node}; status={recorded.get('status')}; "
                    f"exit={recorded.get('exit_code')}; "
                    f"checkpoint={junit.with_suffix('.execution.json')}; "
                    f"stdout={recorded.get('stdout_path')}; stderr={recorded.get('stderr_path')}"
                )
            _check_exact_junit(junit, node)
            require_clean()
            if git_value("rev-parse", "HEAD^{tree}") != tree or git_value("rev-parse", f"HEAD:{path}") != fixture:
                raise ValueError("candidate changed during witness")
            w = RequirementWitness(
                req,
                contract.requirement_oracles[req],
                node,
                identity,
                0,
                "PASS",
                tree,
                junit.relative_to(repo).as_posix(),
                digest_bytes(junit.read_bytes()),
                {
                    "implementation": "IMPLEMENTED",
                    "evidence": "VALID",
                    "acceptance": "PENDING",
                    "governance": "PENDING",
                    "fixture_identity": fixture,
                    "environment_identity": env,
                    "dependency_identity": tree,
                },
            )
            code, msg = validate_witness_pass(
                w,
                requirement_id=req,
                expected_oracle=contract.requirement_oracles[req],
                expected_tree_sha=tree,
                expected_command=identity,
                expected_node=node,
                artifact_repo=repo,
                fixture_identity=fixture,
                environment_identity=env,
                dependency_identity=tree,
            )
            if code:
                raise ValueError(msg)
            results.append(asdict(w))
    return results, intervals


@dataclass
class CommandIntervalRecorder:
    intervals: list[dict[str, Any]]

    def __init__(self) -> None:
        self.intervals: list[dict[str, Any]] = []

    def run(
        self,
        command: list[str],
        *,
        cwd: Path,
        execution_identity: str,
        checkpoint_path: Path | None = None,
        timeout_s: float = 600.0,
        artifact_path: Path | None = None,
    ) -> dict[str, Any]:
        started_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        mono_start = time.monotonic()
        record: dict[str, Any] = {
            "command": " ".join(command),
            "command_argv": list(command),
            "started_at": started_at,
            "ended_at": None,
            "monotonic_start": mono_start,
            "monotonic_end": None,
            "monotonic_seconds": None,
            "execution_identity": execution_identity,
            "exit_code": None,
            "op": "command",
            "status": "RUNNING",
        }

        def checkpoint() -> None:
            if checkpoint_path is None:
                return
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            body = json.dumps(record, sort_keys=True) + "\n"
            wrapper = {"record": record, "digest": digest_bytes(body.encode("utf-8"))}
            fd, tmp = tempfile.mkstemp(dir=checkpoint_path.parent, prefix=".execution-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(wrapper, sort_keys=True) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, checkpoint_path)
            finally:
                Path(tmp).unlink(missing_ok=True)

        checkpoint()
        try:
            proc = subprocess.run(command, cwd=cwd, capture_output=True, check=False, timeout=timeout_s)
            record.update(
                exit_code=proc.returncode,
                status="SUCCESS" if proc.returncode == 0 else "FAILED",
                stdout_digest=digest_bytes(proc.stdout),
                stderr_digest=digest_bytes(proc.stderr),
            )
            if checkpoint_path is not None:
                # Local evidence only. Do not copy command output into inline reports or publish it automatically.
                for name, output in (("stdout", proc.stdout), ("stderr", proc.stderr)):
                    log = checkpoint_path.with_suffix(f".{name}.log")
                    log.write_bytes(output)
                    record[f"{name}_path"] = str(log.resolve())
            if artifact_path is not None and artifact_path.is_file():
                record.update(
                    artifact=str(artifact_path.resolve()), artifact_digest=digest_bytes(artifact_path.read_bytes())
                )
        except subprocess.TimeoutExpired as exc:
            record["status"] = "BUDGET_EXHAUSTED"
            if checkpoint_path is not None:
                for name, output in (("stdout", exc.stdout), ("stderr", exc.stderr)):
                    if output is not None:
                        log = checkpoint_path.with_suffix(f".{name}.log")
                        log.write_bytes(output)
                        record[f"{name}_path"] = str(log.resolve())
                        record[f"{name}_digest"] = digest_bytes(output)
        except OSError as exc:
            record.update(status="FAILED", error_type=type(exc).__name__)
        except KeyboardInterrupt:
            record["status"] = "INTERRUPTED"
            checkpoint()
            self.intervals.append(record)
            raise
        mono_end = time.monotonic()
        record.update(
            ended_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            monotonic_end=mono_end,
            monotonic_seconds=max(0.0, mono_end - mono_start),
        )
        checkpoint()
        self.intervals.append(record)
        return record

    def fail_before_end(self, command: list[str], *, execution_identity: str) -> dict[str, Any]:
        started_at = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        mono_start = time.monotonic()
        record = {
            "command": " ".join(command),
            "started_at": started_at,
            "ended_at": None,
            "monotonic_start": mono_start,
            "monotonic_end": None,
            "monotonic_seconds": None,
            "execution_identity": execution_identity,
            "exit_code": None,
            "op": "command",
            "status": "interrupted",
        }
        self.intervals.append(record)
        return record


def verify_checkpoint_digest(report_path: Path) -> tuple[bool, str]:
    try:
        if not report_path.is_file():
            return False, "missing checkpoint"
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return False, "invalid checkpoint schema"
        stored = raw.pop("report_digest", None)
        if not stored:
            return False, "missing digest"
        calc = digest_bytes((json.dumps(raw, sort_keys=True) + "\n").encode("utf-8"))
        if calc != stored:
            return False, "digest mismatch"
        return True, "ok"
    except (ValueError, OSError, TypeError):
        return False, "unreadable checkpoint"


def review_artifact_readiness(
    repo: Path, locator: str, *, max_age_seconds: int = 86_400
) -> tuple[bool, dict[str, Any]]:
    path = (repo / locator).resolve()
    if not path.is_file():
        return False, {"error": "artifact missing", "locator": locator}
    age = time.time() - path.stat().st_mtime
    if age > max_age_seconds:
        return False, {"error": "artifact expired", "locator": locator, "age_seconds": age}
    return True, {"locator": locator, "digest": digest_bytes(path.read_bytes())}


# Dedicated correction-candidate CI evidence (not a domain acceptance or pilot result).
SDD_CI_PLAN = "governance/tickets/plans/PLAN_T-IGX-099-A.md"
SDD_CI_TICKET = "governance/tickets/T-IGX-099-A.md"
SDD_CI_WORKFLOW = ".github/workflows/unit-tests.yml"
SDD_CI_SCHEMA = "igx.sdd.correction-ci.v1"
SDD_CI_COMMANDS = ("strict_ref", "plan_approval", "ticket_lifecycle", "sync_agent_env", "pytest")


def _ci_candidate_identity(repo: Path, candidate: str, base: str) -> dict[str, str]:
    from scripts.governance.igx_gov.sdd import plan_digest_text

    for sha in (candidate, base):
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("CI requires full immutable commit identities")
    if candidate == base:
        raise ValueError("empty correction qualification range")
    tree = _git(repo, "rev-parse", "--verify", f"{candidate}^{{tree}}")
    plan = _git(repo, "show", f"{candidate}:{SDD_CI_PLAN}")
    workflow = _git(repo, "rev-parse", "--verify", f"{candidate}:{SDD_CI_WORKFLOW}")
    ancestor = _git(repo, "merge-base", "--is-ancestor", base, candidate)
    if any(p.returncode for p in (tree, plan, workflow, ancestor)):
        raise ValueError("cannot resolve CI candidate, workflow, plan or base")
    return {
        "candidate_sha": candidate,
        "candidate_tree": tree.stdout.strip(),
        "base_sha": base,
        "plan_digest": plan_digest_text(plan.stdout),
        "workflow_blob": workflow.stdout.strip(),
    }


def _ci_test_modules(repo: Path, candidate: str) -> list[str]:
    import shlex

    plan = _git(repo, "show", f"{candidate}:{SDD_CI_PLAN}")
    if plan.returncode:
        raise ValueError("missing frozen CI test contract")
    lines = [line for line in plan.stdout.splitlines() if line.startswith("- uv run --no-sync pytest -q ")]
    if len(lines) != 1:
        raise ValueError("ambiguous frozen pytest contract")
    modules = shlex.split(lines[0])[6:]
    if (
        len(modules) != 10
        or len(set(modules)) != len(modules)
        or any(not re.fullmatch(r"tests/unit/governance/test_[a-z0-9_]+\.py", path) for path in modules)
    ):
        raise ValueError("unexpected frozen pytest module population")
    return modules


def _ci_junit_population(data: bytes, modules: list[str]) -> int:
    import xml.etree.ElementTree as ET

    cases = list(ET.fromstring(data).iter("testcase"))
    expected = set(modules)
    seen = set()
    nodes = set()
    for case in cases:
        file = (case.get("file") or "").replace("\\", "/")
        node = (file, case.get("classname"), case.get("name"))
        if (
            file not in expected
            or not case.get("name")
            or node in nodes
            or any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
        ):
            raise ValueError("CI JUnit contains a nonpassing, duplicate or unexpected node")
        seen.add(file)
        nodes.add(node)
    if seen != expected:
        raise ValueError("incomplete CI JUnit module population")
    return len(cases)


def run_correction_ci(repo: Path, candidate: str, base: str, output: Path) -> dict[str, Any]:
    """Run the frozen correction contract in the exact CI checkout."""
    import sys

    identity = _ci_candidate_identity(repo, candidate, base)
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch":
        raise ValueError("dedicated CI qualification requires its actual workflow")
    if os.environ.get("GITHUB_SHA") != candidate or _git(repo, "rev-parse", "HEAD").stdout.strip() != candidate:
        raise ValueError("CI checkout differs from dispatched candidate")
    if _git(repo, "diff", "--quiet", "HEAD", "--").returncode:
        raise ValueError("CI tracked checkout differs from candidate")
    repo = repo.resolve()
    output = output.resolve()
    if not output.is_relative_to(repo / ".tmp" / "ci") or output.exists():
        raise ValueError("CI evidence requires a fresh .tmp/ci directory")
    output.mkdir(parents=True)
    modules = _ci_test_modules(repo, candidate)
    commands = {
        "strict_ref": [
            sys.executable,
            "scripts/governance/verify_commit_ticket_refs.py",
            "--ci",
            "--mode",
            "range",
            "--rev-range",
            f"{base}..{candidate}",
        ],
        "plan_approval": [
            sys.executable,
            "scripts/governance/verify_plan_approval.py",
            SDD_CI_TICKET,
            "--plan",
            SDD_CI_PLAN,
        ],
        "ticket_lifecycle": [
            sys.executable,
            "scripts/governance/verify_ticket_lifecycle.py",
            SDD_CI_TICKET,
            "--plan",
            SDD_CI_PLAN,
        ],
        "sync_agent_env": [sys.executable, "scripts/governance/sync_agent_env.py", "--check"],
        "pytest": [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-o",
            "junit_family=xunit1",
            *modules,
            f"--junitxml={output / 'junit.xml'}",
        ],
    }
    records = []
    for name, argv in commands.items():
        record = CommandIntervalRecorder().run(
            argv,
            cwd=repo,
            execution_identity=f"{candidate}:{name}",
            checkpoint_path=output / f"{name}.json",
            timeout_s=600,
        )
        records.append({"name": name, "status": record["status"], "exit_code": record["exit_code"]})
        if record["status"] != "SUCCESS" or record["exit_code"] != 0:
            break
    passed = [r["name"] for r in records] == list(SDD_CI_COMMANDS) and all(
        r["status"] == "SUCCESS" and r["exit_code"] == 0 for r in records
    )
    count = _ci_junit_population((output / "junit.xml").read_bytes(), modules) if passed else None
    if (
        _git(repo, "rev-parse", "HEAD").stdout.strip() != candidate
        or _git(repo, "diff", "--quiet", "HEAD", "--").returncode
    ):
        raise ValueError("candidate changed during CI")
    files = {path.name: digest_bytes(path.read_bytes()) for path in output.iterdir() if path.is_file()}
    manifest = {
        "schema": SDD_CI_SCHEMA,
        **identity,
        "repository": os.environ["GITHUB_REPOSITORY"],
        "run_id": int(os.environ["GITHUB_RUN_ID"]),
        "run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "modules": modules,
        "commands": records,
        "files": files,
        "passing_nodes": count,
        "status": "PASS" if passed else "FAIL",
        "independent_acceptance": "PENDING",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_correction_ci_archive(
    archive: bytes,
    *,
    identity: dict[str, str],
    modules: list[str],
    repository: str,
    run_id: int,
    attempt: int,
    expected_nodes: int,
) -> dict[str, Any]:
    """Validate downloaded bytes against independently resolved immutable expectations."""
    import io
    import xml.etree.ElementTree as ET
    import zipfile

    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            entries = bundle.infolist()
            names = [entry.filename for entry in entries]
            if (
                len(names) != len(set(names))
                or any(not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or name in {".", ".."} for name in names)
                or sum(entry.file_size for entry in entries) > 64 * 1024 * 1024
            ):
                raise ValueError("invalid CI archive population")
            manifest = json.loads(bundle.read("manifest.json"))
            expected = {
                "schema": SDD_CI_SCHEMA,
                **identity,
                "repository": repository,
                "run_id": run_id,
                "run_attempt": attempt,
                "modules": modules,
                "status": "PASS",
                "independent_acceptance": "PENDING",
            }
            if any(manifest.get(k) != v for k, v in expected.items()):
                raise ValueError("CI manifest identity or disposition mismatch")
            files = manifest["files"]
            if not isinstance(files, dict) or set(files) != set(names) - {"manifest.json"}:
                raise ValueError("CI archive manifest population mismatch")
            for name, digest in files.items():
                if digest_bytes(bundle.read(name)) != digest:
                    raise ValueError(f"CI evidence digest mismatch: {name}")
            records = manifest["commands"]
            if records != [{"name": name, "status": "SUCCESS", "exit_code": 0} for name in SDD_CI_COMMANDS]:
                raise ValueError("CI mandatory command population mismatch")
            for name in SDD_CI_COMMANDS:
                wrapper = json.loads(bundle.read(f"{name}.json"))
                record = wrapper["record"]
                if wrapper["digest"] != digest_bytes((json.dumps(record, sort_keys=True) + "\n").encode("utf-8")):
                    raise ValueError("CI command checkpoint digest mismatch")
                if (
                    record.get("execution_identity") != f"{identity['candidate_sha']}:{name}"
                    or record.get("status") != "SUCCESS"
                    or record.get("exit_code") != 0
                ):
                    raise ValueError("CI command checkpoint identity mismatch")
                for stream in ("stdout", "stderr"):
                    if record.get(f"{stream}_digest") != digest_bytes(bundle.read(f"{name}.{stream}.log")):
                        raise ValueError("CI command log digest mismatch")
            count = _ci_junit_population(bundle.read("junit.xml"), modules)
            if count != expected_nodes or manifest["passing_nodes"] != count:
                raise ValueError("CI JUnit count differs from independently expected population")
            return manifest
    except (OSError, KeyError, TypeError, AttributeError, zipfile.BadZipFile, ET.ParseError) as exc:
        raise ValueError("invalid CI evidence archive") from exc


def read_correction_ci(
    repo: Path,
    candidate: str,
    base: str,
    repository: str,
    run_id: int,
    attempt: int,
    expected_nodes: int,
) -> dict[str, Any]:
    """Read GitHub metadata first, then recover the exact retained CI artifact."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or min(run_id, attempt, expected_nodes) < 1:
        raise ValueError("invalid CI read parameters")
    identity = _ci_candidate_identity(repo, candidate, base)
    modules = _ci_test_modules(repo, candidate)

    def api(path: str) -> bytes:
        result = subprocess.run(["gh", "api", path], cwd=repo, capture_output=True, check=False, timeout=120)
        if result.returncode:
            raise ValueError(f"GitHub CI evidence API unavailable: {path}")
        return result.stdout

    prefix = f"repos/{repository}/actions"
    run = json.loads(api(f"{prefix}/runs/{run_id}"))
    if (
        run.get("id"),
        run.get("head_sha"),
        run.get("run_attempt"),
        run.get("event"),
        run.get("status"),
        run.get("conclusion"),
        run.get("path"),
    ) != (run_id, candidate, attempt, "workflow_dispatch", "completed", "success", SDD_CI_WORKFLOW) or run.get(
        "repository", {}
    ).get("full_name") != repository:
        raise ValueError("remote workflow identity or conclusion mismatch")
    jobs = json.loads(api(f"{prefix}/runs/{run_id}/attempts/{attempt}/jobs?per_page=100"))
    matches = [job for job in jobs["jobs"] if job.get("name") == "sdd-correction-qualification"]
    if len(matches) != 1 or matches[0].get("conclusion") != "success":
        raise ValueError("required CI qualification job absent or unsuccessful")
    job = matches[0]
    for step_name in ("Execute exact correction contract", "Upload exact correction evidence"):
        steps = [step for step in job.get("steps", []) if step.get("name") == step_name]
        if len(steps) != 1 or steps[0].get("conclusion") != "success":
            raise ValueError(f"required CI step absent or unsuccessful: {step_name}")
    artifacts = json.loads(api(f"{prefix}/runs/{run_id}/artifacts?per_page=100"))
    name = f"igx-sdd-correction-{candidate}-{run_id}-{attempt}"
    matches = [item for item in artifacts["artifacts"] if item.get("name") == name]
    if len(matches) != 1 or matches[0].get("expired") is not False:
        raise ValueError("exact retained CI artifact missing or expired")
    artifact = matches[0]
    artifact_id = artifact["id"]
    if type(artifact_id) is not int or artifact_id < 1 or not 0 < artifact.get("size_in_bytes", 0) <= 64 * 1024 * 1024:
        raise ValueError("invalid CI artifact identity or size")
    archive = api(f"{prefix}/artifacts/{artifact_id}/zip")
    digest = digest_bytes(archive)
    if artifact.get("digest") != f"sha256:{digest}":
        raise ValueError("GitHub artifact archive digest mismatch or unavailable")
    manifest = validate_correction_ci_archive(
        archive,
        identity=identity,
        modules=modules,
        repository=repository,
        run_id=run_id,
        attempt=attempt,
        expected_nodes=expected_nodes,
    )
    recovered_root = (repo / ".tmp" / "ci" / "sdd-recovered").resolve()
    if not recovered_root.is_relative_to(repo.resolve()):
        raise ValueError("CI recovery directory outside checkout")
    recovered_root.mkdir(parents=True, exist_ok=True)
    target = recovered_root / f"{candidate}-{run_id}-{attempt}-{artifact_id}.zip"
    if not target.resolve().is_relative_to(recovered_root):
        raise ValueError("CI recovery target outside evidence directory")
    if target.exists():
        if digest_bytes(target.read_bytes()) != digest:
            raise ValueError("existing recovered archive has different bytes")
    else:
        fd, tmp = tempfile.mkstemp(dir=recovered_root, prefix=".recovery-", suffix=".zip")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(archive)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)
    return {
        "status": "CI_EVIDENCE_VERIFIED",
        "artifact_id": artifact_id,
        "artifact_locator": f"https://github.com/{repository}/actions/runs/{run_id}/artifacts/{artifact_id}",
        "recovered_archive": str(target.relative_to(repo.resolve()).as_posix()),
        "archive_sha256": digest,
        "expires_at": artifact.get("expires_at"),
        "manifest": manifest,
        "independent_acceptance": "PENDING",
    }
