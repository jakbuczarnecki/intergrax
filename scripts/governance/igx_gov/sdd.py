# © Artur Czarnecki. All rights reserved.
"""IGX-SDD v0.2 — opt-in delivery contract, session ledger and scope gates."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[3]
_DELIVERY_MARKER = "IGX-SDD v0.2"
_FEATURE_ID = "IGX-SDD"
_FEATURE_REVISION = "v0.2"
_DELTA_REF_RE = re.compile(r"^([^@#\s]+)@([0-9a-f]{40})#([A-Za-z0-9][A-Za-z0-9._-]*)$")
_FIELD_RE = re.compile(
    r"^(DELIVERY_METHOD|SESSION_NAME|TICKET|DELTA_REF)\s*:\s*(.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_EXECUTION_REPOSITORY_RE = re.compile(
    r"^EXECUTION_REPOSITORY\s*:\s*(.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_ENROLLMENT_RECOVERY_RE = re.compile(
    r"^ENROLLMENT_RECOVERY\s*:\s*(confirm|authorized)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_OWNERSHIP_TRANSFER_RE = re.compile(
    r"^OWNERSHIP_TRANSFER\s*:\s*(confirm|authorized)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_DIGEST_RE = re.compile(r"^Plan digest:\s*([0-9a-f]{64})\s*$", re.MULTILINE | re.IGNORECASE)
_APPROVED_RE = re.compile(r"^Approved:\s*.+$", re.MULTILINE)
_WRITE_SET_HEAD = "## Exact write set"
_REQ_TASK_RE = re.compile(r"^(R\d{2})\s*/\s*(K\d+)\b", re.MULTILINE)
_BASELINE_SHA_RE = re.compile(r"^Baseline:\s*([0-9a-f]{40})\b", re.MULTILINE | re.IGNORECASE)
_TICKET_PLAN_RE = re.compile(r"^Plan:\s*(\S+)\s*$", re.MULTILINE)
_REQ_ID_RE = re.compile(r"^R\d{2}$")
_NAMED_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_DELTA_ALIASES = {"K1-K5": "K5"}
_TASK_STATUSES = frozenset({"NOT_STARTED", "READY", "IN_PROGRESS", "DONE", "FAILED", "BLOCKED", "INTERRUPTED"})

# Distinct CLI exit codes (failure-cause equivalence — R06).
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_PREFLIGHT = 10
EXIT_STALE_APPROVAL = 11
EXIT_HANDOFF_INCOMPLETE = 12
EXIT_HANDOFF_CONFLICT = 13
EXIT_SCOPE = 14
EXIT_STALE_DELTA = 15
EXIT_EVIDENCE = 17
EXIT_LEDGER_REVISION = 19
EXIT_FINISH_CONTINUE = 20
EXIT_BLOCKED = 21
EXIT_ORACLE = 22
EXIT_GOVERNANCE = 23


@dataclass(frozen=True)
class HandoffFields:
    delivery_method: str
    session_name: str
    ticket: str
    delta_ref: str
    execution_repository: str | None = None


@dataclass
class ExecutableContract:
    feature_id: str
    feature_revision: str
    session_name: str
    ticket: str
    plan_path: str
    plan_sha: str
    delta_id: str
    plan_digest: str
    baseline_sha: str
    publication_mode: str
    write_set: list[str]
    requirements: list[str]
    task_order: tuple[str, ...]
    task_requirements: dict[str, tuple[str, ...]]
    task_dependencies: dict[str, tuple[str, ...]]
    test_commands: list[str]
    commands: dict[str, str]
    requirement_oracles: dict[str, str]
    task_owners: dict[str, str]
    recovery_budget: int
    authority: str
    branch_worktree: str
    baseline_identity: str
    test_dispositions: dict[str, str]
    witness_nodes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    external_dependencies: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    contract_schema: str = "igx.sdd.executable.v1"
    requirement_sources: dict[str, str] = field(default_factory=dict)


@dataclass
class LedgerState:
    repo_key: str
    session_name: str
    ticket: str
    delta_ref: str
    revision: int = 0
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    events: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_head: str | None = None
    residual: dict[str, Any] | None = None
    residual_fingerprint: str | None = None
    recovery_attempts: int = 0
    enrolled_at: str | None = None
    simulated: bool = False
    task_order: list[str] = field(default_factory=list)
    client_id: str | None = None
    generation_id: str | None = None
    continuation_budget: int = 5
    last_continuation_fp: str | None = None
    baseline_sha: str | None = None
    contract_digest: str | None = None
    publication_base_sha: str | None = None
    recovery_history: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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


def _repo_toplevel(start: Path | None = None) -> Path:
    checkout = start or Path.cwd()
    proc = _git(checkout, "rev-parse", "--show-toplevel")
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError("cannot resolve git toplevel")
    return Path(proc.stdout.strip()).resolve()


def _normalize_plan_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip() + "\n"


def plan_digest_text(text: str) -> str:
    return hashlib.sha256(_normalize_plan_text(text).encode("utf-8")).hexdigest()


def parse_field_block(text: str) -> HandoffFields:
    found: dict[str, str] = {}
    seen: dict[str, int] = {}
    for match in _FIELD_RE.finditer(text):
        key = match.group(1).upper()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            raise ValueError(f"duplicate handoff field {key}")
        found[key] = match.group(2).strip()
    missing = [k for k in ("DELIVERY_METHOD", "SESSION_NAME", "TICKET", "DELTA_REF") if k not in found]
    if missing:
        raise ValueError(f"missing handoff fields: {', '.join(missing)}")
    exec_matches = list(_EXECUTION_REPOSITORY_RE.finditer(text))
    if len(exec_matches) > 1:
        raise ValueError("duplicate handoff field EXECUTION_REPOSITORY")
    execution_repository = exec_matches[0].group(1).strip() if exec_matches else None
    return HandoffFields(
        delivery_method=found["DELIVERY_METHOD"],
        session_name=found["SESSION_NAME"],
        ticket=found["TICKET"],
        delta_ref=found["DELTA_REF"],
        execution_repository=execution_repository or None,
    )


def parse_prose_handoff(text: str) -> HandoffFields:
    """Polish or English prose with the same four logical fields."""
    return parse_field_block(text)


def handoff_requests_enrollment_recovery(text: str) -> bool:
    """Explicit operator recovery marker; never inferred from ambiguous binding alone."""
    return bool(_ENROLLMENT_RECOVERY_RE.search(text))


def handoff_requests_ownership_transfer(text: str) -> bool:
    """Explicit operator ownership-transfer marker for publication-only closeout."""
    return bool(_OWNERSHIP_TRANSFER_RE.search(text))


def parse_delta_ref(delta_ref: str) -> tuple[str, str, str]:
    match = _DELTA_REF_RE.match(delta_ref.strip())
    if not match:
        raise ValueError("invalid DELTA_REF; expected path@40-hex-sha#delta")
    path, sha, delta = match.group(1), match.group(2).lower(), match.group(3)
    return path.replace("\\", "/"), sha, delta


def _read_plan_section_write_set(plan_text: str) -> list[str]:
    lines = plan_text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == _WRITE_SET_HEAD), None)
    if start is None:
        return []
    out: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        stripped = line.strip()
        if stripped and re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", stripped):
            if any(part in {".", ".."} for part in stripped.split("/")) or stripped.split("/")[0].lower() in {
                ".git",
                ".tmp",
            }:
                raise ValueError("invalid owner write path")
            if stripped in out:
                raise ValueError("duplicate owner write path")
            out.append(stripped)
    return out


def _read_plan_test_contract(plan_text: str) -> list[str]:
    lines = plan_text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "## Test contract"), None)
    if start is None:
        return []
    out: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        stripped = line.strip()
        if stripped.startswith("- uv run"):
            out.append(stripped[1:].strip())
        elif stripped.startswith("uv run") or stripped.startswith("python "):
            out.append(stripped.lstrip("- "))
    return out


def _task_sort_key(task_id: str) -> int:
    match = re.match(r"^K(\d+)$", task_id)
    if match:
        return int(match.group(1))
    return 10_000 + sum(ord(c) for c in task_id)


def parse_frozen_requirements(plan_text: str) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Deterministic K/R mapping from the approved plan (R01–R02)."""
    by_task: dict[str, list[str]] = {}
    req_owner: dict[str, str] = {}
    for match in _REQ_TASK_RE.finditer(plan_text):
        req_id, task_id = match.group(1), match.group(2)
        if not _REQ_ID_RE.match(req_id):
            raise ValueError(f"invalid requirement id {req_id}")
        prior = req_owner.get(req_id)
        if prior:
            raise ValueError(f"duplicate requirement {req_id}")
        req_owner[req_id] = task_id
        by_task.setdefault(task_id, []).append(req_id)
    if not by_task:
        raise ValueError("plan missing frozen requirements")
    task_order = tuple(sorted(by_task.keys(), key=_task_sort_key))
    task_reqs = {task: tuple(reqs) for task, reqs in sorted(by_task.items())}
    for idx, task_id in enumerate(task_order):
        if idx and _task_sort_key(task_id) != _task_sort_key(task_order[idx - 1]) + 1:
            raise ValueError(f"missing dependency task node before {task_id}")
    return task_reqs, task_order


def resolve_publication_mode(plan_text: str) -> str:
    if re.search(r"Use\s+DIRECT_DEVELOPMENT\s+for\s+this\s+ticket", plan_text, re.IGNORECASE):
        return "DIRECT_DEVELOPMENT"
    if re.search(r"Use\s+AUTHORIZED_INTEGRATION\s+for\s+this\s+ticket", plan_text, re.IGNORECASE):
        return "AUTHORIZED_INTEGRATION"
    modes = re.findall(r"\b(DIRECT_DEVELOPMENT|AUTHORIZED_INTEGRATION)\b", plan_text)
    if not modes:
        raise ValueError("plan missing publication mode")
    uniq = sorted(set(modes))
    if len(uniq) != 1:
        raise ValueError("conflicting publication modes")
    return uniq[0]


def _plan_baseline_sha(plan_text: str, plan_sha: str) -> str:
    match = _BASELINE_SHA_RE.search(plan_text)
    return match.group(1).lower() if match else plan_sha


def _assert_trusted_approval(repo: Path, ticket_rel: str, ticket_text: str) -> None:
    from scripts.governance.ticket_approval import EXCEPTIONS_REL, Git, check_ticket, load_exceptions

    git = Git(repo)
    trusted = git.rev_parse("refs/remotes/origin/development")
    if not trusted:
        raise ValueError("trusted approval ref origin/development is missing")
    trusted_text = git.show(trusted, ticket_rel)
    if trusted_text is None or trusted_text != ticket_text:
        raise ValueError("ticket approval not identical to trusted origin/development")
    from scripts.governance.ticket_approval import POST_PLAN_STATES, parse_state

    if parse_state(trusted_text) not in POST_PLAN_STATES - {"closed"}:
        raise ValueError("ticket lifecycle does not authorize implementation")
    exc_blob = git.show(trusted, EXCEPTIONS_REL)
    exceptions, exc_errors = load_exceptions(exc_blob)
    if exc_errors:
        raise ValueError("approval exceptions invalid: " + "; ".join(exc_errors))
    result = check_ticket(git, ticket_rel, trusted_text, trusted, exceptions, allow_exceptions=True)
    if not result.ok:
        raise ValueError("stale or missing ticket approval: " + "; ".join(result.errors))


def validate_executable_contract(contract: ExecutableContract) -> None:
    """Validate complete scoped graph and one-to-one requirement ownership (R01)."""
    scoped = set(contract.task_requirements)
    if not scoped or set(contract.task_dependencies) != scoped or set(contract.task_owners) != scoped:
        raise ValueError("incomplete or orphan task graph")
    if len(contract.task_order) != len(set(contract.task_order)) or not scoped.issubset(contract.task_order):
        raise ValueError("duplicate or missing task order entry")
    if any(not str(contract.task_owners[task]).strip() for task in scoped):
        raise ValueError("missing task owner")
    schema = getattr(contract, "contract_schema", "igx.sdd.executable.v1")
    id_pattern = _NAMED_ID_RE if schema == "igx.sdd.executable.v2" else _REQ_ID_RE
    if any(not isinstance(req, str) or not id_pattern.fullmatch(req) for req in contract.requirements):
        raise ValueError("invalid requirement id")
    if schema == "igx.sdd.executable.v2":
        if set(contract.requirement_sources) != set(contract.requirements):
            raise ValueError("unbound requirement sources")
        if any(not isinstance(task, str) or not _NAMED_ID_RE.fullmatch(task) for task in scoped):
            raise ValueError("invalid task id")
    declared = set(contract.requirements)
    assigned = [req for reqs in contract.task_requirements.values() for req in reqs]
    if len(declared) != len(contract.requirements) or len(assigned) != len(set(assigned)):
        raise ValueError("duplicate requirement id")
    if set(assigned) != declared or not declared or any(not reqs for reqs in contract.task_requirements.values()):
        raise ValueError("orphan or missing requirement")
    if set(contract.requirement_oracles) != declared or any(
        not str(oracle).strip() for oracle in contract.requirement_oracles.values()
    ):
        raise ValueError("missing or unbound requirement oracle")
    if not contract.test_commands:
        raise ValueError("missing mandatory test commands")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(task: str) -> None:
        if task in visiting:
            raise ValueError(f"dependency cycle at {task}")
        if task in visited:
            return
        visiting.add(task)
        deps = contract.task_dependencies[task]
        if len(deps) != len(set(deps)):
            raise ValueError(f"duplicate dependency for {task}")
        for dep in deps:
            if dep not in scoped:
                raise ValueError(f"missing dependency node {dep}")
            visit(dep)
        visiting.remove(task)
        visited.add(task)

    for task in scoped:
        visit(task)


def _contract_task_graph(
    task_order: tuple[str, ...],
    task_reqs: dict[str, tuple[str, ...]],
    delta_id: str,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    if delta_id not in task_order:
        raise ValueError(f"unknown delta scope: {delta_id}")
    limit = task_order.index(delta_id)
    scoped = task_order[: limit + 1]
    deps: dict[str, tuple[str, ...]] = {}
    reqs: dict[str, tuple[str, ...]] = {}
    for i, task_id in enumerate(scoped):
        deps[task_id] = (scoped[i - 1],) if i else ()
        reqs[task_id] = task_reqs[task_id]
    return deps, reqs


def _verify_object_at_sha(repo: Path, path: str, sha: str) -> bool:
    proc = _git(repo, "cat-file", "-e", f"{sha}:{path}")
    return proc.returncode == 0


def _object_bytes_at_sha(repo: Path, path: str, sha: str) -> bytes | None:
    proc = _git(repo, "show", f"{sha}:{path}")
    if proc.returncode != 0:
        return None
    return proc.stdout.encode("utf-8")


def load_ticket_and_plan(repo: Path, ticket_rel: str, plan_path: str, plan_sha: str) -> tuple[str, str, str, bool]:
    ticket_rel = ticket_rel.replace("\\", "/")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    ticket_bytes = _object_bytes_at_sha(repo, ticket_rel, head) or _object_bytes_at_sha(repo, ticket_rel, plan_sha)
    if ticket_bytes is None:
        raise ValueError(f"ticket not found at {head}:{ticket_rel}")
    ticket_text = ticket_bytes.decode("utf-8")
    digest_match = _DIGEST_RE.search(ticket_text)
    if not digest_match:
        raise ValueError("ticket missing Plan digest")
    has_approved = _APPROVED_RE.search(ticket_text) is not None
    plan_bytes = _object_bytes_at_sha(repo, plan_path, plan_sha)
    if plan_bytes is None:
        raise ValueError(f"plan not found at {plan_sha}:{plan_path}")
    plan_text = plan_bytes.decode("utf-8")
    current_digest = plan_digest_text(plan_text)
    recorded = digest_match.group(1).lower()
    if recorded != current_digest:
        raise ValueError("stale plan digest")
    return ticket_text, plan_text, current_digest, has_approved


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate machine contract key: {key}")
        out[key] = value
    return out


def _requirement_oracles(plan_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in plan_text.splitlines():
        match = _REQ_TASK_RE.match(line)
        if match:
            req = match.group(1)
            if req in result:
                raise ValueError(f"duplicate requirement {req}")
            result[req] = "oracle-" + hashlib.sha256(line.strip().encode("utf-8")).hexdigest()
    return result


def _read_machine_block(plan_text: str) -> dict[str, Any] | None:
    header = "## SDD executable contract"
    if header not in plan_text:
        return None
    if plan_text.count(header) != 1:
        raise ValueError("duplicate SDD executable contract")
    section = plan_text.split(header, 1)[1]
    match = re.match(r"\s*```json\s*\n(.*?)\n```", section, re.DOTALL)
    if not match:
        raise ValueError("missing executable contract JSON")
    doc = json.loads(match.group(1), object_pairs_hook=_unique_json_object)
    required = {"schema", "tasks", "deltas", "witness_nodes"}
    optional = {"identity", "external_dependencies"}
    if not isinstance(doc, dict):
        raise ValueError("invalid executable contract schema")
    if doc.get("schema") == "igx.sdd.executable.v2":
        required |= {
            "identity",
            "requirements",
            "write_set",
            "test_commands",
            "baseline_sha",
            "publication_mode",
            "authority",
        }
    elif doc.get("schema") != "igx.sdd.executable.v1":
        raise ValueError("unsupported executable contract schema")
    if not required.issubset(doc) or set(doc) - required - optional:
        raise ValueError("invalid executable contract schema")
    return doc


def _v2_contract_inputs(
    doc: dict[str, Any],
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...], list[str], list[str], dict[str, str], dict[str, str]]:
    """Resolve named requirements and exact scope from digest-approved plan content."""
    if doc.get("schema") != "igx.sdd.executable.v2":
        raise ValueError("not a v2 executable contract")
    requirements = doc["requirements"]
    if not isinstance(requirements, dict) or not requirements:
        raise ValueError("empty named requirement population")
    oracles: dict[str, str] = {}
    sources: dict[str, str] = {}
    for req, item in requirements.items():
        if not _NAMED_ID_RE.fullmatch(req) or not isinstance(item, dict) or set(item) != {"source", "oracle"}:
            raise ValueError("invalid named requirement")
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ("source", "oracle")):
            raise ValueError("unbound requirement source or oracle")
        source = item["source"]
        if not (re.fullmatch(r"plan#[A-Za-z0-9][A-Za-z0-9._-]*", source) or _DELTA_REF_RE.fullmatch(source)):
            raise ValueError("requirement source must be plan#anchor or path@full-SHA#anchor")
        sources[req] = source
        oracles[req] = (
            "oracle-"
            + hashlib.sha256(
                json.dumps({"requirement": req, **item}, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
        )
    task_reqs: dict[str, tuple[str, ...]] = {}
    assigned: set[str] = set()
    if not isinstance(doc["tasks"], list):
        raise ValueError("invalid executable tasks")
    for task in doc["tasks"]:
        if not isinstance(task, dict):
            raise ValueError("invalid executable task")
        tid, ids = task.get("id"), task.get("requires")
        if not isinstance(tid, str) or not _NAMED_ID_RE.fullmatch(tid) or tid in task_reqs:
            raise ValueError("duplicate or invalid task id")
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(req, str) or req not in requirements for req in ids)
        ):
            raise ValueError("unbound task requirements")
        if len(set(ids)) != len(ids) or assigned.intersection(ids):
            raise ValueError("duplicate requirement assignment")
        assigned.update(ids)
        task_reqs[tid] = tuple(ids)
    if assigned != set(requirements):
        raise ValueError("orphan requirement")
    write_set = doc["write_set"]
    if (
        not isinstance(write_set, list)
        or not write_set
        or any(
            not isinstance(path, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", path)
            or any(part in {".", ".."} or part.endswith(".") for part in path.split("/"))
            or path.split("/")[0].lower() in {".git", ".tmp"}
            for path in write_set
        )
    ):
        raise ValueError("invalid exact write set")
    if len({path.casefold() for path in write_set}) != len(write_set):
        raise ValueError("duplicate or case-aliased owner write path")
    tests = doc["test_commands"]
    if (
        not isinstance(tests, list)
        or not tests
        or any(not isinstance(cmd, str) or not cmd.strip() or any(c in cmd for c in "\r\n\0") for cmd in tests)
    ):
        raise ValueError("invalid mandatory test commands")
    if len(set(tests)) != len(tests):
        raise ValueError("duplicate mandatory test command")
    if not isinstance(doc["baseline_sha"], str) or not re.fullmatch(r"[0-9a-f]{40}", doc["baseline_sha"]):
        raise ValueError("invalid explicit baseline SHA")
    if doc["publication_mode"] not in ("DIRECT_DEVELOPMENT", "AUTHORIZED_INTEGRATION"):
        raise ValueError("invalid explicit publication mode")
    if not isinstance(doc.get("authority"), str) or not doc["authority"].strip():
        raise ValueError("missing explicit authority reference")
    return task_reqs, tuple(task_reqs), list(write_set), list(tests), oracles, sources


def _machine_contract(
    plan_text: str, task_reqs: dict[str, tuple[str, ...]], delta: str, tests: list[str]
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], dict[str, str]] | None:
    """Resolve the digest-approved machine block; legacy prose is inspection-only."""
    doc = _read_machine_block(plan_text)
    if doc is None:
        return None
    if doc["schema"] not in ("igx.sdd.executable.v1", "igx.sdd.executable.v2"):
        raise ValueError("unsupported executable contract schema")
    if not isinstance(doc["tasks"], list) or not isinstance(doc["deltas"], dict):
        raise ValueError("invalid executable tasks or deltas")
    graph: dict[str, tuple[str, ...]] = {}
    owners: dict[str, str] = {}
    for task in doc["tasks"]:
        if not isinstance(task, dict) or set(task) != {"id", "requires", "depends_on", "owner"}:
            raise ValueError("invalid executable task")
        tid = task["id"]
        if not isinstance(tid, str) or tid in graph or tid not in task_reqs:
            raise ValueError("duplicate or unknown executable task")
        if not isinstance(task["requires"], list) or tuple(task["requires"]) != task_reqs[tid]:
            raise ValueError("machine task requirements differ from frozen plan")
        deps, owner = task["depends_on"], task["owner"]
        if not isinstance(deps, list) or any(not isinstance(dep, str) for dep in deps):
            raise ValueError("invalid machine dependencies")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("missing machine task owner")
        graph[tid] = tuple(deps)
        owners[tid] = owner
    if set(graph) != set(task_reqs):
        raise ValueError("machine tasks do not cover frozen requirements")
    for tid, deps in graph.items():
        if len(set(deps)) != len(deps) or any(dep not in graph for dep in deps):
            raise ValueError(f"invalid predecessors for {tid}")
    # Validate the full graph, not just the requested delta.
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(tid: str) -> None:
        if tid in visiting:
            raise ValueError("dependency cycle")
        if tid in visited:
            return
        visiting.add(tid)
        for dep in graph[tid]:
            visit(dep)
        visiting.remove(tid)
        visited.add(tid)

    for tid in graph:
        visit(tid)
    for name, entry in doc["deltas"].items():
        if not isinstance(name, str) or not _NAMED_ID_RE.fullmatch(name):
            raise ValueError("invalid delta identity")
        if doc["schema"] == "igx.sdd.executable.v2":
            if not isinstance(entry, dict) or set(entry) != {"tasks", "write_set"}:
                raise ValueError(f"missing explicit scoped write set for delta {name}")
            ids = entry["tasks"]
            scoped_paths = entry["write_set"]
            if (
                not isinstance(scoped_paths, list)
                or not scoped_paths
                or any(not isinstance(path, str) or path not in doc["write_set"] for path in scoped_paths)
                or len(set(scoped_paths)) != len(scoped_paths)
            ):
                raise ValueError(f"invalid scoped write set for delta {name}")
        else:
            ids = entry
        if not isinstance(ids, list) or not ids or any(not isinstance(tid, str) or tid not in graph for tid in ids):
            raise ValueError(f"invalid delta {name}")
        if len(ids) != len(set(ids)) or any(not set(graph[tid]).issubset(ids) for tid in ids):
            raise ValueError(f"duplicate or dependency-incomplete delta {name}")
    if delta not in doc["deltas"]:
        raise ValueError(f"unknown explicit delta {delta}")
    selected_entry = doc["deltas"][delta]
    selected_ids = set(selected_entry["tasks"] if doc["schema"] == "igx.sdd.executable.v2" else selected_entry)
    selected = [tid for tid in graph if tid in selected_ids]
    nodes = doc["witness_nodes"]
    approved_files = set(re.findall(r"tests/[A-Za-z0-9_./-]+\.py", "\n".join(tests)))
    frozen_reqs = {req for reqs in task_reqs.values() for req in reqs}
    if not isinstance(nodes, dict) or set(nodes) != frozen_reqs:
        raise ValueError("witness mapping must cover every frozen requirement")
    normalized: dict[str, tuple[str, ...]] = {}
    for req, entries in nodes.items():
        if not isinstance(entries, list) or not entries or any(not isinstance(n, str) for n in entries):
            raise ValueError(f"missing explicit witness nodes for {req}")
        if len(set(entries)) != len(entries):
            raise ValueError(f"duplicate witness node for {req}")
        for node in entries:
            file, sep, test = node.partition("::")
            if (
                not sep
                or file not in approved_files
                or not test
                or ".." in file.split("/")
                or any(c in node for c in "\r\n\0")
            ):
                raise ValueError(f"unapproved or invalid witness node: {node}")
        normalized[req] = tuple(entries)
    reqs = {tid: task_reqs[tid] for tid in selected}
    return (
        {tid: graph[tid] for tid in selected},
        reqs,
        {req: normalized[req] for rs in reqs.values() for req in rs},
        {tid: owners[tid] for tid in selected},
    )


def _machine_metadata(
    plan_text: str,
    task_reqs: dict[str, tuple[str, ...]],
    scoped: dict[str, tuple[str, ...]],
    handoff: HandoffFields,
    branch: str,
    *,
    simulated: bool,
) -> tuple[str, str, dict[str, list[dict[str, str]]]]:
    doc = _read_machine_block(plan_text)
    if doc is None:
        return _FEATURE_ID, _FEATURE_REVISION, {}
    identity = doc.get("identity")
    if identity is None and not simulated:
        raise ValueError("approved feature/domain/session/branch identity is missing")
    feature, revision = _FEATURE_ID, _FEATURE_REVISION
    if identity is not None:
        keys = {"feature_id", "feature_revision", "session_prefix", "branch"}
        if (
            not isinstance(identity, dict)
            or set(identity) != keys
            or any(not isinstance(identity[k], str) or not identity[k].strip() for k in keys)
        ):
            raise ValueError("invalid machine contract identity")
        feature, revision = identity["feature_id"], identity["feature_revision"]
        prefix = identity["session_prefix"]
        if handoff.session_name != prefix and not handoff.session_name.startswith(prefix + " | "):
            raise ValueError("wrong domain/session for approved contract")
        if not simulated and identity["branch"] != branch:
            raise ValueError("wrong branch for approved contract")
    dependencies = doc.get("external_dependencies", {})
    if not isinstance(dependencies, dict) or set(dependencies) - set(task_reqs):
        raise ValueError("external dependency refers to unknown task")
    selected: dict[str, list[dict[str, str]]] = {}
    for tid, entries in dependencies.items():
        if not isinstance(entries, list):
            raise ValueError("invalid external dependency population")
        seen: set[tuple[str, str, str]] = set()
        for item in entries:
            keys = {"owner_ticket", "requirement_id", "oracle", "resume"}
            if (
                not isinstance(item, dict)
                or set(item) != keys
                or any(not isinstance(item[k], str) or not item[k].strip() for k in keys)
            ):
                raise ValueError("unbound external dependency")
            owner = item["owner_ticket"]
            if not re.fullmatch(r"governance/tickets/T-IGX-\d{3}-[A-Z]\.md", owner) or owner == handoff.ticket:
                raise ValueError("invalid or cyclic external owner ticket")
            key = (owner, item["requirement_id"], item["oracle"])
            if key in seen:
                raise ValueError("duplicate external dependency")
            seen.add(key)
            if tid in scoped:
                selected.setdefault(tid, []).append(dict(item))
    return feature, revision, selected


def resolve_contract(
    repo: Path,
    handoff: HandoffFields,
    *,
    require_approval: bool = True,
    simulated: bool = False,
) -> ExecutableContract:
    if handoff.delivery_method.strip() != _DELIVERY_MARKER:
        raise ValueError("DELIVERY_METHOD must be IGX-SDD v0.2")
    ticket_rel = handoff.ticket.replace("\\", "/")
    if not re.fullmatch(r"governance/tickets/T-IGX-\d{3}-[A-Z]\.md", ticket_rel):
        raise ValueError("invalid canonical TICKET path")
    plan_path, plan_sha, delta_id = parse_delta_ref(handoff.delta_ref)
    if not _verify_object_at_sha(repo, plan_path, plan_sha):
        raise ValueError("DELTA_REF plan path not present at pinned SHA")
    ticket_text, plan_text, plan_digest, _has_line = load_ticket_and_plan(repo, ticket_rel, plan_path, plan_sha)
    bound = _TICKET_PLAN_RE.search(ticket_text)
    if not bound or bound.group(1).replace("\\", "/") != plan_path:
        raise ValueError("wrong ticket/plan binding")
    requested_delta = delta_id
    if "## SDD executable contract" not in plan_text and delta_id in _DELTA_ALIASES:
        delta_id = _DELTA_ALIASES[delta_id]
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    ancestor = _git(repo, "merge-base", "--is-ancestor", plan_sha, head)
    if ancestor.returncode != 0:
        raise ValueError("plan SHA is not an ancestor of HEAD")
    machine = _read_machine_block(plan_text)
    schema = machine["schema"] if machine else "igx.sdd.executable.v1"
    sources: dict[str, str] = {}
    if schema == "igx.sdd.executable.v2":
        task_reqs, task_order, write_set, tests, all_oracles, sources = _v2_contract_inputs(machine)
        legacy_paths = _read_plan_section_write_set(plan_text)
        legacy_tests = _read_plan_test_contract(plan_text)
        if legacy_paths and set(legacy_paths) != set(write_set):
            raise ValueError("machine write set conflicts with plan")
        if legacy_tests and not set(legacy_tests).issubset(tests):
            raise ValueError("machine contract omits mandatory plan commands")
    else:
        task_reqs, task_order = parse_frozen_requirements(plan_text)
        write_set = _read_plan_section_write_set(plan_text)
        tests = _read_plan_test_contract(plan_text)
        all_oracles = _requirement_oracles(plan_text)
    if not tests or not write_set:
        raise ValueError("plan missing mandatory test commands or exact write set")
    explicit = _machine_contract(plan_text, task_reqs, requested_delta, tests)
    witness_nodes: dict[str, tuple[str, ...]] = {}
    if explicit is None:
        task_deps, scoped_reqs = _contract_task_graph(task_order, task_reqs, delta_id)
        task_owners = {tid: contract_authority(plan_text) for tid in scoped_reqs}
    else:
        task_deps, scoped_reqs, witness_nodes, task_owners = explicit
        if schema == "igx.sdd.executable.v2":
            write_set = list(machine["deltas"][requested_delta]["write_set"])
    if not scoped_reqs:
        raise ValueError("empty delta scope")
    if not simulated and not witness_nodes:
        raise ValueError(
            "approved plan lacks explicit requirement witness bindings; bootstrap or approved amendment required"
        )
    if schema == "igx.sdd.executable.v2":
        publication, baseline_sha = machine["publication_mode"], machine["baseline_sha"]
        prose_baseline = _BASELINE_SHA_RE.search(plan_text)
        if prose_baseline and prose_baseline.group(1).lower() != baseline_sha:
            raise ValueError("machine baseline conflicts with plan")
        explicit_route = re.search(
            r"Use\s+(DIRECT_DEVELOPMENT|AUTHORIZED_INTEGRATION)\s+for\s+this\s+ticket",
            plan_text,
            re.IGNORECASE,
        )
        if explicit_route and explicit_route.group(1).upper() != publication:
            raise ValueError("machine publication mode conflicts with plan")
        if _git(repo, "merge-base", "--is-ancestor", baseline_sha, head).returncode:
            raise ValueError("machine baseline is not an ancestor of HEAD")
        for req, source in sources.items():
            if source.startswith("plan#"):
                continue  # The source and oracle are covered by the approved plan digest.
            source_path, source_sha, _anchor = parse_delta_ref(source)
            if (
                not _verify_object_at_sha(repo, source_path, source_sha)
                or _git(repo, "merge-base", "--is-ancestor", source_sha, head).returncode
            ):
                raise ValueError(f"missing or unreachable requirement source: {req}")
    else:
        publication = resolve_publication_mode(plan_text)
        baseline_sha = _plan_baseline_sha(plan_text, plan_sha)
    branch = _git(repo, "symbolic-ref", "--short", "HEAD")
    if not simulated and (branch.returncode or not branch.stdout.strip()):
        raise ValueError("cannot resolve actual checkout branch")
    branch_name = branch.stdout.strip() or "UNAVAILABLE"
    if not simulated and publication == "DIRECT_DEVELOPMENT" and branch_name != "development":
        raise ValueError("direct development requires the development checkout")
    if not simulated and publication == "AUTHORIZED_INTEGRATION" and branch_name in {"main", "development"}:
        raise ValueError("integration route requires its authorized candidate checkout")
    commands = {
        "advance": "uv run python -m scripts.governance.igx_gov sdd advance",
        "preflight": "uv run python -m scripts.governance.igx_gov sdd preflight",
        "next": "uv run python -m scripts.governance.igx_gov sdd next",
        "record": "uv run python -m scripts.governance.igx_gov sdd record",
        "finish": "uv run python -m scripts.governance.igx_gov sdd finish",
        "qualify": "uv run python -m scripts.governance.igx_gov sdd qualify",
        "report": "uv run python -m scripts.governance.igx_gov sdd report",
    }
    if require_approval:
        _assert_trusted_approval(repo, ticket_rel, ticket_text)
    elif not simulated:
        raise ValueError("approval cannot be skipped outside simulated tests")
    flat_reqs: list[str] = []
    for task_id in task_order:
        if task_id in scoped_reqs:
            flat_reqs.extend(scoped_reqs[task_id])
    requirement_oracles = {req: all_oracles[req] for req in sorted(set(flat_reqs))}
    test_dispositions: dict[str, str] = {}
    for cmd in tests:
        for rel in re.findall(r"tests/[A-Za-z0-9_./-]+\.py", cmd):
            disp = "EXISTING" if _verify_object_at_sha(repo, rel, baseline_sha) else "TO_CREATE"
            test_dispositions[rel] = disp
    feature, revision, external = _machine_metadata(
        plan_text, task_reqs, scoped_reqs, handoff, branch_name, simulated=simulated
    )
    contract = ExecutableContract(
        feature_id=feature,
        feature_revision=revision,
        session_name=handoff.session_name,
        ticket=ticket_rel,
        plan_path=plan_path,
        plan_sha=plan_sha,
        delta_id=delta_id,
        plan_digest=plan_digest,
        baseline_sha=baseline_sha,
        publication_mode=publication,
        write_set=write_set,
        requirements=sorted(set(flat_reqs)),
        task_order=task_order,
        task_requirements=scoped_reqs,
        task_dependencies=task_deps,
        test_commands=tests,
        commands=commands,
        requirement_oracles=requirement_oracles,
        task_owners=task_owners,
        recovery_budget=2,
        authority=machine["authority"] if schema == "igx.sdd.executable.v2" else contract_authority(plan_text),
        branch_worktree=branch_name,
        baseline_identity=f"{plan_path}@{baseline_sha}",
        test_dispositions=test_dispositions,
        witness_nodes=witness_nodes,
        external_dependencies=external,
        contract_schema=schema,
        requirement_sources={req: sources[req] for req in sorted(set(flat_reqs))} if sources else {},
    )
    validate_executable_contract(contract)
    return contract


def contract_authority(plan_text: str) -> str:
    match = re.search(r"^Owner:\s*(.+)$", plan_text, re.MULTILINE)
    return match.group(1).strip() if match else "Delivery DevOS"


def contract_from_sources(
    *,
    fields: HandoffFields | None = None,
    prose_pl: str | None = None,
    prose_en: str | None = None,
) -> HandoffFields:
    parsed = []
    if fields:
        parsed.append(fields)
    if prose_pl:
        parsed.append(parse_prose_handoff(prose_pl))
    if prose_en:
        parsed.append(parse_prose_handoff(prose_en))
    if not parsed:
        raise ValueError("no handoff source")
    first = parsed[0]
    for other in parsed[1:]:
        if (
            first.delivery_method != other.delivery_method
            or first.session_name != other.session_name
            or first.ticket != other.ticket
            or first.delta_ref != other.delta_ref
        ):
            raise ValueError("conflicting handoff sources")
    return first


def _ledger_key(repo: Path, handoff: HandoffFields) -> str:
    raw = f"{repo.resolve()}|{handoff.ticket}|{handoff.delta_ref}|{handoff.session_name}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def ledger_path(repo: Path, handoff: HandoffFields) -> Path:
    key = _ledger_key(repo, handoff)
    return repo / ".tmp" / "session" / "sdd" / key / "ledger.json"


def active_session_path(repo: Path) -> Path:
    """Legacy path; prefer per-ledger enrollment.json (R08)."""
    return repo / ".tmp" / "session" / "sdd" / "active.json"


def enrollment_path(repo: Path, handoff: HandoffFields) -> Path:
    return ledger_path(repo, handoff).parent / "enrollment.json"


def _iter_enrollments(repo: Path) -> list[tuple[Path, dict[str, Any], LedgerState]]:
    base = repo / ".tmp" / "session" / "sdd"
    if not base.is_dir():
        return []
    found: list[tuple[Path, dict[str, Any], LedgerState]] = []
    for key_dir in sorted(base.iterdir()):
        if not key_dir.is_dir():
            continue
        ledger_file = key_dir / "ledger.json"
        enr_file = key_dir / "enrollment.json"
        if not ledger_file.is_file() or not enr_file.is_file():
            continue
        try:
            enr = json.loads(enr_file.read_text(encoding="utf-8"))
            state = _load_ledger(ledger_file)
        except (json.JSONDecodeError, OSError):
            continue
        if state is None:
            continue
        found.append((ledger_file, enr, state))
    return found


def _load_ledger(path: Path) -> LedgerState | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in LedgerState.__dataclass_fields__.values()}
    return LedgerState(**{k: v for k, v in data.items() if k in known})


# A persistent marker prevents older O_EXCL-based writers from entering.
# The operating system releases the byte/file lock when its owner exits,
# including abnormal process termination. Never unlink the marker on release:
# another process may already have opened its inode.
_LOCK_PROTOCOL = b"IGX-SDD-OSLOCK-v1\n"
_LOCK_GUARD = threading.Lock()
_HELD_LOCKS: dict[Path, tuple[int, int]] = {}


def _lock_path(ledger_path: Path) -> Path:
    return ledger_path.with_name(ledger_path.stem + ".lock")


def _try_os_lock(fd: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            # Lock one byte beyond the protocol marker, which readers may inspect.
            os.lseek(fd, len(_LOCK_PROTOCOL), os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        return False


def _acquire_ledger_lock(ledger_path: Path, *, timeout_s: float = 30.0) -> bool:
    lock = _lock_path(ledger_path).resolve()
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0)
    while time.monotonic() < deadline:
        with _LOCK_GUARD:
            if lock not in _HELD_LOCKS:
                fd = None
                acquired = False
                try:
                    try:
                        fd = os.open(str(lock), flags | os.O_CREAT | os.O_EXCL, 0o600)
                        os.write(fd, _LOCK_PROTOCOL)
                        os.fsync(fd)
                    except FileExistsError:
                        fd = os.open(str(lock), flags)
                    os.lseek(fd, 0, os.SEEK_SET)
                    marker = os.read(fd, len(_LOCK_PROTOCOL))
                    # An unmarked legacy lock has an unknown owner. Never remove
                    # or claim it automatically, even when it looks stale.
                    if marker == _LOCK_PROTOCOL and _try_os_lock(fd):
                        _HELD_LOCKS[lock] = (fd, threading.get_ident())
                        acquired = True
                        return True
                finally:
                    if fd is not None and not acquired:
                        os.close(fd)
        time.sleep(0.02)
    return False


def _release_ledger_lock(ledger_path: Path) -> None:
    lock = _lock_path(ledger_path).resolve()
    with _LOCK_GUARD:
        held = _HELD_LOCKS.get(lock)
        if held is None or held[1] != threading.get_ident():
            raise OSError("ledger lock not held by this writer")
        del _HELD_LOCKS[lock]
        os.close(held[0])


def fingerprint_residual(state: LedgerState) -> str:
    blocked = sorted(t for t, v in state.tasks.items() if v.get("status") == "BLOCKED")
    residual = state.residual or {}
    payload = {
        "ticket": state.ticket,
        "delta_ref": state.delta_ref,
        "blocked": blocked,
        "residual": residual,
        "owner_evidence": residual.get("owner_evidence"),
        "authority_ref": residual.get("authority_ref"),
        "ticket_owner": residual.get("ticket_ref"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _verify_ledger_identity(state: LedgerState, handoff: HandoffFields) -> None:
    if (
        state.session_name != handoff.session_name
        or state.ticket.replace("\\", "/") != handoff.ticket.replace("\\", "/")
        or state.delta_ref != handoff.delta_ref
    ):
        raise ValueError("contract identity mismatch")


def _ledger_mutate(
    repo: Path,
    handoff: HandoffFields,
    apply: Callable[[LedgerState | None], tuple[int, dict[str, Any], LedgerState | None]],
    *,
    allow_create: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Acquire lock → load → verify → mutate → persist → release (R03)."""
    path = ledger_path(repo, handoff)
    if not _acquire_ledger_lock(path):
        return EXIT_LEDGER_REVISION, {"error": "ledger lock not acquired"}
    try:
        state = _load_ledger(path)
        if state is None and not allow_create:
            return EXIT_PREFLIGHT, {"error": "session not enrolled"}
        if state is not None:
            try:
                _verify_ledger_identity(state, handoff)
            except ValueError as exc:
                return EXIT_HANDOFF_CONFLICT, {"error": str(exc)}
        code, out, new_state = apply(state)
        if code not in (EXIT_OK, EXIT_BLOCKED):
            return code, out
        if new_state is not None:
            _atomic_write(path, new_state.to_json())
            out = dict(out)
            out.setdefault("revision", new_state.revision)
        return code, out
    finally:
        _release_ledger_lock(path)


def _persist_ledger(path: Path, state: LedgerState) -> None:
    if not _acquire_ledger_lock(path):
        raise OSError("ledger lock held by another writer")
    try:
        _atomic_write(path, state.to_json())
    finally:
        _release_ledger_lock(path)


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".ledger-", suffix=".json")
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _is_git_repository(path: Path) -> bool:
    return path.is_dir() and (path / ".git").exists()


def normalize_repository_ref(raw: str, *, host_workspace: Path) -> Path:
    candidate = Path(raw.strip())
    if not candidate.is_absolute():
        candidate = host_workspace / candidate
    return candidate.resolve()


def discover_nested_execution_repositories(host_workspace: Path) -> tuple[Path, ...]:
    host = host_workspace.resolve()
    roots: list[Path] = [host]
    trials_root = host / ".tmp" / "session"
    if trials_root.is_dir():
        for trial in trials_root.glob("*/trials/*"):
            if _is_git_repository(trial):
                roots.append(trial.resolve())
    return tuple(dict.fromkeys(roots))


def _execution_repository_authorized(host_workspace: Path, execution_repository: Path, handoff: HandoffFields) -> bool:
    host = host_workspace.resolve()
    execution = execution_repository.resolve()
    if execution == host:
        return True
    try:
        execution.relative_to(host)
    except ValueError:
        return False
    ticket_rel = handoff.ticket.replace(chr(92), "/")
    if not re.fullmatch(r"governance/tickets/T-IGX-\d{3}-[A-Z]\.md", ticket_rel):
        return False
    try:
        plan_path, plan_sha, _ = parse_delta_ref(handoff.delta_ref)
    except ValueError:
        return False
    if not _verify_object_at_sha(execution, plan_path, plan_sha):
        return False
    try:
        ticket_text, _, _, _ = load_ticket_and_plan(execution, ticket_rel, plan_path, plan_sha)
    except ValueError:
        return False
    bound = _TICKET_PLAN_RE.search(ticket_text)
    if not bound or bound.group(1).replace(chr(92), "/") != plan_path:
        return False
    return handoff.delivery_method.strip() == _DELIVERY_MARKER


def resolve_execution_repository(host_workspace: Path, handoff: HandoffFields) -> Path | None:
    """Map the Cursor host workspace to the authorized SDD ledger repository."""
    host = host_workspace.resolve()
    if not _is_git_repository(host):
        return None
    if handoff.execution_repository:
        explicit = normalize_repository_ref(handoff.execution_repository, host_workspace=host)
        if not _is_git_repository(explicit):
            return None
        if not _execution_repository_authorized(host, explicit, handoff):
            return None
        return explicit
    nested = [
        candidate
        for candidate in discover_nested_execution_repositories(host)
        if candidate != host and _execution_repository_authorized(host, candidate, handoff)
    ]
    if len(nested) > 1:
        return None
    if nested:
        return nested[0]
    if _execution_repository_authorized(host, host, handoff):
        return host
    return None


def _handoff_from_ledger_state(state: LedgerState) -> HandoffFields:
    return HandoffFields("IGX-SDD v0.2", state.session_name, state.ticket, state.delta_ref)


def _binding_host_workspace(binding: dict[str, Any]) -> str | None:
    value = binding.get("host_workspace_root")
    if isinstance(value, str) and value.strip():
        return str(Path(value).resolve())
    ledger_repo = binding.get("execution_repository")
    if isinstance(ledger_repo, str) and ledger_repo.strip():
        return str(Path(ledger_repo).resolve())
    return None


def match_host_ledger_enrollments(
    host_workspace: Path, *, client_id: str, generation_id: str
) -> list[tuple[Path, LedgerState]]:
    host = str(host_workspace.resolve())
    matches: list[tuple[Path, LedgerState]] = []
    for repo in discover_nested_execution_repositories(host_workspace):
        for _, _, state in _iter_enrollments(repo):
            if state.simulated or state.client_id != client_id or state.generation_id != generation_id:
                continue
            handoff = _handoff_from_ledger_state(state)
            binding = read_cursor_binding(repo, handoff)
            if not binding:
                continue
            binding_host = _binding_host_workspace(binding)
            if binding_host is not None and binding_host != host:
                continue
            if binding_host is None and str(repo.resolve()) != host:
                continue
            matches.append((repo, state))
    return matches


def cursor_binding_path(repo: Path, handoff: HandoffFields) -> Path:
    return ledger_path(repo, handoff).parent / "cursor-binding.json"


def read_raw_cursor_binding(repo: Path, handoff: HandoffFields) -> dict[str, Any] | None:
    """Read cursor-binding.json without validity filtering (audit and recovery only)."""
    binding = cursor_binding_path(repo, handoff)
    if not binding.is_file():
        return None
    try:
        data = json.loads(binding.read_text(encoding="utf-8"))
    except (ValueError, OSError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _all_tasks_terminal(state: LedgerState) -> bool:
    return bool(state.tasks) and all(
        task.get("status") in {"DONE", "BLOCKED", "FAILED"} for task in state.tasks.values()
    )


def _publication_only_disposition(state: LedgerState) -> bool:
    for event in state.events.values():
        if not isinstance(event, dict):
            continue
        if event.get("publication_only") and event.get("op") in {
            "enrollment_ownership_transfer",
            "enrollment_binding_recovery",
        }:
            return True
    return False


def recover_enrollment_binding(
    repo: Path,
    handoff: HandoffFields,
    *,
    client_id: str,
    generation_id: str,
    host_workspace_root: Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Restore a valid binding after an irreversible ambiguous conflict for the enrolled client."""
    detail: dict[str, Any] = {"op": "enrollment_binding_recovery"}
    if handoff.delivery_method != _DELIVERY_MARKER or not client_id or not generation_id:
        return False, {**detail, "error": "missing host identity"}
    path = ledger_path(repo, handoff)
    if not _acquire_ledger_lock(path):
        return False, {**detail, "error": "ledger lock not acquired"}
    try:
        binding = cursor_binding_path(repo, handoff)
        raw = read_raw_cursor_binding(repo, handoff)
        state = _load_ledger(path)
        if state is None or state.simulated:
            return False, {**detail, "error": "no production enrollment"}
        if state.client_id != client_id:
            try:
                contract = resolve_contract(repo, handoff, require_approval=True, simulated=False)
            except ValueError:
                contract = None
            authority = contract.authority if contract else "unavailable"
            return False, {
                **detail,
                "error": "foreign conversation",
                "required_authority": authority,
                "ownership_transfer": "explicit operator ownership transfer required",
            }
        if raw is None or not raw.get("ambiguous"):
            return False, {**detail, "error": "binding is not ambiguous"}
        if raw.get("cancelled"):
            return False, {**detail, "error": "cancelled binding cannot be recovered silently"}
        try:
            _verify_ledger_identity(state, handoff)
        except ValueError as exc:
            return False, {**detail, "error": str(exc)}
        if str(repo.resolve()) != state.repo_key:
            return False, {**detail, "error": "repository session mismatch"}
        try:
            contract = resolve_contract(repo, handoff, require_approval=True, simulated=False)
            _assert_ledger_contract(state, contract)
        except ValueError as exc:
            return False, {**detail, "error": f"contract verification failed: {exc}"}
        if state.generation_id == generation_id:
            return False, {**detail, "error": "recovery requires a fresh host generation identity"}
        publication_only = _all_tasks_terminal(state)
        event_key = f"enrollment_binding_recovery:{generation_id}"
        if event_key in state.events:
            return True, {**detail, "status": "idempotent", "revision": state.revision}
        preserved = dict(raw)
        binding_payload: dict[str, Any] = {
            "handoff": asdict(handoff),
            "client_id": client_id,
            "generation_id": generation_id,
            "cancelled": False,
            "ambiguous_evidence": preserved,
            "execution_repository": str(repo.resolve()),
            "recovered_at": _utc_now(),
        }
        if host_workspace_root is not None:
            binding_payload["host_workspace_root"] = str(host_workspace_root.resolve())
        state.generation_id = generation_id
        state.revision += 1
        state.events[event_key] = {
            **detail,
            "at": _utc_now(),
            "client_id": client_id,
            "generation_id": generation_id,
            "preserved_binding": preserved,
            "publication_only": publication_only,
            "authority": contract.authority,
            "revision": state.revision,
        }
        _atomic_write(binding, binding_payload)
        _atomic_write(path, state.to_json())
        out = {
            **detail,
            "status": "recovered",
            "revision": state.revision,
            "publication_only": publication_only,
        }
        if publication_only:
            out["note"] = "no additional implementation authorized"
        return True, out
    except (ValueError, OSError, TypeError) as exc:
        return False, {**detail, "error": str(exc)}
    finally:
        _release_ledger_lock(path)


def transfer_enrollment_ownership(
    repo: Path,
    handoff: HandoffFields,
    *,
    client_id: str,
    generation_id: str,
    host_workspace_root: Path | None = None,
    authorized: bool,
) -> tuple[bool, dict[str, Any]]:
    """Bind a fresh conversation to a completed ledger for publication-only closeout."""
    detail: dict[str, Any] = {"op": "enrollment_ownership_transfer"}
    if not authorized:
        return False, {**detail, "error": "ownership transfer not authorized in handoff"}
    if handoff.delivery_method != _DELIVERY_MARKER or not client_id or not generation_id:
        return False, {**detail, "error": "missing host identity"}
    path = ledger_path(repo, handoff)
    if not _acquire_ledger_lock(path):
        return False, {**detail, "error": "ledger lock not acquired"}
    try:
        binding = cursor_binding_path(repo, handoff)
        raw = read_raw_cursor_binding(repo, handoff)
        state = _load_ledger(path)
        if state is None or state.simulated:
            return False, {**detail, "error": "no production enrollment"}
        prior_client_id = state.client_id
        prior_generation_id = state.generation_id
        if not prior_client_id or not prior_generation_id:
            return False, {**detail, "error": "ledger missing enrolled conversation identity"}
        if prior_client_id == client_id:
            return False, {**detail, "error": "transfer requires a different conversation"}
        if prior_generation_id == generation_id:
            return False, {**detail, "error": "transfer requires a fresh host generation identity"}
        if not _all_tasks_terminal(state):
            return False, {**detail, "error": "transfer allowed only for publication-only disposition"}
        if raw and raw.get("cancelled"):
            return False, {**detail, "error": "cancelled binding cannot be transferred"}
        try:
            _verify_ledger_identity(state, handoff)
        except ValueError as exc:
            return False, {**detail, "error": str(exc)}
        if str(repo.resolve()) != state.repo_key:
            return False, {**detail, "error": "repository session mismatch"}
        try:
            contract = resolve_contract(repo, handoff, require_approval=True, simulated=False)
            _assert_ledger_contract(state, contract)
        except ValueError as exc:
            return False, {**detail, "error": f"contract verification failed: {exc}"}
        event_key = f"enrollment_ownership_transfer:{generation_id}"
        if event_key in state.events:
            if state.client_id == client_id and state.generation_id == generation_id:
                return True, {**detail, "status": "idempotent", "revision": state.revision}
            return False, {**detail, "error": "stale or ambiguous transfer request"}
        for key, event in state.events.items():
            if not key.startswith("enrollment_ownership_transfer:"):
                continue
            if isinstance(event, dict) and event.get("generation_id") == generation_id:
                if state.client_id == client_id:
                    return True, {**detail, "status": "idempotent", "revision": state.revision}
                return False, {**detail, "error": "concurrent ownership transfer conflict"}
        if host_workspace_root is not None:
            routes = match_host_ledger_enrollments(
                host_workspace_root, client_id=client_id, generation_id=generation_id
            )
            if len(routes) > 1:
                return False, {**detail, "error": "ambiguous host enrollment route"}
            if len(routes) == 1 and routes[0][1].repo_key != state.repo_key:
                return False, {**detail, "error": "conversation already owns a different ledger"}
        preserved_binding = dict(raw) if isinstance(raw, dict) else {}
        state.client_id = client_id
        state.generation_id = generation_id
        state.revision += 1
        state.events[event_key] = {
            **detail,
            "at": _utc_now(),
            "authority": contract.authority,
            "client_id": client_id,
            "generation_id": generation_id,
            "prior_client_id": prior_client_id,
            "prior_generation_id": prior_generation_id,
            "preserved_binding": preserved_binding,
            "publication_only": True,
            "contract_digest": state.contract_digest,
            "publication_base_sha": state.publication_base_sha,
            "revision": state.revision,
        }
        binding_payload: dict[str, Any] = {
            "handoff": asdict(handoff),
            "client_id": client_id,
            "generation_id": generation_id,
            "cancelled": False,
            "prior_owner": {
                "client_id": prior_client_id,
                "generation_id": prior_generation_id,
            },
            "ownership_transfer_evidence": preserved_binding,
            "execution_repository": str(repo.resolve()),
            "transferred_at": _utc_now(),
        }
        if host_workspace_root is not None:
            binding_payload["host_workspace_root"] = str(host_workspace_root.resolve())
        _atomic_write(binding, binding_payload)
        _atomic_write(path, state.to_json())
        return True, {
            **detail,
            "status": "transferred",
            "revision": state.revision,
            "publication_only": True,
            "prior_client_id": prior_client_id,
            "note": "no additional implementation authorized",
        }
    except (ValueError, OSError, TypeError) as exc:
        return False, {**detail, "error": str(exc)}
    finally:
        _release_ledger_lock(path)


def observe_cursor_handoff(
    repo: Path,
    handoff: HandoffFields,
    *,
    client_id: str,
    generation_id: str,
    host_workspace_root: Path | None = None,
    enrollment_recovery: bool = False,
    ownership_transfer: bool = False,
) -> bool:
    """Capture only the host-observed handoff identity, never authorize edits."""
    if handoff.delivery_method != _DELIVERY_MARKER or not client_id or not generation_id:
        return False
    if ownership_transfer:
        ok, _detail = transfer_enrollment_ownership(
            repo,
            handoff,
            client_id=client_id,
            generation_id=generation_id,
            host_workspace_root=host_workspace_root,
            authorized=True,
        )
        return ok
    if enrollment_recovery:
        ok, _detail = recover_enrollment_binding(
            repo,
            handoff,
            client_id=client_id,
            generation_id=generation_id,
            host_workspace_root=host_workspace_root,
        )
        return ok
    path = ledger_path(repo, handoff)
    if not _acquire_ledger_lock(path):
        return False
    try:
        binding = cursor_binding_path(repo, handoff)
        if binding.is_file():
            old = json.loads(binding.read_text(encoding="utf-8"))
            if old.get("ambiguous"):
                return False
            if old.get("client_id") != client_id:
                preserved = dict(old)
                preserved["ambiguous"] = True
                preserved["conflict_client_id"] = client_id
                preserved["conflict_generation_id"] = generation_id
                _atomic_write(binding, preserved)
                return False
        state = _load_ledger(path)
        if state is not None and (state.simulated or state.client_id != client_id):
            return False
        binding_payload: dict[str, Any] = {
            "handoff": asdict(handoff),
            "client_id": client_id,
            "generation_id": generation_id,
            "cancelled": False,
            "execution_repository": str(repo.resolve()),
        }
        if host_workspace_root is not None:
            binding_payload["host_workspace_root"] = str(host_workspace_root.resolve())
        _atomic_write(binding, binding_payload)
        return True
    except (ValueError, OSError, TypeError):
        return False
    finally:
        _release_ledger_lock(path)


def _cursor_handoff_identity(handoff: HandoffFields) -> dict[str, str]:
    return {
        "delivery_method": handoff.delivery_method,
        "session_name": handoff.session_name,
        "ticket": handoff.ticket,
        "delta_ref": handoff.delta_ref,
    }


def _stored_cursor_handoff_identity(data: dict[str, Any]) -> dict[str, str] | None:
    stored = data.get("handoff")
    if not isinstance(stored, dict):
        return None
    keys = ("delivery_method", "session_name", "ticket", "delta_ref")
    if not all(isinstance(stored.get(key), str) for key in keys):
        return None
    return {key: stored[key] for key in keys}


def read_cursor_binding(repo: Path, handoff: HandoffFields) -> dict[str, Any] | None:
    try:
        data = json.loads(cursor_binding_path(repo, handoff).read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("ambiguous")
            or data.get("cancelled")
            or _stored_cursor_handoff_identity(data) != _cursor_handoff_identity(handoff)
            or not isinstance(data.get("client_id"), str)
            or not data["client_id"]
            or not isinstance(data.get("generation_id"), str)
            or not data["generation_id"]
        ):
            return None
        return data
    except (ValueError, OSError, TypeError):
        return None


def invalidate_cursor_bindings(repo: Path, *, client_id: str, except_key: str | None = None) -> None:
    """A new unrelated user prompt cancels continuation for that conversation."""
    base = repo / ".tmp" / "session" / "sdd"
    if not base.is_dir():
        return
    for binding in base.glob("*/cursor-binding.json"):
        if binding.parent.name == except_key:
            continue
        path = binding.parent / "ledger.json"
        if not _acquire_ledger_lock(path, timeout_s=0.1):
            continue
        try:
            data = json.loads(binding.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("client_id") == client_id:
                data["cancelled"] = True
                _atomic_write(binding, data)
        except (ValueError, OSError, TypeError):
            pass
        finally:
            _release_ledger_lock(path)


def _init_tasks(contract: ExecutableContract) -> dict[str, dict[str, Any]]:
    tasks: dict[str, dict[str, Any]] = {}
    for task_id, reqs in contract.task_requirements.items():
        tasks[task_id] = {
            "status": "NOT_STARTED",
            "deps": list(contract.task_dependencies.get(task_id, ())),
            "requirements": list(reqs),
            "blocked_reason": None,
            "witnesses": [],
        }
    return tasks


def enroll_session(
    repo: Path,
    handoff: HandoffFields,
    contract: ExecutableContract,
    *,
    simulated: bool = False,
    client_id: str | None = None,
    generation_id: str | None = None,
) -> LedgerState:
    cid = client_id or (f"simulated:{handoff.session_name}" if simulated else None)
    if not cid or (not simulated and not generation_id):
        raise ValueError("missing host conversation/generation identity for production enrollment")
    path = ledger_path(repo, handoff)

    def apply(state: LedgerState | None) -> tuple[int, dict[str, Any], LedgerState | None]:
        if not simulated:
            captured = read_cursor_binding(repo, handoff)
            if not captured or captured["client_id"] != cid or captured["generation_id"] != generation_id:
                return EXIT_PREFLIGHT, {"error": "missing matching host handoff capture"}, None
        if state is not None:
            if state.simulated != simulated or state.client_id != cid:
                return EXIT_PREFLIGHT, {"error": "existing enrollment identity mismatch"}, None
            if not simulated and state.contract_digest != contract.plan_digest:
                return EXIT_PREFLIGHT, {"error": "existing contract digest mismatch"}, None
            if not simulated and state.generation_id != generation_id:
                state.generation_id = generation_id
                state.revision += 1
            return EXIT_OK, {"status": "already_enrolled"}, state
        base_proc = _git(repo, "rev-parse", "HEAD")
        if not simulated and (base_proc.returncode or not re.fullmatch(r"[0-9a-f]{40}", base_proc.stdout.strip())):
            return EXIT_PREFLIGHT, {"error": "cannot resolve enrollment publication base"}, None
        new_state = LedgerState(
            repo_key=str(repo.resolve()),
            session_name=handoff.session_name,
            ticket=handoff.ticket,
            delta_ref=handoff.delta_ref,
            revision=0,
            tasks=_init_tasks(contract),
            task_order=list(contract.task_requirements.keys()),
            enrolled_at=_utc_now(),
            simulated=simulated,
            client_id=cid,
            generation_id=generation_id,
            continuation_budget=contract.recovery_budget + 3,
            baseline_sha=contract.baseline_sha,
            contract_digest=contract.plan_digest,
            publication_base_sha=base_proc.stdout.strip() or None,
        )
        enrollment = {
            "client_id": cid,
            "session_name": handoff.session_name,
            "ticket": handoff.ticket,
            "contract_digest": contract.plan_digest,
            "simulated": simulated,
            "ledger": str(path.relative_to(repo)).replace("\\", "/"),
            "continuation_budget": new_state.continuation_budget,
            "last_continuation_fp": None,
        }
        enr = enrollment_path(repo, handoff)
        enr.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(enr, enrollment)
        return EXIT_OK, {"status": "enrolled"}, new_state

    code, out = _ledger_mutate(repo, handoff, apply, allow_create=True)
    if code != EXIT_OK:
        raise OSError(out.get("error", "enrollment failed"))
    loaded = _load_ledger(path)
    if loaded is None:
        raise OSError("enrollment persist failed")
    return loaded


def update_enrollment_continuation(
    repo: Path,
    handoff: HandoffFields,
    *,
    client_id: str,
    generation_id: str,
) -> tuple[int, dict[str, Any]]:
    """Reserve at most one continuation per progress state under the ledger lock."""

    def apply(state: LedgerState | None) -> tuple[int, dict[str, Any], LedgerState | None]:
        if state is None or state.simulated or not state.contract_digest:
            return EXIT_PREFLIGHT, {"error": "no production contract"}, None
        binding = read_cursor_binding(repo, handoff)
        if (
            not binding
            or state.client_id != client_id
            or state.generation_id != generation_id
            or binding["client_id"] != client_id
            or binding["generation_id"] != generation_id
        ):
            return EXIT_PREFLIGHT, {"error": "unmatched host identity"}, None
        if state.continuation_budget <= 0:
            return EXIT_BLOCKED, {"error": "continuation budget exhausted"}, None
        ready = _recompute_ready(state)
        if not ready:
            return EXIT_BLOCKED, {"error": "no eligible task"}, None
        # A continuation itself does not change task progress.
        progress = {"tasks": state.tasks, "residual": state.residual, "head": state.last_head}
        fp = hashlib.sha256(json.dumps(progress, sort_keys=True).encode("utf-8")).hexdigest()
        if state.last_continuation_fp == fp:
            return EXIT_BLOCKED, {"error": "no progress since previous continuation"}, None
        state.continuation_budget -= 1
        state.last_continuation_fp = fp
        state.revision += 1
        return EXIT_OK, {"continuation_budget": state.continuation_budget, "next_task": ready[0]}, state

    return _ledger_mutate(repo, handoff, apply)


def resolve_owner_evidence(repo: Path, dependency: dict[str, str]) -> str | None:
    """Resolve a single independently accepted owner record from the trusted ref.

    The owner ticket carries the immutable record reference. Missing or
    unqualified owner evidence never authorizes consumers to unblock.
    """
    trusted = _git(repo, "rev-parse", "refs/remotes/origin/development")
    if trusted.returncode:
        return None
    tip = trusted.stdout.strip()
    owner = dependency["owner_ticket"]
    raw = _object_bytes_at_sha(repo, owner, tip)
    if raw is None:
        return None
    try:
        from scripts.governance.ticket_approval import EXCEPTIONS_REL, Git, check_ticket, load_exceptions, parse_state

        ticket_text = raw.decode("utf-8")
        if parse_state(ticket_text) != "closed":
            return None
        git = Git(repo)
        exceptions, errors = load_exceptions(git.show(tip, EXCEPTIONS_REL))
        if errors or not check_ticket(git, owner, ticket_text, tip, exceptions, allow_exceptions=True).ok:
            return None
        pattern = r"^Dependency acceptance: ([^\s]+) ([^\s]+) ([^\s@]+)@([0-9a-f]{40})\s*$"
        matches = [
            (path, sha)
            for req, oracle, path, sha in re.findall(pattern, ticket_text, re.MULTILINE)
            if req == dependency["requirement_id"] and oracle == dependency["oracle"]
        ]
        if len(matches) != 1:
            return None
        path, sha = matches[0]
        if path.startswith(("/", ".tmp/", ".git/")) or "\\" in path or ".." in path.split("/"):
            return None
        if _git(repo, "merge-base", "--is-ancestor", sha, tip).returncode:
            return None
        record_bytes = _object_bytes_at_sha(repo, path, sha)
        if record_bytes is None:
            return None
        record = json.loads(record_bytes, object_pairs_hook=_unique_json_object)
        if not isinstance(record, dict) or record.get("schema") != "igx.sdd.owner-evidence.v1":
            return None
        if (
            record.get("owner_ticket") != owner
            or record.get("requirement_id") != dependency["requirement_id"]
            or record.get("oracle") != dependency["oracle"]
            or record.get("verdict") != "ACCEPTED"
            or not record.get("reviewer")
            or not record.get("implementer")
            or record["reviewer"] == record["implementer"]
        ):
            return None
        candidate = record.get("candidate_sha", "")
        if not isinstance(candidate, str) or not re.fullmatch(r"[0-9a-f]{40}", candidate):
            return None
        if _git(repo, "merge-base", "--is-ancestor", candidate, sha).returncode:
            return None
        return f"{path}@{sha}:{hashlib.sha256(record_bytes).hexdigest()}"
    except (ValueError, OSError, TypeError, KeyError):
        return None


def refresh_external_dependencies(repo: Path, state: LedgerState, contract: ExecutableContract) -> bool:
    """Resolve each shared owner once; release only its matching consumers."""
    cache: dict[tuple[str, str, str], str | None] = {}
    changed = False
    invalidated: set[str] = set()
    blockers = []
    for task_id, dependencies in contract.external_dependencies.items():
        task = state.tasks[task_id]
        bindings = {}
        missing = []
        for dependency in dependencies:
            key = (dependency["owner_ticket"], dependency["requirement_id"], dependency["oracle"])
            if key not in cache:
                cache[key] = resolve_owner_evidence(repo, dependency)
            proof = cache[key]
            if proof:
                bindings["|".join(key)] = proof
            else:
                missing.append(dependency)
        if task.get("dependency_evidence", {}) != bindings:
            if task.get("status") in {"DONE", "IN_PROGRESS"}:
                task["status"] = "NOT_STARTED"
                task["witnesses"] = []
                invalidated.add(task_id)
            task["dependency_evidence"] = bindings
            changed = True
        if missing:
            blockers.extend({"task_id": task_id, **dep} for dep in missing)
            if task.get("status") != "BLOCKED" or task.get("blocked_reason") == "external_dependency":
                if task.get("status") != "BLOCKED":
                    task["status"] = "BLOCKED"
                    task["blocked_reason"] = "external_dependency"
                    task["witnesses"] = []
                    changed = True
        elif task.get("status") == "BLOCKED" and task.get("blocked_reason") == "external_dependency":
            task["status"] = "NOT_STARTED"
            task["blocked_reason"] = None
            changed = True
    # Hard descendants must not retain completion based on a superseded owner proof.
    while invalidated:
        descendants = {
            tid
            for tid, task in state.tasks.items()
            if set(task.get("deps", ())) & invalidated and task.get("status") in {"DONE", "IN_PROGRESS"}
        }
        for tid in descendants:
            state.tasks[tid]["status"] = "NOT_STARTED"
            state.tasks[tid]["witnesses"] = []
            changed = True
        invalidated = descendants
    external = {"kind": "external_dependency", "blockers": blockers} if blockers else None
    if external is not None and state.residual != external:
        state.residual = external
        changed = True
    elif external is None and state.residual and state.residual.get("kind") == "external_dependency":
        state.residual = None
        changed = True
    return changed


def _assert_ledger_contract(state: LedgerState, contract: ExecutableContract) -> None:
    if state.contract_digest != contract.plan_digest or set(state.tasks) != set(contract.task_requirements):
        raise ValueError("ledger contract identity mismatch")
    for tid, requirements in contract.task_requirements.items():
        task = state.tasks[tid]
        if (
            tuple(task.get("requirements", ())) != requirements
            or tuple(task.get("deps", ())) != contract.task_dependencies[tid]
        ):
            raise ValueError("ledger task or dependency identity mismatch")


def _task_ready(state: LedgerState, task_id: str) -> bool:
    task = state.tasks.get(task_id)
    if not task or task["status"] in {"DONE", "BLOCKED"}:
        return False
    for dep in task.get("deps", []):
        dep_status = state.tasks.get(dep, {}).get("status")
        if dep_status == "BLOCKED":
            return False
        if dep_status != "DONE":
            return False
    return task["status"] in {"NOT_STARTED", "READY", "IN_PROGRESS"}


def _recompute_ready(state: LedgerState) -> list[str]:
    ready = [tid for tid in state.tasks if _task_ready(state, tid)]
    active = [tid for tid in ready if state.tasks[tid]["status"] == "IN_PROGRESS"]
    if active:
        return active if len(active) == 1 else []
    order = {tid: index for index, tid in enumerate(state.task_order)}
    successors = {tid: [] for tid in state.tasks}
    for tid, task in state.tasks.items():
        for dep in task.get("deps", []):
            if dep in successors:
                successors[dep].append(tid)
    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def length(tid: str) -> int:
        if tid in visiting:
            raise ValueError("cyclic ledger dependency")
        if tid in memo:
            return memo[tid]
        visiting.add(tid)
        memo[tid] = 1 + max((length(n) for n in successors[tid] if state.tasks[n]["status"] != "DONE"), default=0)
        visiting.remove(tid)
        return memo[tid]

    try:
        return sorted(ready, key=lambda tid: (-length(tid), order.get(tid, len(order)), _task_sort_key(tid), tid))
    except ValueError:
        return []


def _check_event_idempotent(
    state: LedgerState,
    event_key: str | None,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]] | None:
    if not event_key:
        return None
    if event_key not in state.events:
        return None
    if state.events[event_key].get("request") != payload:
        return EXIT_LEDGER_REVISION, {"error": "event key reused with different payload"}
    return EXIT_OK, {"status": "idempotent", "event": state.events[event_key]}


def cmd_next(
    repo: Path,
    handoff: HandoffFields,
    *,
    event_key: str | None = None,
    expected_revision: int | None = None,
) -> tuple[int, dict[str, Any]]:
    event_payload = {"op": "next", "expected_revision": expected_revision}
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()

    def apply(state: LedgerState | None) -> tuple[int, dict[str, Any], LedgerState | None]:
        if state is None:
            return EXIT_PREFLIGHT, {"error": "session not enrolled; run preflight first"}, None
        dup = _check_event_idempotent(state, event_key, event_payload)
        if dup:
            return dup[0], dup[1], None
        if not state.simulated:
            if not event_key or expected_revision != state.revision:
                return EXIT_LEDGER_REVISION, {"error": "event key and current revision required"}, None
            try:
                contract = resolve_contract(repo, handoff)
                _assert_ledger_contract(state, contract)
                if refresh_external_dependencies(repo, state, contract):
                    state.residual_fingerprint = None
            except (ValueError, OSError, TypeError) as exc:
                return EXIT_PREFLIGHT, {"error": str(exc)}, None
        if state.tasks and all(task["status"] == "DONE" for task in state.tasks.values()):
            return EXIT_OK, {"status": "NO_READY_TASKS_USE_FINISH", "ready": []}, None
        ready_probe = _recompute_ready(state)
        if not ready_probe:
            fp_now = fingerprint_residual(state)
            if state.residual and state.residual_fingerprint and fp_now == state.residual_fingerprint:
                return (
                    EXIT_BLOCKED,
                    {
                        "ready": [],
                        "residual": state.residual,
                        "diagnosis": "skipped_unchanged_residual",
                        "recovery_attempts": state.recovery_attempts,
                    },
                    None,
                )
        prev_fp = state.residual_fingerprint
        state.last_head = head
        ready = _recompute_ready(state)
        if not ready:
            residual = state.residual or {"owner": "unknown", "resume": "unblock blocked task"}
            fp_now = fingerprint_residual(state)
            if prev_fp is not None and prev_fp == fp_now:
                return (
                    EXIT_BLOCKED,
                    {
                        "ready": [],
                        "residual": residual,
                        "diagnosis": "skipped_unchanged_residual",
                        "recovery_attempts": state.recovery_attempts,
                    },
                    None,
                )
            state.residual = residual
            state.residual_fingerprint = fingerprint_residual(state)
            # A poll is not an executed recovery attempt.
            state.revision += 1
            return (
                EXIT_BLOCKED,
                {"ready": [], "residual": residual, "recovery_attempts": state.recovery_attempts},
                state,
            )
        pick = ready[0]
        task = state.tasks[pick]
        was_active = task["status"] == "IN_PROGRESS"
        task["status"] = "IN_PROGRESS"
        state.revision += 1
        if event_key:
            state.events[event_key] = {**event_payload, "task": pick, "at": _utc_now(), "request": event_payload}
        return (
            EXIT_OK,
            {
                "task": pick,
                "action": "RESUME" if was_active else "DISPATCH",
                "ready": ready,
                "requirements": task["requirements"],
                "revision": state.revision,
            },
            state,
        )

    return _ledger_mutate(repo, handoff, apply)


def cmd_record(
    repo: Path,
    handoff: HandoffFields,
    *,
    task_id: str,
    result: str,
    expected_revision: int | None = None,
    event_key: str | None = None,
    blocker: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    event_payload = {
        "op": "record",
        "task": task_id,
        "result": result.upper(),
        "expected_revision": expected_revision,
        "blocker": blocker,
    }

    def apply(state: LedgerState | None) -> tuple[int, dict[str, Any], LedgerState | None]:
        if state is None:
            return EXIT_PREFLIGHT, {"error": "session not enrolled"}, None
        if expected_revision is None and not state.simulated:
            return EXIT_LEDGER_REVISION, {"error": "expected revision required"}, None
        dup = _check_event_idempotent(state, event_key, event_payload)
        if dup:
            return dup[0], dup[1], None
        if expected_revision is not None and expected_revision != state.revision:
            return EXIT_LEDGER_REVISION, {"expected": expected_revision, "actual": state.revision}, None
        task = state.tasks.get(task_id)
        if not task:
            return EXIT_SCOPE, {"error": f"unknown task {task_id}"}, None
        if result.upper() == "DONE":
            for dep in task.get("deps", []):
                if state.tasks.get(dep, {}).get("status") != "DONE":
                    return EXIT_EVIDENCE, {"error": "DONE before predecessor"}, None
            if not state.simulated:
                if task.get("status") != "IN_PROGRESS":
                    return EXIT_EVIDENCE, {"error": "DONE without dispatched task"}, None
                if not event_key:
                    return EXIT_EVIDENCE, {"error": "DONE requires an event key and executed witness"}, None
                try:
                    contract = resolve_contract(repo, handoff)
                    _assert_ledger_contract(state, contract)
                    if refresh_external_dependencies(repo, state, contract):
                        raise ValueError("dependency identity changed; refresh through next before recording DONE")
                    from scripts.governance.igx_gov import sdd_evidence as ev

                    validated, intervals = ev.execute_task_witnesses(
                        repo,
                        contract,
                        task_id,
                        ledger_path(repo, handoff).parent,
                        force_rerun=bool(contract.external_dependencies.get(task_id)),
                    )
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    return EXIT_EVIDENCE, {"error": str(exc)}, None
                task["witnesses"] = validated
                for index, interval in enumerate(intervals):
                    state.events[f"{event_key}:witness:{index}"] = interval
            task["status"] = "DONE"
        elif result.upper() == "BLOCKED":
            if not state.simulated:
                if not event_key or task.get("status") not in {"IN_PROGRESS", "READY", "NOT_STARTED"}:
                    return EXIT_SCOPE, {"error": "invalid production blocker transition"}, None
                if (
                    not isinstance(blocker, dict)
                    or set(blocker) != {"owner", "reason", "resume"}
                    or any(not isinstance(v, str) or not v.strip() for v in blocker.values())
                ):
                    return EXIT_EVIDENCE, {"error": "explicit blocker owner, reason and resume required"}, None
                state.residual = {"task_id": task_id, **blocker}
                task["residual"] = dict(state.residual)
            else:
                state.residual = {"owner": task_id, "resume": f"unblock {task_id}"}
            task["status"] = "BLOCKED"
            task["blocked_reason"] = "explicit block"
            state.residual_fingerprint = fingerprint_residual(state)
            state.recovery_attempts = int(state.recovery_history.get(task_id, {}).get("count", 0))
        elif result.upper() in {"FAILED", "INTERRUPTED", "IN_PROGRESS"}:
            if not state.simulated and (not event_key or task.get("status") != "IN_PROGRESS"):
                return EXIT_SCOPE, {"error": "invalid production task transition"}, None
            task["status"] = result.upper()
        else:
            return EXIT_USAGE, {"error": "invalid record result"}, None
        state.revision += 1
        if event_key:
            state.events[event_key] = {**event_payload, "at": _utc_now(), "request": event_payload}
        return EXIT_OK, {"task": task_id, "status": task["status"], "revision": state.revision}, state

    return _ledger_mutate(repo, handoff, apply)


def recovery_condition_fingerprint(repo: Path, contract: ExecutableContract, task: dict[str, Any]) -> str:
    """Relevant committed inputs and observed environment; unrelated tip changes do not count."""
    import shutil
    import sys

    blobs: dict[str, str | None] = {}
    for path in sorted(set(contract.write_set) | {"uv.lock"}):
        obj = _git(repo, "rev-parse", "--verify", f"HEAD:{path}")
        blobs[path] = obj.stdout.strip() if obj.returncode == 0 else None
    payload = {
        "plan_digest": contract.plan_digest,
        "residual": task.get("residual"),
        "blobs": blobs,
        "dependencies": task.get("dependency_evidence", {}),
        "python": sys.executable,
        "uv": shutil.which("uv"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def cmd_recover(
    repo: Path, handoff: HandoffFields, *, task_id: str, expected_revision: int, event_key: str
) -> tuple[int, dict[str, Any]]:
    """One explicit ordinary recovery, one additional attempt only on changed inputs."""
    request = {"op": "recover", "task": task_id, "expected_revision": expected_revision}

    def apply(state: LedgerState | None) -> tuple[int, dict[str, Any], LedgerState | None]:
        if state is None or state.simulated or not event_key:
            return EXIT_PREFLIGHT, {"error": "production enrollment and event key required"}, None
        dup = _check_event_idempotent(state, event_key, request)
        if dup:
            return dup[0], dup[1], None
        if state.revision != expected_revision:
            return EXIT_LEDGER_REVISION, {"error": "stale recovery revision"}, None
        try:
            contract = resolve_contract(repo, handoff)
            _assert_ledger_contract(state, contract)
            if refresh_external_dependencies(repo, state, contract):
                return EXIT_BLOCKED, {"error": "dependency changed; refresh through next"}, None
            task = state.tasks[task_id]
            if (
                task.get("status") not in {"BLOCKED", "FAILED", "INTERRUPTED"}
                or task.get("blocked_reason") == "external_dependency"
            ):
                return EXIT_BLOCKED, {"error": "task has no eligible local recovery"}, None
            if any(state.tasks[d]["status"] != "DONE" for d in task.get("deps", [])):
                return EXIT_BLOCKED, {"error": "predecessor not complete"}, None
            if any(t["status"] == "IN_PROGRESS" for t in state.tasks.values()):
                return EXIT_BLOCKED, {"error": "serial task already active"}, None
            if not task.get("residual"):
                return EXIT_BLOCKED, {"error": "missing exact recovery residual"}, None
            fp = recovery_condition_fingerprint(repo, contract, task)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            return EXIT_PREFLIGHT, {"error": str(exc)}, None
        prior = state.recovery_history.get(task_id, {})
        count = int(prior.get("count", 0))
        if count >= min(2, contract.recovery_budget):
            return EXIT_BLOCKED, {"action": "BUDGET_EXHAUSTED"}, None
        if count and prior.get("fingerprint") == fp:
            return EXIT_BLOCKED, {"action": "BLOCKED_NO_ELIGIBLE_DELTA"}, None
        state.recovery_history[task_id] = {"count": count + 1, "fingerprint": fp}
        state.recovery_attempts = count + 1
        task["status"] = "IN_PROGRESS"
        state.revision += 1
        state.events[event_key] = {**request, "request": request, "at": _utc_now(), "fingerprint": fp}
        return EXIT_OK, {"action": "RECOVER", "task": task_id, "attempt": count + 1}, state

    return _ledger_mutate(repo, handoff, apply)


def cmd_finish(repo: Path, handoff: HandoffFields) -> tuple[int, dict[str, Any]]:
    path = ledger_path(repo, handoff)
    state = _load_ledger(path)
    if state is None:
        return EXIT_PREFLIGHT, {"error": "session not enrolled"}
    if not state.simulated and state.contract_digest:
        try:
            contract = resolve_contract(repo, handoff)
            _assert_ledger_contract(state, contract)
            if refresh_external_dependencies(repo, state, contract):
                return EXIT_BLOCKED, {
                    "action": "REFRESH_REQUIRED",
                    "error": "external dependency changed; call next with current revision",
                }
        except (ValueError, OSError, TypeError) as exc:
            return EXIT_PREFLIGHT, {"action": "BLOCKED", "error": str(exc)}
    ready = _recompute_ready(state)
    if ready:
        return EXIT_FINISH_CONTINUE, {"action": "CONTINUE", "next_task": ready[0], "ready": ready}
    if state.tasks and all(v.get("status") == "BLOCKED" for v in state.tasks.values()):
        return EXIT_BLOCKED, {"action": "PARTIAL", "residual": state.residual, "tasks": state.tasks}
    incomplete = [t for t, v in state.tasks.items() if v["status"] not in {"DONE", "BLOCKED"}]
    if incomplete:
        return EXIT_BLOCKED, {"action": "BLOCKED", "incomplete": incomplete, "residual": state.residual}
    if any(v.get("status") != "DONE" for v in state.tasks.values()):
        return EXIT_BLOCKED, {"action": "PARTIAL", "tasks": state.tasks}
    if not state.tasks:
        return EXIT_BLOCKED, {"action": "BLOCKED", "error": "empty task scope"}
    if not state.simulated:
        try:
            contract = resolve_contract(repo, handoff)
            _validate_completed_batch(repo, handoff, state, contract)
        except (ValueError, OSError, TypeError) as exc:
            return EXIT_EVIDENCE, {"action": "VALIDATION_REQUIRED", "error": str(exc)}
    return EXIT_OK, {"action": "COMPLETE", "tasks": state.tasks}


def _validate_completed_batch(
    repo: Path, handoff: HandoffFields, state: LedgerState, contract: ExecutableContract
) -> None:
    from scripts.governance.igx_gov import sdd_evidence as ev

    if state.simulated or state.contract_digest != contract.plan_digest or not state.tasks:
        raise ValueError("production ledger contract identity missing or mismatched")
    _assert_ledger_contract(state, contract)
    if refresh_external_dependencies(repo, state, contract):
        raise ValueError("external dependency state changed; refresh and requalify")
    if set(state.tasks) != set(contract.task_requirements):
        raise ValueError("ledger task population differs from contract")
    for task_id, requirements in contract.task_requirements.items():
        task = state.tasks[task_id]
        if task.get("status") != "DONE" or tuple(task.get("requirements", ())) != requirements:
            raise ValueError(f"incomplete task {task_id}")
        ev.validate_stored_task_witnesses(
            repo, contract, task_id, task.get("witnesses", []), ledger_path(repo, handoff).parent
        )


def cmd_qualify(
    repo: Path,
    handoff: HandoffFields,
    *,
    expected_revision: int,
    event_key: str,
    force_rerun: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Qualify the final tree, reusing only fully verified exact-input witnesses."""
    request = {"op": "qualify", "expected_revision": expected_revision}
    if force_rerun:
        request["force_rerun"] = True

    def apply(state: LedgerState | None) -> tuple[int, dict[str, Any], LedgerState | None]:
        if state is None or state.simulated or not event_key:
            return EXIT_PREFLIGHT, {"error": "production enrollment and event key required"}, None
        dup = _check_event_idempotent(state, event_key, request)
        if dup:
            return dup[0], dup[1], None
        if state.revision != expected_revision:
            return EXIT_LEDGER_REVISION, {"error": "stale qualification revision"}, None
        try:
            contract = resolve_contract(repo, handoff)
            if state.contract_digest != contract.plan_digest or set(state.tasks) != set(contract.task_requirements):
                raise ValueError("qualification contract mismatch")
            from scripts.governance.igx_gov import sdd_evidence as ev

            if any(task.get("status") != "DONE" for task in state.tasks.values()):
                raise ValueError("finish implementation before final-tree qualification")
            _assert_ledger_contract(state, contract)
            if refresh_external_dependencies(repo, state, contract):
                raise ValueError("external dependency state changed; refresh through next before qualification")
            collected = {}
            intervals = []
            dispositions = {}
            for task_id, reqs in contract.task_requirements.items():
                if tuple(state.tasks[task_id].get("requirements", ())) != reqs:
                    raise ValueError("qualification requirement population mismatch")
                root = ledger_path(repo, handoff).parent
                stored = state.tasks[task_id].get("witnesses", [])
                # Dependency-bound tasks retain their mandatory rerun. For local
                # tasks, full-tree identity is deliberately conservative: no
                # cross-tree inference or partial fixture compatibility.
                if not force_rerun and not contract.external_dependencies.get(task_id):
                    try:
                        ev.validate_stored_task_witnesses(repo, contract, task_id, stored, root)
                    except (ValueError, OSError, TypeError):
                        pass
                    else:
                        collected[task_id] = stored
                        dispositions[task_id] = "REUSED"
                        continue
                witnesses, timings = ev.execute_task_witnesses(repo, contract, task_id, root, force_rerun=True)
                collected[task_id] = witnesses
                dispositions[task_id] = "REEXECUTED"
                intervals.extend(timings)
            for task_id, witnesses in collected.items():
                state.tasks[task_id]["witnesses"] = witnesses
            _validate_completed_batch(repo, handoff, state, contract)
        except (ValueError, OSError, TypeError, subprocess.SubprocessError) as exc:
            return EXIT_EVIDENCE, {"error": str(exc)}, None
        for index, interval in enumerate(intervals):
            state.events[f"{event_key}:witness:{index}"] = interval
        state.events[event_key] = {
            **request,
            "request": request,
            "at": _utc_now(),
            "witness_dispositions": dispositions,
        }
        state.revision += 1
        return (
            EXIT_OK,
            {
                "status": "FINAL_TREE_WITNESSES_VERIFIED",
                "revision": state.revision,
                "witness_dispositions": dispositions,
            },
            state,
        )

    return _ledger_mutate(repo, handoff, apply)


def cmd_advance(
    repo: Path,
    handoff: HandoffFields,
    *,
    completed_task: str | None = None,
    blocked_task: str | None = None,
    blocker: dict[str, str] | None = None,
    qualify: bool = False,
) -> tuple[int, dict[str, Any]]:
    """One bounded executor-facing transition over existing authoritative operations.

    No auto-approval, push, gate skipping or invented result. A reported completion
    still executes the bound witness via cmd_record; revision conflicts fail closed.
    """
    if sum(bool(value) for value in (completed_task, blocked_task, qualify)) > 1:
        return EXIT_USAGE, {"error": "only one outcome or qualification per advance"}
    if bool(blocked_task) != bool(blocker):
        return EXIT_USAGE, {"error": "blocked task requires exact blocker details"}
    path = ledger_path(repo, handoff)
    try:
        state = _load_ledger(path)
        if state is None:
            if completed_task or blocked_task or qualify:
                return EXIT_PREFLIGHT, {"error": "no enrollment for task outcome or qualification"}
            text = "\n".join(f"{key.upper()}: {value}" for key, value in asdict(handoff).items())
            code, out = run_preflight(repo, text)
            if code != EXIT_OK:
                return code, out
            state = _load_ledger(path)
        if state is None or state.simulated:
            return EXIT_PREFLIGHT, {"error": "production enrollment required"}
        if _publication_only_disposition(state) and (completed_task or blocked_task):
            return EXIT_SCOPE, {"error": "no additional implementation authorized under publication-only disposition"}
        _verify_ledger_identity(state, handoff)
        binding = read_cursor_binding(repo, handoff)
        if not binding or (binding["client_id"], binding["generation_id"]) != (state.client_id, state.generation_id):
            return EXIT_PREFLIGHT, {"error": "matching active host binding required"}
        contract = resolve_contract(repo, handoff)
        _assert_ledger_contract(state, contract)
        if qualify and (not state.tasks or any(t["status"] != "DONE" for t in state.tasks.values())):
            return EXIT_SCOPE, {"error": "qualification requires a completed implementation batch"}
        if completed_task or blocked_task:
            task_id = completed_task or blocked_task
            task = state.tasks.get(task_id)
            if not task or task["status"] != "IN_PROGRESS":
                return EXIT_SCOPE, {"error": "outcome must refer to the current dispatched task"}
            result = "DONE" if completed_task else "BLOCKED"
            code, out = cmd_record(
                repo,
                handoff,
                task_id=task_id,
                result=result,
                blocker=blocker,
                expected_revision=state.revision,
                event_key=f"advance:record:{state.revision}:{task_id}",
            )
            if code != EXIT_OK:
                return code, out
            state = _load_ledger(path)
            if state is None:
                return EXIT_PREFLIGHT, {"error": "ledger unavailable after recording"}
        # cmd_next refreshes dependency evidence and selects the serial task.
        # Avoid polling a still-active task unless a result was supplied.
        code, out = cmd_next(
            repo,
            handoff,
            expected_revision=state.revision,
            event_key=f"advance:next:{state.revision}",
        )
        if code != EXIT_OK:
            return code, out
        if out.get("status") == "NO_READY_TASKS_USE_FINISH":
            code, final = cmd_finish(repo, handoff)
            qualification = None
            if code == EXIT_EVIDENCE and final.get("action") == "VALIDATION_REQUIRED":
                # One attempt after a newly completed last task, or explicitly
                # requested recovery. A bare poll never loops failed tests.
                if completed_task or qualify:
                    code, qualification = cmd_qualify(
                        repo,
                        handoff,
                        expected_revision=state.revision,
                        event_key=f"advance:qualify:{state.revision}",
                    )
                    if code != EXIT_OK:
                        return code, {"action": "VALIDATION_FAILED", **qualification}
                    code, final = cmd_finish(repo, handoff)
                else:
                    return code, {**final, "resume": "advance --qualify"}
            if code == EXIT_OK:
                return EXIT_OK, {
                    "action": "MANDATORY_GATES_REQUIRED",
                    "qualification": qualification,
                    "publication_mode": contract.publication_mode,
                    "test_commands": contract.test_commands,
                    "independent_acceptance": "PENDING",
                }
            return code, final
        return code, out
    except (ValueError, OSError, TypeError, KeyError) as exc:
        return EXIT_PREFLIGHT, {"error": str(exc)}


def is_sdd_enrolled(repo: Path) -> bool:
    return bool(_iter_enrollments(repo))


def enrollment_ticket(repo: Path) -> str | None:
    enrollments = _iter_enrollments(repo)
    if not enrollments:
        return None
    if len(enrollments) > 1:
        return None
    return enrollments[0][2].ticket


def enrolled_handoff(repo: Path, *, ticket: str | None = None) -> HandoffFields | None:
    """Resolve the active enrolled contract without a fresh DELIVERY_METHOD marker (R07)."""
    matches: list[LedgerState] = []
    for _ledger_file, _enr, state in _iter_enrollments(repo):
        if ticket and state.ticket.replace("\\", "/") != ticket.replace("\\", "/"):
            continue
        matches.append(state)
    if not matches:
        return None
    if len(matches) > 1 and not ticket:
        return None
    state = matches[0]
    return HandoffFields(
        delivery_method=_DELIVERY_MARKER,
        session_name=state.session_name,
        ticket=state.ticket,
        delta_ref=state.delta_ref,
    )


def _candidate_ref_tickets(repo: Path, base_sha: str | None = None) -> set[str]:
    base = base_sha or "refs/remotes/origin/development"
    result = _git(repo, "log", "--format=%B", f"{base}..HEAD")
    if result.returncode:
        raise ValueError(f"cannot inspect publication Ref history: {result.stderr.strip()}")
    return set(re.findall(r"^Ref:\s*(governance/tickets/T-IGX-\d{3}-[A-Z]\.md)\s*$", result.stdout, re.MULTILINE))


def _required_sdd_ticket(repo: Path, ticket: str) -> bool:
    # Explicit trusted opt-in; absence must not convert unrelated tickets.
    for ref in ("refs/remotes/origin/development", "HEAD"):
        raw = _object_bytes_at_sha(repo, ticket, ref)
        if raw and re.search(r"^SDD required:\s*yes\s*$", raw.decode("utf-8"), re.MULTILINE | re.IGNORECASE):
            return True
    return False


def verify_publication_alignment(
    repo: Path,
    *,
    ticket: str | None = None,
    read_remote: bool = True,
    route: str = "DIRECT_DEVELOPMENT",
    phase: str = "publish",
    base_sha: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Resolve the actual candidate ticket(s), not the last session in a workspace."""
    states = [state for _, _, state in _iter_enrollments(repo) if not state.simulated]
    declared = {state.ticket.replace("\\", "/") for state in states}
    try:
        # The trusted integration publisher already checks the exact authorized
        # ticket and candidate Ref. Do not impose SDD on its legacy non-SDD route.
        if route == "AUTHORIZED_INTEGRATION" and ticket and not declared and not _required_sdd_ticket(repo, ticket):
            return True, {"enrolled": False}
        refs = _candidate_ref_tickets(repo, base_sha)
    except (ValueError, OSError) as exc:
        return False, {"enrolled": True, "error": str(exc)}
    if ticket and ticket not in refs and refs & declared:
        return False, {"enrolled": True, "error": "enrolled ticket mismatch"}
    targets = {ticket} if ticket else refs
    required = {name for name in targets if name in declared or _required_sdd_ticket(repo, name)}
    if not required:
        return True, {"enrolled": False}
    if len(required) != 1 or (phase == "publish" and refs and not refs.issubset(required)):
        return False, {"enrolled": True, "error": "mixed or ambiguous SDD publication tickets"}
    expected = next(iter(required))
    matches = [state for state in states if state.ticket.replace("\\", "/") == expected]
    if len(matches) != 1:
        return False, {"enrolled": True, "error": "missing, corrupt or ambiguous required enrollment"}
    state = matches[0]
    handoff = HandoffFields(_DELIVERY_MARKER, state.session_name, state.ticket, state.delta_ref)
    try:
        if read_remote:
            fetched = _git(repo, "fetch", "origin", "development")
            if fetched.returncode:
                raise ValueError("failed to refresh trusted publication authority")
        contract = resolve_contract(repo, handoff)
        if state.contract_digest != contract.plan_digest:
            raise ValueError("publication contract digest mismatch")
        if contract.publication_mode != route:
            raise ValueError("publication route mismatch")
        if phase not in {"preflight", "publish"}:
            raise ValueError("invalid publication phase")
        if phase == "publish":
            if expected not in refs:
                raise ValueError("no canonical owner Ref in candidate history")
            if not state.publication_base_sha:
                raise ValueError("missing enrolled publication base")
            if base_sha is not None and state.publication_base_sha != base_sha:
                raise ValueError("publication base differs from trusted publisher packet")
            head = _git(repo, "rev-parse", "HEAD")
            if head.returncode:
                raise ValueError("cannot resolve candidate")
            from scripts.governance.igx_gov import sdd_evidence as ev

            ok, detail = ev.validate_owner_commit_history(
                repo, state.publication_base_sha, head.stdout.strip(), contract.write_set
            )
            if not ok:
                raise ValueError(f"owner history rejected: {detail}")
            _validate_completed_batch(repo, handoff, state, contract)
    except (ValueError, OSError, TypeError) as exc:
        return False, {"enrolled": True, "error": str(exc)}
    payload: dict[str, Any] = {
        "enrolled": True,
        "session_name": handoff.session_name,
        "ticket": expected,
        "publication_mode": contract.publication_mode,
        "plan_digest": contract.plan_digest,
        "readiness": "PREPUBLICATION_READY" if phase == "publish" else "EDIT_ROUTE_READY",
        "independent_acceptance": "PENDING",
    }
    if read_remote and route == "DIRECT_DEVELOPMENT":
        from scripts.governance.igx_gov import sdd_evidence as ev

        try:
            witness = ev.verify_publication_remote(repo, owner_paths=contract.write_set)
        except (ValueError, OSError, TypeError) as exc:
            return False, {**payload, "error": f"remote verification failed: {exc}"}
        payload["remote_witness"] = witness
        if witness["status"] not in {"NOT_PUBLISHED", "EXACT_REMOTE", "ANCESTOR_OWNER_VERIFIED"}:
            return False, {**payload, "error": f"remote verification rejected: {witness['status']}"}
    # AUTHORIZED_INTEGRATION is reconciled by the trusted candidate publisher
    # against its authorized branch and PR, not against development ancestry.
    return True, payload


def run_preflight(
    repo: Path,
    handoff_text: str,
    *,
    require_approval: bool = True,
    simulated: bool = False,
) -> tuple[int, dict[str, Any]]:
    try:
        handoff = parse_field_block(handoff_text)
        if require_approval and not simulated:
            fetched = _git(repo, "fetch", "origin", "development")
            if fetched.returncode:
                raise ValueError("trusted approval fetch failed")
        contract = resolve_contract(repo, handoff, require_approval=require_approval, simulated=simulated)
    except ValueError as exc:
        msg = str(exc)
        if "approval" in msg:
            return EXIT_STALE_APPROVAL, {"error": msg, "exit_code": EXIT_STALE_APPROVAL}
        if "missing handoff" in msg or "DELTA_REF" in msg or "DELIVERY_METHOD" in msg:
            return EXIT_HANDOFF_INCOMPLETE, {"error": msg, "exit_code": EXIT_HANDOFF_INCOMPLETE}
        if "digest" in msg or "ancestor" in msg:
            return EXIT_STALE_DELTA, {"error": msg, "exit_code": EXIT_STALE_DELTA}
        return EXIT_PREFLIGHT, {"error": msg, "exit_code": EXIT_PREFLIGHT}
    if simulated:
        return EXIT_OK, {
            "status": "PREFLIGHT_OK",
            "contract": asdict(contract),
            "simulated": True,
            "enrolled": False,
        }
    captured = read_cursor_binding(repo, handoff)
    if not captured:
        return EXIT_PREFLIGHT, {"error": "no matching Cursor user-prompt identity; no enrollment"}
    try:
        state = enroll_session(
            repo,
            handoff,
            contract,
            client_id=captured["client_id"],
            generation_id=captured["generation_id"],
        )
    except (ValueError, OSError) as exc:
        return EXIT_PREFLIGHT, {"error": str(exc)}
    payload = {
        "status": "PREFLIGHT_OK",
        "contract": asdict(contract),
        "ledger_revision": state.revision,
        "session_name_applied": handoff.session_name,
        "enrolled": True,
    }
    return EXIT_OK, payload


def _handoff_from_args(args: argparse.Namespace) -> HandoffFields:
    if args.handoff_file:
        text = Path(args.handoff_file).read_text(encoding="utf-8")
    elif args.handoff:
        text = args.handoff
    else:
        raise SystemExit(EXIT_USAGE)
    return parse_field_block(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov sdd", description="IGX-SDD v0.2 delivery controls")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight", help="Resolve handoff and enroll session ledger")
    pf.add_argument("--handoff", help="Handoff text with four fields")
    pf.add_argument("--handoff-file", type=Path)
    pf.add_argument("--simulated", action="store_true")

    adv = sub.add_parser("advance", help="Enroll or advance one verified production task")
    adv.add_argument("--handoff")
    adv.add_argument("--handoff-file", type=Path)
    outcome = adv.add_mutually_exclusive_group()
    outcome.add_argument("--completed-task")
    outcome.add_argument("--blocked-task")
    outcome.add_argument("--qualify", action="store_true", help="Explicit final-tree validation recovery")
    adv.add_argument("--blocker-json")
    nxt = sub.add_parser("next")
    nxt.add_argument("--handoff")
    nxt.add_argument("--handoff-file", type=Path)
    nxt.add_argument("--event-key")
    nxt.add_argument("--expected-revision", type=int)
    rec = sub.add_parser("record")
    rec.add_argument("--handoff")
    rec.add_argument("--handoff-file", type=Path)
    rec.add_argument("--task", required=True)
    rec.add_argument("--result", required=True)
    rec.add_argument("--expected-revision", type=int)
    rec.add_argument("--event-key")
    rec.add_argument("--blocker-json")
    recovery = sub.add_parser("recover")
    recover_enrollment = sub.add_parser("recover-enrollment")
    recover_enrollment.add_argument("--handoff")
    recover_enrollment.add_argument("--handoff-file", type=Path)
    recover_enrollment.add_argument("--client-id", required=True)
    recover_enrollment.add_argument("--generation-id", required=True)
    transfer_enrollment = sub.add_parser("transfer-enrollment")
    transfer_enrollment.add_argument("--handoff")
    transfer_enrollment.add_argument("--handoff-file", type=Path)
    transfer_enrollment.add_argument("--client-id", required=True)
    transfer_enrollment.add_argument("--generation-id", required=True)
    recovery.add_argument("--handoff")
    recovery.add_argument("--handoff-file", type=Path)
    recovery.add_argument("--task", required=True)
    recovery.add_argument("--expected-revision", required=True, type=int)
    recovery.add_argument("--event-key", required=True)
    fin = sub.add_parser("finish")
    fin.add_argument("--handoff")
    fin.add_argument("--handoff-file", type=Path)
    qual = sub.add_parser("qualify", help="Verify bound witnesses against the final committed tree")
    qual.add_argument("--handoff")
    qual.add_argument("--handoff-file", type=Path)
    qual.add_argument("--expected-revision", required=True, type=int)
    qual.add_argument("--event-key", required=True)
    qual.add_argument("--force-rerun", action="store_true", help="Run all bound witnesses anew when policy requires")
    sc = sub.add_parser("scope", help="Validate staged paths against enrolled write set (R05)")
    sc.add_argument("--handoff")
    sc.add_argument("--handoff-file", type=Path)
    sc.add_argument("--allow-missing", action="store_true")
    rep = sub.add_parser("report")
    rep.add_argument("--handoff")
    rep.add_argument("--handoff-file", type=Path)

    publication = sub.add_parser(
        "publication-check", help="Validate actual candidate publication in the project interpreter"
    )
    publication.add_argument("--ticket")
    publication.add_argument(
        "--route", default="DIRECT_DEVELOPMENT", choices=("DIRECT_DEVELOPMENT", "AUTHORIZED_INTEGRATION")
    )
    publication.add_argument("--phase", default="publish", choices=("preflight", "publish"))
    publication.add_argument("--base-sha")
    ci_run = sub.add_parser("ci-qualify", help="Execute the dedicated correction CI contract")
    ci_read = sub.add_parser("ci-read", help="Recover verified correction CI evidence from GitHub")
    for command in (ci_run, ci_read):
        command.add_argument("--candidate", required=True)
        command.add_argument("--base", required=True)
    ci_run.add_argument("--output", type=Path, required=True)
    ci_read.add_argument("--repository", required=True)
    ci_read.add_argument("--run-id", type=int, required=True)
    ci_read.add_argument("--attempt", type=int, required=True)
    ci_read.add_argument("--expected-nodes", type=int, required=True)
    args = parser.parse_args(argv)
    repo = _repo_toplevel()
    if args.cmd in {"ci-qualify", "ci-read"}:
        from scripts.governance.igx_gov import sdd_evidence as ev

        try:
            if args.cmd == "ci-qualify":
                out = ev.run_correction_ci(repo, args.candidate, args.base, args.output)
            else:
                out = ev.read_correction_ci(
                    repo, args.candidate, args.base, args.repository, args.run_id, args.attempt, args.expected_nodes
                )
            print(json.dumps(out, indent=2))
            return EXIT_OK if out["status"] in {"PASS", "CI_EVIDENCE_VERIFIED"} else EXIT_EVIDENCE
        except (ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            print(json.dumps({"status": "CI_EVIDENCE_UNVERIFIED", "error": str(exc)}))
            return EXIT_EVIDENCE
    if args.cmd == "publication-check":
        ok, out = verify_publication_alignment(
            repo, ticket=args.ticket, route=args.route, phase=args.phase, base_sha=args.base_sha
        )
        print(json.dumps(out, indent=2))
        return EXIT_OK if ok else EXIT_EVIDENCE
    if args.cmd == "preflight":
        text = args.handoff or Path(args.handoff_file).read_text(encoding="utf-8")
        code, out = run_preflight(repo, text, require_approval=True, simulated=args.simulated)
        print(json.dumps(out, indent=2))
        return code
    handoff = _handoff_from_args(args)
    if args.cmd == "advance":
        try:
            blocker = (
                json.loads(args.blocker_json, object_pairs_hook=_unique_json_object) if args.blocker_json else None
            )
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}))
            return EXIT_USAGE
        code, out = cmd_advance(
            repo,
            handoff,
            completed_task=args.completed_task,
            blocked_task=args.blocked_task,
            blocker=blocker,
            qualify=args.qualify,
        )
    elif args.cmd == "next":
        code, out = cmd_next(repo, handoff, event_key=args.event_key, expected_revision=args.expected_revision)
    elif args.cmd == "record":
        code, out = cmd_record(
            repo,
            handoff,
            task_id=args.task,
            result=args.result,
            expected_revision=args.expected_revision,
            event_key=getattr(args, "event_key", None),
            blocker=json.loads(args.blocker_json, object_pairs_hook=_unique_json_object) if args.blocker_json else None,
        )
    elif args.cmd == "recover-enrollment":
        text = Path(args.handoff_file).read_text(encoding="utf-8") if args.handoff_file else (args.handoff or "")
        ok, detail = recover_enrollment_binding(
            repo,
            handoff,
            client_id=args.client_id,
            generation_id=args.generation_id,
            host_workspace_root=_repo_toplevel(),
        )
        if not ok and text and handoff_requests_ownership_transfer(text):
            ok, detail = transfer_enrollment_ownership(
                repo,
                handoff,
                client_id=args.client_id,
                generation_id=args.generation_id,
                host_workspace_root=_repo_toplevel(),
                authorized=True,
            )
        print(json.dumps(detail, indent=2))
        return EXIT_OK if ok else EXIT_PREFLIGHT
    elif args.cmd == "transfer-enrollment":
        text = Path(args.handoff_file).read_text(encoding="utf-8") if args.handoff_file else (args.handoff or "")
        ok, detail = transfer_enrollment_ownership(
            repo,
            handoff,
            client_id=args.client_id,
            generation_id=args.generation_id,
            host_workspace_root=_repo_toplevel(),
            authorized=handoff_requests_ownership_transfer(text),
        )
        print(json.dumps(detail, indent=2))
        return EXIT_OK if ok else EXIT_PREFLIGHT
    elif args.cmd == "recover":
        code, out = cmd_recover(
            repo, handoff, task_id=args.task, expected_revision=args.expected_revision, event_key=args.event_key
        )
    elif args.cmd == "finish":
        code, out = cmd_finish(repo, handoff)
    elif args.cmd == "qualify":
        code, out = cmd_qualify(
            repo,
            handoff,
            expected_revision=args.expected_revision,
            event_key=args.event_key,
            force_rerun=args.force_rerun,
        )
    elif args.cmd == "report":
        from scripts.governance.igx_gov import sdd_evidence as ev

        path = ledger_path(repo, handoff)
        state = _load_ledger(path)
        if state is None:
            print(json.dumps({"error": "no ledger"}, indent=2))
            return EXIT_PREFLIGHT
        plan_digest = "UNAVAILABLE"
        validated_task_ids: set[str] = set()
        try:
            contract = resolve_contract(
                repo,
                handoff,
                require_approval=not bool(state.simulated),
                simulated=bool(state.simulated),
            )
            plan_digest = contract.plan_digest
            if not state.simulated:
                _assert_ledger_contract(state, contract)
                if refresh_external_dependencies(repo, state, contract):
                    raise ValueError("dependency inputs changed")
                for tid, task in state.tasks.items():
                    if task.get("status") != "DONE":
                        continue
                    try:
                        ev.validate_stored_task_witnesses(repo, contract, tid, task.get("witnesses", []), path.parent)
                        validated_task_ids.add(tid)
                    except (ValueError, OSError, TypeError):
                        pass
        except (ValueError, OSError, TypeError):
            pass
        session_key = path.parent.name
        report = ev.finalize_session_report(
            repo, state, session_key, plan_digest=plan_digest, ended_at=None, validated_task_ids=validated_task_ids
        )
        print(json.dumps(report, indent=2))
        return EXIT_OK
    elif args.cmd == "scope":
        from scripts.governance.igx_gov import sdd_evidence as ev

        path = ledger_path(repo, handoff)
        ledger_state = _load_ledger(path)
        simulated = bool(ledger_state and ledger_state.simulated)
        try:
            contract = resolve_contract(
                repo,
                handoff,
                require_approval=not simulated,
                simulated=simulated,
            )
        except ValueError as exc:
            out = {"error": str(exc)}
            print(json.dumps(out, indent=2))
            return EXIT_PREFLIGHT
        ok, detail = ev.validate_staged_write_set(repo, contract.write_set, allow_missing=args.allow_missing)
        out = {"status": "SCOPE_OK" if ok else "SCOPE_REJECT", "detail": detail}
        print(json.dumps(out, indent=2))
        return EXIT_OK if ok else EXIT_SCOPE
    else:
        return EXIT_USAGE
    print(json.dumps(out, indent=2))
    return code


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(_REPO))
    raise SystemExit(main())
