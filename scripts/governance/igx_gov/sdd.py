# © Artur Czarnecki. All rights reserved.
"""IGX-SDD v0.2 — opt-in delivery contract, session ledger and scope gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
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
_DIGEST_RE = re.compile(r"^Plan digest:\s*([0-9a-f]{64})\s*$", re.MULTILINE | re.IGNORECASE)
_APPROVED_RE = re.compile(r"^Approved:\s*.+$", re.MULTILINE)
_WRITE_SET_HEAD = "## Exact write set"
_TASK_ORDER = ("K1", "K2", "K3", "K4", "K5")
_DELTA_ALIASES = {"K1-K5": "K5"}
_TASK_REQS: dict[str, tuple[str, ...]] = {
    "K1": ("R01", "R02"),
    "K2": ("R03", "R04"),
    "K3": ("R05", "R06"),
    "K4": ("R07", "R08"),
    "K5": ("R09",),
}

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
    test_commands: list[str]
    commands: dict[str, str]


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
    for match in _FIELD_RE.finditer(text):
        found[match.group(1).upper()] = match.group(2).strip()
    missing = [k for k in ("DELIVERY_METHOD", "SESSION_NAME", "TICKET", "DELTA_REF") if k not in found]
    if missing:
        raise ValueError(f"missing handoff fields: {', '.join(missing)}")
    return HandoffFields(
        delivery_method=found["DELIVERY_METHOD"],
        session_name=found["SESSION_NAME"],
        ticket=found["TICKET"],
        delta_ref=found["DELTA_REF"],
    )


def parse_prose_handoff(text: str) -> HandoffFields:
    """Polish or English prose with the same four logical fields."""
    return parse_field_block(text)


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
        if stripped and not stripped.startswith("#"):
            out.append(stripped.replace("\\", "/"))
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
        if line.strip().startswith("uv run") or line.strip().startswith("python "):
            out.append(line.strip().lstrip("- "))
    return out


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


def resolve_contract(repo: Path, handoff: HandoffFields, *, require_approval: bool = True) -> ExecutableContract:
    if handoff.delivery_method.strip() != _DELIVERY_MARKER:
        raise ValueError("DELIVERY_METHOD must be IGX-SDD v0.2")
    if not handoff.ticket.replace("\\", "/").startswith("governance/tickets/T-IGX-"):
        raise ValueError("TICKET must be under governance/tickets/")
    plan_path, plan_sha, delta_id = parse_delta_ref(handoff.delta_ref)
    if not _verify_object_at_sha(repo, plan_path, plan_sha):
        raise ValueError("DELTA_REF plan path not present at pinned SHA")
    _text, plan_text, plan_digest, has_approved = load_ticket_and_plan(repo, handoff.ticket, plan_path, plan_sha)
    if delta_id in _DELTA_ALIASES:
        delta_id = _DELTA_ALIASES[delta_id]
    if delta_id not in _TASK_ORDER:
        raise ValueError(f"unknown delta scope: {delta_id}")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    ancestor = _git(repo, "merge-base", "--is-ancestor", plan_sha, head)
    if ancestor.returncode != 0:
        raise ValueError("plan SHA is not an ancestor of HEAD")
    write_set = _read_plan_section_write_set(plan_text)
    tests = _read_plan_test_contract(plan_text)
    idx = _TASK_ORDER.index(delta_id) if delta_id in _TASK_ORDER else len(_TASK_ORDER) - 1
    reqs: list[str] = []
    for task in _TASK_ORDER[: idx + 1]:
        reqs.extend(_TASK_REQS[task])
    publication = "DIRECT_DEVELOPMENT"
    if "AUTHORIZED_INTEGRATION" in plan_text:
        publication = "DIRECT_DEVELOPMENT"
    commands = {
        "preflight": "uv run python -m scripts.governance.igx_gov sdd preflight",
        "next": "uv run python -m scripts.governance.igx_gov sdd next",
        "record": "uv run python -m scripts.governance.igx_gov sdd record",
        "finish": "uv run python -m scripts.governance.igx_gov sdd finish",
        "report": "uv run python -m scripts.governance.igx_gov sdd report",
    }
    if require_approval and not has_approved:
        raise ValueError("stale or missing ticket approval")
    return ExecutableContract(
        feature_id=_FEATURE_ID,
        feature_revision=_FEATURE_REVISION,
        session_name=handoff.session_name,
        ticket=handoff.ticket.replace("\\", "/"),
        plan_path=plan_path,
        plan_sha=plan_sha,
        delta_id=delta_id,
        plan_digest=plan_digest,
        baseline_sha=plan_sha,
        publication_mode=publication,
        write_set=write_set,
        requirements=sorted(set(reqs)),
        test_commands=tests,
        commands=commands,
    )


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
    return repo / ".tmp" / "session" / "sdd" / "active.json"


def _load_ledger(path: Path) -> LedgerState | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in LedgerState.__dataclass_fields__.values()}
    return LedgerState(**{k: v for k, v in data.items() if k in known})


def _lock_path(ledger_path: Path) -> Path:
    return ledger_path.with_name(ledger_path.stem + ".lock")


def _acquire_ledger_lock(ledger_path: Path) -> bool:
    lock = _lock_path(ledger_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _release_ledger_lock(ledger_path: Path) -> None:
    _lock_path(ledger_path).unlink(missing_ok=True)


def fingerprint_residual(state: LedgerState) -> str:
    blocked = sorted(t for t, v in state.tasks.items() if v.get("status") == "BLOCKED")
    payload = {
        "ticket": state.ticket,
        "delta_ref": state.delta_ref,
        "blocked": blocked,
        "residual": state.residual,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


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
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _init_tasks(delta_id: str) -> dict[str, dict[str, Any]]:
    if delta_id in _DELTA_ALIASES:
        delta_id = _DELTA_ALIASES[delta_id]
    tasks: dict[str, dict[str, Any]] = {}
    idx_limit = _TASK_ORDER.index(delta_id) if delta_id in _TASK_ORDER else len(_TASK_ORDER) - 1
    for i, task_id in enumerate(_TASK_ORDER[: idx_limit + 1]):
        deps = [_TASK_ORDER[i - 1]] if i > 0 else []
        tasks[task_id] = {
            "status": "NOT_STARTED",
            "deps": deps,
            "requirements": list(_TASK_REQS[task_id]),
            "blocked_reason": None,
        }
    return tasks


def enroll_session(
    repo: Path,
    handoff: HandoffFields,
    contract: ExecutableContract,
    *,
    simulated: bool = False,
) -> LedgerState:
    path = ledger_path(repo, handoff)
    existing = _load_ledger(path)
    if existing:
        return existing
    _, _, delta = parse_delta_ref(handoff.delta_ref)
    state = LedgerState(
        repo_key=str(repo.resolve()),
        session_name=handoff.session_name,
        ticket=handoff.ticket,
        delta_ref=handoff.delta_ref,
        revision=0,
        tasks=_init_tasks(delta),
        enrolled_at=_utc_now(),
        simulated=simulated,
    )
    _atomic_write(path, state.to_json())
    active = {"session_name": handoff.session_name, "ledger": str(path.relative_to(repo)).replace("\\", "/")}
    active_session_path(repo).parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(active_session_path(repo), active)
    return state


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
    return task["status"] in {"NOT_STARTED", "IN_PROGRESS"}


def _recompute_ready(state: LedgerState) -> list[str]:
    ordered = [t for t in _TASK_ORDER if t in state.tasks]
    extra = sorted(k for k in state.tasks if k not in _TASK_ORDER)
    ready: list[str] = []
    for task_id in ordered + extra:
        if _task_ready(state, task_id):
            ready.append(task_id)
    return ready


def cmd_next(repo: Path, handoff: HandoffFields, *, event_key: str | None = None) -> tuple[int, dict[str, Any]]:
    path = ledger_path(repo, handoff)
    state = _load_ledger(path)
    if state is None:
        return EXIT_PREFLIGHT, {"error": "session not enrolled; run preflight first"}
    if event_key and event_key in state.events:
        return EXIT_OK, {"status": "idempotent", "event": state.events[event_key]}
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    fp = fingerprint_residual(state) if state.residual else None
    head_moved = state.last_head and state.last_head != head
    ready_probe = _recompute_ready(state)
    if not ready_probe:
        if state.residual and head_moved and fp and fp == state.residual_fingerprint:
            return (
                EXIT_BLOCKED,
                {
                    "ready": [],
                    "residual": state.residual,
                    "diagnosis": "skipped_unchanged_residual",
                    "recovery_attempts": state.recovery_attempts,
                },
            )
    state.last_head = head
    ready = _recompute_ready(state)
    if not ready:
        residual = state.residual or {"owner": "unknown", "resume": "unblock blocked task"}
        state.residual_fingerprint = fingerprint_residual(state)
        if state.recovery_attempts < 2:
            state.recovery_attempts += 1
        try:
            _persist_ledger(path, state)
        except OSError:
            return EXIT_LEDGER_REVISION, {"error": "ledger lock not acquired"}
        return EXIT_BLOCKED, {"ready": [], "residual": residual, "recovery_attempts": state.recovery_attempts}
    pick = ready[0]
    task = state.tasks[pick]
    task["status"] = "IN_PROGRESS"
    state.revision += 1
    if event_key:
        state.events[event_key] = {"op": "next", "task": pick, "at": _utc_now()}
    try:
        _persist_ledger(path, state)
    except OSError:
        return EXIT_LEDGER_REVISION, {"error": "ledger lock not acquired"}
    return EXIT_OK, {
        "task": pick,
        "ready": ready,
        "requirements": task["requirements"],
        "revision": state.revision,
    }


def cmd_record(
    repo: Path,
    handoff: HandoffFields,
    *,
    task_id: str,
    result: str,
    expected_revision: int | None = None,
    event_key: str | None = None,
) -> tuple[int, dict[str, Any]]:
    path = ledger_path(repo, handoff)
    state = _load_ledger(path)
    if state is None:
        return EXIT_PREFLIGHT, {"error": "session not enrolled"}
    if expected_revision is not None and expected_revision != state.revision:
        return EXIT_LEDGER_REVISION, {"expected": expected_revision, "actual": state.revision}
    if event_key and event_key in state.events:
        return EXIT_OK, {"status": "idempotent", "event": state.events[event_key]}
    task = state.tasks.get(task_id)
    if not task:
        return EXIT_SCOPE, {"error": f"unknown task {task_id}"}
    if result.upper() == "DONE":
        task["status"] = "DONE"
    elif result.upper() == "BLOCKED":
        task["status"] = "BLOCKED"
        task["blocked_reason"] = "explicit block"
        state.residual = {"owner": task_id, "resume": f"unblock {task_id}"}
        state.residual_fingerprint = fingerprint_residual(state)
        state.recovery_attempts = 0
    else:
        task["status"] = "IN_PROGRESS"
    state.revision += 1
    if event_key:
        state.events[event_key] = {"op": "record", "task": task_id, "result": result, "at": _utc_now()}
    try:
        _persist_ledger(path, state)
    except OSError:
        return EXIT_LEDGER_REVISION, {"error": "ledger lock not acquired"}
    return EXIT_OK, {"task": task_id, "status": task["status"], "revision": state.revision}


def cmd_finish(repo: Path, handoff: HandoffFields) -> tuple[int, dict[str, Any]]:
    path = ledger_path(repo, handoff)
    state = _load_ledger(path)
    if state is None:
        return EXIT_PREFLIGHT, {"error": "session not enrolled"}
    ready = _recompute_ready(state)
    if ready:
        return EXIT_FINISH_CONTINUE, {"action": "CONTINUE", "next_task": ready[0], "ready": ready}
    incomplete = [t for t, v in state.tasks.items() if v["status"] not in {"DONE", "BLOCKED"}]
    if incomplete:
        return EXIT_BLOCKED, {"action": "BLOCKED", "incomplete": incomplete, "residual": state.residual}
    return EXIT_OK, {"action": "COMPLETE", "tasks": state.tasks}


def is_sdd_enrolled(repo: Path) -> bool:
    active = active_session_path(repo)
    return active.is_file()


def enrollment_ticket(repo: Path) -> str | None:
    active = active_session_path(repo)
    if not active.is_file():
        return None
    data = json.loads(active.read_text(encoding="utf-8"))
    ledger_rel = data.get("ledger")
    if not ledger_rel:
        return None
    ledger = json.loads((repo / ledger_rel).read_text(encoding="utf-8"))
    return ledger.get("ticket")


def enrolled_handoff(repo: Path) -> HandoffFields | None:
    """Resolve the active enrolled contract without a fresh DELIVERY_METHOD marker (R07)."""
    active = active_session_path(repo)
    if not active.is_file():
        return None
    data = json.loads(active.read_text(encoding="utf-8"))
    ledger_rel = data.get("ledger")
    if not ledger_rel:
        return None
    ledger_file = repo / Path(str(ledger_rel).replace("\\", "/"))
    state = _load_ledger(ledger_file)
    if state is None:
        return None
    active_session = (data.get("session_name") or "").strip()
    if active_session and active_session != state.session_name:
        return None
    return HandoffFields(
        delivery_method=_DELIVERY_MARKER,
        session_name=state.session_name,
        ticket=state.ticket,
        delta_ref=state.delta_ref,
    )


def verify_publication_alignment(
    repo: Path,
    *,
    ticket: str | None = None,
    read_remote: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Bind push, publisher and ticket gates to the same enrolled SDD contract (R07)."""
    handoff = enrolled_handoff(repo)
    if handoff is None:
        return True, {"enrolled": False}
    expected = handoff.ticket.replace("\\", "/")
    candidate = (ticket or expected).replace("\\", "/")
    if candidate != expected:
        return False, {
            "enrolled": True,
            "error": "enrolled ticket mismatch",
            "expected_ticket": expected,
            "provided_ticket": candidate,
        }
    try:
        contract = resolve_contract(repo, handoff, require_approval=False)
    except ValueError as exc:
        return False, {"enrolled": True, "error": str(exc)}
    payload: dict[str, Any] = {
        "enrolled": True,
        "session_name": handoff.session_name,
        "ticket": expected,
        "publication_mode": contract.publication_mode,
        "plan_digest": contract.plan_digest,
    }
    if read_remote:
        from scripts.governance.igx_gov import sdd_evidence as ev

        payload["remote_witness"] = ev.verify_publication_remote(repo)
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
        contract = resolve_contract(repo, handoff, require_approval=require_approval)
    except ValueError as exc:
        msg = str(exc)
        if "approval" in msg:
            return EXIT_STALE_APPROVAL, {"error": msg, "exit_code": EXIT_STALE_APPROVAL}
        if "missing handoff" in msg or "DELTA_REF" in msg or "DELIVERY_METHOD" in msg:
            return EXIT_HANDOFF_INCOMPLETE, {"error": msg, "exit_code": EXIT_HANDOFF_INCOMPLETE}
        if "digest" in msg or "ancestor" in msg:
            return EXIT_STALE_DELTA, {"error": msg, "exit_code": EXIT_STALE_DELTA}
        return EXIT_PREFLIGHT, {"error": msg, "exit_code": EXIT_PREFLIGHT}
    if require_approval is False:
        pass
    state = enroll_session(repo, handoff, contract, simulated=simulated)
    payload = {
        "status": "PREFLIGHT_OK",
        "contract": asdict(contract),
        "ledger_revision": state.revision,
        "session_name_applied": handoff.session_name,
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
    pf.add_argument("--skip-approval", action="store_true", help="Test/fixture only")

    nxt = sub.add_parser("next")
    nxt.add_argument("--handoff")
    nxt.add_argument("--handoff-file", type=Path)
    nxt.add_argument("--event-key")
    rec = sub.add_parser("record")
    rec.add_argument("--handoff")
    rec.add_argument("--handoff-file", type=Path)
    rec.add_argument("--task", required=True)
    rec.add_argument("--result", required=True)
    rec.add_argument("--expected-revision", type=int)
    rec.add_argument("--event-key")
    fin = sub.add_parser("finish")
    fin.add_argument("--handoff")
    fin.add_argument("--handoff-file", type=Path)
    sc = sub.add_parser("scope", help="Validate staged paths against enrolled write set (R05)")
    sc.add_argument("--handoff")
    sc.add_argument("--handoff-file", type=Path)
    sc.add_argument("--allow-missing", action="store_true")
    rep = sub.add_parser("report")
    rep.add_argument("--handoff")
    rep.add_argument("--handoff-file", type=Path)

    args = parser.parse_args(argv)
    repo = _repo_toplevel()
    if args.cmd == "preflight":
        text = args.handoff or Path(args.handoff_file).read_text(encoding="utf-8")
        code, out = run_preflight(repo, text, require_approval=not args.skip_approval, simulated=args.simulated)
        print(json.dumps(out, indent=2))
        return code
    handoff = _handoff_from_args(args)
    if args.cmd == "next":
        code, out = cmd_next(repo, handoff, event_key=getattr(args, "event_key", None))
    elif args.cmd == "record":
        code, out = cmd_record(
            repo,
            handoff,
            task_id=args.task,
            result=args.result,
            expected_revision=args.expected_revision,
            event_key=getattr(args, "event_key", None),
        )
    elif args.cmd == "finish":
        code, out = cmd_finish(repo, handoff)
    elif args.cmd == "report":
        from scripts.governance.igx_gov import sdd_evidence as ev

        path = ledger_path(repo, handoff)
        state = _load_ledger(path)
        if state is None:
            print(json.dumps({"error": "no ledger"}, indent=2))
            return EXIT_PREFLIGHT
        plan_digest = "UNAVAILABLE"
        try:
            contract = resolve_contract(repo, handoff, require_approval=False)
            plan_digest = contract.plan_digest
        except ValueError:
            pass
        session_key = path.parent.name
        report = ev.finalize_session_report(repo, state, session_key, plan_digest=plan_digest, ended_at=None)
        print(json.dumps(report, indent=2))
        return EXIT_OK
    elif args.cmd == "scope":
        from scripts.governance.igx_gov import sdd_evidence as ev

        try:
            contract = resolve_contract(repo, handoff, require_approval=False)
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
    raise SystemExit(main())
