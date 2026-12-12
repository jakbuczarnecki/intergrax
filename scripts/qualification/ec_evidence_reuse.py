"""EC-15 / EC-17: classify reused campaign evidence and re-execute the preregistered probes.

Evidence items are the preregistered workstream probes (``runs/wb*/RUN_MANIFEST.json``) and W2 item
probes (``runs/w2-*/RUN_MANIFEST.json``). Each gets exactly one disposition for the target revision:

``REEXECUTED``             the probe ran to an exit code at the target revision.
``INVALIDATED``            an input of the probe changed since the recorded revision.
``REUSED``                 oracle, code, dependencies, configuration, environment, inputs,
                           provenance and policy are all shown equal.
``REVALIDATION_REQUIRED``  anything else: doubt revalidates.

Usage::

    python scripts/qualification/ec_evidence_reuse.py run --out <dir> [--only <probe-id prefix>]
    python scripts/qualification/ec_evidence_reuse.py classify [--results <dir>/results.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs")

PROBE_DIRS = ("wb*", "w2-*")

# A probe imports arbitrary product code, so any change under these roots counts as an input change.
INPUT_ROOTS = ("intergrax", "agents", "applications", "tests", "scripts", "pyproject.toml", "uv.lock", "pytest.ini")


@dataclass(frozen=True)
class Probe:
    probe_id: str
    revision: str
    command: str
    preregistered_sha256: str
    environment: str | None
    findings: tuple[str, ...]


def command_sha256(command: str) -> str:
    return hashlib.sha256(command.encode("utf-8")).hexdigest()


def load_probes(root: Path = ROOT) -> list[Probe]:
    probes = []
    paths = [path for pattern in PROBE_DIRS for path in sorted((root / RUNS).glob(f"{pattern}/RUN_MANIFEST.json"))]
    for path in paths:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        probes.append(
            Probe(
                probe_id=path.parent.name.upper(),
                revision=str(manifest.get("evidence_pin") or ""),
                command=str(manifest.get("pytest_command") or ""),
                preregistered_sha256=str(manifest.get("pytest_command_sha256") or ""),
                environment=manifest.get("environment_fingerprint"),
                findings=tuple(manifest.get("finding_ids") or ()),
            )
        )
    return probes


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


def is_input(path: str) -> bool:
    return any(path == item or path.startswith(item + "/") for item in INPUT_ROOTS)


def changed_paths(root: Path, revision: str, target: str) -> list[str] | None:
    """Return the paths changed between the revisions, or ``None`` when they cannot be compared."""
    if not revision or _git(root, "merge-base", "--is-ancestor", revision, target).returncode != 0:
        return None
    diff = _git(root, "diff", "--name-only", "--no-renames", revision, target)
    return diff.stdout.split() if diff.returncode == 0 else None


def uncommitted_paths(root: Path) -> list[str]:
    """Return tracked and untracked paths that differ from HEAD (porcelain lines, rename targets included)."""
    status = _git(root, "status", "--porcelain", "--untracked-files=all")
    if status.returncode != 0:
        return ["<git status failed>"]
    paths = []
    for line in status.stdout.splitlines():
        paths.extend(part.strip().strip('"') for part in line[3:].split(" -> "))
    return paths


def environment_fingerprint() -> str:
    return f"{platform.system()}-{platform.machine()}-py{platform.python_version()}"


def classify(
    probe: Probe, *, changed: list[str] | None, reexecution: dict[str, object] | None, environment: str
) -> tuple[str, str]:
    """Return ``(disposition, reason)`` for one evidence item."""
    preregistered = command_sha256(probe.command) == probe.preregistered_sha256
    if reexecution is not None:
        code = reexecution.get("exit_code")
        if not isinstance(code, int) or isinstance(code, bool):
            return "REVALIDATION_REQUIRED", f"re-execution ended without an exit code: {code}"
        recorded = reexecution.get("command_sha256")
        if not recorded:
            return "REVALIDATION_REQUIRED", f"exit code {code}, but the result records no command digest"
        if recorded != command_sha256(probe.command):
            return "REVALIDATION_REQUIRED", f"exit code {code}, but the result digest is of another command"
        if not preregistered:
            return "REVALIDATION_REQUIRED", f"exit code {code}, but the command differs from its preregistered hash"
        return "REEXECUTED", f"exit code {code} at the target revision"
    if changed is None:
        return "REVALIDATION_REQUIRED", "recorded revision is missing or not an ancestor of the target"
    inputs = [path for path in changed if is_input(path)]
    if inputs:
        return "INVALIDATED", f"{len(inputs)} input path(s) changed since the recorded revision"
    if changed:
        # Probes also read records and configuration outside the input roots.
        return "REVALIDATION_REQUIRED", f"{len(changed)} other path(s) changed since the recorded revision"
    if not preregistered:
        return "REVALIDATION_REQUIRED", "command differs from its preregistered hash"
    if probe.environment != environment:
        return "REVALIDATION_REQUIRED", "environment is not recorded as equal"
    return "REUSED", "revision inputs, command and environment are equal"


def classify_all(root: Path, target: str, results: dict[str, object] | None = None) -> list[dict[str, object]]:
    executed: dict[str, dict[str, object]] = {}
    if results and results.get("revision") == target:
        executed = {str(item["probe_id"]): item for item in results["probes"]}  # type: ignore[union-attr]
    environment = environment_fingerprint()
    rows = []
    # Evidence is classified for a committed revision; a dirty tree is an input change the diff cannot see.
    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    dirty = uncommitted_paths(root) if target == head else []
    for probe in load_probes(root):
        changed = changed_paths(root, probe.revision, target)
        if changed is not None:
            changed = [*changed, *dirty]
        disposition, reason = classify(
            probe, changed=changed, reexecution=executed.get(probe.probe_id), environment=environment
        )
        rows.append(
            {
                "probe_id": probe.probe_id,
                "recorded_revision": probe.revision,
                "target_revision": target,
                "disposition": disposition,
                "reason": reason,
                "finding_ids": list(probe.findings),
            }
        )
    return rows


def run_bounded(args: Sequence[str], root: Path, stream: IO[str], timeout: float) -> int | str:
    """Run a command; on timeout stop its whole process tree and return ``"TIMEOUT"``."""
    process = subprocess.Popen(args, cwd=root, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # ``uv run`` starts the interpreter as a child, which outlives a kill of the launcher alone.
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        return "TIMEOUT"


def run_probes(root: Path, out: Path, timeout: int = 1200, only: str = "") -> dict[str, object]:
    """Execute the preregistered command of each selected probe at HEAD and write ``results.json``."""
    probes = [probe for probe in load_probes(root) if probe.probe_id.startswith(only.upper())]
    if not probes:
        raise RuntimeError(f"no probe id starts with {only!r}")
    out.mkdir(parents=True, exist_ok=True)
    if _git(root, "status", "--porcelain").stdout.strip():
        raise RuntimeError("working tree differs from HEAD; evidence would not name a revision")
    results: list[dict[str, object]] = []
    for probe in probes:
        args = shlex.split(probe.command)
        args = [*args[:2], "--frozen", "--no-sync", *args[2:]]
        log = out / f"{probe.probe_id.lower()}.log"
        with log.open("w", encoding="utf-8") as stream:
            code = run_bounded(args, root, stream, timeout)
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        results.append(
            {
                "probe_id": probe.probe_id,
                "command": probe.command,
                "command_sha256": command_sha256(probe.command),
                "matches_preregistration": command_sha256(probe.command) == probe.preregistered_sha256,
                "exit_code": code,
                "summary": lines[-1] if lines else "",
                "failed": [line for line in lines if line.startswith(("FAILED ", "ERROR "))],
                "finding_ids": list(probe.findings),
            }
        )
        print(probe.probe_id, code, flush=True)
    record: dict[str, object] = {
        "revision": _git(root, "rev-parse", "HEAD").stdout.strip(),
        "tree": _git(root, "rev-parse", "HEAD^{tree}").stdout.strip(),
        "environment": environment_fingerprint(),
        "probes": results,
    }
    (out / "results.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--only", default="", help="probe-id prefix, e.g. W2 or WB07")
    classify_parser = commands.add_parser("classify")
    classify_parser.add_argument("--results", type=Path)
    classify_parser.add_argument("--target", default="HEAD")
    args = parser.parse_args(argv)

    if args.command == "run":
        record = run_probes(ROOT, args.out, only=args.only)
        return 0 if all(item["exit_code"] == 0 for item in record["probes"]) else 1  # type: ignore[union-attr]
    target = _git(ROOT, "rev-parse", args.target).stdout.strip()
    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results else None
    print(json.dumps(classify_all(ROOT, target, results), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
