#!/usr/bin/env python3
"""Small, dependency-free File Exchange evidence consistency check; not certification."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_SHA = re.compile(r"[0-9a-f]{40}")
_REPORT = re.compile(
    r"coordination/(arch-freeze|enterprise-campaign|intelligence|adaptive-harness-evolution)/"
    r"[0-9]{4,}-[a-z0-9][a-z0-9-]*/REPORT\.md"
)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, encoding="utf-8"
    ).strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def field(text: str, name: str) -> str:
    values = re.findall(r"^-\s+" + re.escape(name) + r":\s*([^\r\n]+)$", text, re.M)
    require(len(values) == 1, f"Expected exactly one {name} field")
    return values[0].strip()


def split_fields(value: str) -> set[str]:
    return set() if value == "NONE" else {item.strip() for item in value.split(";")}


def sha(value: Any) -> str:
    require(isinstance(value, str) and bool(_SHA.fullmatch(value)), "Expected a full SHA")
    return value


def nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.strip().upper() not in {
        "UNKNOWN", "NONE", "N/A", "PASS", "NOT_RUN",
    } and not re.fullmatch(r"<[^>]+>", value.strip())


def ancestor(repo: Path, older: str, newer: str) -> None:
    require(
        subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer],
            check=False,
        ).returncode == 0,
        f"{older} is not an ancestor of {newer}",
    )


def candidate(repo: Path, expected: str, tree: str) -> None:
    require(git(repo, "rev-parse", "HEAD") == sha(expected), "Wrong candidate SHA")
    require(git(repo, "rev-parse", "HEAD^{tree}") == sha(tree), "Wrong candidate tree")
    require(not git(repo, "status", "--porcelain", "--untracked-files=no"), "Dirty tracked checkout")


def witnesses(items: Any, required: set[str]) -> None:
    require(isinstance(items, dict) and set(items) == required, "Missing or unexpected witness IDs")
    for key, item in items.items():
        require(isinstance(item, dict) and item.get("status") == "PASS", f"{key}: witness not PASS")
        require(type(item.get("exit_code")) is int, f"{key}: missing exit code")
        for name in ("command", "observed", "evidence"):
            require(nonempty(item.get(name)), f"{key}: missing concrete {name}")


def check_report(repo: Path, report_path: str, report_commit: str) -> None:
    require(bool(_REPORT.fullmatch(report_path)), "Invalid coordination report path")
    report_commit = sha(report_commit)
    spec_path = report_path.removesuffix("REPORT.md") + "SPEC.md"
    history = git(repo, "log", "--format=%H", report_commit, "--", spec_path).splitlines()
    require(len(history) == 1, "Missing or changed immutable SPEC")
    spec_commit = history[0]
    spec = git(repo, "show", f"{spec_commit}:{spec_path}")
    if not re.search(r"^Template version: 1\.4\.2\.", spec, re.M):
        return  # Historical contracts are not rewritten.
    report = git(repo, "show", f"{report_commit}:{report_path}")
    require(git(repo, "log", "--format=%H", report_commit, "--", report_path).splitlines() == [report_commit],
            "Expected the immutable report publication commit")
    status = field(report, "Status")
    require(status in {"COMPLETE", "PARTIAL", "BLOCKED", "FAILED"}, "Invalid report status")
    if status != "COMPLETE":
        return  # Truthful failure reports must remain transportable.
    blocks = re.findall(r"<!-- FILE_EXCHANGE_RECEIPT -->\s*" + r"\x60{3}json\s*(.*?)\s*\x60{3}", report, re.S)
    require(len(blocks) == 1, "COMPLETE requires one structured receipt")
    data = json.loads(blocks[0])
    require(isinstance(data, dict), "Receipt must be an object")
    require(data.get("spec_commit") == spec_commit, "Wrong SPEC commit")
    final = sha(data.get("candidate"))
    tree = sha(data.get("tree"))
    require(git(repo, "rev-parse", f"{final}^{{tree}}") == tree, "Candidate tree mismatch")
    ancestor(repo, final, report_commit)
    baseline, base_tree = (sha(item.strip()) for item in field(spec, "Product baseline").split("/"))
    require(git(repo, "rev-parse", f"{baseline}^{{tree}}") == base_tree, "Baseline tree mismatch")
    mode = field(spec, "Publication mode")
    require(mode in {"REPORT_ONLY", "DIRECT_DEVELOPMENT", "AUTHORIZED_INTEGRATION"}, "Invalid publication mode")
    product_commits = data.get("product_commits")
    require(isinstance(product_commits, list), "Missing product commit list")
    if mode == "REPORT_ONLY":
        require(final == baseline and tree == base_tree, "Report-only qualification substituted a candidate")
        require(not product_commits, "Report-only task cannot claim product commits")
    else:
        ancestor(repo, baseline, final)
        require(bool(product_commits), "Implementation requires actual product commits")
        scope = split_fields(field(spec, "Product write paths"))
        changed = set()
        for item in product_commits:
            product_commit = sha(item)
            parents = git(repo, "rev-list", "--parents", "-n", "1", product_commit).split()
            require(len(parents) == 2, "Product commit must have one parent")
            ancestor(repo, baseline, parents[1])
            ancestor(repo, product_commit, final)
            changed.update(git(repo, "diff", "--name-only", parents[1], product_commit).splitlines())
        require(bool(changed) and changed <= scope, "Missing or out-of-scope product delta")
        require(bool(git(repo, "diff", "--name-only", baseline, final, "--", *sorted(changed))),
                "No delivered product delta on final candidate")
    required = split_fields(field(spec, "Mandatory evidence IDs"))
    require(bool(required) and all(re.fullmatch(r"(?:R|CP)[0-9]+", item) for item in required),
            "Invalid evidence IDs")
    declared = set(re.findall(r"^\|\s*(R[0-9]+)\s*\|", spec, re.M))
    require(declared <= required, "Requirement table missing from mandatory evidence IDs")
    witnesses(data.get("witnesses"), required)
    gates = data.get("gates")
    require(isinstance(gates, dict) and set(gates) == split_fields(field(spec, "Mandatory gates")),
            "Missing or unexpected mandatory gates")
    for key, gate in gates.items():
        require(isinstance(gate, dict) and gate.get("status") == "PASS" and nonempty(gate.get("evidence")),
                f"{key}: mandatory gate not evidenced PASS")
    verifier = data.get("verifier")
    require(isinstance(verifier, dict), "Missing independent verifier envelope")
    executor_id = data.get("executor_session")
    require(nonempty(executor_id) and nonempty(verifier.get("session_id"))
            and nonempty(verifier.get("request_id")) and verifier["session_id"] != executor_id,
            "Missing or non-distinct verifier identity")
    result = verifier.get("result")
    if isinstance(result, str):
        result = json.loads(result)
    require(isinstance(result, dict) and result.get("verdict") == "PASS", "Verifier did not return PASS")
    for key in ("spec_commit", "candidate", "tree"):
        require(result.get(key) == data[key], f"Verifier {key} mismatch")
    witnesses(result.get("witnesses"), required)


def check_range(repo: Path) -> None:
    # Existing gates own missing remote/branch authorization. Check the actual
    # development range even on a report worktree without a configured upstream.
    remote = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "origin/development"],
        capture_output=True, text=True, check=False,
    )
    if remote.returncode:
        return
    head = git(repo, "rev-parse", "HEAD")
    paths = git(repo, "diff", "--name-status", "--no-renames", f"{remote.stdout.strip()}..{head}")
    for line in paths.splitlines():
        status, _, path = line.partition("\t")
        if _REPORT.fullmatch(path):
            require(status == "A", "Published File Exchange reports are immutable")
            publication = git(repo, "log", "-1", "--format=%H", head, "--", path)
            check_report(repo, path, publication)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("candidate", "run"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--sha", required=True)
        cmd.add_argument("--tree", required=True)
        if action == "run":
            cmd.add_argument("command", nargs=argparse.REMAINDER)
    rpt = sub.add_parser("report")
    rpt.add_argument("path")
    rpt.add_argument("--commit", required=True)
    sub.add_parser("range")
    args = parser.parse_args()
    try:
        if args.action == "range":
            check_range(args.repo)
        elif args.action == "report":
            check_report(args.repo, args.path, args.commit)
        else:
            candidate(args.repo, args.sha, args.tree)
            if args.action == "run":
                command = args.command
                if command and command[0] == "--":
                    command = command[1:]
                require(bool(command), "Missing witness command")
                print(f"[candidate] {args.sha} / {args.tree}: {command!r}", flush=True)
                result = subprocess.run(command, cwd=args.repo, check=False)
                candidate(args.repo, args.sha, args.tree)
                print(f"[witness] exit={result.returncode}", flush=True)
                return result.returncode
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] File Exchange: {exc}", file=sys.stderr)
        # A negative behavior witness may legitimately return 1; never let a
        # rejected checkout masquerade as that expected witness exit.
        return 125 if args.action == "run" else 1
    print("[OK] File Exchange consistency check (not certification)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
