"""Structural gate for ECS-S6-01 joint qualification record."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
_METADATA_ONLY_PREFIXES = (
    "docs/project/maintainers/qualification/enterprise_campaign/ECS-S6-01/",
    "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43/",
    "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-44/",
)


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            cwd=ROOT,
            check=False,
        ).returncode
        == 0
    )


def _path_is_metadata_only(rel_path: str) -> bool:
    return any(rel_path.startswith(prefix) for prefix in _METADATA_ONLY_PREFIXES)


def _diff_paths_only_metadata_follow_up(older: str, newer: str) -> bool:
    paths = subprocess.check_output(
        ["git", "diff", "--name-only", older, newer],
        cwd=ROOT,
        text=True,
    ).splitlines()
    if not paths:
        return False
    return all(_path_is_metadata_only(p) for p in paths)


def qualification_revision_matches_head(revision: str, head: str) -> bool:
    if revision == head:
        return True
    if not _is_ancestor(revision, head):
        return False
    return _diff_paths_only_metadata_follow_up(revision, head)


def check(data: dict, *, expect_head: str | None = None) -> tuple[str, ...]:
    violations: list[str] = []
    if data.get("schema") != "ecs_s6_01_joint_qualification.v1":
        violations.append("schema mismatch")
    measurement = data.get("measurement")
    if measurement is not None and not measurement.get("operator_heavy_tests"):
        violations.append("measurement.operator_heavy_tests must be true when present")
    rev = data.get("qualification_revision")
    if not rev:
        violations.append("qualification_revision missing")
    elif expect_head and not qualification_revision_matches_head(rev, expect_head):
        violations.append(f"qualification_revision {rev} != HEAD {expect_head}")
    reqs = data.get("requirements") or []
    ids = [r.get("id") for r in reqs]
    if len(ids) != len(set(ids)):
        violations.append("duplicate requirement ids")
    expected = {f"R{n:02d}" for n in range(1, 21)}
    if set(ids) != expected:
        violations.append(f"expected R01..R20, got {sorted(set(ids))}")
    for row in reqs:
        if row["id"] == "R20":
            continue
        if "exit_code" not in row:
            violations.append(f"{row.get('id')}: missing exit_code")
        if "command" not in row:
            violations.append(f"{row.get('id')}: missing command")
        ind = row.get("independent_confirmation")
        if ind not in (None, "PENDING"):
            violations.append(f"{row.get('id')}: implementer cannot set independent_confirmation={ind!r}")
    r20 = next((r for r in reqs if r["id"] == "R20"), None)
    if not r20:
        violations.append("R20 missing")
    return tuple(violations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        type=Path,
        default=Path(__file__).resolve().parent / "JOINT_QUALIFICATION.json",
    )
    parser.add_argument("--require-green", action="store_true")
    args = parser.parse_args(argv)
    data = json.loads(args.record.read_text(encoding="utf-8"))
    violations = check(data, expect_head=git_head())
    if violations:
        for v in violations:
            print(v, file=sys.stderr)
        return 1
    if args.require_green and not data.get("all_gates_green"):
        print("all_gates_green is false", file=sys.stderr)
        return 1
    print("ECS-S6-01 joint qualification check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
