"""Gate for ECS-S5-43: final evidence reuse table integrity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALLOWED = frozenset({"REUSED", "INVALIDATED", "REEXECUTED", "REVALIDATION_REQUIRED"})


def check(data: dict) -> tuple[str, ...]:
    violations: list[str] = []
    if data.get("schema") != "ecs_s5_43_final_classification.v1":
        violations.append(f"schema must be ecs_s5_43_final_classification.v1 (got {data.get('schema')!r})")
    if not data.get("comparison_revision"):
        violations.append("comparison_revision is required")
    items = data.get("items") or []
    for row in items:
        disp = row.get("disposition")
        if disp not in ALLOWED:
            violations.append(f"{row.get('id')}: unclassified disposition {disp!r}")
        if disp == "INVALIDATED" and not str(row.get("exact_blocker") or "").strip():
            violations.append(f"{row.get('id')}: INVALIDATED without exact_blocker")
        if disp == "REUSED":
            dims = row.get("dimensions") or {}
            for name, dim in dims.items():
                if dim.get("state") != "EQUAL":
                    violations.append(f"{row.get('id')}: REUSED but dimension {name} is not EQUAL")
    return tuple(violations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classification",
        type=Path,
        default=Path(__file__).resolve().parent / "classification.json",
    )
    args = parser.parse_args(argv)
    data = json.loads(args.classification.read_text(encoding="utf-8"))
    violations = check(data)
    if violations:
        for v in violations:
            print(v, file=sys.stderr)
        return 1
    print("ECS-S5-43 final classification check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
