"""Attach exact_blocker text to every INVALIDATED row (ECS-S5-43 acceptance helper)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BLOCKER = (
    "INVALIDATED at the joint qualification comparison revision: rerun at ECS-S6-01 or rebind "
    "with equality evidence on all eight dimensions before EC PRODUCT COMPLETE; no reuse claimed here."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classification",
        type=Path,
        default=Path(__file__).resolve().parent / "classification.json",
    )
    args = parser.parse_args(argv)
    data = json.loads(args.classification.read_text(encoding="utf-8"))
    comparison = data.get("comparison_revision", data.get("baseline_revision", ""))
    blocker = f"{BLOCKER} (comparison_revision={comparison})"
    changed = 0
    for row in data.get("items", []):
        if row.get("disposition") == "INVALIDATED":
            if row.get("exact_blocker") != blocker:
                row["exact_blocker"] = blocker
                changed += 1
    args.classification.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    invalidated = sum(1 for r in data["items"] if r["disposition"] == "INVALIDATED")
    print(json.dumps({"invalidated": invalidated, "annotated": changed}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
