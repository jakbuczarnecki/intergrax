#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501

"""AFS-W7-10: apply the EDER settlement edits to ``register.jsonl`` and ``partial_inventory.jsonl``.

Reuses ``plan`` of ``apply_eder_agent_edits_p30.py``: a row is changed only when it is byte-identical to the one the edit
was prepared against (``base_sha256``); any mismatch refuses the whole run and nothing is written.

Usage (repository root)::

    python <this file> [--dry-run]

Exit codes: 0 applied (or dry run clean), 1 refused (nothing written).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
REG_DIR = ROOT / "docs/project/maintainers/qualification/enterprise_debt_register"


def _load_p30() -> Any:
    spec = importlib.util.spec_from_file_location("apply_p30", HERE / "apply_eder_agent_edits_p30.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    p30 = _load_p30()
    edits = _jsonl(HERE / "EDER_REGISTER_EDITS_AFS_W7_10.jsonl")
    inv_edits = {e["reg_id"]: e for e in _jsonl(HERE / "EDER_PARTIAL_INVENTORY_EDITS_AFS_W7_10.jsonl")}
    reg_path, inv_path = REG_DIR / "register.jsonl", REG_DIR / "partial_inventory.jsonl"
    lines = reg_path.read_text(encoding="utf-8").split("\n")
    rows = {json.loads(x)["reg_id"]: json.loads(x) for x in lines if x.strip()}
    changed, problems = p30.plan(edits, rows)
    if problems or set(changed) != set(inv_edits):
        print("REFUSED, nothing written:")
        print("\n".join(f"  {p}" for p in problems) or "  register and inventory edits cover different rows")
        return 1
    out = []
    for line in lines:
        rid = json.loads(line)["reg_id"] if line.strip() else None
        out.append(json.dumps(changed[rid], ensure_ascii=False) if rid in changed else line)
    inv_out = []
    for line in inv_path.read_text(encoding="utf-8").split("\n"):
        rid = json.loads(line)["reg_id"] if line.strip() else None
        if rid in inv_edits:
            e = inv_edits[rid]
            line = json.dumps({"reg_id": rid, "partial": e["partial"], "basis": e["basis"]}, ensure_ascii=False)
        inv_out.append(line)
    print(
        f"{len(changed)} register rows, {len(inv_edits)} inventory rows changed"
        + (" (dry run, not written)" if args.dry_run else "")
    )
    if not args.dry_run:
        reg_path.write_text("\n".join(out), encoding="utf-8", newline="\n")
        inv_path.write_text("\n".join(inv_out), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
