"""EC-14: apply the evidence-debt triage gate (closure criterion C05) to every register row.

A row is TRIAGED only with a confirmed owner, rated severity, known impact, classified next track,
non-template closure conditions and a decided independent-audit need. Otherwise it stays INGESTED and
the failed conditions are recorded in ``triage_blockers``. Nothing is rated, owned or closed here.

Usage: ``python scripts/qualification/ec_register_triage.py [--check] [register-dir]``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

Row = dict[str, object]

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "docs/project/maintainers/qualification/enterprise_debt_register"
# States this gate owns; rows further along the lifecycle are left untouched.
_GATED_STATES = ("INGESTED", "TRIAGED")
# The CODE_FIX by-track template. The register has no row labelled ``TEMPLATE`` for this track (so it cannot be
# derived from the register); it is the one sentence shared by EDER-F-0098, -0114, -0115 and -0127 that names
# nothing row-specific.
REGISTERED_TEMPLATES = (
    "Fix merged after the PDC window under a ticket; negative tests + regression pass; independent audit at the exact "
    "SHA preserved; consistency check green.",
)
# Texts that stand for "no closure condition".
_PLACEHOLDERS = frozenset(
    {"tbd", "tba", "todo", "n/a", "na", "none", "null", "-", "?", "to be defined", "to be determined"}
)


def normalize_text(text: object) -> str:
    """Compare closure texts ignoring whitespace, letter case and trailing punctuation.

    Limit: this is an exact comparison after normalisation; a template with a changed word is not detected.
    """
    return " ".join(str(text or "").lower().split()).rstrip(" .;:,!?")


def template_texts(rows: Sequence[Row]) -> frozenset[str]:
    """Closure-condition texts the register itself labels as templates (basis starts with ``TEMPLATE``).

    The register has no separate template list: its rows with a ``TEMPLATE*`` basis are the by-track template texts.
    """
    from_register = (
        normalize_text(row["closure_condition"])
        for row in rows
        if row.get("closure_condition") and str(row.get("closure_condition_basis") or "").startswith("TEMPLATE")
    )
    return frozenset((*from_register, *(normalize_text(t) for t in REGISTERED_TEMPLATES)))


def triage_blockers(row: Row, templates: frozenset[str] = frozenset()) -> list[str]:
    """Return the C05 conditions the row does not meet, in a stable order.

    A closure condition whose text equals a template text (ignoring whitespace and case) is a template whatever its
    basis says; a placeholder such as TBD is no closure condition.
    """
    blockers: list[str] = []
    if row.get("owner_status") != "CONFIRMED":
        blockers.append("OWNER_NOT_CONFIRMED")
    if row.get("severity") in (None, "UNRATED"):
        blockers.append("SEVERITY_UNRATED")
    if row.get("frz_arch_freeze_impact") in (None, "UNKNOWN"):
        blockers.append("IMPACT_UNKNOWN")
    if row.get("next_track") in (None, "UNCLASSIFIED"):
        blockers.append("TRACK_UNCLASSIFIED")
    basis = str(row.get("closure_condition_basis") or "TEMPLATE")
    text = normalize_text(row.get("closure_condition"))
    placeholder = text in _PLACEHOLDERS or not any(ch.isalnum() for ch in text)
    if placeholder or basis.startswith("TEMPLATE") or text in templates or text in template_texts(()):
        blockers.append("CLOSURE_CONDITION_TEMPLATE")
    if row.get("needs_independent_audit") not in ("yes", "no"):
        blockers.append("AUDIT_NEED_UNDECIDED")
    return blockers


def apply_gate(row: Row, templates: frozenset[str] = frozenset()) -> Row:
    """Return the row with its gate result; only ``lifecycle_state`` and ``triage_blockers`` change."""
    if row.get("lifecycle_state") not in _GATED_STATES:
        return row
    blockers = triage_blockers(row, templates)
    result = dict(row)
    result["lifecycle_state"] = "INGESTED" if blockers else "TRIAGED"
    result["triage_blockers"] = blockers
    return result


def render(text: str) -> str:
    """Apply the gate to a JSONL register, keeping row order and key order."""
    rows = [json.loads(line) for line in text.split("\n") if line.strip()]
    templates = template_texts(rows)
    return "".join(json.dumps(apply_gate(row, templates), ensure_ascii=False) + "\n" for row in rows)


def summarize(text: str) -> dict[str, object]:
    rows = [json.loads(line) for line in text.split("\n") if line.strip()]
    return {
        "rows": len(rows),
        "unique_reg_ids": len({row["reg_id"] for row in rows}),
        "by_lifecycle_state": dict(sorted(Counter(row["lifecycle_state"] for row in rows).items())),
        "by_triage_blocker": dict(
            sorted(Counter(item for row in rows for item in row.get("triage_blockers", [])).items())
        ),
        "triaged_needing_independent_audit": sum(
            1 for row in rows if row["lifecycle_state"] == "TRIAGED" and row["needs_independent_audit"] == "yes"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--check", action="store_true", help="fail if the register differs from the gate result")
    args = parser.parse_args(argv)

    register = args.directory / "register.jsonl"
    current = register.read_bytes().decode("utf-8").replace("\r\n", "\n")
    expected = render(current)
    if args.check:
        if expected != current:
            stale = sum(1 for old, new in zip(current.split("\n"), expected.split("\n")) if old != new)
            print(f"FAIL: {stale} register row(s) differ from the triage gate result")
            return 1
    else:
        register.write_text(expected, encoding="utf-8", newline="\n")
    print(json.dumps(summarize(expected), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
