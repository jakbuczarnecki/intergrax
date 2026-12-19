"""ECS-S3-15 evidence-debt disposition closure (deterministic, read-only on the register).

Derives, for every one of the 1073 register rows, its disposition under the evidence-debt triage gate
(``scripts/qualification/ec_register_triage.py``) and an exact before/after delta. It never rates, owns,
accepts or closes anything and never edits the register.

Pinned inputs (checked against git, so a later legitimate register change cannot turn the pinned result red):
  before = the register blob at the specification baseline commit (c44eadcab)
  base   = the register blob at the ECS-S3-15 base commit (b791a25aa, ECS-S3-14, PR 1647)
  after  = the base blob with the triage gate applied (template closure texts count as templates whatever their
           basis says); this is the register content this item commits for lifecycle_state and triage_blockers
The live register is only checked against invariants (``live_violations``).

Modes: (default) write outputs to --output-dir; --check recompute from the pinned blobs, check invariants,
check the live register invariants and fail (exit 1) on a violation or on stale committed outputs.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
from scripts.qualification.ec_register_triage import apply_gate, template_texts, triage_blockers  # noqa: E402

QUAL = "docs/project/maintainers/qualification"
REGISTER = f"{QUAL}/enterprise_debt_register/register.jsonl"
OUT_DIR = f"{QUAL}/enterprise_campaign/ECS-S3-15"
OUTPUTS = ("disposition_table.jsonl", "delta.json", "summary.json")

BEFORE_COMMIT = "c44eadcab0401f22207a04e03b84702f0bd71a24"
BEFORE_BLOB = "d6b46b9d837875cb5c90fce80ddf17446aebca67"
AFTER_COMMIT = "b791a25aabc0bf62111cf157522d9cde20d311cb"
AFTER_BLOB = "19e3daa1a725a1bba72db558c9bbae8a7c13bc73"

EXPECTED_ROWS = 1073
GATED = ("INGESTED", "TRIAGED")
CRITERIA = {
    "OWNER_NOT_CONFIRMED": "confirmed_owner",
    "SEVERITY_UNRATED": "rated_severity",
    "IMPACT_UNKNOWN": "known_impact",
    "TRACK_UNCLASSIFIED": "classified_track",
    "CLOSURE_CONDITION_TEMPLATE": "non_template_closure_condition",
    "AUDIT_NEED_UNDECIDED": "decided_audit_need",
}
REASON = {
    "OWNER_NOT_CONFIRMED": "owner is not confirmed",
    "SEVERITY_UNRATED": "severity is not rated",
    "IMPACT_UNKNOWN": "impact is UNKNOWN; only the ARCH-FREEZE owner can classify it (ECS-S3-14)",
    "TRACK_UNCLASSIFIED": "next track is not classified",
    "CLOSURE_CONDITION_TEMPLATE": "closure condition is a template, not an authored condition",
    "AUDIT_NEED_UNDECIDED": "independent-audit need is not decided",
}
# Historical counts that must be identical before and after (they are properties of the ingest, not of state).
HISTORICAL_KEYS = ("record_type", "register_class")
# register_schema.json requires closure_evidence, closed_at_sha, closed_by and reviewed_by for CLOSED, and
# independent_audit_ref only when needs_independent_audit is "yes" (allOf rule 3). The rows closed here carry it
# (first verdict, F2); a row whose audit need is "no" (decided, e.g. the AFS-W2-03 technical closures, whose record
# states they carry no independent_audit_ref) is not asked for it. "yes" and "tbd" rows still must carry it.
CLOSED_KEEPS = ("closure_evidence", "closed_at_sha", "closed_by", "reviewed_by", "independent_audit_ref")


def closed_kept(row):
    """True when a CLOSED row keeps every field its audit need requires."""
    keys = CLOSED_KEEPS[:-1] if row.get("needs_independent_audit") == "no" else CLOSED_KEEPS
    return all(row.get(k) for k in keys)


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def parse(text):
    return [json.loads(x) for x in text.split("\n") if x.strip()]


def pinned_rows(commit, blob):
    """Rows of the register blob; the blob id must belong to the commit when the commit is available."""
    if subprocess.run(["git", "cat-file", "-e", commit], cwd=ROOT, capture_output=True).returncode == 0:
        mapped = _git("rev-parse", f"{commit}:{REGISTER}").decode().strip()
        if mapped != blob:
            raise SystemExit(f"pinned blob {blob} is not the register at {commit} (found {mapped})")
    return parse(_git("cat-file", "blob", blob).decode("utf-8").replace("\r\n", "\n"))


def reason_text(blockers):
    return "; ".join(REASON.get(b, b) for b in blockers)


def disposition(row):
    """Classify one row; ``reason`` is non-empty for every INGESTED row."""
    state = row["lifecycle_state"]
    stored = list(row.get("triage_blockers") or [])
    if state == "TRIAGED":
        return "TRIAGED", "all six criteria hold"
    if state == "INGESTED":
        return "INGESTED_WITH_REASON", reason_text(stored)
    if state == "CLOSED":
        note = "closed outside the triage gate (the gate only recomputes INGESTED and TRIAGED rows)"
        if stored:
            note += "; retained triage_blockers are the gate output recorded before closure, not open blockers"
        return "CLOSED_OUTSIDE_GATE", note
    return "OTHER_STATE", f"state {state} is not handled by this item"


def table_rows(after, before_by_id, templates=frozenset()):
    table = []
    for row in after:
        old = before_by_id[row["reg_id"]]
        cls, reason = disposition(row)
        stored = list(row.get("triage_blockers") or [])
        gate = triage_blockers(row, templates)
        table.append(
            {
                "reg_id": row["reg_id"],
                "state_before": old["lifecycle_state"],
                "state_after": row["lifecycle_state"],
                "disposition_class": cls,
                "criteria_met": {name: code not in gate for code, name in CRITERIA.items()},
                "blockers_recorded": stored,
                "blockers_recomputed": gate,
                "reason": reason,
                "closed_evidence_kept": closed_kept(row),
            }
        )
    return table


def violations(table, before, after):
    """Pinned-data violations: every row dispositioned, consistent, with a reason; history preserved."""
    bad = []
    if len(table) != EXPECTED_ROWS or len({t["reg_id"] for t in table}) != EXPECTED_ROWS:
        bad.append(f"expected {EXPECTED_ROWS} unique dispositioned rows, found {len(table)}")
    if {r["reg_id"] for r in before} != {r["reg_id"] for r in after}:
        bad.append("row ids differ between before and after")
    for t in table:
        i = t["reg_id"]
        if t["disposition_class"] == "OTHER_STATE":
            bad.append(f"{i}: undispositioned state {t['state_after']}")
        if t["state_after"] == "TRIAGED" and (
            t["blockers_recomputed"] or t["blockers_recorded"] or not all(t["criteria_met"].values())
        ):
            bad.append(f"{i}: TRIAGED with a missing criterion")
        if t["state_after"] == "CLOSED" and not t["closed_evidence_kept"]:
            bad.append(f"{i}: CLOSED without a schema-required field or independent_audit_ref")
        if t["state_after"] == "INGESTED":
            if t["reason"] != reason_text(t["blockers_recomputed"]):
                bad.append(f"{i}: INGESTED reason does not match the blockers")
            if not t["blockers_recorded"] or not t["reason"]:
                bad.append(f"{i}: INGESTED without a recorded reason")
            if t["blockers_recorded"] != t["blockers_recomputed"]:
                bad.append(f"{i}: INGESTED reason differs from the gate result")
    if historical_counts(before) != historical_counts(after):
        bad.append("historical counts changed between before and after")
    return bad


def live_violations(rows, original_ids, templates=frozenset()):
    """Invariants for the live register (later legitimate changes are allowed)."""
    bad = []
    templates = templates | template_texts(rows)
    ids = [r["reg_id"] for r in rows]
    if len(ids) != len(set(ids)):
        bad.append("duplicate reg_id in the live register")
    for missing in sorted(set(original_ids) - set(ids)):
        bad.append(f"{missing}: original row missing from the live register")
    for r in rows:
        if r["lifecycle_state"] == "CLOSED" and not closed_kept(r):
            bad.append(f"{r['reg_id']}: CLOSED without a schema-required field or independent_audit_ref")
        if r["lifecycle_state"] not in GATED:
            continue
        gate = triage_blockers(r, templates)
        want = "INGESTED" if gate else "TRIAGED"
        if r["lifecycle_state"] != want:
            bad.append(f"{r['reg_id']}: state {r['lifecycle_state']} inconsistent with blockers {gate}")
        if list(r.get("triage_blockers") or []) != gate:
            bad.append(f"{r['reg_id']}: recorded triage_blockers differ from the gate result")
        if r["lifecycle_state"] == "INGESTED" and not r.get("triage_blockers"):
            bad.append(f"{r['reg_id']}: INGESTED without a reason")
    return bad


def historical_counts(rows):
    out = {"rows": len(rows), "by_id_prefix": dict(sorted(Counter(r["reg_id"].split("-")[1] for r in rows).items()))}
    for key in HISTORICAL_KEYS:
        out[key] = dict(sorted(Counter(str(r.get(key)) for r in rows).items()))
    out["origin_kind"] = dict(sorted(Counter(str((r.get("origin") or {}).get("kind")) for r in rows).items()))
    pairs = sorted((r["reg_id"], str(r.get("title"))) for r in rows)
    origins = sorted((r["reg_id"], json.dumps(r.get("origin"), sort_keys=True)) for r in rows)
    out["origin_sha256"] = hashlib.sha256(json.dumps(origins, ensure_ascii=False).encode("utf-8")).hexdigest()
    out["title_sha256"] = hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode("utf-8")).hexdigest()
    return out


def blocker_counts(rows):
    return dict(sorted(Counter(b for r in rows for b in (r.get("triage_blockers") or [])).items()))


def state_counts(rows):
    return dict(sorted(Counter(r["lifecycle_state"] for r in rows).items()))


def delta(before, after, base):
    bid = {r["reg_id"]: r for r in before}
    changed = []
    for r in after:
        o = bid[r["reg_id"]]
        fields = sorted(k for k in set(o) | set(r) if o.get(k) != r.get(k))
        if fields:
            changed.append(
                {
                    "reg_id": r["reg_id"],
                    "from": o["lifecycle_state"],
                    "to": r["lifecycle_state"],
                    "changed_fields": fields,
                }
            )
    return {
        "before": {
            "commit": BEFORE_COMMIT,
            "blob": BEFORE_BLOB,
            "by_lifecycle_state": state_counts(before),
            "by_triage_blocker": blocker_counts(before),
        },
        "after": {
            "derivation": "base blob with the triage gate applied",
            "by_lifecycle_state": state_counts(after),
            "by_triage_blocker": blocker_counts(after),
        },
        "base": {"commit": AFTER_COMMIT, "blob": AFTER_BLOB, "by_lifecycle_state": state_counts(base)},
        "changes_by_this_item": [
            {"reg_id": a["reg_id"], "from": b["lifecycle_state"], "to": a["lifecycle_state"]}
            for a, b in zip(after, base)
            if a != b
        ],
        "rows_unchanged": EXPECTED_ROWS - len(changed),
        "rows_changed": len(changed),
        "transitions": dict(sorted(Counter(f"{c['from']}->{c['to']}" for c in changed).items())),
        "changed_rows": changed,
        "historical_counts_before": historical_counts(before),
        "historical_counts_after": historical_counts(after),
    }


def summarize(table, after):
    by_class = Counter(t["disposition_class"] for t in table)
    ingested = [t for t in table if t["state_after"] == "INGESTED"]
    closed_with = [t["reg_id"] for t in table if t["state_after"] == "CLOSED" and t["blockers_recorded"]]
    return {
        "rows": len(table),
        "dispositioned": len(table) - by_class.get("OTHER_STATE", 0),
        "by_disposition_class": dict(sorted(by_class.items())),
        "ingested_with_reason": len(ingested),
        "ingested_by_blocker": blocker_counts([r for r in after if r["lifecycle_state"] == "INGESTED"]),
        "ingested_by_blocker_count": dict(sorted(Counter(len(t["blockers_recorded"]) for t in ingested).items())),
        "closed_rows_with_retained_blockers": closed_with,
        "register_changed": True,
        "register_fields_changed_by_this_item": ["lifecycle_state", "triage_blockers"],
    }


def render(root=ROOT):
    before = pinned_rows(BEFORE_COMMIT, BEFORE_BLOB)
    base = pinned_rows(AFTER_COMMIT, AFTER_BLOB)
    templates = template_texts(base)
    after = [apply_gate(r, templates) for r in base]
    table = table_rows(after, {r["reg_id"]: r for r in before}, templates)
    files = {
        "disposition_table.jsonl": "".join(json.dumps(t, sort_keys=True) + "\n" for t in table),
        "delta.json": json.dumps(delta(before, after, base), indent=2, sort_keys=True) + "\n",
        "summary.json": json.dumps(summarize(table, after), indent=2, sort_keys=True) + "\n",
    }
    return table, before, after, files, templates


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=str(ROOT / OUT_DIR))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    table, before, after, files, templates = render()
    out = Path(args.output_dir)
    if args.check:
        bad = violations(table, before, after)
        live = parse((ROOT / REGISTER).read_bytes().decode("utf-8").replace("\r\n", "\n"))
        bad += live_violations(live, [r["reg_id"] for r in after], templates)
        for name in OUTPUTS:
            p = out / name
            if not p.is_file() or p.read_bytes().decode("utf-8").replace("\r\n", "\n") != files[name]:
                bad.append(f"{name}: missing or stale")
        for b in bad:
            print("VIOLATION:", b)
        print("FAIL" if bad else "OK")
        return 1 if bad else 0
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_bytes(text.encode("utf-8"))
    print(files["summary.json"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
