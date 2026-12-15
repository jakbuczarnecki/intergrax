"""ECS-S3-14 evidence-debt impact and exception table (deterministic, read-only on inputs).

Reads register.jsonl and the EC03 triage records (EDER_E02_TRIAGE.jsonl, hold flags) and emits
row_table.jsonl, summary.json and open_for_ecs_s3_15.json. It never edits the register, never
changes an impact class and never accepts or signs an exception. An impact stays UNKNOWN unless the
register already carries a known class; the missing input is then named.

The committed outputs are a pinned snapshot: they are derived from the register blob PIN_BLOB (the register at
PIN_COMMIT), so a later legitimate register edit cannot turn them stale. The invariant "no accepted exception on
unknown impact, every accepted exception has a resolving decision record" is checked on the LIVE register.

Modes: (default) write the pinned outputs to --output-dir; --check checks the invariant on the live register and
fails (exit 1) on a violation or on outputs that differ from the pinned recomputation.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
QUAL = "docs/project/maintainers/qualification"
REGISTER = f"{QUAL}/enterprise_debt_register/register.jsonl"
TRIAGE = f"{QUAL}/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/EDER_E02_TRIAGE.jsonl"
OUT_DIR = f"{QUAL}/enterprise_campaign/ECS-S3-14"
KNOWN = {"BLOCKS", "CONDITIONS", "NONE"}
ACCEPTED_STATE = "EXCEPTION_ACCEPTED"
OUTPUTS = ("row_table.jsonl", "summary.json", "open_for_ecs_s3_15.json")
PIN_COMMIT = "b0350ca2f78afe7fef0cf917f027e4444097c254"
PIN_BLOB = "6158be3743ffaefa57e532aff39736dd2d7af44f"


def pinned_rows(root):
    """Rows of the pinned register blob; the blob id must belong to PIN_COMMIT when that commit is available."""
    if subprocess.run(["git", "cat-file", "-e", PIN_COMMIT], cwd=root, capture_output=True).returncode == 0:
        found = (
            subprocess.run(["git", "rev-parse", f"{PIN_COMMIT}:{REGISTER}"], cwd=root, capture_output=True, check=True)
            .stdout.decode()
            .strip()
        )
        if found != PIN_BLOB:
            raise SystemExit(f"pinned blob {PIN_BLOB} is not the register at {PIN_COMMIT} (found {found})")
    blob = subprocess.run(["git", "cat-file", "blob", PIN_BLOB], cwd=root, capture_output=True, check=True).stdout
    return [json.loads(x) for x in blob.decode("utf-8").replace("\r\n", "\n").splitlines() if x.strip()]


def read_lines(rel, root):
    return [json.loads(x) for x in (root / rel).read_text(encoding="utf-8").splitlines() if x.strip()]


def basis_kind(basis):
    return (basis or "").split(":", 1)[-1].strip()[:70]


def impact_part(row):
    impact = row.get("frz_arch_freeze_impact")
    comps = {
        k: row.get(k)
        for k in ("frz_impact_finding_level", "frz_impact_dossier", "production_impact")
        if row.get(k) is not None
    }
    if impact in KNOWN:
        return {
            "impact": impact,
            "impact_known": True,
            "impact_fields": ["frz_arch_freeze_impact", "frz_impact_basis"],
            "impact_basis": basis_kind(row.get("frz_impact_basis")),
            "impact_components": comps,
            "missing_input": None,
        }
    return {
        "impact": impact,
        "impact_known": False,
        "impact_fields": ["frz_arch_freeze_impact", "frz_impact_basis"],
        "impact_basis": basis_kind(row.get("frz_impact_basis")),
        "impact_components": comps,
        # the register rule is "strictest of the components, UNKNOWN dominates": nothing is derivable
        # from the row's own sources, so the class stays UNKNOWN until the ARCH-FREEZE owner classifies it
        "missing_input": "ARCH-FREEZE owner classification of the impact class, confirmed by the Operator "
        "(register README s6; DP-01, DP-02)",
    }


def exception_part(row):
    state = row.get("lifecycle_state")
    candidate = (
        row.get("record_type") == "EXCEPTION"
        or row.get("register_class") == "EXCEPTION_CANDIDATE"
        or str(row.get("disposition", "")).startswith("ACCEPTED_AS_STATED")
        or row.get("next_track") == "ACCEPTED_LIMITATION"
    )
    if state == ACCEPTED_STATE:
        return "ACCEPTED"
    return "CANDIDATE_RECORD_REQUIRED" if candidate else "NONE"


def record_refs(row, root):
    """Existing repository files cited by the row that carry its identity (source acceptance pointer)."""
    ids = {str(v) for v in (row["origin"].get("id"), row["origin"].get("entry_id")) if v}
    refs = []
    for ev in row.get("source_evidence") or []:
        path = ev.split("@", 1)[0]
        target = root / path
        if path.startswith("ws:") or not target.is_file():
            refs.append({"path": path, "resolves": False, "id_found": None})
            continue
        text = target.read_text(encoding="utf-8", errors="replace")
        found = sorted(i for i in ids if re.search(re.escape(i), text))
        refs.append({"path": path, "resolves": True, "id_found": found[0] if found else None})
    acc = row.get("acceptance_record")
    if acc:
        # "<path>#<anchor>@<sha> (note)": the file must exist and name this row's reg_id
        path = re.split(r"[#@\s]", str(acc).strip(), maxsplit=1)[0]
        target = root / path
        if path.startswith("ws:") or not target.is_file():
            refs.append({"path": path, "resolves": False, "id_found": None})
        else:
            text = target.read_text(encoding="utf-8", errors="replace")
            hit = re.search(re.escape(row["reg_id"]), text, re.IGNORECASE)
            refs.append({"path": path, "resolves": True, "id_found": row["reg_id"] if hit else None})
    return refs


def build(rows, triage, root):
    hold = {t["reg_id"]: t["rules"] for t in triage}
    table = []
    for r in rows:
        rules = hold.get(r["reg_id"], {})
        rec = {"reg_id": r["reg_id"], "record_type": r["record_type"], "lifecycle_state": r["lifecycle_state"]}
        rec.update(impact_part(r))
        rec["exception_state"] = exception_part(r)
        refs = record_refs(r, root) if rec["exception_state"] != "NONE" else []
        rec["decision_record_refs"] = refs
        rec["decision_record_resolved"] = any(x["resolves"] and x["id_found"] for x in refs)
        rec["holds"] = {
            "dp02_meta_link": bool(rules.get("R1", {}).get("DP02_hold")),
            "w4_05": bool(rules.get("R2", {}).get("w4_05_hold") or r.get("w4_05_hold")),
        }
        table.append(rec)
    return table


def violations(table):
    out = []
    for t in table:
        if t["exception_state"] == "ACCEPTED":
            if not t["impact_known"]:
                out.append(f"{t['reg_id']}: accepted exception on unknown impact")
            if not t["decision_record_resolved"]:
                out.append(f"{t['reg_id']}: accepted exception without a resolving decision record")
    return out


def open_for_s3_15(rows):
    from scripts.qualification.eder_freeze_counters import UNDISPOSED, classify

    und = [r for r in rows if classify(r) == UNDISPOSED]
    by_disp = Counter(r["disposition"] for r in und)
    by_owner = Counter(r["owner_ref"] for r in und)
    cross = Counter(f"{r['disposition']}|{r['owner_ref']}" for r in und)
    needs = {
        "TRIAGE_PENDING": (
            "triage criteria: rating, impact, track, authored closure condition, audit need (S3-11/12/14 inputs), "
            "then lifecycle TRIAGED"
        ),
        "ACCEPTED_AS_STATED_RECORD_REQUIRED": (
            "Operator/delegate acceptance record (D-2) with known impact, or retire the candidate; none is created here"
        ),
        "CURRENCY_UNVERIFIED": "owner re-verifies the cited source at the current head",
        "STALE_SNAPSHOT_REVERIFY": "owner re-verifies or retires the stale snapshot row",
        "DOC_PATCH_PENDING": "documentation patch plus independent check, then closure evidence",
        "DECISION_PENDING": "decision record by the named authority",
        "VERIFICATION_PENDING": "verification run at an exact SHA",
        "FIX_PENDING_AFTER_PDC": "code fix after the PDC prerequisite",
        "REQUALIFY_PENDING": "requalification run",
    }
    return {
        "undisposed": len(und),
        "by_disposition": dict(sorted(by_disp.items())),
        "by_owner": dict(sorted(by_owner.items())),
        "by_disposition_owner": dict(sorted(cross.items())),
        "need_per_class": {k: needs.get(k, "") for k in sorted(by_disp)},
        "undisposed_with_unknown_impact": sum(1 for r in und if r["frz_arch_freeze_impact"] == "UNKNOWN"),
    }


def summarize(rows, table):
    c = Counter
    return {
        "rows": len(table),
        "impact_known": sum(t["impact_known"] for t in table),
        "impact_unknown": sum(not t["impact_known"] for t in table),
        "impact_by_class": dict(sorted(c(t["impact"] for t in table).items())),
        "accepted_exceptions": sum(t["exception_state"] == "ACCEPTED" for t in table),
        "accepted_exceptions_unknown_impact": sum(
            t["exception_state"] == "ACCEPTED" and not t["impact_known"] for t in table
        ),
        "exception_candidates_record_required": sum(t["exception_state"] == "CANDIDATE_RECORD_REQUIRED" for t in table),
        "exception_candidates_unknown_impact": sum(
            t["exception_state"] == "CANDIDATE_RECORD_REQUIRED" and not t["impact_known"] for t in table
        ),
        "candidates_with_resolving_source_record": sum(
            t["exception_state"] == "CANDIDATE_RECORD_REQUIRED" and t["decision_record_resolved"] for t in table
        ),
        "lifecycle": dict(sorted(c(t["lifecycle_state"] for t in table).items())),
        "holds_dp02_meta_link": sum(t["holds"]["dp02_meta_link"] for t in table),
        "holds_w4_05": sum(t["holds"]["w4_05"] for t in table),
        "register_changed": False,
    }


def render(root, rows=None):
    """Table and output files; the live register by default, the pinned rows for the committed outputs."""
    rows = read_lines(REGISTER, root) if rows is None else rows
    table = build(rows, read_lines(TRIAGE, root), root)
    files = {
        "row_table.jsonl": "".join(json.dumps(t, sort_keys=True) + "\n" for t in table),
        "summary.json": json.dumps(summarize(rows, table), indent=2, sort_keys=True) + "\n",
        "open_for_ecs_s3_15.json": json.dumps(open_for_s3_15(rows), indent=2, sort_keys=True) + "\n",
    }
    return table, files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=str(ROOT / OUT_DIR))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    files = render(ROOT, pinned_rows(ROOT))[1]
    out = Path(args.output_dir)
    if args.check:
        bad = violations(render(ROOT)[0])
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
