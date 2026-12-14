#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501

"""AFS-W2-03-P30 (PR B): build the Operator-tier register edits, the left-out list and the decision record.

Inputs (data, in this directory): ``EDER_P30_B_LISTS.json`` (confirmed and refused ids, with the marked slot for newly
confirmed C2 ids), ``EDER_P30_B_C2_EVIDENCE.jsonl`` (path, sha, line and quote per withdrawal),
``EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.jsonl`` (survivors, C3 and C5 text). Outputs: the edits file, the left-out
file and the record. Run it again on the current register to rebuild after another PR changed the register::

    python <this file> --base-sha <development sha> [--check]

``--check`` rebuilds in memory and fails when the committed edits differ. The build refuses nothing silently: every
candidate row that fails a check goes to the left-out file with its reason.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_eder_operator_register_p30_b import DEFAULT_REGISTER, row_hash  # noqa: E402

HERE = Path(__file__).resolve().parent
REL = "docs/project/maintainers/qualification/arch_freeze_program/eder_triage"
REC_NAME = "EDER_OPERATOR_REGISTER_RECORD_AFS_W2_03_P30_B.md"
REC = f"{REL}/{REC_NAME}"
READER_SHA = "85521d1e95fb5666d22ae9a69596ce7e169a4c4f"
AUTH = (
    "Operator: the Operator (chat decision of 2026-12-14, English rendering; effective only by the Operator's own merge "
    f"of the PR that adds this record); record {REC_NAME}"
)
CLOSER = "Operator: the Operator (chat decision of 2026-12-14, English rendering; effective only by the Operator's own merge of the PR that adds this record)"
READER = (
    "Independent reader session P31 (a read-only agent session that did not write the proposal; not a human audit) at "
    f"{READER_SHA[:9]}, with the Operator decision of 2026-12-14"
)
OPEN_STATES = frozenset({"INGESTED", "TRIAGED", "PLANNED", "IN_PROGRESS", "VERIFYING", "REOPENED"})
SEV = {"UNRATED": 0, "INFO": 1, "LOW": 2, "MEDIUM": 3, "HIGH": 4}
IMP = {"UNKNOWN": 0, "NONE": 1, "CONDITIONS": 2, "BLOCKS": 3}
AUD = {"no": 0, "tbd": 1, "yes": 2}
D = "EDER-D-"
F = "EDER-F-"
DEC = "Operator decision of 2026-12-14 "

ADDENDUM = "historical_certification_campaign/HISTORICAL_CERTIFICATION_CAMPAIGN_ADDENDUM_2026-11-08.md"
EXC: dict[str, dict[str, str]] = {
    D + "0016": {
        "covers": DEC + "Q1: A (accepted on the same terms as EDER-D-0171)",
        "scope": "development branch only (main stays strict); severity and impact unchanged; accepted on the same terms as EDER-D-0171 (OD-ENT-02, ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:30; AFS-W2-10 AF-SPEC-C3 sets no required check on development)",
        "review": "Review trigger: required checks are enabled on development, or the compensating control degrades.",
    },
    D + "0065": {
        "covers": DEC + "Q2: B",
        "scope": "the five EVOL-X delegated plain-form signature lines P3, PRE-P3, B6-ACCEPT, OD-EVOL-12 and OD-EVOLX-08 are declared 'process_enforced only': no independence claim and no Operator signature is claimed for them (as decided for EDER-F-0067 in EDER_PRE_G2_OPERATOR_DECISIONS_Q1_Q4_AFS_W2_03_P26.md, Q3)",
        "review": "Review trigger: any of the five lines is re-signed in a tracked record, or a claim of independence is made for one of them.",
    },
    F + "0196": {
        "covers": DEC + "Q2: B",
        "scope": f"the seven HIST answers DR-1 (OD-HIST04-A), DR-2 (OD-HIST04-B), DR-3 (OD-HIST04-C), DR-4 (OD-HIST01-B), DR-6 (OD-HIST03-B), DR-8 (OD-HIST02-A) and DR-9 (OD-HIST03-A) of {ADDENDUM} are declared 'process_enforced only': delegated session answers, no independence claim, not Operator-signed",
        "review": "Review trigger: any of the seven answers is re-signed in a tracked record, or a claim of independence is made for one of them.",
    },
    F + "0204": {
        "covers": DEC
        + "Q2: C if publishable evidence exists, otherwise B; no publishable delegation record was found, so B",
        "scope": "the delegated decision records SIGN-1, SIGN-2 and SIGN-5 of CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md rest on the delegation record .tmp/session/cert-campaign/SIGNING/DELEGATION_2026-11-07_MASTER.md, which is gitignored and was not found; they are declared 'process_enforced only' with no independence claim (option B, as no publishable evidence exists)",
        "review": "Review trigger: the delegation record is published under a tracked path (option C), or a claim of independence is made for the records.",
    },
    D + "0104": {
        "covers": DEC + "Q6: A",
        "scope": "v1 limitation: no multi-definition ASGI compose (REQ-MCP-S-03); the claim text was corrected in P11",
        "review": "Review trigger: the feature is built, or the claim text changes.",
    },
    D + "0109": {
        "covers": DEC + "Q6: A",
        "scope": "v1 limitation: no concurrent session cap (REQ-MCP-O-02); the claim text was corrected in P11",
        "review": "Review trigger: the feature is built, or the claim text changes.",
    },
}
OPD03_TRIGGER = {
    "EDER-F-0019": "the live Redis idempotency-ledger matrix is run, or a Redis idempotency ledger is to be qualified",
    "EDER-F-0020": "the full COMPAT suite of COMPAT-X-R5 is run at an exact SHA, or COMPAT-X-R5 is relied on for a claim beyond the one gate it rests on",
    "EDER-F-0073": "the W4/W5 replay logs, or the results the roadmap quotes for W6, are committed to a tracked path, or a claim relies on them as evidence",
    "EDER-F-0075": "any of the 7 failed tenant/identity tests, the failed GR6 test or the npsc42 allowlist failure is classified with an owner, or W7/W8/SCHED-01 closure is relied on",
    "EDER-F-0097": "FRZ-HRN-08 is reconciled with scorecard row U and the CE-02 debt, or FRZ-HRN-03..07 get an exact SHA and node IDs, or FRZ-HRN-08 is relied on as 'no PARTIAL/GAP remains'",
}
BLOCKS_NOTE = " The acceptance covers the lost evidence only: it satisfies no FRZ row, does not replace the independent audit (needs_independent_audit stays yes) and does not turn missing evidence into a PASS."
C3_IDS = ["0062", "0063", "0064", "0535", "0562"]
CARD = DEC + "'carry out the recommended resolutions of the EDER cards C1-C7' (card C3: "


def git_show(sha: str, path: str, cache: dict[tuple[str, str], list[str]]) -> list[str]:
    key = (sha, path)
    if key not in cache:
        out = subprocess.run(["git", "show", f"{sha}:{path}"], capture_output=True, encoding="utf-8", check=False)
        cache[key] = out.stdout.split("\n") if out.returncode == 0 else []
    return cache[key]


def norm(text: str) -> str:
    return re.sub(r"[*`\\]", "", text)


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build(register: Path, base_sha: str) -> dict[str, Any]:
    lists = json.loads((HERE / "EDER_P30_B_LISTS.json").read_text(encoding="utf-8"))
    evid = {r["id"]: r for r in load(HERE / "EDER_P30_B_C2_EVIDENCE.jsonl")}
    p28 = {
        r["reg_id"]: r for r in load(HERE / "EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.jsonl") if r["kind"] == "row"
    }
    rows = {
        json.loads(x)["reg_id"]: json.loads(x) for x in register.read_text(encoding="utf-8").split("\n") if x.strip()
    }
    left: dict[str, str] = {}
    edits: dict[str, dict[str, Any]] = {}
    cache: dict[tuple[str, str], list[str]] = {}
    rec = f"{REC}"

    def add(rid: str, group: str, covers: str, fields: dict[str, Any], note: str) -> None:
        e = edits.setdefault(rid, {"groups": [], "covers": [], "notes": [], "set": {}})
        e["groups"].append(group)
        e["covers"].append(covers)
        e["notes"].append(note)
        e["set"].update(fields)

    def terminal_ok(rid: str) -> str | None:
        row = rows.get(rid)
        if row is None:
            return "not in the register"
        if row["lifecycle_state"] not in OPEN_STATES:
            return f"already in state {row['lifecycle_state']}"
        return None

    high = {D + x if not x.startswith("N") else "EDER-" + x for x in lists["high25"]}
    structural: set[str] = set()

    # EXC: Q1/Q2/Q6 rows and the C3 rows
    c3_cfg: dict[str, dict[str, str]] = {}
    for n in C3_IDS:
        rid = D + n
        c3 = (p28.get(rid) or {}).get("c3")
        if not c3:
            left[rid] = "C3 exception: no C3 record in the P28 package"
            continue
        c3_cfg[rid] = {
            "covers": CARD + "recommendation: " + c3["rec"] + ")",
            "scope": f"{c3['risk']}; basis: {c3['evidence']}; later task: {c3['later_task']}",
            "review": "Review trigger: " + c3["review"][0].upper() + c3["review"][1:].rstrip(".") + ".",
        }
    for rid, cfg in {**EXC, **c3_cfg}.items():
        row = rows.get(rid)
        why = terminal_ok(rid)
        if why or row is None:
            left[rid] = f"exception: {why}"
        elif row["frz_arch_freeze_impact"] not in ("BLOCKS", "CONDITIONS", "NONE"):
            left[rid] = (
                f"exception: impact is {row['frz_arch_freeze_impact']}, the schema needs BLOCKS, CONDITIONS or NONE"
            )
        elif not row.get("owner_ref") or row["owner_status"] != "CONFIRMED":
            left[rid] = "exception: no confirmed owner"
        elif rid in high:
            left[rid] = "exception: the row also carries a HIGH rating (OPD-05); not combined"
        else:
            anchor = f"{rec}#{rid.lower()}@{base_sha}"
            add(
                rid,
                "EXC",
                cfg["covers"],
                {
                    "lifecycle_state": "EXCEPTION_ACCEPTED",
                    "disposition": "EXCEPTION_ACCEPTED",
                    "acceptance_record": f"{anchor} (record added by the PR that adds this record)",
                    "accepting_authority": AUTH,
                    "closed_at_sha": base_sha,
                    "closed_by": CLOSER,
                    "closure_evidence": f"Not a closure and no evidence that the closure_condition is met. Exception acceptance record {anchor}",
                    "exception_scope_ref": f"{rec}#{rid.lower()} (scope: EXCEPTION_ACCEPTED (scoped: {cfg['scope']}))",
                    "review_by_or_reopen": cfg["review"] + " The row's own reopen_condition stays in force.",
                    "reviewed_by": f"{CLOSER}; no independent review of this row",
                },
                cfg["scope"],
            )
            structural.add(rid)

    blocks_rows: list[str] = []
    # OPD-03 limitations: owner and reopening condition are the row's own
    for rid_, why in lists["opd03_left_out"].items():
        left[rid_] = "OPD-03: " + why
    for n in lists["opd03_F"]:
        rid = F + n
        row = rows.get(rid)
        why = terminal_ok(rid)
        if why or row is None:
            left[rid] = f"OPD-03: {why}"
        elif row["frz_arch_freeze_impact"] not in ("BLOCKS", "CONDITIONS", "NONE"):
            left[rid] = f"OPD-03: impact is {row['frz_arch_freeze_impact']}"
        elif not row.get("owner_ref") or row["owner_status"] != "CONFIRMED" or not row.get("reopen_condition"):
            left[rid] = "OPD-03: no named owner or no reopening condition on the row"
        elif rid in structural or rid in high:
            left[rid] = "OPD-03: the row has another structural edit"
        else:
            anchor = f"{rec}#{rid.lower()}@{base_sha}"
            scope = f"known limitation (lost evidence); owner {row['owner_ref']}; severity {row['severity']} and impact {row['frz_arch_freeze_impact']} unchanged; the closure_condition stays the way out"
            if row["frz_arch_freeze_impact"] == "BLOCKS" and row["needs_independent_audit"] == "yes":
                scope += "." + BLOCKS_NOTE.rstrip(".")
                blocks_rows.append(rid)
            add(
                rid,
                "OPD03",
                DEC
                + "OPD-03 (accept as limitations, each with an owner and a reopening condition; OPERATOR_DECISIONS_2026-12-14.md)",
                {
                    "lifecycle_state": "EXCEPTION_ACCEPTED",
                    "disposition": "EXCEPTION_ACCEPTED",
                    "acceptance_record": f"{anchor} (record added by the PR that adds this record)",
                    "accepting_authority": AUTH,
                    "closed_at_sha": base_sha,
                    "closed_by": CLOSER,
                    "closure_evidence": f"Not a closure and no evidence that the closure_condition is met. Exception acceptance record {anchor}",
                    "exception_scope_ref": f"{rec}#{rid.lower()} (scope: EXCEPTION_ACCEPTED (scoped: {scope}))",
                    "review_by_or_reopen": f"Named owner: {row['owner_ref']}. Reopening condition (the row's own): {row['reopen_condition']} Specific trigger taken from the row: reopen when {OPD03_TRIGGER[rid]}.",
                    "reviewed_by": f"{CLOSER}; no independent review of this row",
                },
                scope,
            )
            structural.add(rid)

    # C1 supersessions
    survivors_of: dict[str, list[str]] = {}
    for n in lists["c1_confirmed"]:
        rid = D + n
        row = rows.get(rid)
        why = terminal_ok(rid)
        surv = list((p28.get(rid) or {}).get("survivors") or {})
        if why or row is None:
            left[rid] = f"C1: {why}"
        elif rid in high:
            left[rid] = "C1: the row carries a HIGH rating (OPD-05) and a survivor would not carry it; not superseded"
        elif rid in structural:
            left[rid] = "C1: another structural edit"
        elif not surv:
            left[rid] = "C1: no survivor named in the P28 package"
        else:
            bad = []
            for s in surv:
                sr = rows.get(s)
                if sr is None or sr["lifecycle_state"] not in OPEN_STATES:
                    bad.append(f"{s} not open")
                elif (
                    SEV[sr["severity"]] < SEV[row["severity"]]
                    or IMP[sr["frz_arch_freeze_impact"]] < IMP[row["frz_arch_freeze_impact"]]
                    or AUD[sr["needs_independent_audit"]] < AUD[row["needs_independent_audit"]]
                ):
                    bad.append(f"{s} carries less severity, impact or audit need than the row")
            if bad:
                left[rid] = "C1: survivor check failed: " + "; ".join(bad)
            else:
                cond = {
                    "0516": " Condition: this supersession settles before the survivor EDER-D-0180 closes.",
                    "0302": " Condition: the row is read as the R7-Q rollup (roadmap lines 2212, 2213, 2230).",
                    "0472": " The proposal's citation RM:2042 (it points to EBH-2F-R1) is not used.",
                }.get(n, "")
                anchor = f"{rec}#{rid.lower()}@{base_sha}"
                add(
                    rid,
                    "SUPERSEDED",
                    DEC
                    + "'carry out the recommended resolutions of the EDER cards C1-C7' (card C1: yes for the listed rows; row confirmed by the P31 reader)",
                    {
                        "lifecycle_state": "SUPERSEDED",
                        "disposition": "SUPERSEDED",
                        "superseded_by": surv[0],
                        "linked_reg_ids": sorted({*row.get("linked_reg_ids", []), *surv}),
                        "closed_at_sha": base_sha,
                        "closed_by": CLOSER,
                        "reviewed_by": READER,
                        "closure_evidence": f"Superseded by {', '.join(surv)} (open, same subject, carries at least this row's severity, impact and audit need at the build); the debt stays on the survivor.{cond} Record {anchor}",
                    },
                    f"survivor {', '.join(surv)}",
                )
                survivors_of[rid] = surv
                structural.add(rid)
    # a survivor must not itself end in a terminal state in this PR
    for rid, e in list(edits.items()):
        if "SUPERSEDED" in e["groups"]:
            for s in survivors_of[rid]:
                if s in edits and any(g in edits[s]["groups"] for g in ("SUPERSEDED", "EXC", "OPD03")):
                    left[rid] = f"C1: survivor {s} is itself terminal in this PR"
                    del edits[rid]
                    structural.discard(rid)
                    break

    # C2 withdrawals
    c2_ids = list(lists["c2_confirmed"]) + list(lists["c2_NEWLY_CONFIRMED_SLOT"]["ids"])
    for n in c2_ids:
        rid = D + n
        row = rows.get(rid)
        why = terminal_ok(rid)
        ev = evid.get(rid)
        holders = [D + h for h in lists["c2_holders"].get(n, [])]
        if why or row is None:
            left[rid] = f"C2: {why}"
        elif rid in high:
            left[rid] = "C2: the row carries a HIGH rating (OPD-05); the reader did not account for it; not withdrawn"
        elif rid in structural:
            left[rid] = "C2: another structural edit"
        elif ev is None:
            left[rid] = "C2: no evidence record"
        else:
            lines = git_show(ev["sha"], ev["path"], cache)
            line = norm(lines[ev["line"] - 1]) if 0 < ev["line"] <= len(lines) else ""
            miss = [q for q in ev["quotes"] if norm(q) not in line]
            hbad = [h for h in holders if h not in rows or rows[h]["lifecycle_state"] not in OPEN_STATES]
            if miss:
                left[rid] = f"C2: quote not found on {ev['path']}@{ev['sha'][:9]}:{ev['line']}: {miss}"
            elif hbad:
                left[rid] = f"C2: holder not open: {hbad}"
            else:
                anchor = f"{rec}#{rid.lower()}@{base_sha}"
                held = (
                    f" The gap the row mentions is held by {', '.join(holders)} (open at the build)." if holders else ""
                )
                add(
                    rid,
                    "WITHDRAWN",
                    DEC
                    + "'carry out the recommended resolutions of the EDER cards C1-C7' (card C2: yes where the evidence resolves; row confirmed by the P31 reader)",
                    {
                        "lifecycle_state": "WITHDRAWN",
                        "disposition": "WITHDRAWN_VERIFIED",
                        "closed_at_sha": base_sha,
                        "closed_by": CLOSER,
                        "reviewed_by": READER,
                        "closure_evidence": f"Not a debt on the cited evidence: {ev['path']}@{ev['sha']}:{ev['line']} reads {' ... '.join(chr(34) + q + chr(34) for q in ev['quotes'])}; {ev['why_no_debt']}.{held} Record {anchor}",
                    },
                    "holder " + (", ".join(holders) or "none required"),
                )
                structural.add(rid)
    # a holder must not end terminal in this PR
    for rid, e in list(edits.items()):
        if "WITHDRAWN" in e["groups"]:
            for h in lists["c2_holders"].get(rid[len(D) :], []):
                if D + h in edits and any(
                    g in edits[D + h]["groups"] for g in ("SUPERSEDED", "EXC", "OPD03", "WITHDRAWN")
                ):
                    left[rid] = f"C2: holder {D + h} is terminal in this PR"
                    del edits[rid]
                    structural.discard(rid)
                    break

    # HIGH ratings (OPD-05)
    for rid in sorted(high):
        row = rows.get(rid)
        if row is None:
            left[rid] = "HIGH: not in the register"
        elif row["severity"] == "HIGH":
            left[rid] = "HIGH: already HIGH"
        elif row["severity"] != "UNRATED":
            left[rid] = f"HIGH: severity is {row['severity']}, not UNRATED"
        elif row["lifecycle_state"] not in OPEN_STATES:
            left[rid] = "HIGH: row is terminal"
        else:
            add(
                rid,
                "HIGH",
                DEC
                + "OPD-05 (confirm the 25 rows with a proposed HIGH as HIGH; severity_rating_log.jsonl, ECS-S3-09 W4_ACCOUNTING_RECORD.md line 192)",
                {"severity": "HIGH", "severity_source": "OWNER_RATED"},
                "OPD-05",
            )

    # OPD-04 owner ARCH-FREEZE
    for n in lists["opd04_F"]:
        rid = F + n
        row = rows.get(rid)
        if row is None or row["lifecycle_state"] not in OPEN_STATES:
            left[rid] = "OPD-04: row missing or terminal"
        elif row["owner_ref"] == "ARCH-FREEZE":
            left[rid] = "OPD-04: owner is already ARCH-FREEZE (nothing to edit)"
        elif not row.get("closure_condition", "").strip():
            left[rid] = "OPD-04: no closing criterion on the row"
        elif rid in structural:
            left[rid] = "OPD-04: another structural edit"
        else:
            add(
                rid,
                "OPD04",
                DEC
                + "OPD-04 (owner ARCH-FREEZE, a closing criterion per gap; the criterion is the row's closure_condition)",
                {
                    "owner_ref": "ARCH-FREEZE",
                    "owner_status": "CONFIRMED",
                    "co_owner_refs": sorted({*row.get("co_owner_refs", []), row["owner_ref"]}),
                },
                f"owner {row['owner_ref']} -> ARCH-FREEZE (previous owner kept as co-owner)",
            )

    # C5 closure-condition text
    c5_text = None
    card_rows = [
        x
        for x in load(HERE / "EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.jsonl")
        if x["kind"] == "card" and x["card"] == "C5"
    ][0]["rows"]
    for rid in card_rows:
        row = rows.get(rid)
        cl = (p28.get(rid) or {}).get("proposal", {}).get("closure")
        if row is None or not cl or str(cl[0]).startswith("UNDECIDED"):
            left[rid] = "C5: no decided closure text"
        elif row["lifecycle_state"] not in OPEN_STATES:
            left[rid] = f"C5: row is {row['lifecycle_state']}"
        elif rid in structural:
            left[rid] = "C5: row is superseded, withdrawn or excepted in this PR (no closure text needed)"
        else:
            add(
                rid,
                "C5",
                DEC
                + "'carry out the recommended resolutions of the EDER cards C1-C7' (card C5: yes where every blocker has a proposal)",
                {"closure_condition": cl[0]},
                "closure text",
            )
        c5_text = cl[0] if cl else c5_text

    # C7: owner task AFS-W2-03 is owned by the program ARCH-FREEZE (a vocabulary id); the task goes into owner_raw
    for n in ("0040", "0419"):
        rid = D + n
        row = rows.get(rid)
        if row is None or row["lifecycle_state"] not in OPEN_STATES:
            left[rid] = "C7: row missing or terminal"
        else:
            add(
                rid,
                "C7",
                DEC
                + "card C7 (owner task AFS-W2-03 for D-0040 and D-0419; the program that owns the task is ARCH-FREEZE)",
                {
                    "owner_ref": "ARCH-FREEZE",
                    "owner_status": "CONFIRMED",
                    "co_owner_refs": sorted({*row.get("co_owner_refs", []), row["owner_ref"]}),
                    "owner_raw": f"{row['owner_raw']}; owner task AFS-W2-03 (Operator decision of 2026-12-14, card C7)",
                },
                "owner OPERATOR -> ARCH-FREEZE (owner task AFS-W2-03 named in owner_raw; OPERATOR kept as co-owner)",
            )
    # other left-outs, fixed by the order
    left[F + "0015"] = "C3: not accepted by the Operator's recommendation (docs rows are added instead)"
    for n in lists["c1_refused"]:
        left.setdefault(D + n, "C1: refused by the P31 reader (stays open)")
    for n in lists["c2_not_confirmed"]:
        left.setdefault(D + n, "C2: not confirmed by the P31 reader (stays open)")
    for n in lists["c2_refused_substance"]:
        left.setdefault(D + n, "C2: refused by the P31 reader on substance (stays open)")

    out = []
    for rid in sorted(edits):
        e = edits[rid]
        out.append(
            {
                "base_sha256": row_hash(rows[rid]),
                "group": "+".join(e["groups"]),
                "reg_id": rid,
                "covers": " | ".join(e["covers"]),
                "note": "; ".join(e["notes"]),
                "set": e["set"],
                **(
                    {"holders": [D + h for h in lists["c2_holders"].get(rid[len(D) :], [])]}
                    if "WITHDRAWN" in e["groups"]
                    else {}
                ),
            }
        )
    return {"edits": out, "left": dict(sorted(left.items())), "c5_text": c5_text, "blocks_rows": sorted(blocks_rows)}


def record(res: dict[str, Any], base_sha: str) -> str:
    edits = res["edits"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in edits:
        for g in e["group"].split("+"):
            groups.setdefault(g, []).append(e)
    lines = [
        "# EDER Operator-tier register record, 2026-12-14 (AFS-W2-03-P30, PR B)",
        "",
        "This record carries the register edits that need the Operator tier of the merge guard. It is a proposal until the Operator merges the PR that adds it: every edit below is effective only by the Operator's own merge of that PR. It signs nothing for the Operator, closes no row on its own say and changes no qualification status. Agent-tier edits are in PR A (`EDER_REGISTER_EDITS_AFS_W2_03_P30_A.jsonl`).",
        "",
        "## 1. The decisions",
        "",
        "The Operator decision of 2026-12-14 on the EDER P28 package is kept verbatim, with its English rendering, in `EDER_OPERATOR_DECISION_RECORD_AFS_W2_03_P30.md` (PR A, section 1). The parts used here: Q1 A, Q2 B (D-0065, F-0196) and C-or-B (F-0204), Q6 A, 'carry out the recommended resolutions of the EDER cards C1-C7, keeping the individual conditions, mandatory evidence, independent audits and existing limitations; do not automatically accept unresolved risks or real defects; collect the changes that need the Operator in one combined PR'. The order of 2026-12-14 recorded in `enterprise_campaign/OPERATOR_DECISIONS_2026-12-14.md` supplies OPD-03 (limitations with owner and reopening condition), OPD-04 (owner ARCH-FREEZE, a closing criterion per gap) and OPD-05 (the 25 proposed HIGH ratings confirmed).",
        "",
        "Every edit names the decision that covers it (`covers` in `EDER_REGISTER_EDITS_AFS_W2_03_P30_B.jsonl`). A row with no covering decision, or whose check failed, is not edited and is listed in section 3.",
        "",
        f"## 2. Edits ({len(edits)} rows; counts per group, a row may be in two)",
        "",
    ]
    names = {
        "EXC": "EXCEPTION_ACCEPTED (Q1, Q2, Q6, card C3)",
        "OPD03": "EXCEPTION_ACCEPTED limitations (OPD-03)",
        "SUPERSEDED": "SUPERSEDED (card C1)",
        "WITHDRAWN": "WITHDRAWN (card C2)",
        "HIGH": "severity HIGH (OPD-05)",
        "OPD04": "owner ARCH-FREEZE (OPD-04)",
        "C7": "owner ARCH-FREEZE for the owner task AFS-W2-03 (card C7)",
        "C5": "closure condition text (card C5)",
    }
    for g, label in names.items():
        items = groups.get(g, [])
        lines.append(f"### {label}: {len(items)}")
        lines.append("")
        for e in items:
            lines.append(f"- `{e['reg_id']}`: {e['note']}")
        lines.append("")
    if res["blocks_rows"]:
        lines += [
            "### Rows with impact BLOCKS and audit need yes (OPD-03)",
            "",
            "These rows are listed apart for the Operator: "
            + ", ".join(f"`{r}`" for r in res["blocks_rows"])
            + ". The acceptance covers the lost evidence only. It satisfies no FRZ row, does not replace the independent audit and does not turn missing evidence into a PASS.",
            "",
        ]
    lines += ["## 3. Left out (not edited)", ""]
    for rid, why in res["left"].items():
        lines.append(f"- `{rid}`: {why}")
    lines += [
        "",
        "## 4. Conditions that stay",
        "",
        "- A withdrawal is valid only while the row that holds the gap stays open (named in the row's closure_evidence and in `holders`). `tests/unit/qualification/test_eder_p30_operator_register.py` checks it.",
        "- D-0516 supersession settles before survivor D-0180 closes; D-0302 is read as the R7-Q rollup; the D-0472 citation RM:2042 of the proposal is not used.",
        "- A superseded row's debt stays on the survivor; the survivor is added to `linked_reg_ids`.",
        "- The withdrawal quotes were checked against the cited file at the cited commit by the builder (markdown emphasis ignored).",
        "- `reviewed_by` on a withdrawal or supersession names the P31 reader session: a read-only agent that did not write the proposal. It is not a human audit.",
        f"- The register state was built on development {base_sha}.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    ap.add_argument("--base-sha", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    res = build(args.register, args.base_sha)
    text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in res["edits"])
    left = json.dumps(res["left"], ensure_ascii=False, indent=1) + "\n"
    rec = record(res, args.base_sha)
    targets = {
        HERE / "EDER_REGISTER_EDITS_AFS_W2_03_P30_B.jsonl": text,
        HERE / "EDER_P30_B_LEFT_OUT.json": left,
        HERE / REC_NAME: rec,
    }
    if args.check:
        bad = [p.name for p, t in targets.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
        print("differs: " + ", ".join(bad) if bad else "committed edits equal the rebuild")
        return 1 if bad else 0
    for p, t in targets.items():
        p.write_text(t, encoding="utf-8", newline="\n")
    print(f"{len(res['edits'])} edit rows, {len(res['left'])} left out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
