#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03 preparation: propose a freeze disposition for every EDER row (read-only on the register).

Rules apply in a fixed order, first match wins. Output is a PROPOSAL: no row is closed, accepted,
superseded or decided. ``--check`` exits 1 when a committed output differs from a fresh generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[5]
QUAL = REPO_ROOT / "docs/project/maintainers/qualification"
REGISTER = QUAL / "enterprise_debt_register/register.jsonl"
S3_05 = QUAL / "enterprise_campaign/ECS-S3-05/ECS_S3_05_DISPOSITIONS.jsonl"
S3_06 = QUAL / "enterprise_campaign/ECS-S3-06/ECS_S3_06_DECISIONS.jsonl"
DECISION_MAP = QUAL / "arch_freeze_program/continuation/EDER_DECISION_MAP.json"
DECISIONS = QUAL / "eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md"
E02 = QUAL / "enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/EDER_E02_TRIAGE.jsonl"

FIXED = "FIXED-CANDIDATE"
NA = "NA-EVIDENCED-CANDIDATE"
RESIDUAL = "ACCEPTED-RESIDUAL-CANDIDATE"
OPEN = "OPEN-WORK"
DECIDE = "OPERATOR-DECISION"

# operator flag: NEW = a choice is needed; CONFIRM = a record exists, Operator confirms it; "" = no Operator step
NEW = "NEW"
CONFIRM = "CONFIRM"

Row = dict[str, Any]


def read_jsonl(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def out(group: str, proposed: str, operator: str, recommendation: str, evidence: str) -> Row:
    return {
        "group": group,
        "proposed": proposed,
        "operator": operator,
        "recommendation": recommendation,
        "evidence": evidence,
    }


# --- G01: rows resolved or needing a row-specific recommendation (hand-authored, evidence cited) ---

_ODR = "ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md"
_HIST = "historical_certification_campaign/HISTORICAL_REMAINING_EXACT_BLOCKERS.md"
_EBH7 = "EBH_7_OPERATOR_DECISION_REGISTER.md"


def _gap(rec: str, ev: str) -> Row:
    return out("G01-ROW", DECIDE, NEW, rec, ev)


ROW_RULES: dict[str, Row] = {
    "EDER-X-0044": _gap(
        "Do not mark N/A in bulk. Decide: classify the N/A mentions into category rows (owner and validity "
        "condition each) for the frozen scope only, and record mentions outside the frozen scope as one scoped "
        "limitation. Row then closes on the category list, impact CONDITIONS until it exists.",
        "register row closure_condition (README 9.3); 558 mentions in 147 files, only EVOL-X has an N/A register",
    ),
    "EDER-D-0038": _gap(
        "Classify impact CONDITIONS, then accept as residual: tenant semantic heuristic is non-critical, owner "
        "TENANT-X, reopen if it gates an authorization decision.",
        "EBH_7_GAP_REGISTER.md:6",
    ),
    "EDER-D-0039": _gap(
        "Accept as residual until the W8 FRZ impact records exist, or close as FIXED if AFS-W8 records them.",
        "EBH_7_GAP_REGISTER.md:12",
    ),
    "EDER-D-0040": _gap(
        "Not a platform debt: order removal of the tracked generated file platform_proofs/test_domain/"
        "fake_publish/output/report.html (or accept it as a fixture), then record N/A with the git ls-files result.",
        "EBH_7_GAP_REGISTER.md:13; git ls-files shows that one file under platform_proofs/test_*",
    ),
    "EDER-D-0042": _gap(
        "Keep open; close with the layer L9 attestation reusing EBH-6 evidence at the freeze SHA. No acceptance.",
        "EBH_7_GAP_REGISTER.md:16",
    ),
    "EDER-D-0072": _gap(
        "Authorize the red-first fix of the asymmetric branches in RuntimeToolInvoker._execute_once with "
        "independent audit; if verification shows both branches symmetric at the pin, record FIXED instead.",
        f"{_HIST} H01-F015; intergrax/runtime/nexus/tools/invoker.py def _execute_once (not re-verified here)",
    ),
    "EDER-D-0073": out(
        "G01-ROW",
        FIXED,
        CONFIRM,
        "Record FIXED after an independent reviewer re-runs the EBH-4 R1 encapsulation gate at the pin.",
        f"{_HIST} HIST02-F-013; intergrax/runtime/tools/tool_operation_recovery.py:16 imports "
        "RuntimeErrorCode from intergrax.contracts, no nexus error import in runtime/tools",
    ),
    "EDER-D-0075": _gap(
        "Accept as residual: authorship stays process_enforced (mechanical enforcement needs a new policy version "
        "and operator-written activation); owner Operator, reopen when the policy version changes.",
        f"{_HIST} F-H4-03",
    ),
    "EDER-D-0076": _gap(
        "Classify impact first. Do not label operator-only acceptance as independent (DP-42: DIST-SCALE-X stays "
        "BLOCKS until independent evidence exists); run the Q-03 auditor.",
        f"{_HIST} Q-03",
    ),
    "EDER-D-0078": _gap(
        "Run the fresh TOOL-LIFE-X auditor (DP-43 already has the auditor rule on the three C0 residuals); no "
        "acceptance in its place.",
        f"{_HIST} Q-07",
    ),
    "EDER-D-0079": _gap(
        "Accept as residual (optional item, deferred after Q-07), owner ENT-AUDIT-X; rate severity first.",
        f"{_HIST} Q-09",
    ),
    "EDER-D-0082": _gap(
        "Open a W3-class implementation row only if the validators block a freeze gate; otherwise accept as "
        "residual with reopen on the next delegation-rule change.",
        f"{_HIST} Q-12",
    ),
    "EDER-D-0083": _gap(
        "Record N/A: a one-time hung process from an aborted run is not a platform debt (no process survives a "
        "host restart); Operator confirms.",
        f"{_HIST} HK-01",
    ),
    "EDER-D-0157": _gap(
        "Record N/A: authorization was never triggered (no production delta on the closure path).",
        "DUP_X_OPERATOR_DECISION_REGISTER.md OD-DUPX-01 'OPEN - NOT TRIGGERED'",
    ),
    "EDER-D-0158": _gap(
        "Accept as residual: Class C reopen stays per finding; reopen on any ownership or public contract change.",
        "DUP_X_OPERATOR_DECISION_REGISTER.md OD-DUPX-03..07 'TRACKED'",
    ),
    "EDER-D-0160": _gap(
        "Accept as residual: DIST-SCALE historical vendor proofs at the scoped SHA, no production authorisation, "
        "message_bus L3 deferral owned by PROD-Q.",
        "EBH_5_OPERATOR_DECISION_REGISTER.md OD-EBH5-05 'RECOMMENDED'",
    ),
    "EDER-D-0161": _gap(
        "Accept as residual under PROD-Q with reopen when the helper isinstance path is changed.",
        "EBH_5_OPERATOR_DECISION_REGISTER.md OD-EBH5-06",
    ),
    "EDER-D-0162": _gap(
        "Do not accept blind: require an ADR (or an explicit scoped limitation) per EBH-6 finding that still "
        "needs an architecture decision; list them at the pin.",
        "EBH_6_OPERATOR_DECISION_REGISTER.md OD-EBH6-ADR-*",
    ),
    "EDER-D-0163": _gap(
        "Confirm RETAIN as accepted residual only together with the W1-PROD-ADR reconciliation result; "
        "keep fail-closed behaviour, owner EBH-7.",
        f"{_EBH7} W1-PROD-DELTA 'RETAIN - pending architectural reconciliation'",
    ),
    "EDER-D-0164": _gap(
        "No new choice on authorization: record FIXED if the targeted architecture review ran, else keep open "
        "with D-0163.",
        f"{_EBH7} W1-PROD-ADR 'AUTHORIZED' (execution evidence not established here)",
    ),
    "EDER-D-0165": _gap(
        "No new choice on authorization: verify the sqlite + duckdb behavioural evidence at the pin, then FIXED; "
        "else keep open.",
        f"{_EBH7} RPL-REL-SQLITE-DUCKDB 'AUTHORIZED' (execution evidence not established here)",
    ),
    "EDER-D-0166": _gap(
        "Accept scoped closure with the documented non-PROHIBITED residuals (EBH-7 closed, PASS (SCOPED)), "
        "naming each residual; ties to finding EQOA-A7-028.",
        f"{_EBH7} B6 'PASS (SCOPED)'; EBH_7_B6_BLOCKER_REGISTER.md:18",
    ),
    "EDER-D-0167": out(
        "G01-ROW",
        NA,
        CONFIRM,
        "Record N/A (superseded by the IIAC path); EVOL-X B6 acceptance was published.",
        f"{_ODR} OD-EVOL-11 'SUPERSEDED by IIAC'",
    ),
    "EDER-D-0168": out(
        "G01-ROW",
        NA,
        CONFIRM,
        "Record N/A (superseded by the IIAC path); formal closure phase-1 publication recorded.",
        f"{_ODR} OD-EVOL-FORMAL 'SUPERSEDED by IIAC'",
    ),
    "EDER-D-0169": out(
        "G01-ROW",
        NA,
        CONFIRM,
        "Record N/A (superseded by the IIAC path).",
        f"{_ODR} OD-ENT-00 'SUPERSEDED by IIAC'",
    ),
    "EDER-D-0170": out(
        "G01-ROW",
        FIXED,
        CONFIRM,
        "Record FIXED (executed as delegated promotion); the specification places the EDER recording in AFS-W8.",
        f"{_ODR} OD-ENT-01 'EXECUTED'; ACCEPTED_BASELINE_SHA 480550d80",
    ),
    "EDER-D-0171": _gap(
        "Accept as residual: compensating control package for branch protection (OPEN-BP-01), live enforcement "
        "tracked by PT-S01..S06, reopen when those land.",
        f"{_ODR} OD-ENT-02 'COMPENSATING'",
    ),
    "EDER-D-0172": out(
        "G01-ROW",
        FIXED,
        CONFIRM,
        "Record FIXED (stage closure published); the specification places the EDER recording in AFS-W8.",
        f"{_ODR} OD-ENT-08 'COMPLETE'",
    ),
    "EDER-D-0173": _gap(
        "Ordering conflict: this row is the ARCH-FREEZE admission itself, decided at W8, but EDER must be ready "
        "before AFS-W6-11. Decide that the admission row is excluded from the EDER freeze condition (recorded "
        "as accepted residual 'decided at AFS-W8').",
        f"{_ODR} OD-ARCH-FREEZE-01 'OPEN'; specification AFS-W2-03 and the W8 admission task",
    ),
    "EDER-N-0001": _gap(
        "Name the composition root as the only binder of the retrieval source scope and enforce it with a test "
        "(fix), rather than accept the relocation as a limitation.",
        "ECS-S5-39/EDER_N_DISPOSITION_RECORD.md (exact blocker: Operator names binding authority)",
    ),
    "EDER-N-0002": _gap(
        "First inventory the duplicate enum paths, then require one canonical definition in a neutral contract; "
        "do not declare the mirror intended without the inventory.",
        "ECS-S5-39/EDER_N_DISPOSITION_RECORD.md (enums never identified, severity UNRATED)",
    ),
    "EDER-F-0184": _gap(
        "Record SUPERSEDED by the register itself once it is the freeze candidate: the open ARCH-FREEZE entries "
        "are the EDER rows.",
        "register row closure_condition (entries tracked as rows, not a separate list)",
    ),
    "EDER-F-0208": _gap(
        "Close after confirming that only OD-ARCH-FREEZE-01 of the admission-path decisions is still OPEN and "
        "the register markup is machine-countable; same treatment as D-0173.",
        f"{_ODR} OD rows (OD-EVOL/OD-ENT superseded, executed or compensating)",
    ),
    "EDER-F-0020": _gap(
        "Prefer evidence over acceptance: run the tests/qualification/compat_x files at an exact SHA, keep the "
        "artefact and record FIXED if green; accept as scoped limitation (D-2) only if the run is not ordered.",
        "ECS-S5-25 A1-012: accepted scoped limitation, Operator D-2 (PT25 ran 4 of 20 test files)",
    ),
    "EDER-F-0136": _gap(
        "Do not accept: order the fix (fail closed on a missing tenant_id at the five sites and extend the "
        "silent-substitution detector to keyword arguments and field defaults), because FRZ-TEN-10 is PASS.",
        "ECS-S5-16 A4-027: EXACT_BLOCKER, five sites, Operator-reserved",
    ),
    "EDER-F-0140": _gap(
        "Rule OD-031 as fix: add the fail-closed branch for unset context_engine / llm_adapter on the UAEP path "
        "with a gate test.",
        "ECS-S5-17 A4-031: BLOCKED_EXACT, owner Operator, input OD-031",
    ),
    "EDER-F-0149": _gap(
        "Rule D-3 per entrypoint class: strict-production paths adopt run_hosted_application, development and "
        "example serving is a documented scoped limitation with the forgone invariants listed, plus a count gate.",
        "ECS-S5-23 A4-040: EXACT_BLOCKER, DP-19 and G-01 ceiling gate, Operator D-3 (ECS-S7-07)",
    ),
    "EDER-F-0188": _gap(
        "Do not accept the structural N/A for a HIGH tenant gap without proof: order the E2E (or a replayable "
        "structural proof) and align the label in register and audit matrix.",
        "ECS-S5-16 A7-009: EXACT_BLOCKER, missing replayed E2E or Operator disposition",
    ),
    "EDER-F-0207": _gap(
        "Restate EBH-7 closure after D-0163 to D-0166 are settled (ADR outcome, replay evidence, residuals named); "
        "re-open EBH-7 only if the tenant guard delta fails reconciliation.",
        "ECS-S5-16 A7-028: EXACT_BLOCKER, EBH-7 Operator decision and architectural reconciliation",
    ),
    "EDER-F-0210": _gap(
        "Order the replay of the routed equivalent proofs at an exact SHA; record the N/A as evidenced if green, "
        "else a scoped limitation reopened by any tenant-isolation change.",
        "ECS-S5-16 A7-031: EXACT_BLOCKER, routed-proof replay or Operator disposition",
    ),
    **{
        f"EDER-D-00{number}": _gap(
            "Classify impact, then accept the live half as residual: owner PROD-Q, no production authorisation, "
            "reopen at the PROD-Q live gate (DP-34/DP-35: live halves stay OPEN under PROD-Q).",
            "register title 'OPEN, live deferred to PROD-Q'",
        )
        for number in ("62", "63", "64")
    },
}


def deferred_rule(r: Row) -> Row:
    rid, impact, owner = r["reg_id"], r["frz_arch_freeze_impact"], r["owner_ref"]
    entry = str(r["origin"].get("entry_id"))
    classify = "Classify impact first (an UNKNOWN row may not be accepted). Then: " if impact == "UNKNOWN" else ""
    if rid == "EDER-D-0111":
        rec = (
            "Do not accept: run a bounded verification of MCP exposure security against the MCP-SERVER-X "
            "certification; FIXED if covered, else a CONDITIONS limitation with its qualification (DP-37)."
        )
    elif owner == "PROD-Q" or entry.startswith("PROD-Q"):
        rec = (
            "Accept as residual: live qualification is outside the architecture freeze, owner PROD-Q, no "
            "production authorisation, reopen at the PROD-Q live gate (DP-34/DP-35). DEFERRED then leaves 0."
        )
    elif entry == "OD-EBH5-03":
        rec = (
            "Do not authorise live vendor tests now (no new vendors); accept as residual under PROD-Q with "
            "reopen at the live gate."
        )
    else:
        rec = (
            "Accept as scoped limitation (single FastMCP transport), owner MCP-SERVER-X, reopen if a second "
            "transport or capability is exposed."
        )
    return out("G02-DEFERRED", DECIDE, NEW, classify + rec, f"register disposition {r['disposition']}; DP-51 entry")


# --- G03: ECS-S5 final disposition tables ---


def s5_final_dispositions() -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    ranked: dict[str, int] = {}
    for path in sorted((QUAL / "enterprise_campaign").glob("ECS-S5-*/*CLS*.md")):
        header: list[str] | None = None
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.startswith("|"):
                header = None
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if header is None:
                header = [c.lower() for c in cells]
                continue
            match = re.match(r"`?(?:EQOA-)?(A\d-\d{3})", cells[0])
            col = next((i for i, h in enumerate(header) if h in ("final disposition", "corrected disposition")), None)
            if not match or col is None or col >= len(cells):
                continue
            finding = f"EQOA-{match.group(1)}"
            rank = 2 if header[col] == "final disposition" else 1
            if rank >= ranked.get(finding, 0):
                ranked[finding] = rank
                result[finding] = (cells[col].replace("`", ""), path.relative_to(QUAL).as_posix())
    return result


def s5_rule(text: str, source: str) -> Row:
    short = text if len(text) <= 120 else text[:117] + "..."
    evidence = f"{source}: {short}"
    if re.match(r"(CLOSED, EVIDENCED_NO_DEFECT|REFUTED_AT_REV|closed, REFUTED|REFUTED( at| \())", text) and (
        "BLOCKED" not in text
    ):
        return out("G03-S5-NA", NA, "", "Record N/A with the cited evidence after a non-author review.", evidence)
    if re.match(r"(CLOSED|CORRECTED)", text):
        return out(
            "G03-S5-FIXED",
            FIXED,
            "",
            "Record FIXED with closure_evidence and a non-implementer reviewer; keep any scope stated in the record.",
            evidence,
        )
    if re.search(r"Operator|D-2|D-3|D-5|OD-0", text):
        return out(
            "G03-S5-OPERATOR",
            DECIDE,
            NEW,
            "Decide the exact blocker named in the record; recommended: scoped acceptance with owner and reopen "
            "condition only where no open owner can deliver the fix.",
            evidence,
        )
    return out("G03-S5-OPEN", OPEN, "", "Owner delivers the blocker input named in the record.", evidence)


# --- G04/G05: ECS-S3-05 and ECS-S3-06 ---


def s3_05_rule(item: Row) -> Row | None:
    if item["disposition"] not in ("DELIVERED_EARLIER", "CORRECTED_NOW"):
        return None
    docs = item.get("evidence") or []
    paths = [d["path"] for d in docs if isinstance(d, dict) and "path" in d]
    missing = [p for p in paths if not (REPO_ROOT / p).exists()]
    if missing:
        return None
    where = ", ".join(f"{d['path'].split('/')[-1]}@{d.get('revision')}" for d in docs if isinstance(d, dict))
    return out(
        "G04-S3-05-DOC-DELIVERED",
        FIXED,
        "",
        "Record FIXED after a non-implementer reviewer confirms the cited document at the pin (gates were not re-run).",
        f"ECS-S3-05 {item['disposition']}: {where}",
    )


def s3_06_rule(item: Row, register: Row) -> Row:
    if item["decision_status"] == "DECIDED_RECORDED":
        refs = ", ".join(d["decision"] for d in item.get("decision_refs", []))
        return out(
            "G05-S3-06-DECIDED",
            OPEN,
            CONFIRM if register["disposition"] == "DECISION_PENDING" else "",
            f"No new choice: execute the recorded {refs} (unsigned transcription; Operator may confirm once).",
            f"ECS-S3-06 DECIDED_RECORDED: {refs}",
        )
    group = item["group"]
    advice = item.get("decision_package", {}).get("recommendation") or "A where an open owner exists"
    operator = NEW if group.startswith(("G1", "G2")) or register["disposition"] == "DECISION_PENDING" else ""
    return out(
        f"G05-S3-06-PENDING-{group.split('-')[0]}",
        DECIDE if operator else OPEN,
        operator,
        f"{advice} (ECS-S3-06 {group} package"
        + ("; check against the later DP-04/DP-42 rulings first)" if group.startswith("G1") else ")"),
        "ECS-S3-06 PENDING_DECISION",
    )


def decision_texts() -> dict[str, str]:
    texts: dict[str, str] = {}
    for line in DECISIONS.read_text(encoding="utf-8").split("\n"):
        for match in re.finditer(r"(DP-\d{2}) ([^;|]{10,})", line):
            text = match.group(2).strip()
            texts.setdefault(match.group(1), text if len(text) <= 160 else text[:157] + "...")
    return texts


def mapped_rule(entry: Row, texts: dict[str, str]) -> Row:
    refs = entry.get("mapped_dp", []) + entry.get("mapped_od", [])
    applied = "; ".join(f"{ref}: {texts[ref]}" if ref in texts else ref for ref in refs)
    return out(
        "G06-DECISION-MAPPED",
        OPEN,
        CONFIRM,
        f"No new choice: apply the published decision, then close on its evidence. {applied}",
        "EDER_DECISION_MAP.json MAPPED_PUBLISHED_DP_OD",
    )


def duplicate_rule(reg_id: str, r4: Row) -> Row | None:
    survivor = r4.get("candidate_surviving_reg_id")
    if not str(r4.get("status", "")).startswith("DUPLICATE") or not survivor or survivor == reg_id:
        return None
    return out(
        "G07-DUPLICATE",
        NA,
        "",
        f"Supersede by {survivor} (confirm the duplicate first when status is DUPLICATE_UNRESOLVED).",
        f"EDER_E02_TRIAGE.jsonl R4 {r4['status']} {r4.get('dup_kind')}",
    )


def acceptance_rule(r: Row) -> Row:
    impact, severity = r["frz_arch_freeze_impact"], r["severity"]
    evidence = (
        f"disposition ACCEPTED_AS_STATED_RECORD_REQUIRED; impact {impact}; severity {severity}; "
        f"cited paths {r['current_head_status']}"
    )
    recheck = " Re-check the changed cited path first." if r["current_head_status"] == "CHANGED" else ""
    ratify = (
        " Source is a recorded decision: ratify it as the acceptance record."
        if (r.get("entry_kind") == "OPERATOR_DECISION")
        else ""
    )
    if impact == "UNKNOWN":
        return out("G08-ACCEPT-CLASSIFY-FIRST", OPEN, "", "Owner classifies impact, then acceptance.", evidence)
    if impact == "BLOCKS" or severity in ("HIGH", "BLOCKER"):
        return out("G08-ACCEPT-REFUSE", DECIDE, NEW, "Do not accept: fix (EC-14 D4)." + recheck, evidence)
    if severity == "UNRATED":
        return out("G08-ACCEPT-RATE-FIRST", OPEN, "", "Owner rates severity, then acceptance.", evidence)
    if impact == "NONE" and severity in ("INFO", "LOW"):
        return out(
            "G08-ACCEPT-BATCH",
            RESIDUAL,
            NEW,
            "Accept in one collective decision (EC-14 D3) with the row's reopen condition." + ratify + recheck,
            evidence,
        )
    if impact == "NONE":
        return out(
            "G08-ACCEPT-SINGLE-NONE",
            RESIDUAL,
            NEW,
            "Accept individually: scope = row title, owner = owner_ref, reopen = row condition." + ratify + recheck,
            evidence,
        )
    return out(
        "G08-ACCEPT-SINGLE-CONDITIONS",
        RESIDUAL,
        NEW,
        "Accept individually and write the limiting condition into the qualification text." + ratify + recheck,
        evidence,
    )


WORK_BY_DISPOSITION = {
    "TRIAGE_PENDING": "Triage: owner sets impact and track, then fix, evidence or acceptance.",
    "CURRENCY_UNVERIFIED": "Re-verify that the claim still holds at the pin.",
    "DOC_PATCH_PENDING": "Deliver the documentation patch (AFS-W2-02 batches) and cite its closure record.",
    "VERIFICATION_PENDING": "Run the bounded verification at an exact SHA.",
    "STALE_SNAPSHOT_REVERIFY": "Re-verify the contradicted snapshot claim before any closure.",
    "REQUALIFY_PENDING": "Requalify at the freeze SHA.",
    "FIX_PENDING_AFTER_PDC": "Deliver the product fix (AFS-W3 task) with regression and audit.",
    "DECISION_PENDING": "No decision record found.",
}


def work_rule(r: Row) -> Row:
    disposition, current = r["disposition"], r["current_head_status"]
    return out(
        f"G09-{disposition}-{current}",
        OPEN,
        "",
        WORK_BY_DISPOSITION[disposition],
        f"disposition {disposition}; cited paths {current} since baseline",
    )


def triage(rows: list[Row]) -> list[Row]:
    s5 = s5_final_dispositions()
    s305 = {x["finding_id"]: x for x in read_jsonl(S3_05)}
    s306 = {x["finding_id"]: x for x in read_jsonl(S3_06)}
    mapped = {
        x["reg_id"]: x
        for x in json.loads(DECISION_MAP.read_text(encoding="utf-8"))["rows"]
        if x["package_status"] == "MAPPED_PUBLISHED_DP_OD"
    }
    texts = decision_texts()
    r4 = {x["reg_id"]: x["rules"]["R4"] for x in read_jsonl(E02)}
    result: list[Row] = []
    for r in rows:
        rid, finding = r["reg_id"], r["origin"]["id"]
        deferred = r["disposition"].startswith("DEFERRED") or r.get("snapshot_currency") == "DEFERRED"
        verdict: Row | None = ROW_RULES.get(rid)
        if r["lifecycle_state"] == "CLOSED":
            verdict = out("G00-CLOSED", "CLOSED", "", "Closed in the register.", r["closure_evidence"])
        if verdict is None and deferred:
            verdict = deferred_rule(r)
        if verdict is None and finding in s5:
            verdict = s5_rule(*s5[finding])
        if verdict is None and finding in s305:
            verdict = s3_05_rule(s305[finding])
        if verdict is None and finding in s306:
            verdict = s3_06_rule(s306[finding], r)
        if verdict is None and r["disposition"] == "DECISION_PENDING" and rid in mapped:
            verdict = mapped_rule(mapped[rid], texts)
        if verdict is None:
            verdict = duplicate_rule(rid, r4.get(rid, {}))
        if verdict is None and r["disposition"] == "ACCEPTED_AS_STATED_RECORD_REQUIRED":
            verdict = acceptance_rule(r)
        if verdict is None:
            verdict = work_rule(r)
        if r["disposition"] == "DECISION_PENDING" and verdict["group"].startswith("G09"):
            verdict = out(
                "G09-DECISION_PENDING-NO-RECORD",
                DECIDE,
                NEW,
                f"Decide the closure condition; recommended: owner {r['owner_ref']} delivers it, no acceptance "
                "without impact classification.",
                verdict["evidence"],
            )
        result.append({"reg_id": rid, **verdict})
    return result


GROUP_RULES = {
    "G00-CLOSED": "lifecycle_state CLOSED; nothing is proposed.",
    "G01-ROW": "Row-specific rule written in ROW_RULES, from the cited decision or source record.",
    "G02-DEFERRED": "disposition DEFERRED_* or snapshot_currency DEFERRED.",
    "G03-S5-NA": "ECS-S5 final disposition is refuted or evidenced no defect.",
    "G03-S5-FIXED": "ECS-S5 final disposition is CLOSED or CORRECTED.",
    "G03-S5-OPERATOR": "ECS-S5 final disposition is blocked on an Operator decision.",
    "G03-S5-OPEN": "ECS-S5 final disposition is open with a named blocker.",
    "G04-S3-05-DOC-DELIVERED": "ECS-S3-05 delivered or corrected the owner document; cited paths exist.",
    "G05-S3-06-DECIDED": "ECS-S3-06 found a recorded settling decision; execution pending.",
    "G05-S3-06-PENDING-G1": "ECS-S3-06 pending: Operator audit basis (D-2).",
    "G05-S3-06-PENDING-G2": "ECS-S3-06 pending: Operator owners, criteria, limitations (D-2).",
    "G05-S3-06-PENDING-G3": "ECS-S3-06 pending: ARCH-FREEZE owner.",
    "G05-S3-06-PENDING-G4": "ECS-S3-06 pending: domain owner.",
    "G06-DECISION-MAPPED": "DECISION_PENDING with a published DP/OD in EDER_DECISION_MAP.json.",
    "G07-DUPLICATE": "E02 R4 duplicate candidate that is not the survivor.",
    "G08-ACCEPT-CLASSIFY-FIRST": "Accepted-as-stated with impact UNKNOWN (register README 4).",
    "G08-ACCEPT-REFUSE": "Accepted-as-stated with impact BLOCKS or severity HIGH/BLOCKER.",
    "G08-ACCEPT-RATE-FIRST": "Accepted-as-stated with severity UNRATED.",
    "G08-ACCEPT-BATCH": "Accepted-as-stated, impact NONE, severity INFO/LOW (EC-14 D3).",
    "G08-ACCEPT-SINGLE-NONE": "Accepted-as-stated, impact NONE, severity MEDIUM.",
    "G08-ACCEPT-SINGLE-CONDITIONS": "Accepted-as-stated, impact CONDITIONS, not HIGH.",
    "G09-DECISION_PENDING-NO-RECORD": "DECISION_PENDING, no record matched.",
}


def group_rule_text(group: str) -> str:
    if group in GROUP_RULES:
        return GROUP_RULES[group]
    disposition, current = group.removeprefix("G09-").rsplit("-", 1)
    return f"No evidence rule matched; disposition {disposition}, cited paths {current}."


def cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def render_report(rows: list[Row], verdicts: list[Row]) -> str:
    groups: dict[str, list[Row]] = {}
    for v in verdicts:
        groups.setdefault(v["group"], []).append(v)
    proposed = Counter(v["proposed"] for v in verdicts)
    flags = Counter(v["operator"] or "none" for v in verdicts)
    partial = [
        r["reg_id"]
        for r in rows
        if "PARTIAL" in " ".join([r["title"], *map(str, r.get("source_evidence_narrative") or [])])
    ]
    debt_refs = [r["reg_id"] for r in rows if any("DEBT" in str(x) for x in r.get("frz_refs") or [])]
    assessed = len(read_jsonl(REGISTER.parent / "partial_inventory.jsonl"))
    digest = hashlib.sha256(REGISTER.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    lines = [
        "# EDER triage proposal (AFS-W2-03 preparation)",
        "",
        "Generated by `triage_eder.py`; do not edit by hand. Specification:",
        "`docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-03).",
        "",
        "**Proposal only.** No register row is edited, closed, accepted or decided; no FRZ status changes. "
        "The item is not complete: it still depends on AFS-W3-14 and AFS-W3-15 for the rows they close, "
        "and PARTIAL, DEFERRED and UNDISPOSED remain open in the register.",
        "",
        f"Register: {len(rows)} rows, LF-normalised sha256 `{digest}`.",
        "",
        "## Proposed dispositions",
        "",
        "| Proposed | Rows |",
        "| --- | ---: |",
        *[f"| {k} | {v} |" for k, v in sorted(proposed.items())],
        "",
        "A `*-CANDIDATE` still needs the register steps of README sections 5 and 6 (reviewer or acceptance "
        "authority, SHA-pinned evidence, independent audit where `needs_independent_audit=yes`). `OPEN-WORK` "
        "means the repository evidence does not support any of FIXED, ACCEPTED-RESIDUAL or N/A today.",
        "",
        f"Operator steps: {flags.get(NEW, 0)} rows need a choice, {flags.get(CONFIRM, 0)} rows need only "
        f"confirmation of an existing record, {flags.get('none', 0)} need none now. List: "
        "`EDER_TRIAGE_OPERATOR_LIST.md`; per row: `EDER_TRIAGE_PROPOSAL.jsonl`.",
        "",
        "## Groups (rules apply in order G00 to G09, first match wins)",
        "",
        "| Group | Rows | Proposed | Rule | Example evidence |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for group in sorted(groups):
        items = groups[group]
        kinds = ", ".join(sorted({v["proposed"] for v in items}))
        example = f"{items[0]['reg_id']}: {items[0]['evidence']}"
        lines.append(f"| {group} | {len(items)} | {kinds} | {cell(group_rule_text(group))} | {cell(example)} |")
    lines += [
        f"| **Total** | **{len(verdicts)}** | | | |",
        "",
        "## PARTIAL expression",
        "",
        "No register field expresses PARTIAL (EDER-F-0182). `enterprise_debt_register/partial_inventory.jsonl` is the "
        f"source read by `eder_freeze_counters.py`: {assessed} of {len(rows)} rows assessed. A row is PARTIAL when its "
        "source states that only part of the obligation is delivered (the Operator may overrule this meaning). The "
        "counter reaches `ESTABLISHED_ZERO` only when every row is listed and none is PARTIAL.",
        "",
        f"{len(partial)} rows mention the word PARTIAL in their title or source narrative: "
        f"{', '.join(partial) or 'none'}. A text match is not an inventory.",
        "",
        "## Task references",
        "",
        f"Rows carrying a FRZ-DEBT reference ({len(debt_refs)}): {', '.join(debt_refs)}.",
        "FRZ-DEBT-02/03 implementation is AFS-W3-15 and FRZ-DEBT-04 is AFS-W3-14 (specification section "
        "3 traceability); no such row is proposed as closed on the strength of those tasks.",
        "DP-37 (PDC scope decisions, every deferral disposed for FRZ-PLG-08 and FRZ-DEBT-05/06) bears on "
        f"G02; DP-51 keeps the deferred entries ({len(groups.get('G02-DEFERRED', []))} rows in G02).",
        "",
        "## Reproduce",
        "",
        "```text",
        "uv run python docs/project/maintainers/qualification/arch_freeze_program/eder_triage/triage_eder.py --check",
        "```",
        "",
    ]
    return "\n".join(lines)


def render_operator_list(rows: list[Row], verdicts: list[Row]) -> str:
    by_id = {r["reg_id"]: r for r in rows}
    needs = [v for v in verdicts if v["operator"]]
    other_pending = [
        v for v in verdicts if not v["operator"] and by_id[v["reg_id"]]["disposition"] == "DECISION_PENDING"
    ]
    lines = [
        "# EDER rows that need an Operator step",
        "",
        "Generated by `triage_eder.py`. Nothing here is decided; every line is a recommendation.",
        "",
        "Cost of deciding nothing: the EDER freeze condition (PARTIAL = 0, DEFERRED = 0, every row disposed) "
        "cannot be met and AFS-W6-11 stays blocked.",
        "",
        "Suggested order: (1) PARTIAL meaning (see `EDER_TRIAGE_REPORT.md`); (2) G02 deferred; "
        "(3) G08 collective batch; (4) G05 G1/G2 packages; (5) single rows.",
        "",
    ]

    def table(items: list[Row]) -> list[str]:
        header = "| Row | Impact / severity | Step | Recommended resolution | Title |"
        block = [header, "| --- | --- | --- | --- | --- |"]
        for v in items:
            r = by_id[v["reg_id"]]
            title = r["title"] if len(r["title"]) <= 90 else r["title"][:87] + "..."
            block.append(
                f"| {v['reg_id']} | {r['frz_arch_freeze_impact']} / {r['severity']} | {v['operator'] or '-'} "
                f"| {cell(v['recommendation'])} | {cell(title)} |"
            )
        return block

    for group in sorted({v["group"] for v in needs}):
        items = [v for v in needs if v["group"] == group]
        lines += [f"## {group} ({len(items)})", "", cell(group_rule_text(group)), "", *table(items), ""]
    lines += [
        f"## DECISION_PENDING rows that need no Operator step ({len(other_pending)})",
        "",
        "Listed so that every DECISION_PENDING row is accounted for.",
        "",
        *table(other_pending),
        "",
    ]
    return "\n".join(lines)


def build() -> dict[str, str]:
    rows = read_jsonl(REGISTER)
    verdicts = triage(rows)
    return {
        "EDER_TRIAGE_PROPOSAL.jsonl": "".join(
            json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n" for v in verdicts
        ),
        "EDER_TRIAGE_REPORT.md": render_report(rows, verdicts),
        "EDER_TRIAGE_OPERATOR_LIST.md": render_operator_list(rows, verdicts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit 1 if a committed output is stale")
    args = parser.parse_args()
    stale: list[str] = []
    for name, content in build().items():
        target = HERE / name
        if args.check:
            current = target.read_text(encoding="utf-8") if target.exists() else None
            if current != content:
                stale.append(name)
        else:
            target.write_text(content, encoding="utf-8", newline="\n")
    if stale:
        print(f"stale: {', '.join(stale)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
