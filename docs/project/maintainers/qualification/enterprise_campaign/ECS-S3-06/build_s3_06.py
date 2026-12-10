# ruff: noqa: E501, UP031, F601
"""ECS-S3-06 builder and count script (read-only on sources, no decision is taken here).

Run from the repository root:
    python -I docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-06/build_s3_06.py

Reads the W4 accounting rows routed EQO-W4-03 and writes, next to this file:
  ECS_S3_06_DECISIONS.jsonl  (one row per finding, 69 expected)
  ECS_S3_06_SUMMARY.md       (counts computed from the JSONL)
Exits non-zero when a count does not reconcile (69 rows, none missing, none double).
"""

import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[5]
EQO = ROOT / "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure"
ACC = EQO / "runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl"
MATRIX = EQO / "EQO_A_REM_MASTER_FINDING_MATRIX.jsonl"
SPEC = ROOT / "docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md"
BASE_REV = "a3ca484201a870039925a07d756c21c3fc34400a"

Q = "docs/project/maintainers/qualification/"
OD = {
    "OD-REM-02": (
        "Layer-boundary seams: document seams and freeze the allowlist (not automatic debt acceptance; condition C2)",
        "wave 1",
    ),
    "OD-REM-03": (
        "Silent fallbacks: fail closed in PRODUCT/STRICT; code changes after the PDC window (condition C3)",
        "wave 1",
    ),
    "OD-REM-04": (
        "Registers and ownership gaps: one consolidated traceable Enterprise Debt and Exceptions Register plus qualification index (condition C4)",
        "wave 1",
    ),
    "OD-REM-05": (
        "Domains without owner, roadmap stage or FRZ mapping: in ARCH-FREEZE scope until shown otherwise (condition C7)",
        "wave 2",
    ),
    "OD-REM-06": (
        "Open FRZ criteria and Path B: per-row classification, architecture vs live (condition C8)",
        "wave 2",
    ),
    "OD-REM-07": (
        "FRZ-AUD-10 and IIAC/ticket validators: target live enforcement and hardened validators by a separate controlled plan (condition C9)",
        "wave 2",
    ),
    "DP-54": (
        "Standalone ECAP executable is required; owner proposed ARCH-FREEZE, ticket T-IGX-052-E; row stays open until the executable exists",
        "register row DP-54",
    ),
}
OD_PATH = {
    "OD-REM-": Q + "eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md",
    "DP-54": Q + "ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md",
}
OD_REV = {
    "OD-REM-": "0685852d44a64f8c2f523136515df25cb63bd0ca",
    "DP-54": "dbf551e5c3b59e3e59df58492442a30dc16356b0",
}
# finding suffix -> decision id; only findings named by ID (or by the explicit range A0-001..006) count as decided
DECIDED = {}
for f in ("A3-016", "A4-016", "A8-003"):
    DECIDED["EQOA-" + f] = "OD-REM-02"
for f in ("A4-009", "A4-017", "A4-019", "A4-024", "A4-030", "A4-032", "A4-035", "A4-036"):
    DECIDED["EQOA-" + f] = "OD-REM-03"
for f in ("A0-001", "A0-002", "A0-003", "A0-004", "A0-005", "A0-006"):
    DECIDED["EQOA-" + f] = "OD-REM-04"
for f in ("A8-004", "A8-013", "A8-021", "A4-012", "A4-013"):
    DECIDED["EQOA-" + f] = "OD-REM-05"
for f in ("A3-022", "A3-025", "A3-008", "A3-010", "A7-019"):
    DECIDED["EQOA-" + f] = "OD-REM-06"
for f in ("A2-037", "A2-038", "A6-002", "A6-006"):
    DECIDED["EQOA-" + f] = "OD-REM-07"

CONSEQUENCE_ROUTE = {
    "OD-REM-02": "execution in the owner program (seam allowlist freeze, assessed per C2); no ECS task is named for it in Appendix A.5: ECS-S3-09 to route",
    "OD-REM-03": "code fix after the PDC window, red-first, fail closed in PRODUCT/STRICT (C3); no ECS task is named for it in Appendix A.5: ECS-S3-09 to route",
    "OD-REM-04": "EDER register (enterprise_debt_register/register.jsonl) is the consolidated register: rows handled by ECS-S3-10..ECS-S3-15",
    "OD-REM-05": "assignment of each domain to an existing owner inside ARCH-FREEZE scope (C7); ARCH-FREEZE owner program executes; ECS-S3-09 to route",
    "OD-REM-06": "per-row architecture/live classification by the ARCH-FREEZE owner program (C8); ECS-S3-09 to route",
    "OD-REM-07": "separate controlled activation plan and validator hardening (C9); live branch settings stay D-5; ECS-S3-09 to route",
    "DP-54": "ECAP executable built under T-IGX-052-E (owner ARCH-FREEZE); until it exists no text may claim it",
}

# pending findings: (group, deciding authority, decision needed)
OPD2A = "G1-OPERATOR-D2-AUDIT-BASIS"
OPD2B = "G2-OPERATOR-D2-LIMITATION-OWNER"
AFO = "G3-ARCH-FREEZE-OWNER"
DOM = "G4-DOMAIN-OWNER"
PENDING = {
    "EQOA-A1-018": (
        OPD2A,
        "Operator / DIST-SCALE-X stage owner",
        "Independent audit outcome or explicit Operator waiver for DIST-SCALE-X; align SCENARIO-GATE wording",
    ),
    "EQOA-A2-008": (
        OPD2A,
        "Operator",
        "Audit basis per stage for the batch (supply reports/digests or ratify as Operator-only historical acceptance)",
    ),
    "EQOA-A2-020": (
        OPD2A,
        "Operator (ARCH-FREEZE owner supplies records)",
        "TRACE-X, CERT and P6 acceptance: cite audit records or record as operator-only/delegated",
    ),
    "EQOA-A2-034": (OPD2A, "Operator", "Ruling on MCP-SERVER-X conditions C5 and C8 (accept or void)"),
    "EQOA-A2-040": (OPD2A, "Operator", "Settle G-SKILL; archive or restate PRE-ENT W6 cross-audit log as E1"),
    "EQOA-A2-041": (
        OPD2A,
        "Operator (roadmap owner cites artifacts)",
        "Audit basis of 11 historical closures: cite artifacts or record scoped acceptance",
    ),
    "EQOA-A2-048": (
        OPD2A,
        "Operator (parent decides)",
        "Whether a historical-acceptance basis statement is needed for ARCH-FREEZE entry",
    ),
    "EQOA-A2-050": (
        OPD2A,
        "Operator (ratification) / owner supplies records",
        "Independent acceptance of CONFIG-X, COMPAT-X, TENANT-X: attach audit records or ratify the historical acceptance",
    ),
    "EQOA-A7-017": (OPD2A, "Operator", "Confirm or re-sign the seven HIST open-decision answers; mark superseded rows"),
    "EQOA-A7-025": (
        OPD2A,
        "Operator",
        "Re-affirm delegated QUAL-X/SKILL-X/route/SSOT decisions in a repo-tracked signature or publish the delegation record",
    ),
    "EQOA-A4-043": (
        OPD2A,
        "Operator",
        "Whether LKW proof receipts may be cited as certification evidence before provenance fields exist",
    ),
    "EQOA-A2-022": (
        OPD2A,
        "Operator / ARCH-FREEZE owner",
        "Which wording governs PROD-Q closure (amend roadmap 2.0.3 and L499 or revert the checkbox)",
    ),
    "EQOA-A1-011": (
        OPD2B,
        "Operator (D-2 accepted limitation) / ARCH-FREEZE owner stage",
        "Owner stage and closing evidence path for the live Redis idempotency-ledger matrix, or scoped Operator acceptance",
    ),
    "EQOA-A3-007": (
        OPD2B,
        "Operator (D-5 / D-2) with ARCH-FREEZE",
        "At freeze: must OPEN-BP-01 be live or may it remain compensating",
    ),
    "EQOA-A5-009": (
        OPD2B,
        "DIST-SCALE-X owner / Operator (D-2)",
        "Mark envelopes pre-D7 in the freeze packet or re-run the P5/P6 batch",
    ),
    "EQOA-A7-008": (
        OPD2B,
        "Operator / EBH-7 owner",
        "Closure criterion and owner decision per open EBH-7 gap, or accepted limitation",
    ),
    "EQOA-A7-010": (OPD2B, "EBH-7 / DUP-X owners", "Receiving owner/record per deferred EBH-7 obligation"),
    "EQOA-A7-014": (
        OPD2B,
        "PDC-X owner / Operator (D-2)",
        "Per-row re-verdict of 43 open PDC gap rows: close or Operator-accepted exception with owner and reopen condition",
    ),
    "EQOA-A7-015": (
        OPD2B,
        "Operator",
        "Named owner stage and reopen condition for exception-terminated deferral chains; re-rate F-D7-20",
    ),
    "EQOA-A7-018": (
        OPD2B,
        "ARCH-FREEZE owner / Operator (D-2)",
        "Reassign queued HIST work to an open owner or record accepted limitation",
    ),
    "EQOA-A7-023": (
        OPD2B,
        "ARCH-FREEZE owner / Operator (D-2)",
        "Owner and ticket id, or accepted-limitation record, per ownerless open entry",
    ),
    "EQOA-A7-027": (
        OPD2B,
        "Operator",
        "Approve or reject OD-EBH5-05; owner and exit condition for F02-14; confirm no open Class C items",
    ),
    "EQOA-A7-036": (
        OPD2B,
        "Roadmap owner / PDC-X",
        "Confirm each long carry-forward chain ends at an owning stage (PDC-X D7 drain-seam chain R014)",
    ),
    "EQOA-A8-012": (
        OPD2B,
        "PROOF_RECEIPTS owner",
        "Tenant/retention/failure ownership for the proof store, or out-of-tenant-scope declaration",
    ),
    "EQOA-A8-014": (OPD2B, "A4 owner / Operator", "Add concerns or document satellite domains"),
    "EQOA-A8-017": (
        OPD2B,
        "PDC-X D8 owner",
        "Track ARTIFACT_LIFECYCLE reopen conditions in PDC-X; refresh status line",
    ),
    "EQOA-A8-022": (
        OPD2B,
        "MCP-SERVER-X owner / PROD-Q",
        "Carry R-P8-01 and R-P7-04/06 into the ARCH-FREEZE handoff as explicit conditions",
    ),
    "EQOA-A2-004": (
        AFO,
        "HIST campaign / TOOL-LIFE-X owner",
        "Publish, abandon or supersede HELD fix 030-C and test reconciliations; record in the HIST registry",
    ),
    "EQOA-A2-042": (
        AFO,
        "ARCH-FREEZE (HARNESS program)",
        "HARNESS-W4: supply the acceptance artifact or align record and roadmap to one status",
    ),
    "EQOA-A3-014": (
        AFO,
        "COMPAT-X / STATE-X / PDC-X D8 owners",
        "Independent review of re-pinned closed-world counters and classifications at ARCH-FREEZE",
    ),
    "EQOA-A3-026": (
        AFO,
        "ARCH-FREEZE B7 (T-B7-PROMOTE-BND)",
        "Downgrade FRZ-BND-05 to QUALIFICATION_GAP or add a composition-ownership gate",
    ),
    "EQOA-A5-001": (
        AFO,
        "Integrations owner / ARCH-FREEZE",
        "Narrow the EBH-3 claim to the platform tree or extend the gate scan root",
    ),
    "EQOA-A5-006": (AFO, "ARCH-FREEZE", "Per-stage gate-files and enforcement-files list in closure rows"),
    "EQOA-A8-002": (
        AFO,
        "ARCH-FREEZE",
        "Mark domain-hub certification statements historical or scoped, naming the closing stage",
    ),
    "EQOA-A4-046": (AFO, "ARCH-FREEZE", "Canonical architecture owner doc for vendor/backend replaceability"),
    "EQOA-A4-011": (
        DOM,
        "Platform Foundation domain owner / ARCH-FREEZE",
        "Close TL-FIX-A with an executable classifier or state in the owner doc what EBH-3/4 certified; one layer-boundary owner",
    ),
    "EQOA-A4-002": (
        DOM,
        "SKILL-X / durability owner",
        "Derive is_durable from backing-store capability and add a negative test",
    ),
    "EQOA-A6-001": (
        DOM,
        "ENT-AUDIT-X owner",
        "Settled in effect by the linked A6-002/A6-006 decisions (OD-REM-07); owner confirms and closes",
    ),
}

GROUPS = {
    OPD2A: dict(
        label="Operator (D-2): audit basis and ratification of historical acceptances",
        governing="OD-REM-01 (condition C1: Operator acceptance does not replace technical evidence; honest labels, re-audit where a mandatory criterion needs it); no finding here is named by an OD, so the decision is still owed",
        options=[
            "A: record scoped Operator-only historical acceptance with an honest (non-independent) label; re-audit only where a mandatory criterion needs it",
            "B: owner supplies the missing audit artifacts (report, auditor/session, digest) per stage",
            "C: void or reopen the closure",
        ],
        recommendation="A for stages without artifacts, B where artifacts exist; never an unscoped independence claim",
        consequence="A: label corrections in owner docs and debt register rows (ECS-S3-05/12/14); B: artifacts cited; C: stage returns to requalification (ECS-S3-07). A new accepted limitation is D-2.",
    ),
    OPD2B: dict(
        label="Operator (D-2): owners, closure criteria and accepted limitations for open or deferred items",
        governing="OD-REM-04 (consolidated register, condition C4) for the register home only; the per-item owner or limitation is not decided",
        options=[
            "A: name owner stage, closure criterion and reopen condition and deliver",
            "B: Operator-accepted limitation with owner and reopen condition (D-2)",
            "C: reassign to an open owner or supersede",
        ],
        recommendation="A or C wherever an open owner exists; B only with owner and reopen condition (condition C8: no deferral to obtain a positive verdict)",
        consequence="debt register rows get owner, closure condition and impact (ECS-S3-12/14/15); a B choice adds an exception and needs D-2 per item.",
    ),
    AFO: dict(
        label="ARCH-FREEZE deciding authority and owning programs (not Operator-reserved unless an exception results)",
        governing="OD-REM-05/06 and OD-AF-M002 give scope direction; the per-item owner choice is open",
        options=[
            "A: correct the owner document or record to the actual state",
            "B: deliver the missing artifact or gate",
            "C: record a scoped exclusion (D-2 if it is an accepted limitation)",
        ],
        recommendation="A, or B where the finding states a required gate; C only via D-2",
        consequence="owner doc or gate change lands before G2 on held paths (I-6) or via ARCH-FREEZE invalidation; disposition recorded by ECS-S3-09.",
    ),
    DOM: dict(
        label="Domain owner programs",
        governing="OD-REM-02/03 (seams, fail closed) frame the direction where the finding is a boundary or fallback; not named for these IDs",
        options=[
            "A: fix or document per the finding's required action",
            "B: record explicit policy or harness-only scope",
            "C: scoped limitation (D-2)",
        ],
        recommendation="A (source-proposed action)",
        consequence="change in the owner's mechanism, red-first (Q3), tier rules (I-2); disposition recorded by ECS-S3-09.",
    ),
}


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def spec_ids():
    for line in SPEC.read_text(encoding="utf-8").splitlines():
        if line.startswith("| ECS-S3-06 | EQO-W4-03 / EC-09 | 69 |"):
            return [x.strip() for x in line.split("|")[4].split(",")]
    sys.exit("spec row for ECS-S3-06 not found")


def main():
    acc = [r for r in load(ACC) if r["assigned_task_id"] == "EQO-W4-03"]
    ids = [r["finding_id"] for r in acc]
    expected = spec_ids()
    errors = []
    if len(ids) != len(set(ids)):
        errors.append("double rows in accounting")
    if sorted(ids) != sorted(expected):
        errors.append(
            "accounting set differs from Appendix A.5 list: missing %s extra %s"
            % (sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected)))
        )
    matrix_ids = {r["original_id"] for r in load(MATRIX)}
    if not set(ids) <= matrix_ids:
        errors.append("ids absent from matrix")
    if set(DECIDED) & set(PENDING):
        errors.append("decided and pending overlap")
    if set(DECIDED) | set(PENDING) != set(ids):
        errors.append(
            "unclassified: %s; unknown: %s"
            % (sorted(set(ids) - set(DECIDED) - set(PENDING)), sorted((set(DECIDED) | set(PENDING)) - set(ids)))
        )
    if errors:
        sys.exit("COUNT FAILURE: " + "; ".join(errors))

    rows = []
    for r in sorted(acc, key=lambda x: x["finding_id"]):
        fid = r["finding_id"]
        src_action = r["exact_blocker"].split(": ", 1)[-1]
        row = {
            "finding_id": fid,
            "severity": r["severity"],
            "title": r["title"],
            "source_owner": r["owner"],
            "gap_class": "G-DEC",
            "source_status": r["status"],
            "base_revision": BASE_REV,
        }
        if fid in DECIDED:
            did = DECIDED[fid]
            if fid == "EQOA-A0-006":
                did_list = ["OD-REM-04", "DP-54"]
            else:
                did_list = [did]
            refs = []
            for d in did_list:
                key = "OD-REM-" if d.startswith("OD-REM-") else d
                refs.append(
                    {
                        "decision": d,
                        "path": OD_PATH[key],
                        "revision": OD_REV[key],
                        "accepted": OD[d][0] if d in OD else "",
                    }
                )
            row.update(
                {
                    "decision_status": "DECIDED_RECORDED",
                    "deciding_authority": "Operator (decision recorded as the orchestrator's transcription of the Operator's chat decision; unsigned; the record states the Operator may correct it)",
                    "group": "DECIDED",
                    "decision_refs": refs,
                    "decision_package": {
                        "finding": r["title"],
                        "options": ["the option accepted in the recorded decision (see decision_refs.accepted)"],
                        "recommendation": "accepted as recommended by the Operator per the cited record",
                        "consequence": CONSEQUENCE_ROUTE[did_list[-1] if fid == "EQOA-A0-006" else did],
                    },
                    "resulting_disposition": "SETTLING_OWNER_DECISION",
                    "exact_blocker": None,
                    "consequence_execution": "NOT_YET_EXECUTED: "
                    + CONSEQUENCE_ROUTE[did_list[-1] if fid == "EQOA-A0-006" else did],
                }
            )
        else:
            grp, auth, need = PENDING[fid]
            g = GROUPS[grp]
            row.update(
                {
                    "decision_status": "PENDING_DECISION",
                    "deciding_authority": auth,
                    "group": grp,
                    "decision_refs": [],
                    "decision_package": {
                        "finding": r["title"],
                        "decision_needed": need,
                        "options": g["options"],
                        "recommendation": g["recommendation"] + "; source-proposed action: " + src_action,
                        "consequence": g["consequence"],
                        "governing_recorded_direction": g["governing"],
                    },
                    "resulting_disposition": "EXACT_BLOCKER",
                    "exact_blocker": "Missing input: recorded decision of %s on: %s. Owner: %s. Revision: %s (no settling record found for %s). Unblocks: decision record per C-DEC, then disposition by ECS-S3-09."
                    % (auth, need, auth, BASE_REV, fid),
                    "consequence_execution": "NOT_STARTED",
                }
            )
        rows.append(row)

    out = HERE / "ECS_S3_06_DECISIONS.jsonl"
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")

    # recompute counts from the written file
    back = load(out)
    assert len(back) == 69 and len({x["finding_id"] for x in back}) == 69
    st = collections.Counter(x["decision_status"] for x in back)
    grp = collections.Counter(x["group"] for x in back)
    dd = collections.Counter(x["decision_refs"][0]["decision"] for x in back if x["decision_refs"])
    sev = collections.Counter(x["severity"] for x in back)

    L = []
    L.append("# ECS-S3-06 owner decisions: summary\n")
    L.append(
        "Generated by `build_s3_06.py` from `ECS_S3_06_DECISIONS.jsonl` (base revision `%s`). No decision is taken by this record (I-8).\n"
        % BASE_REV
    )
    L.append("## Counts (computed)\n")
    L.append(
        "- Findings: %d, none missing, none double (reconciled to Appendix A.5 and the W4 accounting)." % len(back)
    )
    L.append(
        "- Already decided (recorded settling decision found): %d. Disposition SETTLING_OWNER_DECISION."
        % st["DECIDED_RECORDED"]
    )
    L.append("- Pending a decision by its authority (exact blocker recorded): %d." % st["PENDING_DECISION"])
    L.append(
        "- Pending by group: " + "; ".join("%s = %d" % (k, v) for k, v in sorted(grp.items()) if k != "DECIDED") + "."
    )
    L.append(
        "- Decided by record: "
        + ", ".join("%s = %d" % (k, v) for k, v in sorted(dd.items()))
        + " (A0-006 also under DP-54)."
    )
    L.append("- Severity of all 69: " + ", ".join("%s = %d" % (k, v) for k, v in sorted(sev.items())) + ".\n")
    L.append("## Caveats on the decided rows\n")
    L.append(
        "- The recorded decisions are the orchestrator's transcription of the Operator's chat decisions of 2026-11-16 (`%seqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md`, rev `0685852d4`), unsigned; the record itself says nothing in it closes a finding. They settle direction; execution of each consequence is not done and no ECS task other than ECS-S3-10..15 (register) is named for it in Appendix A.5. ECS-S3-09 must route them."
        % Q
    )
    L.append(
        "- Only findings named by ID (or the stated range A0-001..006) count as decided. The wildcard `A7-*` of OD-REM-04 and the topic of OD-REM-01 (independent-audit claims) do not name these findings, so they were not counted as settling."
    )
    L.append(
        "- A0-006 is also covered by DP-54 (`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`, rev `dbf551e5c`): executable required, still unbuilt.\n"
    )
    L.append("## Decisions the Operator must take (relay in one message)\n")
    for key in (OPD2A, OPD2B):
        g = GROUPS[key]
        members = [x for x in back if x["group"] == key]
        L.append("### %s: %d findings\n" % (g["label"], len(members)))
        L.append("- Findings: " + ", ".join(x["finding_id"].replace("EQOA-", "") for x in members))
        L.append("- Options: " + " | ".join(g["options"]))
        L.append("- Recommendation: " + g["recommendation"])
        L.append("- Consequence: " + g["consequence"] + "\n")
    L.append("## Decisions owned by programs (no Operator action unless an exception results)\n")
    for key in (AFO, DOM):
        g = GROUPS[key]
        members = [x for x in back if x["group"] == key]
        L.append("### %s: %d findings\n" % (g["label"], len(members)))
        L.append("- Findings: " + ", ".join(x["finding_id"].replace("EQOA-", "") for x in members))
        L.append("- Recommendation: " + g["recommendation"] + "\n")
    L.append(
        "## Per-finding detail\n\nEach row of `ECS_S3_06_DECISIONS.jsonl` carries authority, decision package (options, recommendation, consequence), decision reference with path and revision where decided, resulting disposition, and the exact blocker where pending."
    )
    (HERE / "ECS_S3_06_SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(
        "OK rows=%d decided=%d pending=%d groups=%s"
        % (len(back), st["DECIDED_RECORDED"], st["PENDING_DECISION"], dict(grp))
    )


main()
