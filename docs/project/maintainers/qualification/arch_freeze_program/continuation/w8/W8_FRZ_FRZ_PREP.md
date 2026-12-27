# W8-04 FRZ-FRZ admission dossier skeleton

**DRAFT — no outcome claimed.** Refreshed and prepared before the final pin; claims no outcome. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-04 and Part IV (N1-N12). Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

The dossier references every N1-N12 evidence item. It admits nothing. Paths below are relative to `docs/project/maintainers/qualification/` unless they start with `docs/`, `scripts/` or `tests/`; `P/` = `arch_freeze_program/`.

| N | Condition (short) | Evidence to reference | Reference | State |
| --- | --- | --- | --- | --- |
| N1 | ladder records complete (AUDIT_BASELINE_2, G2, R, FCS, M3, AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION, RB-2 phases, pre/post-freeze ENT baselines; FORMAL_CLOSURE_PUBLICATION follows) | `ARCH_FREEZE_SHA_LADDER.md`; ladder check output | `ARCH_FREEZE_SHA_LADDER.md` (at old pins, to be re-bound) | open |
| N2 | ancestry; `git diff G2 R` docs only; held paths at FCS and product tree at M3 equal G2; identity violations empty; baseline JSON only through OD-AF-17 A | R and FCS records; held-path verifier output | `P/AFS_W4_03_R_DIFF_RECORD.md`, `P/AFS_W4_04_FCS_T4_RECORD.md`, `P/AFS_W6_09_TREE_IDENTITY_PROBE.md` (at old pins, to be re-bound); redo at the new pins | open |
| N3 | predecessors CLOSED with RM@499 independence (SKILL-X, TOOL-LIFE-X, DIST-SCALE-X, EBH-7, ROADMAP-REPLAY-X, DUP-X, EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X) | AFS-W6 verdicts (`w6_audits/`) | `P/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md`, `EBH_7_B6_T4_VERDICT_RECORD.md` (at old pins, to be re-bound) | open |
| N4 | architecture-scoped OPEN = 0, BLOCKED = 0; TEN PASS; only X-1 OPEN; 225/26 | counter report | `P/w7_records/AFS_W7_T4_ROW_VERDICT_INDEX.md` (at old pins, to be re-bound); `scripts/governance/arch_freeze_counters.py` | open |
| N5 | VBN 2.1-2.7 and SQLite annex, 7 verdicts at M3 | AFS-W7-04 | `P/w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md`, `AFS_W7_04_PT_VBN_VERDICT_RECORD_9D91C812.md`, `ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md` (at old pins, to be re-bound) | open |
| N6 | ECAP 2.C PASS at M3; FREEZE exit 0; BLOCKER, unclassified, expired debt = 0 | AFS-W7-02, W7-03 | `P/w7_records/AFS_W7_03_ECAP_2C_VERDICT_RECORD_9D91C812.md`, `AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md`, `AFS_W7_02_B6_M3_VERDICT_RECORD.md` (at old pins, to be re-bound) | open |
| N7 | EDER frozen; residual qualification accepted | EDER records; AFS-W7-10 | `P/w7_records/AFS_W7_10_EDER_CLOSURE_AT_M3.md`, `AFS_W7_10_EXCEPTION_CONFIRMATION_M3.md`, `ARCH_FREEZE_EDER_FREEZE_PREP.md` (at old pins, to be re-bound) | open |
| N8 | manifests frozen and drift-gated | `manifests/FINAL_INDEX.json`; drift check output | `P/manifests/FINAL_INDEX.json` (at old pins, to be re-bound) | open |
| N9 | IIAC IN_FORCE bound to G2; validators exit 0; `_CLOSURE` lint clean | activation record; verifier output | `IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G8_2026-12-25.md`, `IIAC_POLICY_ACTIVATION_RECORD.json` (at old pins, to be re-bound); a new PT-Q02 and RB-2 are needed for `<G2>` | open |
| N10 | required checks LIVE on `main`, negative and positive trials, PT-AUD-ENFA PASS | AFS-W4E records | `AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md`, `AFS_W2_11_ENFORCEMENT_PROBE_RECORD.md`, `AFS_W2_11_INDEPENDENT_AUDIT_RECORD.md` | open |
| N11 | post-freeze policy active and verified | PFP-VERIFY record | `AFS_W5_07_PFP_ACTIVATION_RECORD.md`; PFP-VERIFY record not yet written | open |
| N12 | OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b recorded | decision register rows | `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (all three OPEN when this file was refreshed) | open |

Rows of the FRZ-FRZ family and their statuses are read from the checklist at the admission SHA; when this file was refreshed 12 read OPEN and 1 PASS — SCOPED (re-read at the admission SHA).
