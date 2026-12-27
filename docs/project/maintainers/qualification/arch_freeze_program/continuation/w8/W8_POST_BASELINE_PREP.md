# W8-02 FREEZE evidence bundle and post-freeze ENT baseline

**DRAFT — no outcome claimed.** Refreshed and prepared before the final pin; claims no outcome. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-02 (N1, N2, N12). Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

## FREEZE evidence bundle manifest (at M3)

Paths below are relative to `docs/project/maintainers/qualification/` unless they start with `docs/`, `scripts/` or `tests/`; `P/` = `arch_freeze_program/`. A path given for an old pin is the existing record, not the bundle item at `<M3>`.

| Item | Producing task | Path | SHA it was run at | sha256 |
| --- | --- | --- | --- | --- |
| certifying run record (L1-L3, FULL, clean checkout, FRZ-AUD-10 LIVE, EDER) | AFS-W7-02 | `P/w7_records/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md` (old pin); record at `<M3>`: not determined | open | open |
| ECAP 2.C verdict and executable output | AFS-W7-03 | `P/w7_records/AFS_W7_03_ECAP_2C_VERDICT_RECORD_9D91C812.md` (old pin); record at `<M3>`: not determined | open | open |
| VBN verdicts (7) | AFS-W7-04 | `P/w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD_9D91C812.md`, `AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md` (old pins); record at `<M3>`: not determined | open | open |
| family row verdicts | AFS-W7-05..W7-20 | `P/w7_records/AFS_W7_T4_ROW_VERDICT_INDEX.md` (T4); `AFS_W7_FINAL_PIN_CARRY_FORWARD_PREP.md` (preparation) | open | open |
| coordination record and counter report | AFS-W7-21 | `P/continuation/W7_COORD_ENTRY_LADDER_DRAFT.md` section 1 (draft); record and counter report: not determined | open | open |
| ENTRY record | AFS-W7-22 | `P/continuation/W7_COORD_ENTRY_LADDER_DRAFT.md` section 2 (draft); record: not determined | open | open |
| publication ladder rows | AFS-W7-23 | `ARCH_FREEZE_SHA_LADDER.md` (old pins); drafts in `P/continuation/W7_COORD_ENTRY_LADDER_DRAFT.md` section 3 | open | open |
| PFP-VERIFY record | AFS-W8-01 | `P/continuation/w8/W8_PFP_VERIFY_PREP.md` (preparation); record: not determined | open | open |
| IIAC activation and RB-2 manifest | AFS-W4-02 | `IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G8_2026-12-25.md`, `IIAC_POLICY_ACTIVATION_RECORD.json`, `iiac_evidence/ARCH-FREEZE/RB-2/g8/` (old pins; to be re-bound) | open | open |
| R and FCS records | AFS-W4-03, W4-04 | `P/AFS_W4_03_R_DIFF_RECORD.md`, `P/AFS_W4_04_FCS_T4_RECORD.md` (old pins; to be re-bound) | open | open |
| frozen architecture manifests (`manifests/FINAL_INDEX.json`) | AFS-W3G-05 | `P/manifests/FINAL_INDEX.json` (old pins; to be re-bound) | open | open |
| pre-freeze ENT baseline | AFS-W5-11 | `P/AFS_W5_11_PRE_FREEZE_BASELINE_RECORD.md`, `P/AFS_W5_11_BASELINE_ARCHIVE_RECORD.md` (old pins; to be re-bound) | open | open |

A result produced at another SHA is listed with its original SHA and the independent equivalence confirmation (section 1.8a rule 2).

## Post-freeze ENT baseline

| Field | Value |
| --- | --- |
| location (OD-AF-17 A) | `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`, the only baseline file on the allowlist |
| accepted SHA, digest | open |
| run id | open |
| OD-AF-16b row (baseline promotion and section 16 handoff) | **OPEN** in the register |

Acceptance (spec): bundle digests verify; baseline JSON changed only through the allowlist. This note edits no baseline.
