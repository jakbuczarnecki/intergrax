# W8-02 FREEZE evidence bundle and post-freeze ENT baseline

**DRAFT — no outcome claimed.** SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-02 (N1, N2, N12). Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

## FREEZE evidence bundle manifest (at M3)

| Item | Producing task | Path | SHA it was run at | sha256 |
| --- | --- | --- | --- | --- |
| certifying run record (L1-L3, FULL, clean checkout, FRZ-AUD-10 LIVE, EDER) | AFS-W7-02 | open | open | open |
| ECAP 2.C verdict and executable output | AFS-W7-03 | open | open | open |
| VBN verdicts (7) | AFS-W7-04 | open | open | open |
| family row verdicts | AFS-W7-05..W7-20 | open | open | open |
| coordination record and counter report | AFS-W7-21 | open | open | open |
| ENTRY record | AFS-W7-22 | open | open | open |
| publication ladder rows | AFS-W7-23 | open | open | open |
| PFP-VERIFY record | AFS-W8-01 | open | open | open |
| IIAC activation and RB-2 manifest | AFS-W4-02 | open | open | open |
| R and FCS records | AFS-W4-03, W4-04 | open | open | open |
| frozen architecture manifests (`manifests/FINAL_INDEX.json`) | AFS-W3G-05 | open | open | open |
| pre-freeze ENT baseline | AFS-W5-11 | open | open | open |

A result produced at another SHA is listed with its original SHA and the independent equivalence confirmation (section 1.8a rule 2).

## Post-freeze ENT baseline

| Field | Value |
| --- | --- |
| location (OD-AF-17 A) | `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`, the only baseline file on the allowlist |
| accepted SHA, digest | open |
| run id | open |
| OD-AF-16b row (baseline promotion and section 16 handoff) | **OPEN** in the register |

Acceptance (spec): bundle digests verify; baseline JSON changed only through the allowlist. This note edits no baseline.
