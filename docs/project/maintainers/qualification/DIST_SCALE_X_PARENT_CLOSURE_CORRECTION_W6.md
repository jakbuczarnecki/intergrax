# DIST-SCALE-X - Parent Closure Correction Record (W6, DFC-W6-03-4)

| Field | Value |
| --- | --- |
| **Date** | 2026-12-18 |
| **Corrects** | [DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md](DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md) (section 0 and section 2) |
| **Authority** | Ratified ruling R-W6-03-DSX in `arch_freeze_program/w6_audits/OPERATOR_DELEGATED_RULINGS_2026-12-17_W6.md` (merged in #2167, ratified by the Operator 2026-12-18) |
| **Requirement** | Addendum A1.2 of `arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md`, "What remains for CLOSED", item 1 |
| **Findings cited** | ECS-S5-34 F1 (WL-7 manifest environment mismatch) and F2 (the 1 h loop was single-tenant and single-thread, not the locked WL-7 workload); W6-03 independent verdict (row table) |
| **Specification** | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` |

## 1. Purpose and limits

R-W6-03-DSX narrows the DIST-SCALE-X freeze claim to the ceiling the independent audit accepted (PostgreSQL-only native runs, out of the locked profile). The parent closure reconciliation still reads rows 11 and 16 as PASS (SCOPED) on the 1 h run that ECS-S5-34 found invalid (F1, F2). This record restates the dispositions so the family's own closure record does not state more than the narrowed claim.

This record claims no new run, no new evidence and no PASS beyond the independent audit. It does not say the WL-7 1 h evidence is valid; the audit found it invalid and that finding stands. Where this record and section 2 of the reconciliation differ, this record controls.

## 2. Corrected 16-row matrix

| Row | Invariant | Reconciliation status (superseded) | Corrected disposition (W6) | In the DIST-SCALE-X claim |
| --- | --- | --- | --- | --- |
| 1 | WL-1..7 specs; WL-7 soak harness | PASS (SCOPED) | **NOT PROVEN** (WL-7 harness of the closure run was not the locked workload, F2; corrected harness never run physically) | Excluded |
| 2 | Adapters MB-1..5 | ALREADY PROVEN | **NOT PROVEN** (RabbitMQ / Celery / HTTP targets outside the ceiling) | Excluded |
| 3 | Multi-worker N>=2 | ALREADY PROVEN | **SCOPED (out of profile)** (native PostgreSQL runs only) | Inside |
| 4 | Overload | ALREADY PROVEN | **NOT PROVEN** (not in the accepted ceiling) | Excluded |
| 5 | Retry storm WL-6 | ALREADY PROVEN | **NOT PROVEN** (RabbitMQ target outside the ceiling; J-02/J-07 reuse stale) | Excluded |
| 6 | Hot key WL-3 | ALREADY PROVEN | **SCOPED (out of profile)** | Inside |
| 7 | Crash / restart | ALREADY PROVEN | **SCOPED (out of profile)** (P4 G/H native runs) | Inside |
| 8 | Partial failure | PASS | **NOT PROVEN** (P4 F half without manifest; P5 I manifests local only) | Excluded |
| 9 | Tenant stress WL-2 | ALREADY PROVEN | **SCOPED (out of profile)** | Inside |
| 10 | Resource exhaustion L | PASS | **NOT PROVEN** (`p5_resource_exhaustion.py` needs RabbitMQ; not run) | Excluded |
| 11 | Soak M WL-7 | PASS (SCOPED), 1 h `wl07-soak-c8e86ebef60e` | **NOT PROVEN** (F1, F2; covers WL-7 at any duration and the 14400 s soak) | Excluded |
| 12 | Chaos N | PASS | **NOT PROVEN** (Docker / RabbitMQ chaos targets not run) | Excluded |
| 13 | Zero invariant violations | PASS | **SCOPED**, limited to the runs inside the ceiling | Inside, limited to those runs |
| 14 | Capacity envelope | PASS (ENVELOPE_ONLY) | **Documentary only**; limited to the narrowed ceiling; rests on rows 2-12, no claim rests on it | Not evidence |
| 15 | Failure envelope | PASS (ENVELOPE_ONLY) | **Documentary only**; limited to the narrowed ceiling; rests on rows 2-12, no claim rests on it | Not evidence |
| 16 | Blockers = 0 | PASS (SCOPED) | **NOT PROVEN** (consistent with row 11 only if row 11 holds; it does not) | Excluded |

Rows 11 and 16 are NOT PROVEN and excluded from the DIST-SCALE-X claim, not claimed as passed (ECS-S5-34 F1/F2; W6-03 verdict). The "PASS (SCOPED)" dispositions of rows 11 and 16, the "PASS" and "ALREADY PROVEN" dispositions of rows 1, 2, 4, 5, 8, 10, 12, and the "PASS (ENVELOPE_ONLY)" of rows 14 and 15 in section 2 of the reconciliation are superseded by the table above. The envelope documents (P7 capacity and failure) are valid only as documents bounded by the narrowed ceiling.

## 3. Items kept open, unchanged

- **DFC-W6-03-3** (MEDIUM, evidence): all five dimension J reuse entries are stale; dimension J has no current evidence. It supports no row inside the claim. Open.
- **Harness drift note:** the DIST-SCALE-X harness drift after V2 (11 commits) was not independently reviewed; the claim rests on the committed evidence at its own SHAs. Open.
- **DFC-W6-03-4** itself is addressed by this record but is closed only by the auditor check named in addendum A1.2, "What remains for CLOSED", item 2.

## 4. Non-claims

No new physical run. No PASS beyond the independent audit. No claim on WL-7 at any duration, including 3600 s and 14400 s. No change to the parent status label, roadmap, FRZ rows or IIAC records by this record; the status change to DIST-SCALE-X is made only by the independent auditor after checking this record.
