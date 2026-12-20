# EBH-5 — Operator Decision Register

**EDER label:** `SNAPSHOT_AS_OF_258bbf6abb6fdbb92ef0185d058527fbb1e47f04`

> **Currency note (EQO-A remediation, as of 2026-11-16).** The rows are unchanged. At `258bbf6abb6fdbb92ef0185d058527fbb1e47f04` EBH-5 parent closure is recorded in this register (OD-EBH5-07 and OD-EBH5-08, rows L14-L15). Three rows are not closed or waived by that record and keep the status written in them: `OD-EBH5-03` (L7, OPEN, default deferred), `OD-EBH5-05` (L12, RECOMMENDED) and `OD-EBH5-06` (L13, TRACKED DEBT, FRZ-RPL-04 global only). This note takes no disposition for them. Line references (L<n>) are to the files at that SHA, before this note was added.

| ID | Decision | Status | Blocks |
| --- | --- | --- | --- |
| OD-EBH5-01 | Authorize EBH-5 implementation wave (`production delta > 0`) | **WAVE COMPLETE** @ publication commit | Formal roadmap **READY FOR AUDIT** |
| OD-EBH5-02 | Approve SAC-EBH-5-v1 freeze | **APPROVED 2026-10-28** — `OPERATOR APPROVED — EBH-5 SAC FREEZE` | — (SAC **FROZEN**) |
| OD-EBH5-03 | Allow L4 physical/live vendor tests | **OPEN** (default: deferred) | Optional QUALIFIED rows needing live brokers |
| OD-EBH5-04 | Runtime SQLite extensibility vs FIXED ratification | **APPROVED 2026-10-28** (see sub-rows) | Parent resolved by sub-rows OD-EBH5-04-A/B/C (L9-L11) |
| OD-EBH5-04-A | Runtime SQLite persistence bundle (scoped FIXED) | **APPROVED 2026-10-28** — `OPERATOR APPROVED — OD-EBH5-04 RUNTIME SQLITE FIXED SUBSTRATE (SCOPED)` | Scope: `runtime-sqlite-persistence-bundle`; single-node/profile constraints preserved |
| OD-EBH5-04-B | Lab adaptive SQLite (lab-only FIXED) | **APPROVED 2026-10-28** — `OPERATOR APPROVED — OD-EBH5-04 LAB ADAPTIVE SQLITE FIXED SUBSTRATE (LAB ONLY)` | Scope: `lab-adaptive-sqlite`; H_REFERENCE / not production-effective default |
| OD-EBH5-04-C | Single-node profile v1 SQLite triad | **RATIFIED — SCOPED PROD-Q** (unchanged; prior qualification; ratification record: `EBH_5_ALLOWED_FIXED_SUBSTRATE_DECISIONS.md@87fe8016e:14`; nothing changed by this row) | `platform.single_node_profile_v1.sqlite_triad` |
| OD-EBH5-05 | Accept DIST-SCALE historical vendor proofs @ scoped SHA | **RECOMMENDED** | message_bus L3 deferral |
| OD-EBH5-06 | PROD-Q F02-14 isinstance debt disposition | **TRACKED DEBT** (disposition note: Superseded by OD-AF-26 R5 (2026-12-19, PR #2206) and OD-AF-35 O8 (2026-12-20): promise withdrawn as fixed/internal; not tracked debt.) | FRZ-RPL-04 global only |
| OD-EBH5-07 | Independent auditor + Protocol 03 | **CLOSED — INDEPENDENT AUDIT PASS (SCOPED)** @ **2026-10-28** — auditor ChatGPT; baseline `33ecf19cc020b112d9e586c87b49e819202f5d6d` — [`EBH_5_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md`](EBH_5_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md) | — |
| OD-EBH5-08 | Roadmap §5 EBH-5 closure publication | **APPROVED 2026-10-28 — FORMAL PARENT CLOSURE PUBLICATION (SCOPED)** — [`EBH_5_OD_EBH5_08_CLOSURE_SIGNATURE_RECORD.md`](EBH_5_OD_EBH5_08_CLOSURE_SIGNATURE_RECORD.md) | Parent **CLOSED — INDEPENDENTLY ACCEPTED (SCOPED)** |

## Operator approval record (2026-10-28)

```text
OPERATOR APPROVED — EBH-5 SAC FREEZE
OPERATOR APPROVED — OD-EBH5-04 RUNTIME SQLITE FIXED SUBSTRATE (SCOPED)
OPERATOR APPROVED — OD-EBH5-04 LAB ADAPTIVE SQLITE FIXED SUBSTRATE (LAB ONLY)
OPERATOR APPROVED — EBH-5 FORMAL PARENT CLOSURE PUBLICATION (SCOPED)
```

## Independent audit record (2026-10-28)

```text
OD-EBH5-07 — INDEPENDENT AUDIT PASS — SCOPED @ 33ecf19cc020b112d9e586c87b49e819202f5d6d (ChatGPT)
```

Recorded by publication batch on `development` — **OPERATOR_DECISIONS_PUBLICATION_SHA** `6c1eb84eadb30d5e7a8069ef0fbc6b605ac3c49d` in [`EBH_5_CERTIFICATION_COMPLETION_RECONCILIATION.md`](EBH_5_CERTIFICATION_COMPLETION_RECONCILIATION.md).

**OD-EBH5-08:** explicit operator authorization received 2026-10-28; scope remains limited to the independent Protocol 03 PASS baseline. No global FRZ PASS.
