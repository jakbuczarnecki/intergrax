# ARCH-FREEZE node AFS disposition (AFS-W2-01)

Specification: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (AFS-W2-01, Appendix B, exclusions X-4 and X-5). Companion of [`ARCH_FREEZE_NODE_LEDGER.md`](./ARCH_FREEZE_NODE_LEDGER.md), which records node state; this file records only the owning AFS task of each historical node. It records no PASS and promotes nothing.

## Method

- The 218 node IDs are those of the archived coverage matrix (`agent-env/plans/archive/ARCH_FREEZE_COVERAGE_MATRIX.md`: `T-AF2-*`, `T-B<n>-*`, `PT-*`, `T-IGX-<nnn>-<L>` extracted from `MEP-AF2_v2.1.md` and the node ledger).
- `MAPPED`: the node has at least one owning AFS task, derived from the **Legacy refs** field of the task blocks, Appendix B, or (where the specification is silent) the MEP-AF2 TASK_ID disposition table and the ticket-to-node pairing of the ledger. The Basis column names the source; "best fit" marks a genuinely ambiguous choice.
- `VOID` (X-4): not executed, listed for traceability, no AFS task. `OPTIONAL` (X-5): executed only if chosen, never blocks CLOSED; the AFS task that would carry it is listed.
- `AFS-W7-08..AFS-W7-20` is the parametric family-promotion range; the 13 per-family nodes carry their own task.
- Reconciled by `tests/unit/qualification/test_arch_freeze_afs_reconciliation.py` (every node mapped, every AFS ID exists in the specification, 218 count, FRZ matrix and requirement trace agree on 225 rows and 26 families).

## Node disposition (218)

| Node | Disposition | AFS task(s) | Basis |
|---|---|---|---|
| PT-AUD-DOC | MAPPED | AFS-W5-05 | Legacy refs |
| PT-AUD-ENF1 | MAPPED | AFS-W2-11 | Legacy refs |
| PT-AUD-ENF12 | MAPPED | AFS-W2-11 | Legacy refs |
| PT-AUD-ENFA | MAPPED | AFS-W4E-04 | Legacy refs |
| PT-B01 | MAPPED | AFS-W2-08 | Legacy refs |
| PT-B02 | MAPPED | AFS-W2-08 | Legacy refs |
| PT-B1W | MAPPED | AFS-W6-01 | Legacy refs |
| PT-B2W | MAPPED | AFS-W6-01 | Legacy refs |
| PT-BA | MAPPED | AFS-W6-02 | Legacy refs |
| PT-C01 | MAPPED | AFS-W3G-08, AFS-W6-08 | Legacy refs |
| PT-D01 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D02 | MAPPED | AFS-W2-03 | Legacy refs |
| PT-D03 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D04 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D05 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D06 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D07 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D08 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D09 | MAPPED | AFS-W5-03 | Legacy refs |
| PT-D10 | MAPPED | AFS-W5-04 | Legacy refs |
| PT-D11 | MAPPED | AFS-W5-06 | Legacy refs |
| PT-D12 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-D13 | MAPPED | AFS-W6-10 | Legacy refs |
| PT-E00 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-E01 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-E02 | MAPPED | AFS-W2-07 | Legacy refs |
| PT-E03 | MAPPED | AFS-W2-02 | Legacy refs |
| PT-E04 | MAPPED | AFS-W2-06 | Legacy refs |
| PT-E05 | MAPPED | AFS-W2-06 | Legacy refs |
| PT-FC1 | MAPPED | AFS-W3-03 | Legacy refs |
| PT-FC2 | MAPPED | AFS-W3-04 | Legacy refs |
| PT-FC3 | MAPPED | AFS-W3-05 | Legacy refs |
| PT-FC4 | MAPPED | AFS-W3-09 | Legacy refs |
| PT-FRZ-RR | MAPPED | AFS-W5-04 | Legacy refs |
| PT-G01 | MAPPED | AFS-W3G-09 | Legacy refs |
| PT-G02 | MAPPED | AFS-W3-20 | Legacy refs |
| PT-PB | MAPPED | AFS-W5-02 | Legacy refs |
| PT-Q02 | MAPPED | AFS-W4-01 | Legacy refs |
| PT-Q03 | MAPPED | AFS-W4-02 | Legacy refs |
| PT-Q04 | MAPPED | AFS-W5-01 | Legacy refs |
| PT-Q05 | MAPPED | AFS-W6-04 | Legacy refs |
| PT-Q06 | MAPPED | AFS-W6-05 | Legacy refs |
| PT-Q07 | MAPPED | AFS-W6-06 | Legacy refs |
| PT-Q08 | MAPPED | AFS-W6-03 | Legacy refs |
| PT-Q09 | MAPPED | AFS-W6-03 | Legacy refs |
| PT-Q10 | VOID | - | X-4 VOID node |
| PT-Q11 | MAPPED | AFS-W6-11 | Legacy refs |
| PT-Q12 | MAPPED | AFS-W6-07 | Legacy refs |
| PT-Q13 | MAPPED | AFS-W7-02 | Legacy refs |
| PT-R01 | MAPPED | AFS-W2-03 | Legacy refs |
| PT-R02 | MAPPED | AFS-W2-03 | Legacy refs |
| PT-R03 | MAPPED | AFS-W2-03 | Legacy refs |
| PT-S01 | MAPPED | AFS-W2-10 | Legacy refs |
| PT-S02 | MAPPED | AFS-W2-10 | Legacy refs |
| PT-S03 | MAPPED | AFS-W2-10 | Legacy refs |
| PT-S04 | MAPPED | AFS-W4E-01 | Legacy refs |
| PT-S05 | MAPPED | AFS-W3G-03, AFS-W4E-02 | Legacy refs; both tasks WITHDRAWN (AF-SPEC-C1) |
| PT-S06 | MAPPED | AFS-W3G-04, AFS-W4E-03 | Legacy refs |
| PT-S07 | OPTIONAL | AFS-W2-10 | X-5 optional node; executed only if chosen, never blocks CLOSED; the specification lists it under AFS-W2-10 |
| PT-T01 | MAPPED | AFS-W2-09 | Legacy refs |
| PT-V02 | MAPPED | AFS-W2-08 | Legacy refs |
| PT-V03 | MAPPED | AFS-W2-08 | Legacy refs |
| PT-V04 | MAPPED | AFS-W2-08 | Legacy refs |
| PT-V05 | MAPPED | AFS-W2-08 | Legacy refs |
| PT-V06 | MAPPED | AFS-W2-08 | Legacy refs |
| PT-VBN | MAPPED | AFS-W7-04 | Legacy refs |
| PT-WA | MAPPED | AFS-W3-01 | Legacy refs |
| PT-WB | MAPPED | AFS-W3-02 | Legacy refs |
| PT-WD | MAPPED | AFS-W3G-08 | Legacy refs |
| PT-WE | VOID | - | X-4 VOID node (DAG optional) |
| PT-WF | MAPPED | AFS-W3-07 | Legacy refs |
| T-AF2-BASELINE-PIN | MAPPED | AFS-W2-01 | Baseline pin AUDIT_BASELINE_2 is part of SSOT reconciliation; ambiguous (no Legacy refs), best fit |
| T-AF2-BND-CLOSURE | MAPPED | AFS-W2-04 | Legacy refs of AFS-W2-04 (BND-CLOSURE) |
| T-AF2-CI-HEAD-RUN | MAPPED | AFS-G2-01 | Legacy refs of AFS-G2-01 (CI-HEAD-RUN) |
| T-AF2-CLOSED-WORLD | MAPPED | AFS-W2-04 | Legacy refs |
| T-AF2-DAG-REGEN | MAPPED | AFS-W2-01 | DAG regeneration is SSOT reconciliation; ambiguous, best fit |
| T-AF2-DEPS-BATCH | MAPPED | AFS-W3-15 | RW_PLAN maps it to ticket T-IGX-051-H (compatibility-seam gate), Legacy refs of AFS-W3-15 |
| T-AF2-DS-EXC-PACKAGE | MAPPED | AFS-W2-12 | DS-EXC scope predecessor, Legacy refs of AFS-W2-12 |
| T-AF2-ECAP-REVISION | MAPPED | AFS-W5-09 | Legacy refs |
| T-AF2-ENT-BASELINE-PREFREEZE | MAPPED | AFS-W5-11 | Legacy refs |
| T-AF2-EXPECTED-RED-PROBE | MAPPED | AFS-G2-01 | Legacy refs of AFS-G2-01 (EXPECTED-RED-PROBE) |
| T-AF2-FRZ-MATRIX | MAPPED | AFS-W2-01 | Legacy refs of AFS-W2-01 (FRZ-MATRIX) |
| T-AF2-MAIN-SYNC | VOID | - | X-4 VOID node (FIND-AF2-19 false; MEP L845 NOT REQUIRED) |
| T-AF2-MANIFESTS | MAPPED | AFS-W3G-05, AFS-W5-08 | Legacy refs |
| T-AF2-OD-RECORD | MAPPED | AFS-W2-01 | Operator decision record (PR 613) is a W2 record reconciled here; ambiguous, best fit |
| T-AF2-PLAN-PUBLISH | MAPPED | AFS-W2-12 | Remediation plan publication; AFS-W2-12 owns the plan and its audit |
| T-AF2-POST-BASELINE | MAPPED | AFS-W8-02 | Legacy refs |
| T-AF2-RED-CLASSES | MAPPED | AFS-W2-05 | Legacy refs |
| T-AF2-REQUAL-HIST-PASS | MAPPED | AFS-W7-05 | Legacy refs |
| T-AF2-RM499-ENTRY | MAPPED | AFS-W2-01 | Legacy refs of AFS-W2-01 (RM499-ENTRY) |
| T-AF2-RW-GATES | MAPPED | AFS-W3-14 | Legacy refs |
| T-AF2-RW-MERGE | MAPPED | AFS-W4-04 | Superseded (no train merge; FCS carries the confirmation), AFS-W4-04 |
| T-AF2-RW-PLAN | MAPPED | AFS-W2-12 | Legacy refs |
| T-AF2-RW-PLAN-AUDIT | MAPPED | AFS-W2-12 | Legacy refs of AFS-W2-12 (RW-PLAN-AUDIT) |
| T-AF2-RW-RECOVERY | MAPPED | AFS-W3-11 | Legacy refs |
| T-AF2-RW-RUNTIME | MAPPED | AFS-W3-10 | Legacy refs |
| T-AF2-RW-SUPPLY | MAPPED | AFS-W3-13 | Legacy refs |
| T-AF2-RW-TENANT | MAPPED | AFS-W3-18 | Legacy refs |
| T-AF2-RW-TRUST | MAPPED | AFS-W3-12 | Legacy refs |
| T-AF2-RW-TYP | MAPPED | AFS-W3-17 | Legacy refs |
| T-AF2-SSOT-RECONCILE-A | MAPPED | AFS-W2-01 | Legacy refs of AFS-W2-01 (SSOT reconciliation) |
| T-AF2-SSOT-RECONCILE-B | MAPPED | AFS-W2-01 | Legacy refs of AFS-W2-01 (SSOT-RECONCILE-B) |
| T-AF2-TYP-MEASURE | MAPPED | AFS-W2-04 | Legacy refs |
| T-AF2-VALIDATOR-AMEND | MAPPED | AFS-W2-06 | Validator hardening, AFS-W2-06 |
| T-AF2-VALIDATOR-INDEP-REVIEW | MAPPED | AFS-W2-06 | Legacy refs of AFS-W2-06 (VALIDATOR-INDEP-REVIEW) |
| T-AF2-VBN-DOSSIER | MAPPED | AFS-W5-10 | Legacy refs |
| T-AF2-W8-INDEP-CONFIRM | MAPPED | AFS-W8-03 | Legacy refs |
| T-B0-001 | MAPPED | AFS-W2-01 | MEP: superseded by AUDIT_BASELINE_2 (T-AF2-BASELINE-PIN) |
| T-B0-SSOT-REFRESH | MAPPED | AFS-W2-06 | MEP: carried by T-AF2-VALIDATOR-AMEND |
| T-B0-TRACE-VALIDATE | MAPPED | AFS-W2-06 | MEP: re-run after T-AF2-VALIDATOR-INDEP-REVIEW |
| T-B1-ENGINE | MAPPED | AFS-W2-04 | MEP: reused by T-AF2-CLOSED-WORLD |
| T-B1-INDEP-AUDIT-PACKAGE | MAPPED | AFS-W2-04 | MEP: historical, no successor named; closed-world package is the closest owner (best fit) |
| T-B1-INV | MAPPED | AFS-W2-04 | MEP: carried by T-AF2-CLOSED-WORLD |
| T-B1-MANDATORY-DISPOSITION | MAPPED | AFS-W2-04 | MEP: carried by T-AF2-CLOSED-WORLD (21 unknown:dynamic) |
| T-B1-PROD-REACH-SCAN | MAPPED | AFS-W2-04 | MEP: SUPERSEDED (kept), no successor named; closed-world measurement is the closest owner (best fit) |
| T-B1-STRICT-QUALIFY | MAPPED | AFS-W2-04, AFS-W7-02 | MEP: T-AF2-CLOSED-WORLD; PT-Q13 |
| T-B2-BND03-RECONCILE | MAPPED | AFS-W2-04, AFS-W3-01, AFS-W3G-09 | Legacy refs |
| T-B2-DEBT | MAPPED | AFS-W2-03 | Legacy refs |
| T-B2-VBN | MAPPED | AFS-W5-10 | Legacy refs |
| T-B3-DOC | MAPPED | AFS-W2-02 | Legacy refs |
| T-B4-L1 | MAPPED | AFS-W7-02 | MEP: requalified by PT-Q13 at M3 |
| T-B5-EVOL-B6 | MAPPED | AFS-W7-05 | MEP: superseded; M3 re-acceptance by T-AF2-REQUAL-HIST-PASS |
| T-B5-EVOL-FORMAL-CLOSURE | MAPPED | AFS-W7-05 | MEP: superseded; EVOL chain re-accepted by T-AF2-REQUAL-HIST-PASS |
| T-B5-EVOL-FRZ | MAPPED | AFS-W2-06, AFS-W7-05 | Legacy refs |
| T-B6-ENT-B6 | MAPPED | AFS-W6-08 | MEP: ENT-AUDIT-X closed via IIAC; ENT-AUDIT runs re-judged in AFS-W6-08 (best fit) |
| T-B6-FRZ-AUD | MAPPED | AFS-W2-06, AFS-W4E-04, AFS-W7-05 | Legacy refs |
| T-B6-OD-ENT-00 | MAPPED | AFS-W6-08 | MEP: ENT-AUDIT-X closed via IIAC; AFS-W6-08 (best fit) |
| T-B6-OD-ENT-01 | MAPPED | AFS-W5-11 | MEP: new promotions T-AF2-ENT-BASELINE-PREFREEZE (AFS-W5-11) and T-B8-ECAP-16 (AFS-W8-07) |
| T-B6-OD-ENT-02 | MAPPED | AFS-W2-10, AFS-W4E-01 | MEP: live required checks PT-S01..S06 |
| T-B6-OD-ENT-08 | MAPPED | AFS-W2-01 | MEP: fix the OD register and audit matrix; SSOT reconciliation (best fit) |
| T-B7-CMP-REVAL | MAPPED | AFS-W7-07 | Legacy refs |
| T-B7-COORD-ARCH-FRZ | MAPPED | AFS-W7-21 | Legacy refs |
| T-B7-ECAP-2C | MAPPED | AFS-W7-03 | Legacy refs |
| T-B7-FRZ-FRZ | MAPPED | AFS-W8-04 | Legacy refs |
| T-B7-L3-FREEZE | MAPPED | AFS-W7-02 | MEP: inside PT-Q13 |
| T-B7-LOCK | MAPPED | AFS-W7-01 | Legacy refs |
| T-B7-LOCK-FREEZE-SHA | MAPPED | AFS-W7-01 | Legacy refs |
| T-B7-PFP-ACTIVATE | MAPPED | AFS-W5-07 | Legacy refs |
| T-B7-PFP-VERIFY | MAPPED | AFS-W8-01 | Legacy refs |
| T-B7-PROMOTE | MAPPED | AFS-W7-08..AFS-W7-20 | Family promotions, parametric task AFS-W7-08..AFS-W7-20 |
| T-B7-PROMOTE-BND | MAPPED | AFS-W7-08 | Appendix B |
| T-B7-PROMOTE-CTR | MAPPED | AFS-W7-09 | Appendix B |
| T-B7-PROMOTE-DEBT | MAPPED | AFS-W7-10 | Appendix B |
| T-B7-PROMOTE-DOC | MAPPED | AFS-W7-11 | Appendix B |
| T-B7-PROMOTE-OBS | MAPPED | AFS-W7-12 | Appendix B |
| T-B7-PROMOTE-OWN | MAPPED | AFS-W7-13 | Appendix B |
| T-B7-PROMOTE-PLG | MAPPED | AFS-W7-14 | Appendix B |
| T-B7-PROMOTE-PRD | MAPPED | AFS-W7-15 | Appendix B |
| T-B7-PROMOTE-REG | MAPPED | AFS-W7-16 | Appendix B |
| T-B7-PROMOTE-REL | MAPPED | AFS-W7-17 | Appendix B |
| T-B7-PROMOTE-RPL | MAPPED | AFS-W7-18 | Appendix B |
| T-B7-PROMOTE-SEC | MAPPED | AFS-W7-19 | Appendix B |
| T-B7-PROMOTE-TYP | MAPPED | AFS-W7-20 | Appendix B |
| T-B7-TEN-REVAL | MAPPED | AFS-W7-06 | Legacy refs |
| T-B7-VBN-HEAD-DOSSIER | MAPPED | AFS-W5-10 | MEP: = T-AF2-VBN-DOSSIER |
| T-B7-VBN-INDEPENDENT-ACCEPT | MAPPED | AFS-W7-04 | MEP: = PT-VBN |
| T-B8-ECAP-16 | MAPPED | AFS-W8-07 | Legacy refs |
| T-B8-ROADMAP | MAPPED | AFS-W8-06 | Legacy refs |
| T-IGX-010-C | MAPPED | AFS-W2-01 | Scope ticket of the R0 SSOT reconciliation (operator decision record); ambiguous, best fit |
| T-IGX-041-P | MAPPED | AFS-W6-07 | Legacy refs |
| T-IGX-042-A | MAPPED | AFS-W2-02 | Ticket of PT-D01 |
| T-IGX-042-B | MAPPED | AFS-W2-02 | Ticket of PT-D07 |
| T-IGX-042-C | MAPPED | AFS-W2-02 | Ticket of PT-D05 |
| T-IGX-042-D | MAPPED | AFS-W2-03 | Ticket of PT-D02 |
| T-IGX-043-A | MAPPED | AFS-W3-03 | Legacy refs |
| T-IGX-043-B | MAPPED | AFS-W3-04 | Legacy refs |
| T-IGX-043-C | MAPPED | AFS-W3-05 | Legacy refs |
| T-IGX-043-D | MAPPED | AFS-W3-21 | Legacy refs |
| T-IGX-043-H | MAPPED | AFS-W3-02 | Legacy refs |
| T-IGX-043-I | MAPPED | AFS-W3-21 | Legacy refs |
| T-IGX-043-J | MAPPED | AFS-W3-07 | Legacy refs |
| T-IGX-044-A | MAPPED | AFS-W2-02 | Ticket of PT-E00 |
| T-IGX-044-B | MAPPED | AFS-W2-02 | Ticket of PT-E01 |
| T-IGX-044-C | MAPPED | AFS-W2-07 | Ticket of PT-E02 |
| T-IGX-044-E | MAPPED | AFS-W2-06 | Ticket of PT-E04 |
| T-IGX-044-F | MAPPED | AFS-W3-21 | Legacy refs |
| T-IGX-046-A | MAPPED | AFS-W2-02 | Ticket of PT-D03 |
| T-IGX-046-B | MAPPED | AFS-W2-02 | Ticket of PT-D06 |
| T-IGX-046-C | MAPPED | AFS-W2-02 | Ticket of PT-D12 |
| T-IGX-046-D | MAPPED | AFS-W3-21 | Legacy refs |
| T-IGX-046-E | MAPPED | AFS-W2-02, AFS-W2-03 | Ticket of PT-D04 and PT-R03 |
| T-IGX-046-G | MAPPED | AFS-W3-20 | Legacy refs |
| T-IGX-046-H | MAPPED | AFS-W3G-09 | Legacy refs |
| T-IGX-047-A | MAPPED | AFS-W2-03 | Ticket of PT-R01 and PT-R02 |
| T-IGX-050-A | MAPPED | AFS-W2-01 | Ticket of T-AF2-OD-RECORD |
| T-IGX-050-B | MAPPED | AFS-W2-06 | Ticket of T-AF2-VALIDATOR-AMEND |
| T-IGX-050-C | MAPPED | AFS-W2-12 | Ticket of T-AF2-DS-EXC-PACKAGE |
| T-IGX-050-D | MAPPED | AFS-W2-01 | Ticket of T-AF2-FRZ-MATRIX |
| T-IGX-050-E | MAPPED | AFS-W2-04 | Ticket of T-AF2-CLOSED-WORLD |
| T-IGX-050-F | MAPPED | AFS-W2-01 | Ticket of T-AF2-RM499-ENTRY |
| T-IGX-050-G | MAPPED | AFS-W3G-05, AFS-W5-08 | Ticket of T-AF2-MANIFESTS |
| T-IGX-050-H | MAPPED | AFS-W5-10 | Legacy refs |
| T-IGX-050-I | MAPPED | AFS-W5-09 | Ticket of T-AF2-ECAP-REVISION |
| T-IGX-050-J | MAPPED | AFS-W2-05 | Ticket of T-AF2-RED-CLASSES |
| T-IGX-050-K | VOID | - | X-4 VOID node (ticket of T-AF2-MAIN-SYNC) |
| T-IGX-050-L | MAPPED | AFS-W2-06 | Ticket of T-AF2-VALIDATOR-INDEP-REVIEW |
| T-IGX-051-A | MAPPED | AFS-W3-18 | Legacy refs |
| T-IGX-051-B | MAPPED | AFS-W3-13 | Legacy refs |
| T-IGX-051-C | MAPPED | AFS-W3-12 | Legacy refs |
| T-IGX-051-D | MAPPED | AFS-W3-10 | Legacy refs |
| T-IGX-051-E | MAPPED | AFS-W3-11 | Ticket of T-AF2-RW-RECOVERY |
| T-IGX-051-F | MAPPED | AFS-W3-14 | Legacy refs |
| T-IGX-051-G | MAPPED | AFS-W3-16 | Legacy refs |
| T-IGX-051-H | MAPPED | AFS-W3-15 | Legacy refs |
| T-IGX-052-A | MAPPED | AFS-W5-11 | Legacy refs |
| T-IGX-052-B | MAPPED | AFS-W3G-05 | Legacy refs |
| T-IGX-052-C | MAPPED | AFS-W5-10 | Legacy refs |
| T-IGX-052-D | MAPPED | AFS-W5-09 | Legacy refs |
| T-IGX-052-E | MAPPED | AFS-W3G-06 | Legacy refs |
| T-IGX-052-F | MAPPED | AFS-W6-01, AFS-W6-03 | Legacy refs |
| T-IGX-052-G | MAPPED | AFS-W6-04, AFS-W6-05, AFS-W6-06, AFS-W6-07 | Legacy refs |
| T-IGX-052-H | MAPPED | AFS-W6-10, AFS-W6-11 | Legacy refs |
| T-IGX-053-I | MAPPED | AFS-W3G-04, AFS-W4E-03 | Legacy refs (Part A and Part B) |
| T-IGX-065-A | MAPPED | AFS-W3-20 | Legacy refs |
| T-IGX-073-A | MAPPED | AFS-W5-04 | Ticket of PT-FRZ-RR (AFS-W5-04 Legacy refs) |
| T-IGX-073-D | MAPPED | AFS-W2-12 | Ticket of T-AF2-RW-PLAN (scope predecessor) |
| T-IGX-073-E | MAPPED | AFS-W2-12 | SCOPE closure ticket (AF-W2-SCOPE-CLOSE-01); also touches PT-V04 (AFS-W2-08) |
| T-IGX-078-A | MAPPED | AFS-W3-23 | Legacy refs |

Totals: 218 nodes; MAPPED 213, VOID 4, OPTIONAL 1; unmapped 0.

## RM@499 entry state record (AFS-W2-01)

- [`RM499_ENTRY_MAP.md`](./RM499_ENTRY_MAP.md) is a frozen planning record at base `332c5217c390202a911ad5592e88a8f366845587`; its digest is pinned in `SOURCES.sha256`, so it is not rewritten here. Its condition list (RM499-M10.x, RM499-M25a..f) and closing nodes remain the reference; the closing nodes map to AFS tasks through the table above (T-AF2-RM499-ENTRY -> AFS-W2-01, ENTRY check -> AFS-W7-22).
- Current entry state: every RM@499 condition that the map lists as `OPEN` stays open. The node ledger records G2, R, FCS, M3, ENTRY and ARCH-FREEZE as unset; the roadmap ARCH-FREEZE row is not CLOSED. No condition is promoted by this record.
- Refreshing the map to a newer `development` SHA is a re-render of the pinned record and is owned by AFS-W7-22 (ENTRY, L499 check), which re-reads the roadmap at the freeze SHA.
