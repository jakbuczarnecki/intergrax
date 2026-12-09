# ARCH-FREEZE roadmap coverage matrix

Companion to [`ARCH_FREEZE_ROADMAP_PLAN.md`](ARCH_FREEZE_ROADMAP_PLAN.md) revision 5. Generated 2026-12-04 at `development` @ `3334f1706`.

**Method.** Every node ID was extracted from `MEP-AF2_v2.1.md` and `ARCH_FREEZE_NODE_LEDGER.md` with the pattern `T-AF2-*`, `T-B<n>-*`, `PT-*`, `T-IGX-<nnn>-<L>`: 218 IDs. Each ID was mapped to the plan stage that mentions it (a family entry counts, for example `13× PROMOTE-*`), or to a recorded disposition in MEP:132-165 or the ledger. Script: `.tmp/session/arch-freeze-orch/cov.py`.

**Result.** 0 unmapped.
- W3 nodes are covered through their `RW_PLAN.md` tickets. Every ticket that `RW_PLAN.md` lists appears in the plan; the one exception is T-IGX-056-A, which is only a historical mention.
- W4-W8 nodes are covered by stages S4-S9.
- Revision 4 adds S1.6 for the 68 S1.6-citing rows (62 S1.6-only) W1/W2 nodes that had no stage.
- Legacy T-B0..T-B6 rows are carried by their successor nodes as MEP:132-160 records.
- VOID nodes: PT-Q10, PT-WE, T-AF2-MAIN-SYNC / T-IGX-050-K (FIND-AF2-19 false). PT-S07 is void unless the Operator enables auto-merge.

**Ledger status.** "Ledger status" is the V5 main-table value, including the 2026-11-26 and 2026-11-27 updates. It is not a current landed or closed claim; S1.6a re-establishes it.

| Node | Ledger status (V5 + updates) | Plan coverage |
|---|---|---|
| PT-AUD-DOC | UNK | S5 |
| PT-AUD-ENF1 | UNK | S1.6 |
| PT-AUD-ENF12 | UNK | S1.6 |
| PT-AUD-ENFA | UNK | S5 |
| PT-B01 | PARTIAL | S1.6 |
| PT-B02 | PARTIAL | S1.6 |
| PT-B1W | UNK | S6 |
| PT-B2W | UNK | S6 |
| PT-BA | UNK | S6 |
| PT-C01 | UNK | S2, S6 |
| PT-D01 | PARTIAL | S1.6 |
| PT-D02 | UNK | S1.6 |
| PT-D03 | UNK | S1.6 |
| PT-D04 | UNK | S1.6 |
| PT-D05 | REQ | S1.6 |
| PT-D06 | UNK | S1.6 |
| PT-D07 | REQ | S1.6 |
| PT-D08 | PUBLISHED | S1.6 |
| PT-D09 | UNK | S5 |
| PT-D10 | UNK | S5 |
| PT-D11 | UNK | S5 |
| PT-D12 | REQ | S1.6 |
| PT-D13 | UNK | S6 |
| PT-E00 | REQ | S1.6 |
| PT-E01 | REQ | S1.6 |
| PT-E02 | REQ | S1.6 |
| PT-E03 | UNK | S1.6 |
| PT-E04 | UNK | S1.6 |
| PT-E05 | ABSENT / PARTIAL | S1.6 |
| PT-FC1 | PUBLISHED | S1 (via RW_PLAN tickets) |
| PT-FC2 | PARTIAL | S1 (via RW_PLAN tickets) |
| PT-FC3 | PUBLISHED / PARTIAL | S1 (via RW_PLAN tickets) |
| PT-FC4 | PUBLISHED | S1 (via RW_PLAN tickets) |
| PT-FRZ-RR | DONE-FORMAL | closed or carried by a later node |
| PT-G01 | PARTIAL | S1.6 |
| PT-G02 | PARTIAL | S1.6 |
| PT-PB | UNK | S5 |
| PT-Q02 | UNK | S1.4, S1.6, S4, S7 |
| PT-Q03 | UNK | S1.4, S4 |
| PT-Q04 | UNK | S5 |
| PT-Q05 | UNK | S6 |
| PT-Q06 | UNK | S6 |
| PT-Q07 | UNK | S6 |
| PT-Q08 | UNK | S6 |
| PT-Q09 | UNK | S6 |
| PT-Q10 | VOID | VOID / not required |
| PT-Q11 | UNK | S6 |
| PT-Q12 | UNK | S6 |
| PT-Q13 | UNK | S1.4, S7, S8 |
| PT-R01 | UNK | S1.6 |
| PT-R02 | UNK | S1.6 |
| PT-R03 | UNK | S1.6 |
| PT-S01 | UNK | S1.6 |
| PT-S02 | UNK | S1.6 |
| PT-S03 | UNK | S1.6 |
| PT-S04 | UNK | S1.6, S4 |
| PT-S05 | UNK | S1.4, S2 |
| PT-S06 | UNK | S1.4, S2, S5 |
| PT-S07 | UNK | S1.6 |
| PT-T01 | ABSENT / PARTIAL | S1 (via RW_PLAN tickets) |
| PT-V02 | UNK | S1.6 |
| PT-V03 | UNK | S1.6 |
| PT-V04 | PARTIAL | S1.6 |
| PT-V05 | UNK | S1.6 |
| PT-V06 | UNK | S1.6 |
| PT-VBN | UNK | S7 |
| PT-WA | PUBLISHED (slice) / PARTIAL | S1.6 |
| PT-WB | PARTIAL | S1 (via RW_PLAN tickets) |
| PT-WD | PARTIAL | S1 (via RW_PLAN tickets) |
| PT-WE | VOID | VOID / not required |
| PT-WF | PARTIAL | S1 (via RW_PLAN tickets) |
| T-AF2-BASELINE-PIN | DONE-FORMAL | closed or carried by a later node |
| T-AF2-BND-CLOSURE | UNK | S1.6 |
| T-AF2-CI-HEAD-RUN | PARTIAL | S1.6 |
| T-AF2-CLOSED-WORLD | UNK | S1.6 |
| T-AF2-DAG-REGEN | DONE-FORMAL | closed or carried by a later node |
| T-AF2-DEPS-BATCH | ABSENT | S1 (via RW_PLAN tickets) |
| T-AF2-DS-EXC-PACKAGE | DONE-FORMAL | closed or carried by a later node |
| T-AF2-ECAP-REVISION | UNK | S5 |
| T-AF2-ENT-BASELINE-PREFREEZE | UNK | S5 |
| T-AF2-EXPECTED-RED-PROBE | UNK | S1.6 |
| T-AF2-FRZ-MATRIX | UNK | S1.6 |
| T-AF2-MAIN-SYNC | VOID | VOID / not required |
| T-AF2-MANIFESTS | UNK | S5 |
| T-AF2-OD-RECORD | DONE-FORMAL | closed or carried by a later node |
| T-AF2-PLAN-PUBLISH | DONE-FORMAL | closed or carried by a later node |
| T-AF2-POST-BASELINE | UNK | S8 |
| T-AF2-RED-CLASSES | PARTIAL - red-first card DECIDED (that card only) | closed or carried by a later node |
| T-AF2-REQUAL-HIST-PASS | UNK | S7 |
| T-AF2-RM499-ENTRY | UNK | S1.6 |
| T-AF2-RW-GATES | ABSENT / PARTIAL | S1 (via RW_PLAN tickets) |
| T-AF2-RW-MERGE | - | superseded (no train merge; FCS = S4.5) |
| T-AF2-RW-PLAN | VALIDATED | closed or carried by a later node |
| T-AF2-RW-PLAN-AUDIT | DONE-FORMAL | closed or carried by a later node |
| T-AF2-RW-RECOVERY | PARTIAL | S1 (via RW_PLAN tickets) |
| T-AF2-RW-RUNTIME | ABSENT / PARTIAL | S1 (via RW_PLAN tickets) |
| T-AF2-RW-SUPPLY | PARTIAL | S1.2b (051-N) |
| T-AF2-RW-TENANT | PARTIAL | S1 (via RW_PLAN tickets) |
| T-AF2-RW-TRUST | PARTIAL | S1 (via RW_PLAN tickets) |
| T-AF2-RW-TYP | ABSENT | S1 (via RW_PLAN tickets) |
| T-AF2-SSOT-RECONCILE-A | DONE-FORMAL | closed or carried by a later node |
| T-AF2-SSOT-RECONCILE-B | UNK | S1.6 |
| T-AF2-TYP-MEASURE | UNK | S1.6 |
| T-AF2-VALIDATOR-AMEND | DONE-FORMAL | closed or carried by a later node |
| T-AF2-VALIDATOR-INDEP-REVIEW | PARTIAL | S1.6 (named in S1.6 intro; S1.6a, S1.6d) |
| T-AF2-VBN-DOSSIER | UNK | S5 |
| T-AF2-W8-INDEP-CONFIRM | UNK | S8 |
| T-B0-001 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B0-SSOT-REFRESH | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B0-TRACE-VALIDATE | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B1-ENGINE | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B1-INDEP-AUDIT-PACKAGE | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B1-INV | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B1-MANDATORY-DISPOSITION | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B1-PROD-REACH-SCAN | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B1-STRICT-QUALIFY | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B2-BND03-RECONCILE | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B2-DEBT | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B2-VBN | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B3-DOC | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B4-L1 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B5-EVOL-B6 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B5-EVOL-FORMAL-CLOSURE | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B5-EVOL-FRZ | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B6-ENT-B6 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B6-FRZ-AUD | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B6-OD-ENT-00 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B6-OD-ENT-01 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B6-OD-ENT-02 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B6-OD-ENT-08 | - | legacy (MEP:132-160 disposition; carried by successor) |
| T-B7-CMP-REVAL | UNK | S7 |
| T-B7-COORD-ARCH-FRZ | UNK | S7 |
| T-B7-ECAP-2C | UNK | S7 |
| T-B7-FRZ-FRZ | UNK | S8 |
| T-B7-L3-FREEZE | - | S7 |
| T-B7-LOCK | - | S1.6, S7 |
| T-B7-LOCK-FREEZE-SHA | OPEN | S1.6, S7 |
| T-B7-PFP-ACTIVATE | UNK | S5 |
| T-B7-PFP-VERIFY | UNK | S8 |
| T-B7-PROMOTE | - | S7 |
| T-B7-PROMOTE-BND | UNK | S7 |
| T-B7-PROMOTE-CTR | UNK | S7 |
| T-B7-PROMOTE-DEBT | UNK | S7 |
| T-B7-PROMOTE-DOC | UNK | S7 |
| T-B7-PROMOTE-OBS | UNK | S7 |
| T-B7-PROMOTE-OWN | UNK | S7 |
| T-B7-PROMOTE-PLG | UNK | S7 |
| T-B7-PROMOTE-PRD | UNK | S7 |
| T-B7-PROMOTE-REG | UNK | S7 |
| T-B7-PROMOTE-REL | UNK | S7 |
| T-B7-PROMOTE-RPL | UNK | S7 |
| T-B7-PROMOTE-SEC | UNK | S7 |
| T-B7-PROMOTE-TYP | UNK | S7 |
| T-B7-TEN-REVAL | UNK | S7 |
| T-B7-VBN-HEAD-DOSSIER | - | S5 |
| T-B7-VBN-INDEPENDENT-ACCEPT | - | S7 |
| T-B8-ECAP-16 | UNK | S8 |
| T-B8-ROADMAP | UNK | S8 |
| T-IGX-010-C | - | umbrella (superseded by MEP-AF2, OD-AF-01) |
| T-IGX-041-P | - | S6.4 (EX-L-12 verify in PT-Q11/Q12; named in S1.6 intro) |
| T-IGX-042-A | - | S1.6 |
| T-IGX-042-B | - | S1.6 |
| T-IGX-042-C | - | S1.6 |
| T-IGX-042-D | - | S1.6 |
| T-IGX-043-A | - | S0, S1.1 |
| T-IGX-043-B | - | landed (section 1 baseline) |
| T-IGX-043-C | - | S0, S1.2, S1.3 |
| T-IGX-043-D | - | S1.5 |
| T-IGX-043-H | - | S1.2 |
| T-IGX-043-I | - | S0, S1.2 |
| T-IGX-043-J | - | S1.1, S1.3 |
| T-IGX-044-A | - | S1.6 |
| T-IGX-044-B | - | S1.6 |
| T-IGX-044-C | - | S1.6 |
| T-IGX-044-E | - | S1.6 |
| T-IGX-044-F | - | S0, S1.5, S1.6 |
| T-IGX-046-A | - | S1.6 |
| T-IGX-046-B | - | S1.6 |
| T-IGX-046-C | - | S1.6 |
| T-IGX-046-D | - | S0, S1.5 |
| T-IGX-046-E | - | S1.6 |
| T-IGX-046-G | - | S1.3, S1.6 |
| T-IGX-046-H | - | S1.6 |
| T-IGX-047-A | - | S1.6 |
| T-IGX-050-A | - | closed or carried by a later node |
| T-IGX-050-B | - | closed or carried by a later node |
| T-IGX-050-C | - | closed or carried by a later node |
| T-IGX-050-D | - | S1.6 |
| T-IGX-050-E | - | S1.6 |
| T-IGX-050-F | - | S1.6 |
| T-IGX-050-G | - | closed or carried by a later node |
| T-IGX-050-H | - | closed or carried by a later node |
| T-IGX-050-I | - | closed or carried by a later node |
| T-IGX-050-J | - | closed or carried by a later node |
| T-IGX-050-K | - | VOID / not required |
| T-IGX-050-L | - | S1.6 |
| T-IGX-051-A | - | S1.1, S1.3 |
| T-IGX-051-B | - | S0, S1.2 |
| T-IGX-051-C | - | S1.2, S1.3 |
| T-IGX-051-D | - | landed (section 1 baseline) |
| T-IGX-051-E | - | landed (section 1 baseline) |
| T-IGX-051-F | - | S1.1, S1.3 |
| T-IGX-051-G | - | S1.1, S1.3 |
| T-IGX-051-H | - | S0, S1.1 |
| T-IGX-052-A | - | S1.4 |
| T-IGX-052-B | - | S1.4, S2, S5 |
| T-IGX-052-C | - | S5 |
| T-IGX-052-D | - | S5 |
| T-IGX-052-E | - | S2 |
| T-IGX-052-F | - | S1.4, S6 |
| T-IGX-052-G | - | S2, S6 |
| T-IGX-052-H | - | S6 |
| T-IGX-053-I | - | S1.4, S2 |
| T-IGX-065-A | - | S1.3 |
| T-IGX-073-A | - | closed or carried by a later node |
| T-IGX-073-D | - | closed or carried by a later node |
| T-IGX-073-E | - | section 0 shared ledger (S0/S1.4 ledger writer) |
| T-IGX-078-A | - | S1.6 (named in S1.6 intro; S1.6a, S1.6d) |
