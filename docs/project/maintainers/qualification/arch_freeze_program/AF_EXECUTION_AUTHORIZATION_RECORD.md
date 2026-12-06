# ARCH-FREEZE execution authorization record (`development`, 2026-12-05)

> **SUPERSEDED by mandate M-002 / OD-AF-M002 (2026-12-06).** Historical record; it grants nothing and is not an instruction. The current authorization is governance/mandates/M-002.yaml.

**Status:** UNSIGNED. Prepared under ticket 152-B (its plan in `governance/tickets/plans/`, decisions E-1..E-15 of the ARCH-FREEZE execution contract plan rev. 3, re-disposed in `../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`). The record grants nothing until the signature block below is signed, by the Operator in person or by an `operator-delegate` session named in the block that neither implemented nor reviewed this record, acting on a verbatim-quoted Operator instruction, and the Operator merges the pull request that publishes it into `development`; the merge uses a merge commit, not a squash. No implementing or reviewing session signs this record; after the merge no agent extends or amends it. Assurance: `process_enforced`.

## Grant (E-1)

Once signed and merged, this record is the only grant for ARCH-FREEZE execution. It authorizes only the tickets named in section Authorized tickets and in section Annex A, only within each ticket's own approved plan write set, and only through the canonical execution contract: `governance/agent-control-plane/role_registry.yaml`, `governance/agent-control-plane/task_lifecycle.yaml`, the ticket approval grammar and the guarded merge route `igx_gov merge` (merge policy `governance/merge_policy/protected_paths.yaml`, `scripts/governance/agent_merge.py`). The record restates no write set: each ticket's own approved plan digest governs it. A write-set amendment needs a new independent review and a delegate signature.

It grants no authority over other roadmaps, protected surfaces, GitHub settings, environment or vendors. No implementing or reviewing session may sign it, and no session may self-grant or extend it.

Ticket naming in this record: the full ticket form appears only for authorized tickets. Every other ticket is written in the short form `NNN-L` (for example `044-F (excluded)`, `152-A`, `152-B`).

## Authorized tickets

Base list of decision E-3 (rev. 3 text, unchanged):

Authorized: T-IGX-043-A, T-IGX-043-B, T-IGX-043-C, T-IGX-043-D, T-IGX-043-E, T-IGX-043-F, T-IGX-043-G, T-IGX-043-H, T-IGX-043-I, T-IGX-043-J, T-IGX-043-M, T-IGX-043-N, T-IGX-046-D, T-IGX-046-G, T-IGX-051-A, T-IGX-051-B, T-IGX-051-C, T-IGX-051-D, T-IGX-051-E, T-IGX-051-F, T-IGX-051-G, T-IGX-051-H, T-IGX-051-I, T-IGX-051-N, T-IGX-052-C, T-IGX-052-I, T-IGX-052-J, T-IGX-050-H, T-IGX-078-C, T-IGX-078-D, T-IGX-078-E, T-IGX-076-A, T-IGX-077-A, T-IGX-077-B, T-IGX-077-C, T-IGX-080-A, T-IGX-115-B, T-IGX-115-J, T-IGX-039-A

Excluded: 044-F stays excluded (its digests are an Operator item; DAG node PT-E05).

Work on 043-J follows decision E-8(a): before any work, amendment A2 is re-planned, independently reviewed PASS and delegate-signed; FRZ-BND-06 stays open until then. 043-J is named here, but it is executable only per E-8(a): its stale plan digest makes `verify_plan_approval.py` refuse it until it is re-planned, independently reviewed PASS and delegate-signed. PR #927 is merged (`3e938fff3`) and is neither reverted nor accepted by this record.

## Annex A

Every authorized ticket with its stage, predecessors and evidence pointer, derived by check AT-C2 (section Completeness). It contains the E-3 base list and the documentation and test node tickets that own an open ledger row. Predecessors are DAG or ledger nodes and tickets in the short form `NNN-L`; edges come from `WP12_DAG.md` and RW_PLAN section 9.

| Ticket | Stage | Predecessors | Evidence pointer |
|---|---|---|---|
| T-IGX-042-A | W1 | M-NOW | ledger PT-D01 (RESIDUAL, #605) |
| T-IGX-044-C | W1 | DS-6 | ledger PT-E02 (RESIDUAL, #641); DAG PT-E02, PT-V06 |
| T-IGX-042-B | W2 | DS-3, DS-5 | ledger PT-D07 (RESIDUAL, #608) |
| T-IGX-042-C | W2 | DS-5, PT-D02 | ledger PT-D05 (RESIDUAL, #606) |
| T-IGX-046-B | W2 | M1, DS-5 | ledger PT-D06 (RESIDUAL, #621) |
| T-IGX-046-E | W2 | PT-R01 | ledger PT-R03 (RESIDUAL, #656) |
| T-IGX-047-A | W2 | PT-R01 | ledger PT-R02 (RESIDUAL) |
| T-IGX-046-H | W2 | DS-2 | ledger PT-G01 (PARTIAL); DAG PT-G01 |
| T-IGX-046-G | W2 | DS-4 | ledger PT-G02 (PARTIAL); rw_plan merge order |
| T-IGX-073-E | W2 | M1, DS-6 | ledger PT-V04 (PARTIAL); DAG PT-V04 |
| T-IGX-115-J | W2 | PT-D02 | DAG PT-E03; ledger reconciliation PT-E03 (RESIDUAL) |
| T-IGX-050-J | W2 | DS-4 | ledger T-AF2-RED-CLASSES (PARTIAL) |
| T-IGX-050-G | W2 | DS-EXC | ledger T-AF2-MANIFESTS; ACCOUNTING section 4 EX-D4-05, EX-D4-03 |
| T-IGX-050-I | W2 | 050-G | ledger T-AF2-ECAP-REVISION |
| T-IGX-050-H | W2 | DS-5 | ledger T-AF2-VBN-DOSSIER; ACCOUNTING section 4 EX-G-01 |
| T-IGX-115-H | W2 | - | ledger T-AF2-CLOSED-WORLD (RESIDUAL): diagnosis run and ownership report; the remainder returns to the Operator (section Completeness) |
| T-IGX-115-I | W2 | DS-2, 046-H | ledger PT-G01 (RESIDUAL): remainder beyond 046-H, gate gap diagnosis |
| T-IGX-115-K | W2 | PT-R01 | ledger PT-R02 (RESIDUAL); DAG PT-R02 (EDER batch C) |
| T-IGX-043-G | W3 | SCOPE | ledger PT-WA; RW_PLAN section 9; rw_plan merge order |
| T-IGX-043-H | W3 | 043-G | ledger PT-WB; RW_PLAN section 9; ACCOUNTING section 1 OWN-03, OWN-05, PRD-05 |
| T-IGX-043-B | W3 | 043-H | ledger PT-FC2; RW_PLAN section 9 |
| T-IGX-043-A | W3 | 043-B, 043-H | ledger PT-FC1, PT-WA; ACCOUNTING section 2 |
| T-IGX-043-D | W3 | 043-H | ledger PT-FC4; RW_PLAN section 9 |
| T-IGX-043-E | W3 | 043-B, 043-H | ledger PT-FC2; RW_PLAN section 9 |
| T-IGX-043-I | W3 | 043-H | ledger PT-WD; RW_PLAN section 9 |
| T-IGX-051-B | W3 | 043-H | ledger T-AF2-RW-SUPPLY; ACCOUNTING section 1 SEC-06 |
| T-IGX-043-C | W3 | 043-A, 043-B, 043-H, 051-B | ledger PT-FC3; RW_PLAN section 9 |
| T-IGX-043-F | W3 | 043-C, 043-H | ledger PT-FC3; register E-8(b) (CFG-08) |
| T-IGX-043-M | W3 | 043-C, 043-H, 043-I | ledger PT-WD; RW_PLAN section 9 |
| T-IGX-043-N | W3 | 043-A, 043-C, 043-H | ledger PT-FC1; RW_PLAN section 9 |
| T-IGX-043-J | W3 | 043-A, 043-H, 043-N | ledger PT-WF; ACCOUNTING section 1 BND-06, PRD-08, OWN-02, PLG-01, PLG-02, PLG-06, PLG-07; register E-8(a) |
| T-IGX-046-D | W3 | M1, 043-H | ledger PT-D08 (REQ); RW_PLAN section 9 |
| T-IGX-051-C | W3 | 043-C, 043-H | ledger T-AF2-RW-TRUST; RW_PLAN section 9 |
| T-IGX-051-D | W3 | SCOPE | ledger T-AF2-RW-RUNTIME; rw_plan merge order |
| T-IGX-051-E | W3 | SCOPE | ledger T-AF2-RW-RECOVERY; rw_plan merge order |
| T-IGX-051-N | W3 | 043-H, 051-B | ledger T-AF2-RW-SUPPLY; register E-8(e) |
| T-IGX-051-F | W3 | 043-H, 051-B, 051-N | ledger T-AF2-RW-GATES; ACCOUNTING section 1 DEBT-04 |
| T-IGX-051-G | W3 | 043-H | ledger T-AF2-RW-TYP; register E-8(d) |
| T-IGX-051-H | W3 | 043-H, OD-AF-23 | ledger T-AF2-DEPS-BATCH; ACCOUNTING section 1 DEBT-02 |
| T-IGX-051-I | W3 | 043-H | rw_plan merge order; register E-8(c) |
| T-IGX-078-C | W3 | 043-A, 043-H, 051-F, 051-G | RW_PLAN section 9; register E-8(d) (Q-WF-04) |
| T-IGX-051-A | W3 | 043-A, 043-B, 043-C, 043-H, 043-J, 043-N, 051-B, 051-C, 051-N, 078-C | ledger T-AF2-RW-TENANT; ACCOUNTING section 1 TEN-10 |
| T-IGX-078-D | W3 | 043-H, 051-A | RW_PLAN section 9; rw_plan merge order |
| T-IGX-078-E | W3 | 043-H, 051-F | RW_PLAN section 9; rw_plan merge order |
| T-IGX-052-I | W3 | 043-H | rw_plan ticket 052-I (pre-G2, FRZ-FRZ-10); ACCOUNTING section 1 FRZ-10 |
| T-IGX-052-J | W3 | 052-I | ledger T-B7-PFP-ACTIVATE (FRZ-FRZ-10); ACCOUNTING section 1 FRZ-10 |
| T-IGX-115-B | W3 | 115-A (Operator item), 052-I | held-path freeze CI workflow (MEP Appendix V6.3, FRZ-FRZ-10) |
| T-IGX-065-A | W3 | SCOPE, PT-B01 | ledger PT-T01; DAG PT-T01 |
| T-IGX-076-A | W3 | SCOPE | ACCOUNTING section 3; reconciliation AF-0002..0007 |
| T-IGX-077-A | W3 | SCOPE | ACCOUNTING section 4 (EC tickets) |
| T-IGX-077-B | W3 | SCOPE | ACCOUNTING section 4 (EC tickets) |
| T-IGX-077-C | W3 | SCOPE | ACCOUNTING section 4 (EC tickets) |
| T-IGX-080-A | W3 | SCOPE | ACCOUNTING section 3 and section 4 (EC tickets) |
| T-IGX-039-A | W3 | SCOPE | ACCOUNTING section 4 KR-24 |
| T-IGX-115-M | W3 | SCOPE | KNOWN_RED_REGISTER KR-15 (polluter hunt) |
| T-IGX-115-C | W3 | SCOPE | KNOWN_RED_REGISTER KR-16 |
| T-IGX-115-D | W3 | SCOPE | KNOWN_RED_REGISTER KR-17; ACCOUNTING section 4 KR-17 |
| T-IGX-115-E | W3 | SCOPE | KNOWN_RED_REGISTER KR-18; ACCOUNTING section 4 KR-18 |
| T-IGX-115-F | W3 | SCOPE | KNOWN_RED_REGISTER KR-19 (diagnosis); ACCOUNTING section 4 KR-19 |
| T-IGX-115-G | W3 | SCOPE | KNOWN_RED_REGISTER KR-24 (diagnosis); ACCOUNTING section 4 KR-24 |
| T-IGX-053-I | W5 | 046-H, PT-S04 | DAG PT-S06 (part A CI gate; part B required checks = Operator settings); ledger PT-S04 |
| T-IGX-052-A | W5 | PT-S06, 050-J, 053-I | ledger T-AF2-ENT-BASELINE-PREFREEZE; DAG ENT-BASELINE-PREFREEZE |
| T-IGX-052-B | W5 | 050-G | ledger T-AF2-MANIFESTS; DAG MANIFESTS |
| T-IGX-052-C | W5 | 050-H | ledger T-AF2-VBN-DOSSIER; ACCOUNTING section 4 EX-G-01 (PT-Q09) |
| T-IGX-052-D | W5 | 050-I, 052-B | ledger T-AF2-ECAP-REVISION; DAG ECAP-REVISION |
| T-IGX-052-E | W5 | - | ledger ECAP-EXEC (DP-54); DAG ECAP-EXEC |
| T-IGX-053-A | W5 | FCS, DS-6 | ledger PT-Q04; DAG PT-Q04 (AR-34) |
| T-IGX-053-C | W5 | FCS, DS-4, DS-6 | ledger PT-PB; DAG PT-PB; the gate-meaning decision stays with the Operator (rev. 3 E.3 list; DP-60 per `WP12_AUTHORIZATION_REQUESTS.md` line 7 and WP12-Q15) |
| T-IGX-053-D | W5 | FCS, DS-4, PT-D03, PT-D04 | ledger PT-D09; DAG PT-D09 (DB-A roadmap hunks) |
| T-IGX-053-E | W5 | FCS, DS-4, PT-FRZ-RR | ledger PT-D10; DAG PT-D10 (DB-B FRZ checklist hunks) |
| T-IGX-053-F | W5 | PT-D09, PT-D10 | ledger PT-AUD-DOC; DAG PT-AUD-DOC (review prep; the review itself is independent) |
| T-IGX-053-G | W5 | PT-D09, PT-D10, PT-AUD-DOC | ledger PT-D11; DAG PT-D11 (generated F10 render) |
| T-IGX-053-H | W5 | PT-S04, PT-E02 | ledger PT-S05; DAG PT-S05; Part A CI workflow and contract test; Part B ruleset settings stay with the Operator (GitHub settings, rev. 3 E.3 list) |
| T-IGX-053-J | W5 | PT-S03, PT-S04, PT-S05, PT-S06, PT-AUD-ENF12 | ledger PT-AUD-ENFA; DAG PT-AUD-ENFA (audit prep; the audit itself is independent) |
| T-IGX-052-F | W6 | FCS, PT-B01, PT-B02, 065-A | ledger PT-B1W, PT-B2W, PT-BA, PT-D13, PT-Q08, PT-Q09 |
| T-IGX-052-G | W6 | FCS, PT-Q04, PT-PB | ledger PT-C01, PT-Q05, PT-Q06, PT-Q07, PT-Q12 |
| T-IGX-052-H | W6 | PT-Q04, PT-Q05, PT-D01, PT-D05, PT-D07, PT-D09, PT-D10, PT-D11 | ledger PT-Q11; DAG PT-Q11 |

## Action classes

- **Material decision:** the Operator decides. Covers the reserved list below, the Operator items and every rung marked Operator in section Rungs.
- **Routine execution:** a named ticket within its approved plan write set, through the canonical contract (implementer on its own branch, independent review, guarded merge). Includes the independent auditor starts of decision E-4 (PT-AUD-ENF1, PT-AUD-ENF12, PT-Q02, ECAP-2C, PT-VBN, RB-2 and W8-INDEP-CONFIRM) once their `WP12_DAG.md` predecessors have landed; an auditor authored, implemented, reviewed and merged nothing it audits.
- **Deterministic settlement:** a rung whose canonical predicate passes at the named SHA is settled by the settling role in section Rungs; the settlement records the SHA and the predicate outputs. A failing predicate, a waiver need or a non-reproducible RED goes to the Operator.

## Rungs

Predicates are not restated here; sources: `../ARCH_FREEZE_SHA_LADDER.md`, `MEP-AF2_v2.1.md` Appendix V6 and section N, `agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md` S3-S9. The settling role is never the implementer of the work being settled (decision E-14).

| Rung | Stage | Class | Predicate source | Settling role |
|---|---|---|---|---|
| G2 | W3 end (S3) | deterministic predicate | MEP V6 / ladder row G2: `development` commit after the last product change | independent auditor (PT-Q02, S4.1) confirms; held-path list activation at G2 (115-B, FRZ-FRZ-10) = Operator item |
| R | W4 (S4.4) | routine execution | ladder row R: RB-2 phase-2 docs commit, `git diff G2 R` docs only | RB-2 certifier session (S4.3) |
| FCS | W4 (S4.5) | Operator decision | ladder row FCS: held paths equal G2; `verify_iiac_policy_activation.py --require-in-force` exit 0 | Operator |
| M3 | W6 (S6.4-S6.5) | Operator decision | ladder row M3: EBH-7 final pin, product tree equal G2, independent B6 | Operator (OD-AF-14) |
| FRZ-FRZ | W8 (S8) | Operator decision | T-B7-FRZ-FRZ section 15 dossier, auditor #4 (T-AF2-W8-INDEP-CONFIRM) | Operator (DS-ADM / OD-ARCH-FREEZE-01) |
| CLOSED | S9 | Operator decision | MEP section N exact-SHA closure matrix, N1-N13 terminal check | Operator (OD-AF-15 closure text) |

## Expected red (E-15)

The initial list is empty: `expected_red: []`. Entries live only in the merge policy (`governance/merge_policy/protected_paths.yaml` at `origin/development`), never in this record. An entry (with stage, rung and `expires`), derived from a `known_red_register.v1.json` row, is added only by an Operator change of the merge policy and of the GitHub ruleset, in the order of plan 152-A. A check that is not a pytest job can never be expected red.

## Execution limits

- One implementer at a time; one active `uv run pytest` at a time.
- Budget (E-9): no product execution budget is granted by this record (the Operator set no amounts at signing); ARCH-FREEZE product execution starts only after an Operator register row in ../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md sets the amounts. Work stops at 100 % of a cap and at the stop conditions of the execution contract plan rev. 3 section J.

## Reserved (never delegated, rev. 3 E.3)

Scope change; waiver or security exception; production admission; budget increase; protected authority or protected path changes; GitHub settings; environment or vendor changes (C10/C15); each non-reproducible historical RED.

## Operator items

These stay with the Operator; none is reduced to a predicate:

- ENTRY: `T-B7-COORD-ARCH-FRZ` (MEP-AF2 section J); ladder G2 -> R -> FCS -> M3 -> ENTRY -> FRZ-FRZ -> CLOSED.
- DS-ADM: ARCH-FREEZE admission operator steps (register row DS-ADM; prerequisite ENTRY).
- OD-ARCH-FREEZE-01: ARCH-FREEZE admission (section 15), decided inside DS-ADM.
- OD-AF-15: closure text and acceptance of the FRZ promotions (the `T-B7-PROMOTE-*` nodes).
- OD-AF-16b: post-freeze baseline promotion and the section 16 handoff (`T-AF2-POST-BASELINE`).
- Held-path set 115-A: it defines the V6.3 held-path list (a protected path change); the list and its activation at G2 stay with the Operator (section Rungs).
- Further Operator items of rev. 3 E.2 and H: OD-AF-23 / Q-SEAM-05 (DEBT-03, 051-H); WP12 Q15 (DP-60); the digests of 044-F (excluded; PT-E05); rulesets PT-S01..PT-S04, the 115-B held-path required check and the E-5 ruleset (GitHub settings).
- Unowned rows (Operator chat decision 2026-12-06 "All as Operator items"):
  - PT-Q13 (with the PT-Q13 part of T-B7-TEN-REVAL and T-B7-CMP-REVAL): no executor until an Operator-approved owning ticket exists.
  - PT-V02: no executor until an Operator-approved owning ticket exists.
  - PT-V03: no executor until an Operator-approved owning ticket exists.
  - PT-V05: no executor until an Operator-approved owning ticket exists.
  - PT-V06: no executor until an Operator-approved owning ticket exists.
  - T-AF2-BND-CLOSURE: no executor until an Operator-approved owning ticket exists.
  - T-AF2-CI-HEAD-RUN: no executor until an Operator-approved owning ticket exists.
  - T-AF2-CLOSED-WORLD (remainder after the 115-H diagnosis): no executor until an Operator-approved owning ticket exists.
  - T-AF2-EXPECTED-RED-PROBE: no executor until an Operator-approved owning ticket exists.
  - T-AF2-REQUAL-HIST-PASS: no executor until an Operator-approved owning ticket exists.
  - T-AF2-TYP-MEASURE: no executor until an Operator-approved owning ticket exists.
  - T-AF2-VALIDATOR-HARDEN: no executor until an Operator-approved owning ticket exists.
  - T-B8-ECAP-16: no executor until an Operator-approved owning ticket exists.
  - T-B8-ROADMAP: no executor until an Operator-approved owning ticket exists.
  - KR-07: no executor until an Operator-approved owning ticket exists.
  - KR-23 (KNOWN_RED_REGISTER owner column names a product path): no executor until an Operator-approved owning ticket exists.
  - KR-27 (KNOWN_RED_REGISTER owner column names a product path): no executor until an Operator-approved owning ticket exists.

## Scope limit

ARCH-FREEZE CLOSED is not production admission of real integrations. Real vendor or provider integrations stay under their own admission: the C10/C15 operator freeze, `/intergrax-env-vendor-qualification` and `docs/project/architecture/satellites/PLATFORM_PLUGINS_provider_qualification.md`.

## Completeness (AT-C2)

Inputs: `ARCH_FREEZE_NODE_LEDGER.md`, `WP12_DAG.md`, `rw_plan.v1.json`, `RW_PLAN.md` section 9, `agent-env/plans/ARCH_FREEZE_ACCOUNTING_2026-12-05.md` sections 1-4. Commands: `build_rw_plan.py` with an empty regeneration diff, `verify_rw_plan_phase_check3.py`. Every `rw_plan.v1.json` ticket and every RW_PLAN section 9 edge ticket is in Annex A, except 044-F (excluded) and 056-A (the non-train ticket in `rw_plan.v1.json`, outside this grant). Ledger rows owned by rungs, E-4 auditors or Operator items are covered by sections Rungs, Action classes and Operator items. Ledger rows whose tickets have landed (reconciliation table of the ledger) need no grant. Every uncovered row is now either owned (Annex A, sections Rungs and Action classes, or the rows owned elsewhere below) or an Operator item; Annex A is complete for signing.

Rows with no owning ticket: the 17 rows listed under section Operator items (Operator chat decision 2026-12-06 "All as Operator items"); none has an executor until an Operator-approved owning ticket exists.

Rows owned elsewhere: PT-S07 is VOID (ledger line 251, DP-67); EX-D7-03 is owned by 051-E Part G; T-B7-PFP-VERIFY belongs to the 052-I family (`RW_PLAN.md` line 51); PT-Q04, PT-PB, PT-D09, PT-D10, PT-AUD-DOC, PT-D11, PT-S05, PT-AUD-ENFA, KR-15, KR-16, KR-17, KR-18, KR-19 and KR-24 are owned by their Annex A rows.

## Signature (Operator or operator-delegate)

Approved: operator-delegate @ 2026-12-06T06:40:18+01:00
Delegation: Operator chat instruction, 2026-12-06 (labelled English rendering of the Polish original): "Decide yourself which option is the recommended one. You have my permissions and authorization to modify and open pull requests."; earlier the same day: "carry out all the steps on my behalf". No standing delegation record applies.
Delegate session: addd6f5d6a32abdac
Date: 2026-12-06
Signed text: 25dcfbe52099a7be08ef5e60d3555bb712cb7925

## Ancestry and merge rule

A ticket counts as named only when the commit that adds this signed record is an ancestor of `origin/development` and the record file at that commit names it. The pull request that publishes this record is merged by the Operator with a merge commit. The record file at the merge commit is identical to the file at the `Signed text` commit except for the filled-in signature block lines; any other change after signing voids the signature. The record is voided by an Operator register row; rollback is one revert commit by the Operator.
