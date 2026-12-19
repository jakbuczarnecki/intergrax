# EDER settlement table report, AFS-W2-03-P23

Status: PROPOSAL. Nothing is accepted, closed, superseded or withdrawn. No register row, state, owner or audit flag is changed. Every R3, R4 and R6 route is an Operator act; R1 and R2 name rows a non-implementer reviewer (and, for R2, an independent auditor or an audit-need decision) could close.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-03). Table: `EDER_SETTLEMENT_TABLE_AFS_W2_03_P23.jsonl` (one line per row). Tree: `cf6597332`.

## 1. Measured set and method

- `eder_freeze_counters.py --check` at `cf6597332`: 970 undisposed, 25 deferred, 698 unassessed, 56 partial (as in the order). Undisposed or deferred rows: 995.
- Rows named in the P10 packet (full id, short id such as "D-0664, 0666", id range "D-0163..0166", or a list line): 286 of the 995, including all 25 deferred rows. Not named: **709**. The order says 708; the one-row difference comes from how a mention is counted and is not resolved here. The 709 are in the table by id.
- Per row, one route. Sources: B and C appendix verdicts (C correction note of 2026-12-12 applied: 9 FIXED to PARTIAL, D-0557/0564/0574 to OPEN-TASK, 4 duplicate survivors changed), P5, P8, P11 (override or add a note), the triage proposal groups and the register row itself.
- Old-verdict check: every cited path or `RM:line` was resolved on the tree by file name (existence and line count only, not meaning). A FIXED or CONFIRMED verdict whose cited paths all fail, or an R1 row with nothing to resolve, goes to R7. Evidence SHA of the verdict is in the table (`evidence_sha`).
- Ids not matched: none. All ids parsed from verdict rows (full, shortened and ranged forms) are register rows. C states 312 verdict rows and 305 verdict lines parse; every row that appears in a B or C table also has an appendix verdict line, so no id is unmatched. B and C verdict ids do not overlap.

## 2. Counts per route (sum = 709)

| Route | Rows | Meaning |
|---|---:|---|
| R1 | 7 | closable by a non-implementer reviewer now (audit need `no`) |
| R2 | 124 | closable, needs G6 audit (`yes`) or an audit-need decision (`tbd`) first |
| R3 | 97 | duplicate or superseded, survivor named (Operator act) |
| R4 | 87 | not a debt, N/A with evidence (Operator act) |
| R5 | 330 | real work remains |
| R6 | 57 | residual or decision for the Operator |
| R7 | 7 | no verdict, evidence missing |
| Total | 709 | |

- R2 by audit need: `yes` 37, `tbd` 87, `no` 0. R5 by scope: claim/docs 27, code 24, docs/records 97, docs/records/ops 38, later run 142, tests 2.
- PARTIAL: 45 rows of the set are `partial: true` in the inventory (routes: R3 1, R5 44). The R5 PARTIAL rows must reach FIXED or an owner-recorded residual before PARTIAL = 0; 11 further partial rows are outside this set. Unassessed in the set: 417.
- R3: 97 rows; 1 have a survivor that is itself R3 or R4 (chain; see `note`). All survivors exist in the register; most survivors are open rows, so a supersession moves the debt to the survivor and does not remove it.

## 3. PRE-G2 rows (26): need a change in intergrax/, agents/, applications/ or scripts/ before G2

The flag follows the owner stage (AFS-W3 and W3G tasks land before G2) or, without an owner, a verdict text that names a code gap. It does not prove the code change is needed: a W3 owner can still close a row by record. Rows P8 and P11 examined as dormant or NOT_COMPOSED capability gaps ("Fix pre-G2: No") are not flagged; EDER-D-0318 and D-0537 are test-side only (tests/) and not flagged.

  D-0004 D-0005 D-0006 D-0009 D-0125 D-0127 D-0138 D-0139 D-0144 D-0145 D-0146 D-0147 D-0148 D-0149
  D-0150 D-0153 D-0214 D-0238 D-0310 D-0364 D-0371 F-0067 F-0116 F-0172 F-0173 F-0177

Owner or condition per row: D-0004, D-0005 AFS-W3-15 (acceptance AFS-W7-10); D-0006, D-0009, D-0127, D-0138, D-0139, D-0145, D-0148, D-0149, D-0150 AFS-W3-14; D-0144 AFS-W3-18; D-0146, D-0147 AFS-W3-13; D-0153 AFS-W3-11; D-0214 AFS-W3-15; D-0238 AFS-W3-17; D-0310 AFS-W3-02; D-0364 and D-0371 no owner (blocked behind the unowned D03 ruling); F-0067, F-0172, F-0173, F-0177 no owner (scripts, tests, tooling per P5; F-0172 run part AFS-W6-01). Conditional on an Operator ruling: D-0125 (R40, S-M change) and F-0116 (prefix guard on `context_engine_resolver.py:29`), both routed R6.

## 4. R6 rows by group (the Operator answers per group)

**G-D03** (4): D03 chain: DP-39 split, Decision-03/D03-A rulings, retention/price/SLO. If accepted: FRZ-SEC-01 and FRZ-REL-03 promotion stays blocked; history-continuity wiring has no ruling to follow. Reopen: A D03 ruling is recorded or a task is assigned.
  D-0339 D-0340 D-0341 D-0395
**G-PROOFGAP** (4): PROD-Q proof gaps with an Operator limitation alternative. If accepted: Duplicate POST, in-process immediate reopen, IG-F01 HTTP re-entry, DIM18 composite stay unproven or accepted as limitation. Reopen: A test or idempotency contract lands, or the Operator records a limitation.
  D-0296 D-0325 D-0327 D-0380
**G-POSTFREEZE** (2): Operator signatures needed only after the freeze. If accepted: OD-SFX-10 and ADR-SEF-001 stay open until after G2. Reopen: The freeze is confirmed and the signature is taken.
  D-0412 D-0423
**G-MCPGAP** (2): MCP capability gaps documented as open limitation (D-0104, D-0109). If accepted: No multi-definition ASGI compose and no session cap in v1; claims were corrected (P11). Reopen: Feature is built or the claim text changes again.
  D-0104 D-0109
**G-D0125** (1): Product vocabulary in the generic host profile (D-0125, R40). If accepted: business_agents_deploy_enabled stays in the generic profile; a code change (S-M) is needed before G2 if the Operator rules to remove it. Reopen: Operator rules R40, or the field is used outside its documented scope.
  D-0125
**G-SECLOAD** (1): Dynamic loader without prefix guard (F-0116, ECS-S5-19-C01). If accepted: A Tier-2/3 module might be reachable through a configured reference; not proven. Reopen: The Operator security decision is recorded, or the loader is guarded.
  F-0116
**G-ACC-HIGH** (1): Accept-as-stated rows with severity HIGH or impact BLOCKS. If accepted: A blocking or high-severity residual would be accepted without a fix. Reopen: Operator rejects; no bulk acceptance (EC-14 D3).
  D-0646
**G-ACC-XPTR** (39): IIAC manifest limitation pointers (EDER-X rows), accept as stated. If accepted: Limitations stay as stated in the manifests; impact still unclassified. Reopen: The manifest or its limitation text changes.
  X-0001 X-0002 X-0003 X-0004 X-0005 X-0006 X-0007 X-0008 X-0009 X-0010 X-0011 X-0012 X-0013 X-0014
  X-0015 X-0016 X-0017 X-0018 X-0019 X-0020 X-0021 X-0022 X-0023 X-0024 X-0025 X-0026 X-0027 X-0028
  X-0029 X-0030 X-0031 X-0032 X-0033 X-0034 X-0035 X-0036 X-0037 X-0038 X-0039
**G-ACC-UNKNOWN** (2): Accept-as-stated rows with impact UNKNOWN (classify first, README 4). If accepted: Acceptance without an impact class is not allowed; classification step first. Reopen: Impact class assigned, or cited paths change.
  D-0641 D-0642
**G-OPDEC** (1): Rows the triage proposal marks as an Operator choice. If accepted: Row stays open until the Operator picks an option. Reopen: Option chosen.
  X-0044

Rows of the accept-as-stated groups (G-ACC-*) have no B or C verdict; they stand on the register disposition `ACCEPTED_AS_STATED_RECORD_REQUIRED`. Impact UNKNOWN rows need a class before any acceptance (README section 4). No acceptance is proposed here.

## 5. R7 batches (rows with no verdict and missing evidence)

Batch 1 (7 rows, disjoint): F-0139 N-0003 N-0004 X-0040 X-0041 X-0042 X-0043
What to read: for each row its `to_read` field in the table. EDER-F-0139: memory platform wiring (Mongo and no-backend branches), its negative tests, docs on supported org-store backends (P5 says "mostly fixed, not fully verified"). The others (N-0003, N-0004, X-0040..43): the row's own owner document and closure condition; no verdict exists in any source.

## 6. R5 and R1/R2 notes

- R5 rows with owner coverage `weak` or `self` in C section 5 (owner task reaches the row only through counters) are marked in `owner_coverage`; a task owner is not a settlement until its block reaches the row.
- R5 rows with `no owner` need an Operator or specification decision to assign one (C section 7, D4); the table gives C's recommendation where it made one.
- R1/R2: most rows are INGESTED or TRIAGED with triage blockers (impact UNKNOWN, closure-condition template, audit need undecided); the `evidence` field names them. Triage is an agent step and precedes closure. 7 R1 rows need a reviewer who is not the implementer. The R2 `tbd` rows (about 87) first need the audit-need decision (C section 7, D2/D2b/D6).
- The verdicts B and C came from reviewer sub-agents of the implementer session without a shell; they are not G6 audits. The table repeats their verdicts and adds an existence check on the current tree only.
