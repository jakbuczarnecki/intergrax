# AFS-W2-03: technical pre-verification record for EDER triage batches 5 to 8 (third record)

- **Specification:** `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-03).
- **Assessed tree:** `development` at `4cc2afcb9` (the verdict files name it as their start head). Evidence cited here was re-checked at `45bf1e64c`.
- **Who produced the verdicts:** a read-only sub-agent of the implementer session, with file access and **no shell**. It ran no test and no gate; every run count it quotes comes from an already committed record. It edited no file. It is an AI agent and may share a model family with the implementer.
- **What this record is:** a **technical pre-verification**. It is **not a G6 audit** (no new chat, no Operator authorization) and **not organisationally independent**. It does not satisfy the independent-audit requirement where `needs_independent_audit` is `yes` and does not decide it where it is `tbd`.
- **Verdicts are reproduced unchanged** in appendices A to D (line endings normalised to LF). A verdict is evidence, not a disposition; the register disposition is set by the implementer after opening the cited file and line itself.
- **This record changes no qualification status and no `needs_independent_audit` value.** It adds no lifecycle state outside INGESTED, TRIAGED and CLOSED.
- **Scope:** 312 rows (batches 5 to 8, 78 rows each), all `INGESTED` in `register.jsonl` before this change. Path prefixes (`RM`, `Q`, `EC`, `R`, ...) are defined at the top of each appendix.

## 1. Result in numbers

| Verdict | Rows | audit `no` | audit `tbd` | audit `yes` |
|---|---:|---:|---:|---:|
| FIXED | 40 | 9 | 31 | 0 |
| PARTIAL | 54 | 22 | 32 | 0 |
| OPEN-TASK | 56 | 15 | 41 | 0 |
| OPEN-UNOWNED | 18 | 2 | 16 | 0 |
| DUPLICATE | 83 | 11 | 72 | 0 |
| NA | 61 | 2 | 59 | 0 |
| **Total** | **312** | **61** | **251** | **0** |

Register effect of this change: **0 rows closed, 0 rows edited in `register.jsonl`.** `partial_inventory.jsonl` gains 312 assessed rows (54 `partial: true` after the correction of 2026-12-12; 45 when first written). Counts per outcome:

| Outcome | Rows |
|---|---:|
| Closed in the register | 0 |
| FIXED, `no`, evidence re-checked, held back because the row is not triaged yet (section 2; was 18 before the correction of 2026-12-12) | 9 |
| FIXED, awaiting G6 audit (`yes`) | 0 |
| FIXED, awaiting the audit-need decision (`tbd`) | 31 |
| PARTIAL | 54 (remainder without an AFS owner: 3) |
| OPEN-TASK (owner task named, coverage checked, section 5) | 56 |
| OPEN-UNOWNED | 18 (plus 3 PARTIAL remainders) |
| DUPLICATE (canonical row named) | 83 |
| NA (scope notes and intended restrictions) | 61 |

## Correction note of 2026-12-12 (independent reader, PR 1676)

An independent reader checked the 61 closure conditions and the section 2 verdicts against their sources. The verdicts in appendices A to D are the original ones and stay unchanged as evidence. This note replaces them where they were wrong. No row is closed, and no owner, severity, impact or `needs_independent_audit` value changed.

**Why the first conditions were wrong.** "Or the ledger states that none exists" let a debt that is the missing proof be settled by writing down that it is missing. RM:396 already says so for these stages. That alternative is removed from every condition. These rows end only with a tracked record, a requalification at an exact SHA, or an Operator or delegate EXCEPTION_ACCEPTED (DP-03, DP-04).

**Verdict corrections, FIXED to PARTIAL (9 rows; the run or ledger line is real, the proof is incomplete):**

| Row | Reason |
|---|---|
| EDER-D-0487 | The run is real (41 passed at b5281543f), but no log or JUnit is cited as preserved and RM:443, RM:2017, RM:2041 do not cite it. Line 14 is only a summary row. |
| EDER-D-0492, 0496, 0499, 0501 | RM:396 confirms the absence of an audit or acceptance record; it does not cure it. |
| EDER-D-0500 | Same, and RM:2037 does not name the four predecessors with their evidence basis. |
| EDER-D-0503 | The logs are in gitignored `.tmp`; the "184/184" figure covers other gate files; RM:2041 does not link HARNESS-FINAL-R2. |
| EDER-D-0539 | The regression test is sound, but `ECS-S5-37/INDEPENDENT_VERDICT.md:54-59` says no TENANT-X gate asserts TASK-scope behaviour. |
| EDER-D-0576 | No preserved artefact found for the 32 passed at b7b6dce70; KR-23 still says "Excluded from the regression selection". |

**FIXED rows that stay FIXED:** EDER-D-0480, 0483, 0485 and 0489 were not closable because RM:2012, 2013, 2015 and 2017 still said "independently audited" with no audit record. DP-05 of `OPERATOR_DECISIONS_EQOA_REMEDIATION.md` (strike unevidenced independence claims, no implied re-audit) covers striking that wording. This PR replaces it in those four rows with "qualified, no independence implied (DP-05)" and adds no claim. EDER-D-0484 and 0490 hold only with the corrected condition (the audited code state must be named). EDER-D-0493, 0502 and 0542 hold. FIXED rows with audit `no`: 9 (was 18).

**DUPLICATE verdicts corrected:**

| Row | Was | Is |
|---|---|---|
| EDER-D-0557 | DUPLICATE of EDER-D-0203 | OPEN-TASK AFS-W6-03. 0203 is about a missing audit result, not the 269 changed files. |
| EDER-D-0564 | DUPLICATE of EDER-D-0208 | OPEN-TASK AFS-W6-04. 0208 is the DUP-X bundle; this row is owned by ROADMAP-REPLAY-X. |
| EDER-D-0574 | DUPLICATE of EDER-D-0254 | OPEN-TASK AFS-W2-03, structural cause AFS-W4E-01. 0254 covers P8-PROC-01 and the GOV findings, not the early merge of PR 480. |
| EDER-D-0540 | DUPLICATE of EDER-D-0441 | Stays DUPLICATE, but 0441 covers only 819 to 831; the 800 to 819 part is carried by this row's own condition. |
| EDER-D-0553 | DUPLICATE of EDER-D-0202 | Stays DUPLICATE of EDER-D-0202 and EDER-D-0203 (the DS-4 audit authorised but not run). |
| EDER-D-0566 | DUPLICATE of EDER-D-0410 | Stays DUPLICATE of EDER-D-0410 and EDER-D-0564 (gitignored artefacts). |
| EDER-D-0570 | DUPLICATE of EDER-D-0166 | Stays DUPLICATE of EDER-D-0166 and EDER-D-0224 (VBN acceptance). |

**Corrected totals** (312 rows): FIXED 40 (audit `no` 9, `tbd` 31); PARTIAL 54 (`no` 22, `tbd` 32); OPEN-TASK 56 (`no` 15, `tbd` 41); OPEN-UNOWNED 18; DUPLICATE 83 (`no` 11, `tbd` 72); NA 61. Audit `no` total stays 61. `partial_inventory.jsonl` has 54 `partial: true` rows.

**Rows that can end only by an Operator EXCEPTION_ACCEPTED or a requalification:** EDER-D-0477, 0481, 0486, 0488, 0491, 0492, 0494, 0496, 0499, 0500, 0501 (record absent), and EDER-D-0535 and 0562 (accepted limitation).

## 2. FIXED rows with `needs_independent_audit=no`: evidence holds, closure held back

The order was to close these 18 rows in the PR 1662 form. They are **not closed**, for one reason found in the register itself: every one of them is `INGESTED` with `next_track=UNCLASSIFIED` and `triage_blockers` `TRACK_UNCLASSIFIED` and `CLOSURE_CONDITION_TEMPLATE`, and its `closure_condition` reads "Not closable before triage". The 28 rows PR 1662 closed were all `TRIAGED` with `next_track` `DOC_PATCH` or `VERIFY_TEST`; the B record states that rows needing a prior triage were not closed. Closing here would move a row from `INGESTED` to `CLOSED` and contradict its own closure condition. Rating a track and authoring a closure condition is the register steward's or owner's step (README section 6), not the implementer's. Decision D1 in section 7 names exactly that step (correction: it is steward work, not an Operator decision); once the 18 rows are `TRIAGED`, they close on the evidence below with no further reading.

Evidence re-checked at `45bf1e64c` (cited file and line exist and say what the verdict claims):

| Row | Verdict evidence | Check at HEAD |
|---|---|---|
| EDER-D-0480 | RM:396 | RM:396 reads "Qualified CLOSED, no independence implied"; holds. |
| EDER-D-0483 | RM:396 | RM:396 same sentence; holds. |
| EDER-D-0484 | RM:2015 | RM:2015 ADR3-IMP-04 row carries "DOCS TREE PIN"; holds. |
| EDER-D-0485 | RM:396 | RM:396 same sentence; holds. |
| EDER-D-0487 | RM:443, RM:2041 | RM:443 HARNESS-QINF-01 CLOSED with audited SHA; RM:2041 present; `ECS-S3-08/V_AUD_INDEPENDENT_VERIFICATION.md:14` states the harness gates file is green; holds. |
| EDER-D-0489 | RM:396 | RM:396 same sentence; holds. |
| EDER-D-0490 | RM:2029 | RM:2029 EBH-2F row carries "DOCS TREE PIN"; holds. |
| EDER-D-0492 | RM:396 | RM:396 lists the stage under "no preserved audit artefact is relied on"; holds. |
| EDER-D-0493 | RM:2035 | RM:2035 EBH-2G row carries "DOCS TREE PIN"; holds. |
| EDER-D-0496 | RM:396 | RM:396 lists the stage as above; holds. |
| EDER-D-0499 | RM:396 | RM:396 lists EBH-2E to EBH-2I as above; holds. |
| EDER-D-0500 | RM:396 | RM:396 lists the predecessors with the same basis; holds. |
| EDER-D-0501 | RM:396 | RM:396 lists HARNESS-QINF-01 as above; holds. |
| EDER-D-0502 | RM:2041 | RM:2041 marks the W4 prerequisite as "QINF prerequisite only" and historical; holds. |
| EDER-D-0503 | RM:2076 | RM:2076 HARNESS-FINAL row states "184/184"; holds. |
| EDER-D-0539 | R\intergrax\memory\default_memory_control_plane.py:886,915 | `intergrax/memory/default_memory_control_plane.py:886,915` call `task_namespace_for_tenant(identity.tenant_id, namespace)`; `ECS-S5-37/INDEPENDENT_VERDICT.md:30,47` record 221 passed and the A3-012 regression check; holds. |
| EDER-D-0542 | EC\ECS-S5-16\V_AUD_INDEPENDENT_VERIFICATION.md:33 | `ECS-S5-16/V_AUD_INDEPENDENT_VERIFICATION.md:33` records the P1 and P0 gates exit 0; holds. |
| EDER-D-0576 | KRR:42 | `arch_freeze_program/KNOWN_RED_REGISTER.md:42` (KR-23) records 32 passed at b7b6dce70 with the mcp extra; holds. |

No cited line was missing or contradicted at HEAD. The roadmap line numbers did not shift between the assessed tree and HEAD for these rows.

### FIXED rows awaiting the audit-need decision (`tbd`): 31

Not closed and not re-checked for closure (the decision comes first). Their `needs_independent_audit` stays `tbd`.

EDER-D-0174, EDER-D-0184, EDER-D-0236, EDER-D-0257, EDER-D-0259, EDER-D-0322, EDER-D-0376, EDER-D-0390, EDER-D-0402, EDER-D-0403, EDER-D-0413, EDER-D-0435, EDER-D-0459, EDER-D-0463, EDER-D-0466, EDER-D-0467, EDER-D-0468, EDER-D-0509, EDER-D-0512, EDER-D-0514, EDER-D-0515, EDER-D-0517, EDER-D-0518, EDER-D-0521, EDER-D-0523, EDER-D-0524, EDER-D-0528, EDER-D-0532, EDER-D-0551, EDER-N-0003, EDER-N-0004

### FIXED rows awaiting G6 audit (`yes`): 0

No row in batches 5 to 8 carries `needs_independent_audit=yes`.

## 3. DUPLICATE rows (83 after the correction of 2026-12-12)

A duplicate names the canonical row that carries the obligation. No row is superseded here: `SUPERSEDED` is outside the lifecycle states this change may use (the register triage test contract allows INGESTED, TRIAGED and CLOSED; the same constraint kept 13 supersessions out of the B record). All 86 canonical rows are outside batches 5 to 8; their register state is shown.

| Row | audit | Canonical row(s) | Canonical state (register) | Reviewer note |
|---|---|---|---|---|
| EDER-D-0181 | tbd | EDER-D-0179 | EDER-D-0179: INGESTED/UNCLASSIFIED | Same exclusion list at RM:2063. |
| EDER-D-0183 | tbd | EDER-D-0179 | EDER-D-0179: INGESTED/UNCLASSIFIED | Same provider exclusion, X-2. |
| EDER-D-0262 | tbd | EDER-D-0267 | EDER-D-0267: INGESTED/UNCLASSIFIED | Same unclaimed label. |
| EDER-D-0263 | tbd | EDER-D-0266 | EDER-D-0266: INGESTED/UNCLASSIFIED | Same ACCEPT_SCOPED state. |
| EDER-D-0277 | tbd | EDER-D-0273 | EDER-D-0273: INGESTED/UNCLASSIFIED | Same P0 closure-record audit. |
| EDER-D-0278 | tbd | EDER-D-0274, EDER-D-0275 | EDER-D-0274: INGESTED/UNCLASSIFIED; EDER-D-0275: INGESTED/UNCLASSIFIED | Same two process-termination gaps. |
| EDER-D-0284 | tbd | EDER-D-0281 | EDER-D-0281: INGESTED/UNCLASSIFIED | Same P2 closure-record audit. |
| EDER-D-0288 | tbd | EDER-D-0286 | EDER-D-0286: INGESTED/UNCLASSIFIED | Same P3 closure-record audit. |
| EDER-D-0289 | tbd | EDER-D-0287 | EDER-D-0287: INGESTED/UNCLASSIFIED | Same P3 exclusions. |
| EDER-D-0290 | tbd | EDER-D-0268 | EDER-D-0268: INGESTED/UNCLASSIFIED | Also covers D-0269 and D-0270. |
| EDER-D-0292 | tbd | EDER-D-0268 | EDER-D-0268: INGESTED/UNCLASSIFIED | Parent R1 open. |
| EDER-D-0294 | tbd | EDER-D-0296 | EDER-D-0296: INGESTED/UNCLASSIFIED | Business exactly-once is part of P09-B. |
| EDER-D-0295 | tbd | EDER-D-0268 | EDER-D-0268: INGESTED/UNCLASSIFIED | Parent R1 open. |
| EDER-D-0297 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | DIM6, DIM17 and IMPL-01 open. |
| EDER-D-0300 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0301 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0302 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0304 | tbd | EDER-D-0309 | EDER-D-0309: INGESTED/UNCLASSIFIED | Same cross-process SQLite debt. |
| EDER-D-0320 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0321 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0323 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | DIM6 and DIM17 open. |
| EDER-D-0329 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0330 | tbd | EDER-D-0339 | EDER-D-0339: INGESTED/UNCLASSIFIED | Same blocked ratification. |
| EDER-D-0331 | tbd | EDER-D-0344 | EDER-D-0344: INGESTED/UNCLASSIFIED | OD-02 is within OD-02..10. |
| EDER-D-0332 | tbd | EDER-D-0344 | EDER-D-0344: INGESTED/UNCLASSIFIED | Same unresolved OD set; retention and SLO also in D-0341. |
| EDER-D-0336 | tbd | EDER-D-0340 | EDER-D-0340: INGESTED/UNCLASSIFIED | Same D03-B/C block. |
| EDER-D-0337 | tbd | EDER-D-0341 | EDER-D-0341: INGESTED/UNCLASSIFIED | Same OD-06/07. |
| EDER-D-0342 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q parent chain. |
| EDER-D-0343 | tbd | EDER-D-0371, EDER-D-0354 | EDER-D-0371: INGESTED/UNCLASSIFIED; EDER-D-0354: INGESTED/UNCLASSIFIED | Same two gaps. |
| EDER-D-0345 | tbd | EDER-D-0340 | EDER-D-0340: INGESTED/UNCLASSIFIED | Same D03-B/C block. |
| EDER-D-0346 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q parent chain. |
| EDER-D-0347 | tbd | EDER-D-0339 | EDER-D-0339: INGESTED/UNCLASSIFIED | Same blocked D03-A ratification. |
| EDER-D-0349 | tbd | EDER-D-0340, EDER-D-0270 | EDER-D-0340: INGESTED/UNCLASSIFIED; EDER-D-0270: INGESTED/UNCLASSIFIED | Same blocked stages. |
| EDER-D-0351 | tbd | EDER-D-0339 | EDER-D-0339: INGESTED/UNCLASSIFIED | Same D03-A parent. |
| EDER-D-0352 | tbd | EDER-D-0340 | EDER-D-0340: INGESTED/UNCLASSIFIED | Same D03-B/C block. |
| EDER-D-0353 | tbd | EDER-D-0341 | EDER-D-0341: INGESTED/UNCLASSIFIED | Same OD-06/07. |
| EDER-D-0360 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q not-qualified state. |
| EDER-D-0363 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | R7-Q and IMPL-01 chain open (RM:330, 563); exclusion X-1. |
| EDER-D-0365 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q parent chain. |
| EDER-D-0366 | tbd | EDER-D-0395 | EDER-D-0395: INGESTED/UNCLASSIFIED | Gate A. |
| EDER-D-0367 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q parent chain. |
| EDER-D-0369 | tbd | EDER-D-0344 | EDER-D-0344: INGESTED/UNCLASSIFIED | Same OD-02..08 decisions. |
| EDER-D-0370 | tbd | EDER-D-0340 | EDER-D-0340: INGESTED/UNCLASSIFIED | Same D03-B/C block. |
| EDER-D-0379 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0386 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0388 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | R7-Q not qualified. |
| EDER-D-0389 | tbd | EDER-D-0285 | EDER-D-0285: INGESTED/UNCLASSIFIED | Global FRZ open. |
| EDER-D-0391 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0394 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q parent chain. |
| EDER-D-0396 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q parent chain. |
| EDER-D-0404 | tbd | EDER-D-0397 | EDER-D-0397: INGESTED/UNCLASSIFIED | FRZ-REG-01..10 still open; owner AFS-W7-16. |
| EDER-D-0406 | tbd | EDER-D-0397 | EDER-D-0397: INGESTED/UNCLASSIFIED | FRZ-REG open, AFS-W7-16. |
| EDER-D-0455 | tbd | EDER-D-0449 | EDER-D-0449: INGESTED/UNCLASSIFIED | Audit ACCEPTED (EC\ECS-S4-02\AUDIT_REPORT.md:96); RM:480 not updated; AFS-W6-05. |
| EDER-D-0456 | tbd | EDER-D-0449 | EDER-D-0449: INGESTED/UNCLASSIFIED | As D-0455. |
| EDER-D-0457 | tbd | EDER-D-0450 | EDER-D-0450: INGESTED/UNCLASSIFIED | Audit PASS_SCOPED (EC\ECS-S4-02\AUDIT_REPORT.md:97); RM:489 not updated; AFS-W6-05. |
| EDER-D-0458 | tbd | EDER-D-0450 | EDER-D-0450: INGESTED/UNCLASSIFIED | As D-0457. |
| EDER-D-0461 | tbd | EDER-D-0269 | EDER-D-0269: INGESTED/UNCLASSIFIED | Same PROD-Q-P1 live slice. |
| EDER-D-0464 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0465 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Same R7-Q open state. |
| EDER-D-0469 | tbd | EDER-D-0194 | EDER-D-0194: INGESTED/UNCLASSIFIED | Same missing CONFIG-X-FINAL row (RM:497-500). |
| EDER-D-0472 | tbd | EDER-D-0249 | EDER-D-0249: INGESTED/UNCLASSIFIED | Same HARNESS-W4 child chain, prose only at RM:2042. |
| EDER-D-0475 | tbd | EDER-D-0270 | EDER-D-0270: INGESTED/UNCLASSIFIED | Also covers D-0269. |
| EDER-D-0497 | no | EDER-D-0213 | EDER-D-0213: INGESTED/UNCLASSIFIED | Same Mongo vendor evidence gap. |
| EDER-D-0506 | tbd | EDER-F-0073 | EDER-F-0073: INGESTED/DOC_PATCH | Logs not retained; disclosed at line 223 of the same record. |
| EDER-D-0516 | tbd | EDER-D-0180 | EDER-D-0180: INGESTED/UNCLASSIFIED | Already judged FIXED; child rows at RM:2062-2069. |
| EDER-D-0519 | tbd | EDER-D-0215 | EDER-D-0215: INGESTED/UNCLASSIFIED | EBH-3-R1/R2 still only in prose; D-0215 is OPEN-UNOWNED |
| EDER-D-0530 | tbd | EDER-D-0206 | EDER-D-0206: INGESTED/UNCLASSIFIED | FIXED; run PASSED at EC\ECS-S3-05\ECS_S3_05_RESIDUAL_NODES_RUN.md:21 |
| EDER-D-0533 | tbd | EDER-D-0246 | EDER-D-0246: INGESTED/UNCLASSIFIED | PARTIAL: audit exists, EC\ECS-S4-01\V_AUD_INDEPENDENT_AUDIT.md:6, but is not cited |
| EDER-D-0534 | tbd | EDER-D-0246 | EDER-D-0246: INGESTED/UNCLASSIFIED | PARTIAL: auditor rerun 45 passed; raw logs not committed |
| EDER-D-0540 | no | EDER-D-0441 | EDER-D-0441: INGESTED/UNCLASSIFIED | PARTIAL: gates green; carrier reclassification is AFS-W5-01 |
| EDER-D-0544 | tbd | EDER-D-0273 | EDER-D-0273: INGESTED/UNCLASSIFIED | PARTIAL: P0/P2/P3 gates replayed at ce8b857c1; historical log absent; AFS-W6-06 |
| EDER-D-0548 | tbd | EDER-D-0442 | EDER-D-0442: INGESTED/UNCLASSIFIED | PARTIAL: C-1/C-2 green; re-audit is AFS-W6-03 |
| EDER-D-0549 | tbd | EDER-D-0443 | EDER-D-0443: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W6-03 (F-03) |
| EDER-D-0550 | tbd | EDER-D-0444 | EDER-D-0444: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W6-03 |
| EDER-D-0553 | no | EDER-D-0202 | EDER-D-0202: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W6-03 |
| EDER-D-0554 | no | EDER-D-0201 | EDER-D-0201: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W6-03; scope excludes the 14400 s soak |
| EDER-D-0557 | no | EDER-D-0203 | EDER-D-0203: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W6-03 |
| EDER-D-0560 | no | EDER-D-0222 | EDER-D-0222: INGESTED/UNCLASSIFIED | FIXED: ledger row at RM:2237 |
| EDER-D-0561 | no | EDER-D-0162 | EDER-D-0162: INGESTED/DECISION | Still needs Operator disposition, W4REC:132; AFS-W2-03 |
| EDER-D-0564 | no | EDER-D-0208 | EDER-D-0208: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W6-04 |
| EDER-D-0565 | no | EDER-D-0408 | EDER-D-0408: INGESTED/UNCLASSIFIED | FIXED; RM:573-574 still says the FAIL is retained |
| EDER-D-0566 | no | EDER-D-0410 | EDER-D-0410: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W6-04 |
| EDER-D-0570 | no | EDER-D-0166 | EDER-D-0166: INGESTED/DECISION | Still OPEN; VBN part is EDER-D-0224, AFS-W7-04 |
| EDER-D-0574 | no | EDER-D-0254 | EDER-D-0254: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W2-03; structural cause AFS-W4E-01 |
| EDER-D-0575 | no | EDER-D-0254 | EDER-D-0254: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W2-03; recorded at RM:578, not waived |
| EDER-D-0577 | no | EDER-D-0255 | EDER-D-0255: INGESTED/UNCLASSIFIED | OPEN-TASK AFS-W2-03 |

No canonical row is CLOSED; every canonical row is itself still open, so a duplicate does not become closed by its canonical.

Special case: EDER-D-0519 duplicates EDER-D-0215, which batch 6 itself records as OPEN-UNOWNED (not in these batches).

## 4. NA rows (61) and PARTIAL rows (45 as first assessed; 9 more after the correction of 2026-12-12)

### NA

Scope notes, intended restrictions and historical remarks; the reviewer found no debt in them. N/A is a decided state only as `SUPERSEDED` or `WITHDRAWN` (`eder_freeze_counters.py`), both outside the allowed lifecycle states here, so the rows stay open with the verdict recorded.

| Row | audit | Verdict |
|---|---|---|
| EDER-D-0182 | tbd | RM:2062 | Scope note; environment is stated. |
| EDER-D-0230 | tbd | RM:2018 | Row says "initial"; current set is 225 rows / 26 families. |
| EDER-D-0258 | tbd | RM:578-579 | Ordering rule only; both stages have closed. |
| EDER-D-0261 | tbd | RM:2252 | Process note. |
| EDER-D-0267 | tbd | RM:2250 | Label deliberately not claimed. |
| EDER-D-0291 | tbd | RM:2229 | Path B scope decision, as D-0272. |
| EDER-D-0299 | tbd | RM:2209 | Scope note. |
| EDER-D-0305 | tbd | RM:2187 | Rejected R4 lineage kept on purpose. |
| EDER-D-0306 | tbd | RM:2190 | Rejected R4 lineage kept on purpose. |
| EDER-D-0307 | tbd | RM:2191 | A1 scope note. |
| EDER-D-0308 | tbd | RM:2189 | A1 scope note. |
| EDER-D-0312 | tbd | RM:2187 | Scope note. |
| EDER-D-0313 | tbd | RM:2192 | A1 scope note. |
| EDER-D-0314 | tbd | RM:2212 | Scope note. |
| EDER-D-0315 | tbd | RM:2213 | Scope note. |
| EDER-D-0316 | tbd | RM:2214 | Supersession note. |
| EDER-D-0317 | tbd | RM:2215 | Scope note. |
| EDER-D-0324 | tbd | RM:2211 | DIM16 accepted under Package D; Section C only records it did not re-accept. |
| EDER-D-0333 | tbd | RM:2199 | Intended restriction. |
| EDER-D-0335 | tbd | RM:2197 | Authority note; authority sits on the parent row. |
| EDER-D-0338 | tbd | RM:2197 | Authority note. |
| EDER-D-0348 | tbd | RM:2198 | Intended restriction. |
| EDER-D-0355 | tbd | RM:2196 | Sequencing note. |
| EDER-D-0356 | tbd | RM:2222 | No monolithic artifact was claimed; FULL run is AFS-W7-02. |
| EDER-D-0357 | tbd | RM:2222 | Historical label kept; later C replay is closure-grade. |
| EDER-D-0373 | tbd | RM:2216 | Scope note. |
| EDER-D-0377 | tbd | RM:2218 | Scope note. |
| EDER-D-0381 | tbd | RM:2221 | Scope note. |
| EDER-D-0382 | tbd | RM:2220 | Declared profile scope. |
| EDER-D-0392 | tbd | RM:2225 | Scope note. |
| EDER-D-0414 | tbd | RM:581 | Post-freeze closure condition, not a defect. |
| EDER-D-0415 | tbd | RM:581 | Planned post-freeze work; status statement only. |
| EDER-D-0416 | tbd | RM:584 | SCENARIO-GATE blocking is the intended order. |
| EDER-D-0417 | tbd | RM:584 | Entry condition of a post-freeze gate. |
| EDER-D-0420 | tbd | RM:583 | Planned post-freeze work; status statement only. |
| EDER-D-0421 | tbd | RM:583 | Describes the reference scenario's scope. |
| EDER-D-0422 | tbd | RM:583 | Ordering note. |
| EDER-D-0424 | tbd | RM:582 | Planned post-freeze work; status statement only. |
| EDER-D-0425 | tbd | `Q\sef\ASF_SEF_OPERATOR_DECISION_REGISTER.md:14` | Decided: Option 4 is not authorized. |
| EDER-D-0426 | tbd | RM:581-582 | Post-freeze ordering condition. |
| EDER-D-0437 | tbd | RM:2010 | Scope note. |
| EDER-D-0462 | tbd | RM:280 | Intended restriction, as D-0272. |
| EDER-D-0471 | tbd | RM:1813 | Pre-wave EVOL-X scope note; stage since closed. |
| EDER-D-0511 | tbd | `Q\enterprise_quality_oversight\campaign_a\A2\cert_rows.jsonl` | Describes a reading limit of the campaign, not a product or record defect. |
| EDER-D-0535 | no | R\...\campaign_a\A2\cert_rows.jsonl (TRACE-X) | Describes the assessor's sampling, not a platform defect |
| EDER-D-0543 | tbd | R\...\campaign_a\A2\cert_rows.jsonl:36 | Describes the assessor's sampling, not a platform defect |
| EDER-D-0547 | tbd | R\...\campaign_a\A2\cert_rows.jsonl:36 | Assessor scope note; TENANT-X evidence is judged in 0538-0542 |
| EDER-D-0562 | no | Q\EBH_6_E01_PRE_01_INDEPENDENT_ACCEPTANCE_RECORD.md:7,11 | Record states its SHA and scope limit openly |
| EDER-D-0579 | tbd | RM (PDC-X row) | Assessor scope note: status and dependency only |
| EDER-D-0580 | tbd | RM:580 | Scope note: registers were assigned to another batch |
| EDER-D-0581 | tbd | RM:580 | Scope note; stage is openly still open |
| EDER-D-0582 | tbd | RM (SCENARIO-FACTORY-X row) | Scope note only |
| EDER-D-0583 | tbd | RM (SEF-X row) | Scope note only |
| EDER-D-0584 | tbd | RM (SCENARIO-READINESS-X row) | Scope note only |
| EDER-D-0585 | tbd | RM:584 | Assessor scope note; FRZ-PRD-01 split is AFS-W5-04 |
| EDER-D-0586 | tbd | RM:584 | Scope note; gate is openly BLOCKED |
| EDER-D-0587 | tbd | RM (T-IGX-010-B row) | Scope note only |
| EDER-D-0589 | tbd | W4REC:130 | Search caveat; the missing audit itself is tracked as EQOA-A2-015 |
| EDER-D-0590 | tbd | W4REC:130 | Historical date note, no defect stated |
| EDER-D-0591 | tbd | Q\pre_ent_enterprise_certification | Scope note: documentation publication only |
| EDER-D-0596 | tbd | R\...\campaign_a\A2\cert_rows.jsonl | Template placeholder, no subject |

### PARTIAL (each one is `partial: true` in `partial_inventory.jsonl`)

| Row | audit | Owner task named | Verdict |
|---|---|---|---|
| EDER-D-0177 | tbd | AFS-W7-04 | `Q\ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:66-68`; AFS-W7-04 | FORMAL-B6 and ACCEPTED-BASELINE closed; VBN-PARTIAL remains. |
| EDER-D-0264 | tbd | AFS-W6-13 | AFS-W6-13 | G-SKILL limited (RM:410), EVOL-X published, pin durability fixed; F10, HIST04-B/C, 034-D/G remain. |
| EDER-D-0293 | tbd | AFS-W7-15 | AFS-W7-15; HTTPT:728, 812, 933 | HTTP CREATE, ACCEPT, CANCEL covered with fake provider; live end-to-end excluded (X-1). |
| EDER-D-0310 | tbd | AFS-W3-02 | RM:2211; AFS-W3-02 | DIM16 accepted scoped in Package D; S2b debt remains in FRZ-PRD-05 (MX:915). |
| EDER-D-0311 | tbd | AFS-W6-06 | RM:2187; AFS-W6-06 | Scoped acceptance recorded; closure record not audited. |
| EDER-D-0319 | tbd | AFS-W5-04, AFS-W7-21 | RM:2187; AFS-W5-04, AFS-W7-21 | D1-D3 closed scoped; R7-Q, PROD-Q and global FRZ open. |
| EDER-D-0328 | tbd | AFS-W5-04 | AFS-W5-04; RM:2209 | DIM20 closed scoped by Package P; DIM6, DIM17 and parent sign-off remain. |
| EDER-D-0334 | tbd | AFS-W6-06 | RM:2197; AFS-W6-06 | P1-P6 and P7 accepted scoped; readiness row itself still READY FOR AUDIT. |
| EDER-D-0344 | tbd | none named | RM:2197,2199 | 03/04/05 accepted, 08 direction only; 02, 06, 07 open. Remainder unowned, see D-0339. |
| EDER-D-0359 | tbd | AFS-W6-06 | AFS-W6-06; RM:2207 | R2 implemented and lab-passed, so "blocked" is stale; audit and closure remain. |
| EDER-D-0362 | tbd | AFS-W7-15 | AFS-W7-15; IMPL:45-52 | SQLite bundle exists, 9 passed recorded; production durability NOT PROVEN. |
| EDER-D-0364 | tbd | none named | ANCHOR:87-93; scripts\qualification\pis_create_provenance_inventory.py:31 | Inventory and PIS-only check exist, run recorded; implementation stopped on unowned D03 ruling. |
| EDER-D-0372 | tbd | AFS-W7-15 | AFS-W7-15; HTTPT:728, 812, 933 | Strict HTTP tests now exist; full dynamic bypass proof still not claimed (RM:2216). |
| EDER-D-0384 | tbd | AFS-W6-06 | AFS-W6-06; RM:2208 | IMPL-01 is implemented, so "NOT STARTED" is stale; audit remains. |
| EDER-D-0385 | tbd | AFS-W5-04 | AFS-W5-04; RM:2209 | Interpretation B accepted, scoped to CREATE, ACCEPT_QUOTE, CANCEL; R7-Q gate still open. |
| EDER-D-0387 | tbd | AFS-W7-19 | Q\PROD_Q_R1_R7_Q_IMPL_01_R2_FINAL_DURABILITY_AND_QUALIFICATION.md:29-52; AFS-W7-19 | Lab gates recorded, unaudited; production GCA durability NOT PROVEN. |
| EDER-D-0393 | tbd | AFS-W7-17 | Q\PROD_Q_R1_R7_Q_STABLE_CREATE_IDENTITY_SCOPED_QUALIFICATION_EVIDENCE.md:42; AFS-W7-17 | Implemented; recorded run 23 passed at 1bf97ce8; independent audit missing. |
| EDER-D-0405 | tbd | AFS-W6-13 | AFS-W6-13 | AUD-QUALX replayed P5 manifest, 630 passed; no separate P5 audit; RM:2231 stale. |
| EDER-D-0436 | tbd | AFS-W7-04 | Q\ARCH_FREEZE_W2_04_CLOSED_WORLD_BND03_TYP_RECORD.md:93-94; AFS-W7-04 | B6 and baseline blockers recorded closed; VBN acceptance remains. |
| EDER-D-0460 | tbd | AFS-W5-04 | RM:562; AFS-W5-04 | Own row added (DP-41); live qualification still open, X-1. |
| EDER-D-0473 | tbd | none named | RM:2065 | Row and SHA added; AW-7C qualification document still says READY FOR AUDIT. Remainder has no AFS owner. |
| EDER-D-0474 | tbd | AFS-W5-03 | AFS-W5-03; AFP\PT_FRZ_RR_FORMAL_CLOSEOUT_RECORD.md:20-23 | Path B audited PASS_WITH_FINDINGS and node closed; RM:2229 still says audit pending. |
| EDER-D-0476 | tbd | AFS-W7-02 | AFS-W7-02 | Dimension A run done (630 passed); full run remains. |
| EDER-D-0477 | no | AFS-W7-09 | RM:396; AFS-W7-09 | EBH-2E claim qualified; results and record still absent. |
| EDER-D-0481 | no | AFS-W7-05 | RM:396; AFS-W7-05 | Claim qualified; results still absent. |
| EDER-D-0486 | no | AFS-W7-05 | RM:396; AFS-W7-05 | Claim qualified; results still absent. |
| EDER-D-0488 | no | AFS-W7-05 | RM:396; AFS-W7-05 | Closure basis qualified; still no W3-specific record. |
| EDER-D-0491 | no | AFS-W5-03 | RM:2019-2040; AFS-W5-03 | Rejection row labelled, child SHAs present; child closures remain ledger-only. |
| EDER-D-0494 | no | AFS-W5-03 | RM:396; AFS-W5-03 | Parent qualified; its child rows are not named there. |
| EDER-D-0504 | tbd | AFS-W5-03 | RM:397; AFS-W5-03 | Roadmap basis corrected; W4 record still says READY FOR AUDIT without a status-owner header. |
| EDER-D-0505 | tbd | AFS-W7-17 | `Q\ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md:214-215`; AFS-W7-17 | Both SHAs disclosed; no replay at the closure SHA. |
| EDER-D-0508 | tbd | AFS-W7-05 | RM:396, RM:398; AFS-W7-05 | GOV-X1 claim qualified; DP-09 still asks for an artefact. |
| EDER-D-0510 | tbd | AFS-W7-05 | RM:396; AFS-W7-05 | Basis qualified; logs still absent. |
| EDER-D-0513 | tbd | AFS-W7-05 | RM:397, RM:2061; AFS-W7-05 | Tests and replay basis exist; no dedicated record or log. |
| EDER-D-0520 | tbd | AFS-W5-03, AFS-W6-04 | RM:394,397; AFS-W5-03, AFS-W6-04 | Independence disclaimed, replay basis named; row wording and replay currency remain |
| EDER-D-0522 | tbd | AFS-W5-03 | RM:394,397; same EBH-4 record:1405; AFS-W5-03 | Wording disclaimed; no acceptance artefact exists and RM:467 still says accepted |
| EDER-D-0527 | tbd | AFS-W7-05 | Q\HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md:138-142; AFS-W7-05 | Named nodes resolved; seven failures unclassifiable because node ids were not recorded |
| EDER-D-0536 | no | AFS-W6-05 | W208:199; AFS-W6-05 | Hashed CI run now exists (727 tests, 3 failed); requalification remains |
| EDER-D-0537 | no | AFS-W3-22, AFS-W6-05 | W208:206-212; AFS-W3-22, then AFS-W6-05 | Three P6 nodes red at c3ee10e61; module still unclassified in tree |
| EDER-D-0538 | no | AFS-W5-01 | W208:197; AFS-W5-01 | Current tenant_x suite 213 passed; delta gate still pinned to old range |
| EDER-D-0541 | no | AFS-W6-06 | RM:396; AFS-W6-06 | Independence disclaimed; later separate-session verdict qualifies no FRZ-TEN row |
| EDER-D-0567 | no | AFS-W6-11 | Q\ebh_7_p03_independent_replay\MANIFEST.json:21-38; AFS-W6-11 | 146e7acf replayed, 6 failed; current pin replayed, 2 failed and 720 passed |
| EDER-D-0573 | no | AFS-W6-06 | RM:409; AFS-W6-06 | C5/C8 ruled with scope; R-P8-01 re-verification at freeze SHA remains |
| EDER-D-0578 | no | AFS-W4-02 | Q\IIAC_POLICY_ACTIVATION_RECORD.json:4-6; AFS-W4-02 | Now IN_FORCE; closure is bound to G2 |
| EDER-D-0595 | tbd | AFS-W6-13 | RM:410; AFS-W6-13 | G-SKILL ruled a scoped limitation; SKILL-X closure still conditional, cf. EDER-D-0427 |

Remainder with no AFS owner: EDER-D-0473, EDER-D-0344, EDER-D-0364. They are listed again as unowned work in section 6 and decision D4.

## 5. OPEN-TASK rows (53 as first assessed; 56 after the correction of 2026-12-12): owner task and coverage check

Each row names an owning task of the specification. The coverage check reads that task's block in `ARCH_FREEZE_DELIVERY_SPECIFICATION.md` and asks whether the block's goal, scope or requirements reach the row. `yes` = the block text reaches the row; `weak` = the block reaches it only through counters or a family name; `self` = the task is AFS-W2-03. **No row was found uncovered**, so none is reclassified as UNOWNED; the `weak` rows are listed so the owner knows what to carry.

| Row | audit | Owner task(s) | Coverage | Basis | Verdict |
|---|---|---|---|---|---|
| EDER-D-0175 | tbd | AFS-W7-22 | yes | AFS-W7-22: block: ENTRY, L499 check (spec L1217) | Mechanical freeze entry check not yet executed. |
| EDER-D-0176 | tbd | AFS-W6-08 | yes | AFS-W6-08: block: ENT-AUDIT runs, ENT-AUDIT-X CLOSED per N3 (spec L1047) | Enterprise audit at the freeze SHA still owed; closure in W8. |
| EDER-D-0178 | tbd | AFS-W5-04 | yes | AFS-W5-04: block: Checklist A/B split, X-1 and X-2 recorded (spec L887); the live slice stays OPEN by design under X-1 | Live slice is split out under exclusion X-1. |
| EDER-D-0229 | tbd | AFS-W5-03 | yes | AFS-W5-03: block: roadmap statements aligned to evidence, no statement exceeds evidence (spec L877-885) | RM:2018 still claims an audit with one SHA and no record link. |
| EDER-D-0260 | tbd | AFS-W7-21 | weak | AFS-W7-21: block (spec L1208) consolidates promotions and verifies counters; it promotes no row itself, so the row is covered as a counter input only, the promotion belongs to the family tasks | FRZ promotion is still to come. |
| EDER-D-0265 | tbd | AFS-W7-02 | yes | AFS-W7-02: block: FREEZE certifying run L1-L3 FULL (spec L1121) | Full regression still NOT RUN (PRE\PRE_ENT_WAVE6_CROSS_AUDIT_REPORT.md:81). |
| EDER-D-0266 | tbd | AFS-W6-13 | yes | AFS-W6-13: block: predecessor closure verification, 10/10 CLOSED (spec L1094); only the predecessor-closure part of D-0592, its other blockers (G-SKILL, F10, OD-HIST04-A/B/C, 034-C/D/G/H) are named in the row, not in the block | Still ACCEPT_SCOPED; W6-13 closes the ten stage predecessors. |
| EDER-D-0285 | tbd | AFS-W7-21 | weak | AFS-W7-21: block (spec L1208) consolidates promotions and verifies counters; it promotes no row itself, so the row is covered as a counter input only, the promotion belongs to the family tasks | Global checklist still open; this task verifies the counters. |
| EDER-D-0298 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | Package P closure record has no independent audit. |
| EDER-D-0303 | tbd | AFS-W7-21 | weak | AFS-W7-21: block (spec L1208) consolidates promotions and verifies counters; it promotes no row itself, so the row is covered as a counter input only, the promotion belongs to the family tasks | No FRZ promotion. |
| EDER-D-0309 | tbd | AFS-W5-10, AFS-W7-04 | yes | AFS-W5-10: block: VBN dossier final incl. SQLite annex (spec L948); AFS-W7-04: block: VBN sections plus SQLite annex accepted independently (spec L1141) | VBN:81,137 require a fail-closed guard shown on every SQLite touchpoint. |
| EDER-D-0318 | tbd | AFS-W3-02 | yes | AFS-W3-02: block: Requirements name FRZ-PRD-05 remediation (spec L356) | FRZ-PRD-05 scope names it (MX:915); only hook_blocked has a store read-back test. |
| EDER-D-0326 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | Section C closure record not independently audited. |
| EDER-D-0354 | tbd | AFS-W5-04 | yes | AFS-W5-04: block: Checklist A/B split, X-1 and X-2 recorded (spec L887); the live slice stays OPEN by design under X-1 | Live environment qualification; FRZ-PRD-08 live part, X-1. |
| EDER-D-0358 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | E.1 closure record not audited. |
| EDER-D-0361 | tbd | AFS-W7-21 | weak | AFS-W7-21: block (spec L1208) consolidates promotions and verifies counters; it promotes no row itself, so the row is covered as a counter input only, the promotion belongs to the family tasks | No FRZ promotion; family tasks W7-15, W7-17, W7-19 promote. |
| EDER-D-0368 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | Anchor-gate record still unaudited (RM:2204); PROD-Q architecture scope. |
| EDER-D-0374 | tbd | AFS-W7-21 | weak | AFS-W7-21: block (spec L1208) consolidates promotions and verifies counters; it promotes no row itself, so the row is covered as a counter input only, the promotion belongs to the family tasks | No FRZ promotion. |
| EDER-D-0375 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | Only historical run at 4dfbf4e (16 passed); no later replay found under EC. |
| EDER-D-0378 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | ADR-01 closure documents still pending audit (RM:2217). |
| EDER-D-0383 | tbd | AFS-W7-19 | yes | AFS-W7-19: family promotion SEC (spec L1180, L1205), X-1 and X-2 recorded | SEC-01 and SEC-04 open (CHK:204, 207); SEC-04 live part is X-1. |
| EDER-D-0418 | tbd | AFS-W5-04 | yes | AFS-W5-04: block: Checklist A/B split, X-1 and X-2 recorded (spec L887); the live slice stays OPEN by design under X-1 | Live slice before rollout; exclusion X-1. |
| EDER-D-0452 | tbd | AFS-W6-05 | yes | AFS-W6-05: block: STATE-X and TRACE-X requalification (spec L1020) | RM:2107 still READY FOR AUDIT. |
| EDER-D-0453 | tbd | AFS-W6-05 | yes | AFS-W6-05: block: STATE-X and TRACE-X requalification (spec L1020) | RM:2110 still READY FOR AUDIT. |
| EDER-D-0454 | tbd | AFS-W6-05 | yes | AFS-W6-05: block: STATE-X and TRACE-X requalification (spec L1020) | RM:2114 still READY FOR AUDIT. |
| EDER-D-0478 | no | AFS-W5-03 | yes | AFS-W5-03: block: roadmap statements aligned to evidence, no statement exceeds evidence (spec L877-885) | RM:2011 does not separate audited SHA from fix commit. |
| EDER-D-0479 | no | AFS-W7-09 | weak | AFS-W7-09: family promotion CTR at M3 (spec L1180, L1195) asks per-row evidence at M3; it names the family, not this drift | LLM adapter surface drifted; contract family is re-accepted at M3. |
| EDER-D-0482 | no | AFS-W5-03 | yes | AFS-W5-03: block: roadmap statements aligned to evidence, no statement exceeds evidence (spec L877-885) | RM:2013 still lacks the later SHAs b466e0a and b672811 (EQOA-A5-005). |
| EDER-D-0495 | no | AFS-W7-09 | weak | AFS-W7-09: family promotion CTR at M3 (spec L1180, L1195) asks per-row evidence at M3; it names the family, not this drift | RAG surface drifted; needs evidence at M3. |
| EDER-D-0498 | no | AFS-W7-05 | yes | AFS-W7-05: block: historical-PASS requalification, families include STA and HRN (spec L1151) | Memory control plane drifted; state family is requalified at M3. |
| EDER-D-0507 | tbd | AFS-W7-17 | yes | AFS-W7-17: family promotion REL (spec L1180, L1203) | Audit confirmed the gap (`EC\ECS-S5-21\V_AUD_INDEPENDENT_VERIFICATION.md:57`); needs a SHA-to-delta requalification. |
| EDER-D-0525 | tbd | AFS-W7-05 | yes | AFS-W7-05: block: historical-PASS requalification, families include STA and HRN (spec L1151) | RM:398 and W4REC:138 still require an artefact or audit |
| EDER-D-0526 | tbd | AFS-W7-05 | yes | AFS-W7-05: block: historical-PASS requalification, families include STA and HRN (spec L1151) | Original logs absent; needs fresh evidence at M3 |
| EDER-D-0529 | tbd | AFS-W7-05 | yes | AFS-W7-05: block: historical-PASS requalification, families include STA and HRN (spec L1151) | Same missing audit artefact as W7, W4REC:138 |
| EDER-D-0531 | tbd | AFS-W7-05 | yes | AFS-W7-05: block: historical-PASS requalification, families include STA and HRN (spec L1151) | Session evidence only; needs fresh evidence at M3 |
| EDER-D-0545 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | Closure records still unaudited, EC\ECS-S5-25\V_AUD_INDEPENDENT_VERIFICATION.md:53 |
| EDER-D-0546 | tbd | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | Same audit line 53 names Path B amendment unaudited; AF-02A-G6 covered PT-FRZ-RR |
| EDER-D-0552 | tbd | AFS-W5-03 | yes | AFS-W5-03: block: roadmap statements aligned to evidence, no statement exceeds evidence (spec L877-885) | Stale "READY FOR INDEPENDENT PUBLICATION AUDIT" still in RM:569 |
| EDER-D-0555 | no | AFS-W6-03 | yes | AFS-W6-03: block: TOOL-LIFE-X and DIST-SCALE-X independent audits (spec L1002) | Audit at scoped ceiling must confirm the envelope-only limits |
| EDER-D-0556 | no | AFS-W6-03 | yes | AFS-W6-03: block: TOOL-LIFE-X and DIST-SCALE-X independent audits (spec L1002) | Same task re-audits TOOL-LIFE-X first |
| EDER-D-0563 | no | AFS-W6-04 | yes | AFS-W6-04: block: ROADMAP-REPLAY-X counter and DUP-X verdict (spec L1011) | KR-10 counter red, KRR:29; preparation in AFS-W5-01 |
| EDER-D-0568 | no | AFS-W5-06, AFS-W6-11 | yes | AFS-W5-06: block: F10 matrix re-rendered and attested (spec L909); AFS-W6-11: block: EBH-7 final pin, replay dispatch and independent B6 (spec L1074) | Q\EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md:7,15-19 still BLOCKED; KR-09 |
| EDER-D-0569 | no | AFS-W6-11 | yes | AFS-W6-11: block: EBH-7 final pin, replay dispatch and independent B6 (spec L1074) | Scope includes replay dispatch and independent B6 |
| EDER-D-0571 | no | AFS-W6-11 | yes | AFS-W6-11: block: EBH-7 final pin, replay dispatch and independent B6 (spec L1074) | Final pin must absorb later product commits |
| EDER-D-0572 | no | AFS-W6-06 | yes | AFS-W6-06: block: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta qualified (spec L1029); the row owner is PROD-Q, TENANT-X or MCP-SERVER-X | MCP-SERVER-X delta is in its scope |
| EDER-D-0592 | tbd | AFS-W6-13 | yes | AFS-W6-13: block: predecessor closure verification, 10/10 CLOSED (spec L1094); only the predecessor-closure part of D-0592, its other blockers (G-SKILL, F10, OD-HIST04-A/B/C, 034-C/D/G/H) are named in the row, not in the block | Blockers still listed, PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md:47-56,87-89 |
| EDER-D-0593 | tbd | AFS-W7-02 | yes | AFS-W7-02: block: FREEZE certifying run L1-L3 FULL (spec L1121) | Old logs uncommitted; the certifying run supplies replacement evidence |
| EDER-D-0594 | tbd | AFS-W7-02 | yes | AFS-W7-02: block: FREEZE certifying run L1-L3 FULL (spec L1121) | L1-L3 FULL certifying run is its written scope |
| EDER-X-0040 | tbd | AFS-W2-03 | self | AFS-W2-03: this item itself (spec L215): scope all EDER rows, every N/A evidenced; not yet done | No per-marker register for no_ci; only nine EBH-7 nodes are disposed. |
| EDER-X-0041 | tbd | AFS-W2-03 | self | AFS-W2-03: this item itself (spec L215): scope all EDER rows, every N/A evidenced; not yet done | importorskip markers have no disposition register. |
| EDER-X-0042 | tbd | AFS-W2-03 | self | AFS-W2-03: this item itself (spec L215): scope all EDER rows, every N/A evidenced; not yet done | Environment-gated skips undisposed; start with the 150 high-surface markers. |
| EDER-X-0043 | tbd | AFS-W2-03 | self | AFS-W2-03: this item itself (spec L215): scope all EDER rows, every N/A evidenced; not yet done | Eight unconditional skip/xfail markers undisposed (baseline count, not recounted). |
| EDER-X-0044 | tbd | AFS-W2-03 | self | AFS-W2-03: this item itself (spec L215): scope all EDER rows, every N/A evidenced; not yet done | SPEC:223 requires evidence for every N/A; only a raw list exists. |

Notes the reviewer did not have:

- **EDER-D-0318** (hook_error and hook_timeout have no store read-back test): `tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py` exists at HEAD (commit `24a990d15`, PR 1666), after the assessed tree. Candidate evidence only: it was not run or read for closure here, and the row stays open until a reviewer confirms it.
- **EDER-D-0310** (S2b debt) and the unowned rows **EDER-D-0327** (in-process immediate reopen) and **EDER-D-0380** (IG-F01 HTTP re-entry): PR 1666 also added `tests/qualification/prod_q/test_afs_prd05_s2b_same_process_strict_reopen_after_close.py` and an IG-F01 HTTP re-entry test. Same reservation: candidate evidence, not verified here.
- **EDER-X-0040 to EDER-X-0044** are owned by AFS-W2-03 itself and are this item's own open work (per-marker dispositions, evidence for every N/A).

## 6. OPEN-UNOWNED rows (18) and PARTIAL remainders (3)

No specification task block covers these rows. They are not assigned here; assigning an owner is an Operator decision (section 7, D4).

### Group A: D03 chain (DP-39 split, Decision-03 / D03-A ruling, D03-B/C, retention and SLO, history-continuity wiring) (6)

| Row | audit | Verdict |
|---|---|---|
| EDER-D-0339 | tbd | MX:451,468 | DP-39 split and D03-A ruling have no task. Fix: assign both in SPEC, then rule. |
| EDER-D-0340 | tbd | RM:2199 | D03-B and D03-C blocked behind D03-A. Same fix as D-0339. |
| EDER-D-0341 | tbd | RM:2197 | Retention, price, capacity, SLO undecided. Fix: Operator decision, or record as live-only. |
| EDER-D-0350 | tbd | Q\PROD_Q_R1_R7_Q_D03_A_OFFLINE_PROVIDER_IMPL_01.md:204-207,307 | Reruns are not independent. Fix: one independent run of the five files. |
| EDER-D-0371 | tbd | intergrax\applications\_shared\history_continuity_composition.py | Only unit tests call it. Fix: wire production opener and CREATE gate after D03 rulings. |
| EDER-D-0395 | tbd | ANCHOR:53-57,80-83 | All three gates unproven in production. Fix: D03-A/B/C rulings, then bounded wiring. |

### Group B: Proof gaps with an Operator limitation alternative (duplicate POST, in-process immediate reopen, IG-F01 HTTP re-entry, DIM18 composite) (4)

| Row | audit | Verdict |
|---|---|---|
| EDER-D-0296 | tbd | HTTPT:263 | Duplicate POST not deduplicated; needs Operator limitation record, or idempotency contract plus test. |
| EDER-D-0327 | tbd | PKGD:251 | In-process immediate reopen NOT PROVEN, no test found; add one test or Operator waiver. |
| EDER-D-0380 | tbd | HTTPT:164, 221 | IG-F01 proven at gate level only; add HTTP re-entry test or Operator limitation record. |
| EDER-D-0325 | tbd | RM:2210 | Composite of D-0327, D-0296, D-0270, D-0362; DIM18 AST debt has no owner; record disposition. |

### Group C: Roadmap ledger or statement rows missing (protected file, deciding-authority path) (3)

| Row | audit | Verdict |
|---|---|---|
| EDER-D-0407 | tbd | RM:566 | Document fix: add one QUAL-X-P5 row to section 3. |
| EDER-D-0470 | tbd | RM:2230 | No QUAL-X-P1 ledger row. Document fix: add one, or note it subsumed by RM:2232. |
| EDER-D-0419 | tbd | RM:106, RM:584 | All three stages closed, but no "READY FOR SCENARIO CONSUMPTION" statement exists. Document fix in section 1.1. |

### Group D: Audit-record documents missing or pending (3)

| Row | audit | Verdict |
|---|---|---|
| EDER-D-0558 | no | W4REC:131 | Fix (document): Operator records auditor identity and basis, or stage is re-accepted |
| EDER-D-0559 | no | Q\ebh_6_p03_independent_replay\final-b5-replay-attestation.json:10 | Still PENDING; fix (document): supersession note in E01-PRE-01 acceptance record |
| EDER-D-0588 | tbd | Q\ARCH_FREEZE_EXECUTION_WAVE1_INDEPENDENT_AUDIT_HANDOFF.md | No tracked report found; fix (document): commit report or digest, or record its loss |

### Group E: Operator signatures needed only after the freeze (2)

| Row | audit | Verdict |
|---|---|---|
| EDER-D-0412 | tbd | `Q\SCENARIO_FACTORY_ROADMAP.md:141` | OD-SFX-10 still open. Reserved Operator signature; needed only after the freeze. |
| EDER-D-0423 | tbd | `R\docs\project\technical\adr\entries\2026-11-05\ADR-SEF-001.md:5` | Still Proposed, by OD-SEF-03. Needs a separate Operator acceptance, post-freeze. |

### Group F: PARTIAL remainders with no AFS owner (3)

| Row | audit | Verdict |
|---|---|---|
| EDER-D-0473 | tbd | RM:2065 | Row and SHA added; AW-7C qualification document still says READY FOR AUDIT. Remainder has no AFS owner. |
| EDER-D-0344 | tbd | RM:2197,2199 | 03/04/05 accepted, 08 direction only; 02, 06, 07 open. Remainder unowned, see D-0339. |
| EDER-D-0364 | tbd | ANCHOR:87-93; scripts\qualification\pis_create_provenance_inventory.py:31 | Inventory and PIS-only check exist, run recorded; implementation stopped on unowned D03 ruling. |

Reviewer's batch-5 remarks kept as given: the spec never names D03 or DP-39 (the batch-3 mapping of D03 to AFS-W5-04 was withdrawn; the freeze matrix puts Decision-03/D03-A under FRZ-SEC-01 and FRZ-REL-03, MX:451 and MX:468); `compose_history_continuity_authority` has no production caller (D-0371); no `hook_error`/`hook_timeout` record exists in an AFS-W3 record (D-0318, see the note in section 5).

## 7. Decisions that need the Operator (nothing is decided here)

Each line is a recommendation with its consequence. The register, `needs_independent_audit` and every status stay as they are until the Operator records a decision.

| Id | Decision | Rows (count) | Recommendation | Consequence if decided / not decided |
|---|---|---|---|---|
| D1 (correction: not an Operator decision; steward work under README sections 5 and 6, carried out in the AFS-W2-03 triage-conditions PR, which sets `next_track` and a row-specific closure condition and moves the 18 rows to TRIAGED) | Order the register steward to triage the FIXED/`no` rows (set `next_track`, author a closure condition, then move to TRIAGED), so that they can be closed on the section 2 evidence | 18: EDER-D-0480, EDER-D-0483, EDER-D-0484, EDER-D-0485, EDER-D-0487, EDER-D-0489, EDER-D-0490, EDER-D-0492, EDER-D-0493, EDER-D-0496, EDER-D-0499, EDER-D-0500, EDER-D-0501, EDER-D-0502, EDER-D-0503, EDER-D-0539, EDER-D-0542, EDER-D-0576 | Yes. Track `DOC_PATCH` for the roadmap rows, `VERIFY_TEST` for EDER-D-0539, EDER-D-0542, EDER-D-0576 | Decided: 18 rows close in the next package, no new reading. Not decided: they stay INGESTED, the EDER freeze counters keep them open |
| D2 | Decide `needs_independent_audit` for the FIXED/`tbd` rows. Doc-defect rows (statement fixed in a document, no run needed) | 22: EDER-D-0174, EDER-D-0184, EDER-D-0236, EDER-D-0257, EDER-D-0259, EDER-D-0322, EDER-D-0390, EDER-D-0403, EDER-D-0413, EDER-D-0435, EDER-D-0459, EDER-D-0463, EDER-D-0466, EDER-D-0467, EDER-D-0468, EDER-D-0512, EDER-D-0514, EDER-D-0517, EDER-D-0524, EDER-D-0528, EDER-D-0532, EDER-D-0551 | `no`: the claim is a document statement checkable by reading | Decided `no`: they join D1 and can close after triage. Not decided: they stay `tbd`, which blocks TRIAGED |
| D2b | Same decision for FIXED/`tbd` rows that rest on a recorded run or test | 9: EDER-D-0376, EDER-D-0402, EDER-D-0509, EDER-D-0515, EDER-D-0518, EDER-D-0521, EDER-D-0523, EDER-N-0003, EDER-N-0004 | `yes` where the closing evidence is a run the implementer cannot self-certify; otherwise `no` per row | Decided `yes`: they wait for one G6 audit (D3). Not decided: they stay `tbd` |
| D3 | Authorize one G6 audit session for the rows whose audit flag D2b sets to `yes` (and none exists with `yes` today in these batches: 0 rows) | 0 now; up to 9 after D2b | Authorize only after D2b; bundle all `yes` rows of the batch in one audit | Authorized: one audit record can close them. Not authorized: they stay open |
| D4 | Assign an owner (spec task) or record a limitation for the unowned rows, group by group (section 6) | 21: group A 6, B 4, C 3, D 3, E 2, F 3 | A: assign the DP-39 split and the Decision-03/D03-A ruling to one task (they gate FRZ-REL-03 and FRZ-SEC-01 promotion in AFS-W7-17 and AFS-W7-19) and rule. B: order the proofs as tests under AFS-W3-02 (PR 1666 already added candidates) rather than accept a limitation. C: extend AFS-W5-03 to add the three roadmap rows. D: add them to AFS-W6-13. E: record as post-freeze, Operator signature reserved | Decided: no row stays without an owner and the AFS-W7 promotions can end. Not decided: A blocks the promotion of two blocking families |
| D5 | Widen the register triage test contract (outside this change) to allow `SUPERSEDED` and `WITHDRAWN`, and approve applying them to DUPLICATE and NA rows | DUPLICATE 83 (audit `no`: 11, `tbd`: 72); NA 61 (`no`: 2, `tbd`: 59) | Yes for DUPLICATE rows whose canonical row survives (all 83 do); NA rows as `WITHDRAWN` with the cited note as evidence | Decided: up to 147 rows leave the open count. Not decided: they stay open and the EDER N/A and DEFERRED counters cannot reach zero by this route |
| D6 | Decide `needs_independent_audit` for the remaining `tbd` rows (DUPLICATE 72, NA 59, PARTIAL/OPEN-TASK/OPEN-UNOWNED 89) | 220 | DUPLICATE and NA `no` (a pointer or a scope note); the rest decided when the owner task delivers | Decided: they can be triaged. Not decided: C05 keeps them INGESTED |
| D7 | Meaning of PARTIAL for the freeze (already item 1 of the generated Operator list) | 54 | Count a row PARTIAL only while its source states a delivered part and an open part; the owner of the open part is then mandatory | Decided: PARTIAL becomes countable to zero. Not decided: the counter stays non-zero and AFS-W6-11 stays blocked |

`EDER_TRIAGE_OPERATOR_LIST.md` is generated by `triage_eder.py` from the register and its own rules. It was regenerated, not edited; the grouped list above is the Operator list for these 312 rows.

## Appendix A: Batch 5 (78 rows)

Source file: `eder-triage-batch5-verdicts.md` (verbatim below).

Assessed against the tree at `4cc2afcb9`, by reading only. I ran no tests, so any run result below is quoted from a record.

**Correction to batch 3's mapping:** I do not give the D03 rows to AFS-W5-04. That task splits only FRZ-PRD-01/02/03/08 and FRZ-SEC-04/05/06 (SPEC:890). The freeze matrix puts Decision-03/D03-A under FRZ-SEC-01 and FRZ-REL-03 (MX:451, MX:468). Both are blocking rows outside Path B that need an Operator ruling. The spec never names D03 or DP-39.

Path keys:
- `Q` = `D:\Projekty\intergrax\docs\project\maintainers\qualification`
- `RM` = `D:\Projekty\intergrax\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `SPEC` = `D:\Projekty\intergrax\docs\project\maintainers\delivery-specifications\ARCH_FREEZE_DELIVERY_SPECIFICATION.md`
- `MX` = `Q\ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`
- `VBN` = `Q\ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md`
- `ANCHOR` = `Q\PROD_Q_R1_R7_Q_LEGACY_HISTORY_TRUST_ANCHOR_GATE_QUALIFICATION_EVIDENCE.md`

## Verdicts

```text
EDER-D-0460 | PARTIAL | RM:562; AFS-W5-04 | Own row added (DP-41); live qualification still open, X-1.
EDER-D-0461 | DUPLICATE | EDER-D-0269 | Same PROD-Q-P1 live slice.
EDER-D-0462 | NA | RM:280 | Intended restriction, as D-0272.
EDER-D-0471 | NA | RM:1813 | Pre-wave EVOL-X scope note; stage since closed.
EDER-D-0435 | FIXED | RM:2010 | Scoped independent acceptance, audit SHA and closure matrix now recorded. Document defect, no run needed.
EDER-D-0436 | PARTIAL | Q\ARCH_FREEZE_W2_04_CLOSED_WORLD_BND03_TYP_RECORD.md:93-94; AFS-W7-04 | B6 and baseline blockers recorded closed; VBN acceptance remains.
EDER-D-0437 | NA | RM:2010 | Scope note.
EDER-D-0229 | OPEN-TASK | AFS-W5-03 | RM:2018 still claims an audit with one SHA and no record link.
EDER-D-0230 | NA | RM:2018 | Row says "initial"; current set is 225 rows / 26 families.
EDER-D-0472 | DUPLICATE | EDER-D-0249 | Same HARNESS-W4 child chain, prose only at RM:2042.
EDER-D-0182 | NA | RM:2062 | Scope note; environment is stated.
EDER-D-0183 | DUPLICATE | EDER-D-0179 | Same provider exclusion, X-2.
EDER-D-0181 | DUPLICATE | EDER-D-0179 | Same exclusion list at RM:2063.
EDER-D-0184 | FIXED | RM:2064 | "Not entered" is now marked historical. Document defect, no run needed.
EDER-D-0473 | PARTIAL | RM:2065 | Row and SHA added; AW-7C qualification document still says READY FOR AUDIT. Remainder has no AFS owner.
EDER-D-0236 | FIXED | RM:2077 | GOV-X1-GR10 now has SHA 4e5878f5 and provenance. Document defect, no run needed.
EDER-D-0452 | OPEN-TASK | AFS-W6-05 | RM:2107 still READY FOR AUDIT.
EDER-D-0453 | OPEN-TASK | AFS-W6-05 | RM:2110 still READY FOR AUDIT.
EDER-D-0454 | OPEN-TASK | AFS-W6-05 | RM:2114 still READY FOR AUDIT.
EDER-D-0277 | DUPLICATE | EDER-D-0273 | Same P0 closure-record audit.
EDER-D-0278 | DUPLICATE | EDER-D-0274 (POSIX), EDER-D-0275 (Windows) | Same two process-termination gaps.
EDER-D-0284 | DUPLICATE | EDER-D-0281 | Same P2 closure-record audit.
EDER-D-0285 | OPEN-TASK | AFS-W7-21 | Global checklist still open; this task verifies the counters.
EDER-D-0288 | DUPLICATE | EDER-D-0286 | Same P3 closure-record audit.
EDER-D-0289 | DUPLICATE | EDER-D-0287 | Same P3 exclusions.
EDER-D-0309 | OPEN-TASK | AFS-W5-10, AFS-W7-04 | VBN:81,137 require a fail-closed guard shown on every SQLite touchpoint.
EDER-D-0310 | PARTIAL | RM:2211; AFS-W3-02 | DIM16 accepted scoped in Package D; S2b debt remains in FRZ-PRD-05 (MX:915).
EDER-D-0311 | PARTIAL | RM:2187; AFS-W6-06 | Scoped acceptance recorded; closure record not audited.
EDER-D-0312 | NA | RM:2187 | Scope note.
EDER-D-0304 | DUPLICATE | EDER-D-0309 | Same cross-process SQLite debt.
EDER-D-0305 | NA | RM:2187 | Rejected R4 lineage kept on purpose.
EDER-D-0308 | NA | RM:2189 | A1 scope note.
EDER-D-0306 | NA | RM:2190 | Rejected R4 lineage kept on purpose.
EDER-D-0307 | NA | RM:2191 | A1 scope note.
EDER-D-0313 | NA | RM:2192 | A1 scope note.
EDER-D-0318 | OPEN-TASK | AFS-W3-02 | FRZ-PRD-05 scope names it (MX:915); only hook_blocked has a store read-back test.
EDER-D-0319 | PARTIAL | RM:2187; AFS-W5-04, AFS-W7-21 | D1-D3 closed scoped; R7-Q, PROD-Q and global FRZ open.
EDER-D-0387 | PARTIAL | Q\PROD_Q_R1_R7_Q_IMPL_01_R2_FINAL_DURABILITY_AND_QUALIFICATION.md:29-52; AFS-W7-19 | Lab gates recorded, unaudited; production GCA durability NOT PROVEN.
EDER-D-0388 | DUPLICATE | EDER-D-0270 | R7-Q not qualified.
EDER-D-0389 | DUPLICATE | EDER-D-0285 | Global FRZ open.
EDER-D-0339 | OPEN-UNOWNED | MX:451,468 | DP-39 split and D03-A ruling have no task. Fix: assign both in SPEC, then rule.
EDER-D-0340 | OPEN-UNOWNED | RM:2199 | D03-B and D03-C blocked behind D03-A. Same fix as D-0339.
EDER-D-0341 | OPEN-UNOWNED | RM:2197 | Retention, price, capacity, SLO undecided. Fix: Operator decision, or record as live-only.
EDER-D-0342 | DUPLICATE | EDER-D-0270 | Same R7-Q parent chain.
EDER-D-0343 | DUPLICATE | EDER-D-0371 (CREATE), EDER-D-0354 (cloud) | Same two gaps.
EDER-D-0351 | DUPLICATE | EDER-D-0339 | Same D03-A parent.
EDER-D-0352 | DUPLICATE | EDER-D-0340 | Same D03-B/C block.
EDER-D-0353 | DUPLICATE | EDER-D-0341 | Same OD-06/07.
EDER-D-0354 | OPEN-TASK | AFS-W5-04 | Live environment qualification; FRZ-PRD-08 live part, X-1.
EDER-D-0355 | NA | RM:2196 | Sequencing note.
EDER-D-0334 | PARTIAL | RM:2197; AFS-W6-06 | P1-P6 and P7 accepted scoped; readiness row itself still READY FOR AUDIT.
EDER-D-0335 | NA | RM:2197 | Authority note; authority sits on the parent row.
EDER-D-0336 | DUPLICATE | EDER-D-0340 | Same D03-B/C block.
EDER-D-0337 | DUPLICATE | EDER-D-0341 | Same OD-06/07.
EDER-D-0338 | NA | RM:2197 | Authority note.
EDER-D-0347 | DUPLICATE | EDER-D-0339 | Same blocked D03-A ratification.
EDER-D-0348 | NA | RM:2198 | Intended restriction.
EDER-D-0349 | DUPLICATE | EDER-D-0340, EDER-D-0270 | Same blocked stages.
EDER-D-0350 | OPEN-UNOWNED | Q\PROD_Q_R1_R7_Q_D03_A_OFFLINE_PROVIDER_IMPL_01.md:204-207,307 | Reruns are not independent. Fix: one independent run of the five files.
EDER-D-0330 | DUPLICATE | EDER-D-0339 | Same blocked ratification.
EDER-D-0331 | DUPLICATE | EDER-D-0344 | OD-02 is within OD-02..10.
EDER-D-0332 | DUPLICATE | EDER-D-0344 | Same unresolved OD set; retention and SLO also in D-0341.
EDER-D-0333 | NA | RM:2199 | Intended restriction.
EDER-D-0344 | PARTIAL | RM:2197,2199 | 03/04/05 accepted, 08 direction only; 02, 06, 07 open. Remainder unowned, see D-0339.
EDER-D-0345 | DUPLICATE | EDER-D-0340 | Same D03-B/C block.
EDER-D-0346 | DUPLICATE | EDER-D-0270 | Same R7-Q parent chain.
EDER-D-0395 | OPEN-UNOWNED | ANCHOR:53-57,80-83 | All three gates unproven in production. Fix: D03-A/B/C rulings, then bounded wiring.
EDER-D-0396 | DUPLICATE | EDER-D-0270 | Same R7-Q parent chain.
EDER-D-0366 | DUPLICATE | EDER-D-0395 | Gate A.
EDER-D-0367 | DUPLICATE | EDER-D-0270 | Same R7-Q parent chain.
EDER-D-0364 | PARTIAL | ANCHOR:87-93; scripts\qualification\pis_create_provenance_inventory.py:31 | Inventory and PIS-only check exist, run recorded; implementation stopped on unowned D03 ruling.
EDER-D-0365 | DUPLICATE | EDER-D-0270 | Same R7-Q parent chain.
EDER-D-0368 | OPEN-TASK | AFS-W6-06 | Anchor-gate record still unaudited (RM:2204); PROD-Q architecture scope.
EDER-D-0369 | DUPLICATE | EDER-D-0344 | Same OD-02..08 decisions.
EDER-D-0370 | DUPLICATE | EDER-D-0340 | Same D03-B/C block.
EDER-D-0371 | OPEN-UNOWNED | intergrax\applications\_shared\history_continuity_composition.py | Only unit tests call it. Fix: wire production opener and CREATE gate after D03 rulings.
EDER-D-0393 | PARTIAL | Q\PROD_Q_R1_R7_Q_STABLE_CREATE_IDENTITY_SCOPED_QUALIFICATION_EVIDENCE.md:42; AFS-W7-17 | Implemented; recorded run 23 passed at 1bf97ce8; independent audit missing.
EDER-D-0394 | DUPLICATE | EDER-D-0270 | Same R7-Q parent chain.
```

## Counts

| Verdict | Rows |
|---|---|
| FIXED | 3 |
| PARTIAL | 11 |
| OPEN-TASK | 9 |
| OPEN-UNOWNED | 6 |
| DUPLICATE | 33 |
| NA | 16 |
| UNPROVEN | 0 |
| **Total** | **78** |

Three things need care when recording these:
- **D-0318:** FRZ-PRD-05 remediation belongs to AFS-W3-02, but no AFS-W3 record mentions `hook_error` or `hook_timeout`. If AFS-W3-02 is already accepted, this debt was missed. I did not check whether the same is true of S2b in D-0310.
- **D-0364:** the recorded run is in `Q\AFS_W3_07_RED_GREEN_RECORD.md:26,35`. The script states that exit 0 is not compatibility evidence.
- **PARTIAL rows with no AFS owner for the remainder:** D-0473, D-0344 and D-0364.

## Cheap document fixes

**`RM`** (protected file, so through its deciding authority):
- **2010:** mark FIND-FORMAL-B6 and FIND-ACCEPTED-BASELINE as closed since submission; only FIND-VBN-PARTIAL remains.
- **2018:** link the audit record, or qualify the claim.
- **2042:** add one lineage row for the HARNESS-W4 child chain, as RM:2065 does.
- **2103:** add the missing SHA and resolve "CLOSED" against "does not claim R2 parent CLOSED".
- **2107, 2110, 2114:** give the three TRACE-X bookkeeping rows one disposition after AFS-W6-05.
- **2193:** remove D1-D3 from the open list; RM:2187 closes them.
- **2205:** replace "NOT IMPLEMENTED/QUALIFIED" with implemented, scoped run recorded, audit pending.

**`Q\AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md`:**
- **After 1119:** append a dated note pointing to RM:2065 and RM:2069. The existing note at 1116-1117 still says the roadmap has no row for P2, P3, P4 or CERT.

**`SPEC`:**
- Name an owner for the DP-39 split and the Decision-03/D03-A ruling. Without it, AFS-W7-17 and AFS-W7-19 cannot promote FRZ-REL-03 and FRZ-SEC-01.
- Name the `hook_error`/`hook_timeout` durability debt and S2b under AFS-W3-02 or another task.

## Real product gaps

1. **History continuity is not wired (D-0371).** `compose_history_continuity_authority` has no production caller, and the CREATE dispatch gate has no history check. After a restore, an orphaned legacy `inv-*` CREATE could be dispatched again (ANCHOR:43,60).
2. **No independent anchor, global PIS or cross-store continuity (D-0395).** Only local and offline library versions exist. This needs Operator rulings before code.
3. **No production-qualified, restart-durable GCA backend (D-0387).** Only laboratory SQLite with in-process reopen has evidence.
4. **Cross-process SQLite guard is unproven (D-0309).** Candidate guard code exists, but nothing shows it fails closed on all 39 touchpoints.
5. **Test gap, not missing code (D-0318).** `hook_error` and `hook_timeout` are emitted, but no test reads them back from a store.

DONE: 78 rows

## Appendix B: Batch 6 (78 rows)

Source file: `eder-triage-batch6-verdicts.md` (verbatim below).

Every row in batch 6 has a verdict. I used reads and greps only: no tests were run and no files were changed. Negative claims mean "none found by search".

Path prefixes:
- `R` = D:\Projekty\intergrax
- `RM` = R\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
- `Q` = R\docs\project\maintainers\qualification
- `EC` = Q\enterprise_campaign
- `CHK` = Q\PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md
- `PRE` = Q\pre_ent_enterprise_certification
- `AFP` = Q\arch_freeze_program
- `IMPL` = Q\PROD_Q_R1_R7_Q_IMPL_01_R2_FINAL_DURABILITY_AND_QUALIFICATION.md
- `PKGD` = Q\PROD_Q_R1_R7_Q_C_PACKAGE_D_INDEPENDENT_ACCEPTANCE_READINESS.md
- `HTTPT` = R\tests\qualification\prod_q\test_prod_q_r1_strict_http_invocation_identity_qualification.py

## Verdicts

EDER-D-0362 | PARTIAL | AFS-W7-15; IMPL:45-52 | SQLite bundle exists, 9 passed recorded; production durability NOT PROVEN.
EDER-D-0363 | DUPLICATE | EDER-D-0270 | R7-Q and IMPL-01 chain open (RM:330, 563); exclusion X-1.
EDER-D-0359 | PARTIAL | AFS-W6-06; RM:2207 | R2 implemented and lab-passed, so "blocked" is stale; audit and closure remain.
EDER-D-0360 | DUPLICATE | EDER-D-0270 | Same R7-Q not-qualified state.
EDER-D-0361 | OPEN-TASK | AFS-W7-21 | No FRZ promotion; family tasks W7-15, W7-17, W7-19 promote.
EDER-D-0384 | PARTIAL | AFS-W6-06; RM:2208 | IMPL-01 is implemented, so "NOT STARTED" is stale; audit remains.
EDER-D-0385 | PARTIAL | AFS-W5-04; RM:2209 | Interpretation B accepted, scoped to CREATE, ACCEPT_QUOTE, CANCEL; R7-Q gate still open.
EDER-D-0386 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0296 | OPEN-UNOWNED | HTTPT:263 | Duplicate POST not deduplicated; needs Operator limitation record, or idempotency contract plus test.
EDER-D-0297 | DUPLICATE | EDER-D-0270 | DIM6, DIM17 and IMPL-01 open.
EDER-D-0298 | OPEN-TASK | AFS-W6-06 | Package P closure record has no independent audit.
EDER-D-0299 | NA | RM:2209 | Scope note.
EDER-D-0323 | DUPLICATE | EDER-D-0270 | DIM6 and DIM17 open.
EDER-D-0324 | NA | RM:2211 | DIM16 accepted under Package D; Section C only records it did not re-accept.
EDER-D-0325 | OPEN-UNOWNED | RM:2210 | Composite of D-0327, D-0296, D-0270, D-0362; DIM18 AST debt has no owner; record disposition.
EDER-D-0326 | OPEN-TASK | AFS-W6-06 | Section C closure record not independently audited.
EDER-D-0327 | OPEN-UNOWNED | PKGD:251 | In-process immediate reopen NOT PROVEN, no test found; add one test or Operator waiver.
EDER-D-0328 | PARTIAL | AFS-W5-04; RM:2209 | DIM20 closed scoped by Package P; DIM6, DIM17 and parent sign-off remain.
EDER-D-0329 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0314 | NA | RM:2212 | Scope note.
EDER-D-0315 | NA | RM:2213 | Scope note.
EDER-D-0316 | NA | RM:2214 | Supersession note.
EDER-D-0317 | NA | RM:2215 | Scope note.
EDER-D-0372 | PARTIAL | AFS-W7-15; HTTPT:728, 812, 933 | Strict HTTP tests now exist; full dynamic bypass proof still not claimed (RM:2216).
EDER-D-0373 | NA | RM:2216 | Scope note.
EDER-D-0374 | OPEN-TASK | AFS-W7-21 | No FRZ promotion.
EDER-D-0378 | OPEN-TASK | AFS-W6-06 | ADR-01 closure documents still pending audit (RM:2217).
EDER-D-0375 | OPEN-TASK | AFS-W6-06 | Only historical run at 4dfbf4e (16 passed); no later replay found under EC.
EDER-D-0376 | FIXED | EC\ECS-S1-03\EVIDENCE.md:13 | Recorded P2-C run: 13 passed, all seven cases, exit 0.
EDER-D-0377 | NA | RM:2218 | Scope note.
EDER-D-0293 | PARTIAL | AFS-W7-15; HTTPT:728, 812, 933 | HTTP CREATE, ACCEPT, CANCEL covered with fake provider; live end-to-end excluded (X-1).
EDER-D-0294 | DUPLICATE | EDER-D-0296 | Business exactly-once is part of P09-B.
EDER-D-0295 | DUPLICATE | EDER-D-0268 | Parent R1 open.
EDER-D-0382 | NA | RM:2220 | Declared profile scope.
EDER-D-0383 | OPEN-TASK | AFS-W7-19 | SEC-01 and SEC-04 open (CHK:204, 207); SEC-04 live part is X-1.
EDER-D-0380 | OPEN-UNOWNED | HTTPT:164, 221 | IG-F01 proven at gate level only; add HTTP re-entry test or Operator limitation record.
EDER-D-0381 | NA | RM:2221 | Scope note.
EDER-D-0356 | NA | RM:2222 | No monolithic artifact was claimed; FULL run is AFS-W7-02.
EDER-D-0357 | NA | RM:2222 | Historical label kept; later C replay is closure-grade.
EDER-D-0358 | OPEN-TASK | AFS-W6-06 | E.1 closure record not audited.
EDER-D-0379 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0292 | DUPLICATE | EDER-D-0268 | Parent R1 open.
EDER-D-0390 | FIXED | RM:2225 | Document fix: label now reads OPEN RESIDUAL, READINESS ONLY.
EDER-D-0391 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0392 | NA | RM:2225 | Scope note.
EDER-D-0320 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0321 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0322 | FIXED | RM:2226 | Marked historical entry; Package C closed at RM:2210.
EDER-D-0300 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0301 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0302 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0303 | OPEN-TASK | AFS-W7-21 | No FRZ promotion.
EDER-D-0290 | DUPLICATE | EDER-D-0268 | Also covers D-0269 and D-0270.
EDER-D-0291 | NA | RM:2229 | Path B scope decision, as D-0272.
EDER-D-0474 | PARTIAL | AFS-W5-03; AFP\PT_FRZ_RR_FORMAL_CLOSEOUT_RECORD.md:20-23 | Path B audited PASS_WITH_FINDINGS and node closed; RM:2229 still says audit pending.
EDER-D-0475 | DUPLICATE | EDER-D-0270 | Also covers D-0269.
EDER-D-0405 | PARTIAL | AFS-W6-13 | AUD-QUALX replayed P5 manifest, 630 passed; no separate P5 audit; RM:2231 stale.
EDER-D-0406 | DUPLICATE | EDER-D-0397 | FRZ-REG open, AFS-W7-16.
EDER-D-0407 | OPEN-UNOWNED | RM:566 | Document fix: add one QUAL-X-P5 row to section 3.
EDER-D-0476 | PARTIAL | AFS-W7-02 | Dimension A run done (630 passed); full run remains.
EDER-D-0266 | OPEN-TASK | AFS-W6-13 | Still ACCEPT_SCOPED; W6-13 closes the ten stage predecessors.
EDER-D-0267 | NA | RM:2250 | Label deliberately not claimed.
EDER-D-0264 | PARTIAL | AFS-W6-13 | G-SKILL limited (RM:410), EVOL-X published, pin durability fixed; F10, HIST04-B/C, 034-D/G remain.
EDER-D-0265 | OPEN-TASK | AFS-W7-02 | Full regression still NOT RUN (PRE\PRE_ENT_WAVE6_CROSS_AUDIT_REPORT.md:81).
EDER-D-0261 | NA | RM:2252 | Process note.
EDER-D-0262 | DUPLICATE | EDER-D-0267 | Same unclaimed label.
EDER-D-0263 | DUPLICATE | EDER-D-0266 | Same ACCEPT_SCOPED state.
EDER-D-0459 | FIXED | RM:2253 | Placeholder replaced by an explicit index row.
EDER-D-0463 | FIXED | RM:563 | Own row added; the open state itself is D-0268.
EDER-D-0464 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0465 | DUPLICATE | EDER-D-0270 | Same R7-Q open state.
EDER-D-0466 | FIXED | RM:2075 | CE-01 closed and names its child chain; as D-0216.
EDER-D-0467 | FIXED | RM:2075 | As D-0466.
EDER-D-0468 | FIXED | RM:2075 | As D-0466.
EDER-D-0455 | DUPLICATE | EDER-D-0449 | Audit ACCEPTED (EC\ECS-S4-02\AUDIT_REPORT.md:96); RM:480 not updated; AFS-W6-05.
EDER-D-0456 | DUPLICATE | EDER-D-0449 | As D-0455.
EDER-D-0457 | DUPLICATE | EDER-D-0450 | Audit PASS_SCOPED (EC\ECS-S4-02\AUDIT_REPORT.md:97); RM:489 not updated; AFS-W6-05.
EDER-D-0458 | DUPLICATE | EDER-D-0450 | As D-0457.

## Counts

| Verdict | Rows |
|---|---|
| FIXED | 8 |
| PARTIAL | 11 |
| OPEN-TASK | 11 |
| OPEN-UNOWNED | 5 |
| DUPLICATE | 27 |
| NA | 16 |
| UNPROVEN | 0 |
| Total | 78 |

## Cheap document fixes by file

**RM** (protected file, through AFS-W5-03)
- 2207 and 2208: replace the stale "IMPL-01-R1 blocked" and "IMPL-01 NOT STARTED" wording.
- 2211: DIM20 is still listed as mandatory, but Package P closed it scoped.
- 2218: cite EC\ECS-S1-03 for P2-C.
- 2226: "Packages B/C READY FOR AUDIT" is stale.
- 2229: replace "audit pending" for Path B with PASS_WITH_FINDINGS and a link to the PT-FRZ-RR closeout record. Do not write an unconditional PASS.
- 2231: cite the AUD-QUALX replay.
- After 566: add the QUAL-X-P5 row.
- 335, 480 and 489: cite EC\ECS-S4-02. Keep gate q14 green, which needs the row A lock, the parent row and the text `BLOCKED / SUPERSEDED BY CHILD`.

**Other files**
- IMPL:8 has no Evidence SHA, and IMPL:100 contains Polish text.
- PRE\PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md: append a note that HIST-F-DUR-01 is fixed in code and G-SKILL is a scoped limitation. Sources are Q\AFS_W3_21_QUALITY_GATE_CLOSURE.md:63 and EC\ECS-S5-05\EVIDENCE.md:7.
- Q\historical_certification_campaign\HISTORICAL_RESIDUAL_FINDINGS_REGISTER.md:14: the HIST-F-DUR-01 description no longer matches the code.

**New Operator decision record**
- One record covering S2b, P09-B, IG-F01 and DIM18 AST would settle D-0296, D-0325, D-0327 and D-0380.
- AFS-W3-23 is the nearest task, but its written scope does not list these four items. Adding them there would also give them an owner.

## Real product gaps

- **History continuity:** `compose_history_continuity_authority` (R\intergrax\applications\_shared\history_continuity_composition.py:44) has no production caller, and there is no CREATE gate predicate (RM:2204).
- **GCA durability:** there is no production-qualified, restart-durable backend (IMPL:52). Only the SQLite bundle exists.
- **HTTP idempotency:** two identical POSTs create two tasks (HTTPT:263). This is a gap only if the Operator wants that guarantee.

S2b in-process reopen and IG-F01 HTTP re-entry are missing proofs, not missing code.

**Not verified:** PI-01 and PI-02 are recorded red (434 passed, 2 failed) in Q\PROD_Q_PLATFORM_PRODUCTION_QUALIFICATION.md:346-353. I did not check whether they were fixed later.

DONE: 78 rows

## Appendix C: Batch 7 (78 rows)

Source file: `eder-triage-batch7-verdicts.md` (verbatim below).

I judged all 78 rows from reads and searches only; I ran no tests. The Read hook refused the two earlier verdict files as unchanged, so I read them by grep.

Path prefixes:
- `R` = `D:\Projekty\intergrax`
- `RM` = `R\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `Q` = `R\docs\project\maintainers\qualification`
- `EC` = `Q\enterprise_campaign`

**Rule for "audit claimed only in the ledger" rows.** RM:394-397 now says "independently accepted" wording is historical and "not evidence of independence", and names the stages.
- A row about the claim alone is FIXED.
- A row about missing results or records is PARTIAL.
- RM:390 calls the source an unsigned transcription. If the Operator corrects it, the rows citing RM:396 or RM:397 reopen.

## Verdicts

**Roadmap rows**

EDER-D-0469 | DUPLICATE | EDER-D-0194 | Same missing CONFIG-X-FINAL row (RM:497-500).
EDER-D-0402 | FIXED | RM:2232 | P1 ran; parent QUAL-X later closed at d9ea0d6e, scoped, 630 passed recorded.
EDER-D-0403 | FIXED | RM:2230; `R\scripts\maintenance\check_architecture_boundary_chaos.py:30` | Erratum recorded; script now resolves child paths. No recorded run of the repaired script found.
EDER-D-0404 | DUPLICATE | EDER-D-0397 | FRZ-REG-01..10 still open; owner AFS-W7-16.
EDER-D-0470 | OPEN-UNOWNED | RM:2230 | No QUAL-X-P1 ledger row. Document fix: add one, or note it subsumed by RM:2232.
EDER-D-0257 | FIXED | RM:579 | PDC-X workstreams closed, scoped, at 969cbd964.
EDER-D-0258 | NA | RM:578-579 | Ordering rule only; both stages have closed.
EDER-D-0259 | FIXED | RM:579 | Later PASS_SCOPED at 969cbd964 supersedes the PARTIAL verdict.
EDER-D-0260 | OPEN-TASK | AFS-W7-21 | FRZ promotion is still to come.
EDER-D-0174 | FIXED | RM:579 | PDC-X is closed, so this entry condition is met.
EDER-D-0175 | OPEN-TASK | AFS-W7-22 | Mechanical freeze entry check not yet executed.
EDER-D-0176 | OPEN-TASK | AFS-W6-08 | Enterprise audit at the freeze SHA still owed; closure in W8.
EDER-D-0177 | PARTIAL | `Q\ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:66-68`; AFS-W7-04 | FORMAL-B6 and ACCEPTED-BASELINE closed; VBN-PARTIAL remains.
EDER-D-0178 | OPEN-TASK | AFS-W5-04 | Live slice is split out under exclusion X-1.
EDER-D-0412 | OPEN-UNOWNED | `Q\SCENARIO_FACTORY_ROADMAP.md:141` | OD-SFX-10 still open. Reserved Operator signature; needed only after the freeze.
EDER-D-0413 | FIXED | RM:581 | P0..P4 closed out; P5+ is an ordering note.
EDER-D-0414 | NA | RM:581 | Post-freeze closure condition, not a defect.
EDER-D-0415 | NA | RM:581 | Planned post-freeze work; status statement only.
EDER-D-0423 | OPEN-UNOWNED | `R\docs\project\technical\adr\entries\2026-11-05\ADR-SEF-001.md:5` | Still Proposed, by OD-SEF-03. Needs a separate Operator acceptance, post-freeze.
EDER-D-0424 | NA | RM:582 | Planned post-freeze work; status statement only.
EDER-D-0425 | NA | `Q\sef\ASF_SEF_OPERATOR_DECISION_REGISTER.md:14` | Decided: Option 4 is not authorized.
EDER-D-0426 | NA | RM:581-582 | Post-freeze ordering condition.
EDER-D-0420 | NA | RM:583 | Planned post-freeze work; status statement only.
EDER-D-0421 | NA | RM:583 | Describes the reference scenario's scope.
EDER-D-0422 | NA | RM:583 | Ordering note.
EDER-D-0416 | NA | RM:584 | SCENARIO-GATE blocking is the intended order.
EDER-D-0417 | NA | RM:584 | Entry condition of a post-freeze gate.
EDER-D-0418 | OPEN-TASK | AFS-W5-04 | Live slice before rollout; exclusion X-1.
EDER-D-0419 | OPEN-UNOWNED | RM:106, RM:584 | All three stages closed, but no "READY FOR SCENARIO CONSUMPTION" statement exists. Document fix in section 1.1.

**N/A and skip categories**

EDER-X-0044 | OPEN-TASK | AFS-W2-03 | SPEC:223 requires evidence for every N/A; only a raw list exists.
EDER-X-0040 | OPEN-TASK | AFS-W2-03 | No per-marker register for no_ci; only nine EBH-7 nodes are disposed.
EDER-X-0041 | OPEN-TASK | AFS-W2-03 | importorskip markers have no disposition register.
EDER-X-0042 | OPEN-TASK | AFS-W2-03 | Environment-gated skips undisposed; start with the 150 high-surface markers.
EDER-X-0043 | OPEN-TASK | AFS-W2-03 | Eight unconditional skip/xfail markers undisposed (baseline count, not recounted).

**N rows**

EDER-N-0004 | FIXED | `R\scripts\qualification\ecap_section_2c_gate.py` | Executable exists; test pass recorded at `EC\ECS-S3-09\W4_INDEPENDENT_VERDICTS_S3_09.md:22`. Freeze-time use: AFS-W7-03.
EDER-N-0003 | FIXED | `EC\ECS-S5-19\COR_DRV_CLS_RECORD.md:96` | Callers merged (PR 675, 283 passed recorded); A4-007 closed as scoped. Ticket closure: AFS-W3-21.

**Certification records**

EDER-D-0477 | PARTIAL | RM:396; AFS-W7-09 | EBH-2E claim qualified; results and record still absent.
EDER-D-0478 | OPEN-TASK | AFS-W5-03 | RM:2011 does not separate audited SHA from fix commit.
EDER-D-0479 | OPEN-TASK | AFS-W7-09 | LLM adapter surface drifted; contract family is re-accepted at M3.
EDER-D-0480 | FIXED | RM:396 | Claim no longer implies independence.
EDER-D-0481 | PARTIAL | RM:396; AFS-W7-05 | Claim qualified; results still absent.
EDER-D-0482 | OPEN-TASK | AFS-W5-03 | RM:2013 still lacks the later SHAs b466e0a and b672811 (EQOA-A5-005).
EDER-D-0483 | FIXED | RM:396 | Claim no longer implies independence.
EDER-D-0484 | FIXED | RM:2015 | Docs-tree pin is now labelled.
EDER-D-0485 | FIXED | RM:396 | Claim no longer implies independence.
EDER-D-0486 | PARTIAL | RM:396; AFS-W7-05 | Claim qualified; results still absent.
EDER-D-0487 | FIXED | RM:443, RM:2041 | QINF-01 closed the three failures; gate file recorded green (`EC\ECS-S3-08\V_AUD_INDEPENDENT_VERIFICATION.md:14`).
EDER-D-0488 | PARTIAL | RM:396; AFS-W7-05 | Closure basis qualified; still no W3-specific record.
EDER-D-0489 | FIXED | RM:396 | Claim no longer implies independence.
EDER-D-0490 | FIXED | RM:2029 | Docs-tree pin is now labelled.
EDER-D-0491 | PARTIAL | RM:2019-2040; AFS-W5-03 | Rejection row labelled, child SHAs present; child closures remain ledger-only.
EDER-D-0492 | FIXED | RM:396 | Stage is listed as having no preserved audit artefact.
EDER-D-0493 | FIXED | RM:2035 | Docs-tree pin is now labelled.
EDER-D-0494 | PARTIAL | RM:396; AFS-W5-03 | Parent qualified; its child rows are not named there.
EDER-D-0495 | OPEN-TASK | AFS-W7-09 | RAG surface drifted; needs evidence at M3.
EDER-D-0496 | FIXED | RM:396 | Stage is listed as having no preserved audit artefact.
EDER-D-0497 | DUPLICATE | EDER-D-0213 | Same Mongo vendor evidence gap.
EDER-D-0498 | OPEN-TASK | AFS-W7-05 | Memory control plane drifted; state family is requalified at M3.
EDER-D-0499 | FIXED | RM:396 | Stage is listed as having no preserved audit artefact.
EDER-D-0500 | FIXED | RM:396 | All four predecessors are listed with the same qualified basis.
EDER-D-0501 | FIXED | RM:396 | QINF-01 is listed as having no preserved audit artefact.
EDER-D-0502 | FIXED | RM:2041 | States that QINF is a prerequisite of W4.
EDER-D-0503 | FIXED | RM:2076 | Realignment accepted under HARNESS-FINAL-R2; replay 184/184 recorded.
EDER-D-0504 | PARTIAL | RM:397; AFS-W5-03 | Roadmap basis corrected; W4 record still says READY FOR AUDIT without a status-owner header.
EDER-D-0505 | PARTIAL | `Q\ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md:214-215`; AFS-W7-17 | Both SHAs disclosed; no replay at the closure SHA.
EDER-D-0506 | DUPLICATE | EDER-F-0073 | Logs not retained; disclosed at line 223 of the same record.
EDER-D-0507 | OPEN-TASK | AFS-W7-17 | Audit confirmed the gap (`EC\ECS-S5-21\V_AUD_INDEPENDENT_VERIFICATION.md:57`); needs a SHA-to-delta requalification.
EDER-D-0508 | PARTIAL | RM:396, RM:398; AFS-W7-05 | GOV-X1 claim qualified; DP-09 still asks for an artefact.
EDER-D-0509 | FIXED | `Q\GOV_X1_GOVERNANCE_AUTHORITY_BOUNDARY_RECERTIFICATION.md:3` | Status-owner note supersedes the old status.
EDER-D-0510 | PARTIAL | RM:396; AFS-W7-05 | Basis qualified; logs still absent.
EDER-D-0511 | NA | `Q\enterprise_quality_oversight\campaign_a\A2\cert_rows.jsonl` | Describes a reading limit of the campaign, not a product or record defect.
EDER-D-0512 | FIXED | INT-CONFIG-REAL-X architecture document, line 3 | Status-owner note supersedes the BLOCKED status.
EDER-D-0513 | PARTIAL | RM:397, RM:2061; AFS-W7-05 | Tests and replay basis exist; no dedicated record or log.
EDER-D-0514 | FIXED | RM:397 | Basis is now the parent replay, not an audit report.
EDER-D-0515 | FIXED | `Q\AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md:3` | Status-owner note supersedes the old status.
EDER-D-0516 | DUPLICATE | EDER-D-0180 | Already judged FIXED; child rows at RM:2062-2069.
EDER-D-0517 | FIXED | RM:397 | Basis is now the parent replay, not an audit report.
EDER-D-0518 | FIXED | `R\tests\unit\architecture\test_ebh_3_dependency_ownership_gate.py:23` | Gate now scans `agents` and `applications`; recorded run 92 passed, audit confirmed (ECS-S5-19).

## Counts

| Verdict | Rows |
|---|---|
| FIXED | 29 |
| PARTIAL | 12 |
| OPEN-TASK | 16 |
| OPEN-UNOWNED | 4 |
| DUPLICATE | 5 |
| NA | 12 |
| UNPROVEN | 0 |
| **Total** | **78** |

**Weakest ownership.** The PARTIAL and drift rows sent to W7-05, W7-09 and W7-17 rely on family re-acceptance at M3. No W7 task text names these surfaces. D-0507 in particular needs its delta requalification written into AFS-W7-17, or it could be missed.

## Cheap document fixes

**`RM`**
- RM:2011: name the audited SHA separately from the fix commit (D-0478).
- RM:2012-2013: cite the later SHAs b466e0a and b672811. Sync the matching rows in `Q\ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md` (D-0482).
- After RM:2230: add a QUAL-X-P1 row or a "subsumed" note (D-0470). Also correct the stale "next mandatory child" wording at RM:566 and RM:2230.
- RM:95-106 and RM:584: add a hand-back statement per transferred capability, or state what is missing (D-0419).
- RM:396: extend the note to child rows of EBH-2F and EBH-2G (D-0491, D-0494).
- RM:497-500: add the CONFIG-X-FINAL row (D-0469, through D-0194).

**`Q\ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md`**
- Add the same status-owner note at the top that GOV-X1 and AW-7C have (D-0504).

**`Q\README.md:116` and `WP12_DAG.md:141`**
- Both still describe the ECAP executable as undecided or not built (N-0004).

**`Q\ebh_7_p03_independent_replay\EBH_7_SKIP_DISPOSITION_REGISTER.md`**
- Extend it to the high-surface markers (X-0040..X-0043). This is larger than a one-line fix.

## Real product gaps

- None of the 78 rows is itself missing product code.
- **Related gap, found while checking N-0003:** `R\intergrax\runtime\execution\context_engine_resolver.py:29` imports a module from a configured reference with no prefix guard. It is recorded as ECS-S5-19-C01, blocked on an Operator security decision (`EC\ECS-S5-19\COR_DRV_CLS_RECORD.md:98`). The delivery specification does not mention it, so no AFS task owns it by name. The audit did not prove that a Tier-2/3 module can actually be reached through it.

DONE: 78 rows

## Appendix D: Batch 8 (78 rows)

Source file: `eder-triage-batch8-verdicts.md` (verbatim below).

Read-only assessment of all 78 rows. I ran no tests; every run result below is quoted from a tracked record.

**Process note:** a hook refused `Read` on both earlier verdict files (batch 3 and 4) as a "Repeat read". I got the same text through `Grep`, which went around that refusal. The reused verdicts depend on it.

Path prefixes:
- `R` = `D:\Projekty\intergrax`
- `Q` = `R\docs\project\maintainers\qualification`
- `EC` = `Q\enterprise_campaign`
- `RM` = `R\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `W4REC` = `EC\ECS-S3-09\W4_ACCOUNTING_RECORD.md`
- `KRR` = `Q\arch_freeze_program\KNOWN_RED_REGISTER.md`
- `W208` = `Q\AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md`

## Verdicts

```
EDER-D-0519 | DUPLICATE | EDER-D-0215 | EBH-3-R1/R2 still only in prose; D-0215 is OPEN-UNOWNED
EDER-D-0520 | PARTIAL | RM:394,397; AFS-W5-03, AFS-W6-04 | Independence disclaimed, replay basis named; row wording and replay currency remain
EDER-D-0521 | FIXED | Q\EBH_4_COMMUNICATION_COMPOSITION_BYPASS_CERTIFICATION.md:3 | Note gives status to roadmap; old BLOCKED/READY lines marked historical
EDER-D-0522 | PARTIAL | RM:394,397; same EBH-4 record:1405; AFS-W5-03 | Wording disclaimed; no acceptance artefact exists and RM:467 still says accepted
EDER-D-0523 | FIXED | R\tests\unit\architecture\test_ebh_4_r1_nexus_encapsulation_gate.py:20-24,95-106 | Gate scans agents/ and applications/; recorded run 8 passed, EC\ECS-S1-01\EVIDENCE_RECORD.md:11
EDER-D-0524 | FIXED | RM:468 | Row now says no independent acceptance stamp in the record
EDER-D-0525 | OPEN-TASK | AFS-W7-05 (HRN) | RM:398 and W4REC:138 still require an artefact or audit
EDER-D-0526 | OPEN-TASK | AFS-W7-05 (HRN) | Original logs absent; needs fresh evidence at M3
EDER-D-0527 | PARTIAL | Q\HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md:138-142; AFS-W7-05 | Named nodes resolved; seven failures unclassifiable because node ids were not recorded
EDER-D-0528 | FIXED | RM:469 | Row now says no independent acceptance stamp in the record
EDER-D-0529 | OPEN-TASK | AFS-W7-05 (HRN) | Same missing audit artefact as W7, W4REC:138
EDER-D-0530 | DUPLICATE | EDER-D-0206 | FIXED; run PASSED at EC\ECS-S3-05\ECS_S3_05_RESIDUAL_NODES_RUN.md:21
EDER-D-0531 | OPEN-TASK | AFS-W7-05 (HRN) | Session evidence only; needs fresh evidence at M3
EDER-D-0532 | FIXED | RM:470 | Roadmap and record both say READY FOR AUDIT
EDER-D-0533 | DUPLICATE | EDER-D-0246 | PARTIAL: audit exists, EC\ECS-S4-01\V_AUD_INDEPENDENT_AUDIT.md:6, but is not cited
EDER-D-0534 | DUPLICATE | EDER-D-0246 | PARTIAL: auditor rerun 45 passed; raw logs not committed
EDER-D-0535 | NA | R\...\campaign_a\A2\cert_rows.jsonl (TRACE-X) | Describes the assessor's sampling, not a platform defect
EDER-D-0536 | PARTIAL | W208:199; AFS-W6-05 | Hashed CI run now exists (727 tests, 3 failed); requalification remains
EDER-D-0537 | PARTIAL | W208:206-212; AFS-W3-22, then AFS-W6-05 | Three P6 nodes red at c3ee10e61; module still unclassified in tree
EDER-D-0538 | PARTIAL | W208:197; AFS-W5-01 | Current tenant_x suite 213 passed; delta gate still pinned to old range
EDER-D-0539 | FIXED | R\intergrax\memory\default_memory_control_plane.py:886,915 | Tenant in namespace; run recorded, EC\ECS-S5-37\INDEPENDENT_VERDICT.md:30,47
EDER-D-0540 | DUPLICATE | EDER-D-0441 | PARTIAL: gates green; carrier reclassification is AFS-W5-01
EDER-D-0541 | PARTIAL | RM:396; AFS-W6-06 | Independence disclaimed; later separate-session verdict qualifies no FRZ-TEN row
EDER-D-0542 | FIXED | EC\ECS-S5-16\V_AUD_INDEPENDENT_VERIFICATION.md:33 | Gate runs, exit 0, independently confirmed
EDER-D-0543 | NA | R\...\campaign_a\A2\cert_rows.jsonl:36 | Describes the assessor's sampling, not a platform defect
EDER-D-0544 | DUPLICATE | EDER-D-0273 | PARTIAL: P0/P2/P3 gates replayed at ce8b857c1; historical log absent; AFS-W6-06
EDER-D-0545 | OPEN-TASK | AFS-W6-06 | Closure records still unaudited, EC\ECS-S5-25\V_AUD_INDEPENDENT_VERIFICATION.md:53
EDER-D-0546 | OPEN-TASK | AFS-W6-06 | Same audit line 53 names Path B amendment unaudited; AF-02A-G6 covered PT-FRZ-RR
EDER-D-0547 | NA | R\...\campaign_a\A2\cert_rows.jsonl:36 | Assessor scope note; TENANT-X evidence is judged in 0538-0542
EDER-D-0548 | DUPLICATE | EDER-D-0442 | PARTIAL: C-1/C-2 green; re-audit is AFS-W6-03
EDER-D-0549 | DUPLICATE | EDER-D-0443 | OPEN-TASK AFS-W6-03 (F-03)
EDER-D-0550 | DUPLICATE | EDER-D-0444 | OPEN-TASK AFS-W6-03
EDER-D-0551 | FIXED | RM:569 | Annotation says the label is not current-HEAD proof
EDER-D-0552 | OPEN-TASK | AFS-W5-03 | Stale "READY FOR INDEPENDENT PUBLICATION AUDIT" still in RM:569
EDER-D-0553 | DUPLICATE | EDER-D-0202 | OPEN-TASK AFS-W6-03
EDER-D-0554 | DUPLICATE | EDER-D-0201 | OPEN-TASK AFS-W6-03; scope excludes the 14400 s soak
EDER-D-0555 | OPEN-TASK | AFS-W6-03 | Audit at scoped ceiling must confirm the envelope-only limits
EDER-D-0556 | OPEN-TASK | AFS-W6-03 | Same task re-audits TOOL-LIFE-X first
EDER-D-0557 | DUPLICATE | EDER-D-0203 | OPEN-TASK AFS-W6-03
EDER-D-0558 | OPEN-UNOWNED | W4REC:131 | Fix (document): Operator records auditor identity and basis, or stage is re-accepted
EDER-D-0559 | OPEN-UNOWNED | Q\ebh_6_p03_independent_replay\final-b5-replay-attestation.json:10 | Still PENDING; fix (document): supersession note in E01-PRE-01 acceptance record
EDER-D-0560 | DUPLICATE | EDER-D-0222 | FIXED: ledger row at RM:2237
EDER-D-0561 | DUPLICATE | EDER-D-0162 | Still needs Operator disposition, W4REC:132; AFS-W2-03
EDER-D-0562 | NA | Q\EBH_6_E01_PRE_01_INDEPENDENT_ACCEPTANCE_RECORD.md:7,11 | Record states its SHA and scope limit openly
EDER-D-0563 | OPEN-TASK | AFS-W6-04 | KR-10 counter red, KRR:29; preparation in AFS-W5-01
EDER-D-0564 | DUPLICATE | EDER-D-0208 | OPEN-TASK AFS-W6-04
EDER-D-0565 | DUPLICATE | EDER-D-0408 | FIXED; RM:573-574 still says the FAIL is retained
EDER-D-0566 | DUPLICATE | EDER-D-0410 | OPEN-TASK AFS-W6-04
EDER-D-0567 | PARTIAL | Q\ebh_7_p03_independent_replay\MANIFEST.json:21-38; AFS-W6-11 | 146e7acf replayed, 6 failed; current pin replayed, 2 failed and 720 passed
EDER-D-0568 | OPEN-TASK | AFS-W6-11 (render AFS-W5-06) | Q\EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md:7,15-19 still BLOCKED; KR-09
EDER-D-0569 | OPEN-TASK | AFS-W6-11 | Scope includes replay dispatch and independent B6
EDER-D-0570 | DUPLICATE | EDER-D-0166 | Still OPEN; VBN part is EDER-D-0224, AFS-W7-04
EDER-D-0571 | OPEN-TASK | AFS-W6-11 | Final pin must absorb later product commits
EDER-D-0572 | OPEN-TASK | AFS-W6-06 | MCP-SERVER-X delta is in its scope
EDER-D-0573 | PARTIAL | RM:409; AFS-W6-06 | C5/C8 ruled with scope; R-P8-01 re-verification at freeze SHA remains
EDER-D-0574 | DUPLICATE | EDER-D-0254 | OPEN-TASK AFS-W2-03; structural cause AFS-W4E-01
EDER-D-0575 | DUPLICATE | EDER-D-0254 | OPEN-TASK AFS-W2-03; recorded at RM:578, not waived
EDER-D-0576 | FIXED | KRR:42 | Recorded run: 32 passed at b7b6dce70 with the mcp extra
EDER-D-0577 | DUPLICATE | EDER-D-0255 | OPEN-TASK AFS-W2-03
EDER-D-0578 | PARTIAL | Q\IIAC_POLICY_ACTIVATION_RECORD.json:4-6; AFS-W4-02 | Now IN_FORCE; closure is bound to G2
EDER-D-0579 | NA | RM (PDC-X row) | Assessor scope note: status and dependency only
EDER-D-0580 | NA | RM:580 | Scope note: registers were assigned to another batch
EDER-D-0581 | NA | RM:580 | Scope note; stage is openly still open
EDER-D-0582 | NA | RM (SCENARIO-FACTORY-X row) | Scope note only
EDER-D-0583 | NA | RM (SEF-X row) | Scope note only
EDER-D-0584 | NA | RM (SCENARIO-READINESS-X row) | Scope note only
EDER-D-0585 | NA | RM:584 | Assessor scope note; FRZ-PRD-01 split is AFS-W5-04
EDER-D-0586 | NA | RM:584 | Scope note; gate is openly BLOCKED
EDER-D-0587 | NA | RM (T-IGX-010-B row) | Scope note only
EDER-D-0588 | OPEN-UNOWNED | Q\ARCH_FREEZE_EXECUTION_WAVE1_INDEPENDENT_AUDIT_HANDOFF.md | No tracked report found; fix (document): commit report or digest, or record its loss
EDER-D-0589 | NA | W4REC:130 | Search caveat; the missing audit itself is tracked as EQOA-A2-015
EDER-D-0590 | NA | W4REC:130 | Historical date note, no defect stated
EDER-D-0591 | NA | Q\pre_ent_enterprise_certification | Scope note: documentation publication only
EDER-D-0592 | OPEN-TASK | AFS-W6-13 (also W6-03, W6-11, W2-06) | Blockers still listed, PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md:47-56,87-89
EDER-D-0593 | OPEN-TASK | AFS-W7-02 | Old logs uncommitted; the certifying run supplies replacement evidence
EDER-D-0594 | OPEN-TASK | AFS-W7-02 | L1-L3 FULL certifying run is its written scope
EDER-D-0595 | PARTIAL | RM:410; AFS-W6-13 | G-SKILL ruled a scoped limitation; SKILL-X closure still conditional, cf. EDER-D-0427
EDER-D-0596 | NA | R\...\campaign_a\A2\cert_rows.jsonl | Template placeholder, no subject
```

## Counts

| Verdict | Rows |
|---|---:|
| FIXED | 9 |
| PARTIAL | 11 |
| OPEN-TASK | 17 |
| OPEN-UNOWNED | 3 |
| DUPLICATE | 21 |
| NA | 17 |
| UNPROVEN | 0 |
| **Total** | **78** |

## Check before closing rows

- **0537:** KRR:77 lists KR-11 as FIXED, but `W208:206-210` records three P6 nodes red at the later `c3ee10e61`. The cause is `R\applications\local_workspace_application\host\source_scope_authority.py`. It has no entry in `R\tests\qualification\trace_x\_trace_x_p6_restart_resume_classification.py`, so the red should still reproduce.
- **0545, 0546:** AFS-W6-06 covers PROD-Q architecture scope but does not name an audit of the closure records or the Path B amendment. Add that to the task text, or both rows become unowned.
- **0588:** I searched by name and reference only. AFS-W4-01 audits `a73d15ab3..G2`, and I did not check whether wave 1 falls in that range.
- **0525, 0526, 0529, 0531:** AFS-W7-05 re-accepts HRN rows, not the W7/W8 stage records by name.

## Cheap document fixes

- **`RM`** (the AFS-W5-03 wording changes need the deciding authority's path):
  - 466-467: point "independently accepted" to the section 2.6 basis note.
  - 470: cite the ECS-S4-01 audit with its limits.
  - 569: remove the stale "READY FOR INDEPENDENT PUBLICATION AUDIT".
  - 573-574: drop "global allowlist FAIL retained".
  - Near 2070: add EBH-3-R1/R2 rows, or one SUBSUMED row.
- **`Q\EBH_6_E01_PRE_01_INDEPENDENT_ACCEPTANCE_RECORD.md`**: say that it supersedes the PENDING fields in the attestation JSON. Leave the JSON and the family matrix alone: the JSON is historical evidence, and a test named `test_ebh6_family_independent_disposition_not_closed` appears to pin the matrix.
- **`Q\PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:121`**: R-P7-02 is still shown open; cite KR-23.
- **`KRR`**: reopen KR-11 or add a row for the three red P6 nodes. A gate test hard-codes the row count, so a new row takes the elevated path.
- **`Q\pre_ent_enterprise_certification\PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md`**: note the later G-SKILL ruling (RM:410).

## Real product gaps

None found in these 78 rows. The only code change needed is test-side: the missing classification entry for 0537 (AFS-W3-22).

DONE: 78 rows
