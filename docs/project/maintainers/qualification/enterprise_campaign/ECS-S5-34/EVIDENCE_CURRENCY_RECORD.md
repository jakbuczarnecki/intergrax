# ECS-S5-34: L499 evidence currency (EQOA-A2-001, EQOA-A2-002)

Specification: `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-34 (G-IQ / G-DEC; C-AUD, C-DEC).
Scope: locate and bind existing evidence only. No qualification suite was run. No qualification status, matrix row or register row was changed.
Ancestry reference: `origin/development` @ `a29a917f6f77e3c02090a482ebbffa93dfcfdb6d`. The joint qualification revision (ECS-S6-01) does not exist yet. ECS-S6-01 must re-check every ancestry line below against its own revision.

## Evidence per program

| Program | Independent-evidence claim (file) | Bound revision(s) | Ancestor of development HEAD |
|---|---|---|---|
| TOOL-LIFE-X | `TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` section 0: "External independent review (ChatGPT)", parent `CLOSED - INDEPENDENTLY ACCEPTED`, scope section 3.0.5 (TL1-TL15) | `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` = `IMPLEMENTATION_AND_TEST_SHA` = `1548640708c850b3fbfca3f2db0e5ecfee4274dd` (67 passed, historical) | yes (`git merge-base --is-ancestor`, exit 0) |
| SKILL-X | `SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` section 0: "External independent review", parent `CLOSED - INDEPENDENTLY ACCEPTED`, scope section 3.0.4 (EC1-EC11) | acceptance baseline `552e379845a9512c275f3ebe520ac51767c97cf8`; implementation and test SHA `e00a0aab20d98a7050dc26a0e46324f635afe798` | both yes (exit 0) |
| DIST-SCALE-X | `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` rows 10-12 and G-06 line: `CLOSED - OPERATOR SCOPED ACCEPTANCE`; `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` = N/A | execution `9ac74ca3849013e729dbc8c893f64427ef588f94`; WL-7 1 h `9a062322826de8444d430eed1556d7463a2cd2bf`; L9 audit baseline `1786a7fc762360dfa90c9ac7eddf2ae30c0c4327` | all three yes (exit 0). `df485a962688c4fdc4c4e95fea4005d614578c2d` (operator acceptance baseline) is also an ancestor. |

Ancestry only shows the pins are in the history of development. It does not show that the code at the pin equals the code at the joint revision.

## Assessment against "independent" and "exact revision"

The campaign criteria define independence as "a property of the evidence" (`ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`). The three programs differ.

- **TOOL-LIFE-X: exact revision yes; independence not demonstrable from the repository.** The reviewer is named only as "ChatGPT" in the reconciliation. No review report, transcript, reviewer identity or prompt is in the repository. The independence rests on the reconciliation's own statement. Further, the acceptance predates the later HIST-01 audit: `EC25_BLOCKS_EVIDENCE_RECEIPT.md` (EQOA-A1-017) records that the roadmap label is still `CLOSED - INDEPENDENTLY ACCEPTED`, that a product defect was found after it, and that the later run "is not independent exact-SHA evidence". The pinned 67-test inventory was not re-run at any later revision.
- **SKILL-X: exact revision yes; independence not demonstrable.** Same pattern ("External independent review", no named reviewer, no report in the repository). The record itself lists non-claims (registry-less `recover_*` structural only, no signing infrastructure).
- **DIST-SCALE-X: exact revisions yes; not independent.** The program's own record states that no external Protocol 03 audit is on file and that "Cursor/agent reports are not independent acceptance". The state is operator scoped acceptance. The 14400 s WL-7 soak is not proven (1 h substitute, 4 h deferred by the Operator).

## Dispositions

| Finding | Matrix state (unchanged) | Disposition recorded here |
|---|---|---|
| `EQOA-A2-001` (HIGH, EVIDENCE_DEFICIENCY, owner TOOL-LIFE-X / Operator, EDER-F-001) | BLOCKED | **Not closed. Exact-revision evidence located and bound; independence not established.** Remaining for the TOOL-LIFE-X part: see blockers B1 and B3. The SKILL-X and DIST-SCALE-X conditions named by the EC-25 criterion: B2, B3 and B4. |
| `EQOA-A2-002` (BLOCKER, CONFIRMED_DEFECT, owner ARCH-FREEZE / Operator, EDER-F-002; `EQOA-A2-025` merged into it) | BLOCKED | **Not closed.** It follows the same condition (EC25 receipt). It stays BLOCKED until B1-B4 are met for all three programs. |

Neither finding can reach `CLOSED_WITH_EVIDENCE` from this record, and no part of this record claims it.

## Exact blockers

- **B1 (TOOL-LIFE-X, independence).** Needed: an independent reviewer who did not produce the code or the evidence (a person or a separate review run recorded with identity) examines `1548640708c850b3fbfca3f2db0e5ecfee4274dd`, or the joint qualification revision if that differs in the TOOL-LIFE-X delta, and files the written verdict in the repository. Alternative: an Operator decision that names which existing review is accepted as independent. Who: the Operator decides; the reviewer is assigned by the ECS-S6 orchestrator, not by this task.
- **B2 (SKILL-X, independence).** Same as B1 for `552e379845a9512c275f3ebe520ac51767c97cf8`, scope section 3.0.4.
- **B3 (currency, TOOL-LIFE-X and SKILL-X).** The pinned scoped test inventories (TOOL-LIFE-X F8 67 tests; SKILL-X batch E integrated inventory) were run at the pins only. Needed: the same files run once at the joint qualification revision (ECS-S6-01), after `igx_goal test-claim`, by the ECS-S6-01 executor, with the result recorded against that revision. This task did not run them (instruction: no qualification suites). The later product defect `H01-F015` (A1-017) means the delta between the pin and development touches this area, so a pin-only claim is not enough.
- **B4 (DIST-SCALE-X, independence and proof).** Needed: the external Protocol 03 audit named as G-06 in the program record (`DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md`, audit baseline `1786a7fc762360dfa90c9ac7eddf2ae30c0c4327`) performed by a reviewer other than the implementer, and its verdict filed. Or an Operator decision that operator scoped acceptance satisfies the L499 condition. The WL-7 14400 s run stays `NOT PROVEN`; its closure is an Operator decision (accept the 1 h substitute) or a physical run on the joint revision.
- **B5 (ECS-S6-01).** After B1-B4, ECS-S6-01 must record ancestry of each bound revision against the joint revision and re-check this file.

## Verification

- `git merge-base --is-ancestor <rev> origin/development` for the seven revisions in the table (`1548640708c8`, `552e379845a9`, `e00a0aab20d9`, `9ac74ca3849`, `9a062322826`, `1786a7fc762`, `df485a962688`): all exit 0. Tool: git in this worktree.
- Files read: the three parent reconciliation records, `EC25_EVIDENCE_RECEIPT.md`, `EC25_BLOCKS_EVIDENCE_RECEIPT.md`, `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`, matrix rows 3-4 of `EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`.
- Not done: no test or qualification run; the pinned test results are the programs' own historical claims, not re-verified here. The independent verification of this record (V-AUD) is a separate step by a different verifier.

## Correction (SKILL-X, review finding R3)

The SKILL-X statement above that there is no named reviewer and no report in the repository is wrong. [`AUD-SKILLX`](../../iiac_evidence/SKILL-X/audit/AUD-SKILLX/AUDIT_REPORT.md) (report, findings and log for `552e37984`) and [`SIGN-2_SKILLX`](../../iiac_evidence/CERT-CAMPAIGN-2026-11-07/signing/SIGN-2_SKILLX/SIGNED_DECISIONS.md) (`OD-SKILLX-ACCEPT-2026-11-07`) exist. The text above is kept as written; finding states are unchanged by this correction.

## Blockers, state 2026-12-13

Appended; the text above is unchanged. This section sets no qualification status and decides no finding disposition. Runs of this date: `PHYSICAL_RERUN_20261213.md` (revision `5c10fa9d45e03059692e3b016c6049413fae085f`, native PostgreSQL 17.6, outside the locked profile Docker `postgresql:16.6` + `rabbitmq:3.13`).

| Id | State | Evidence file | Stays open: missing input, owner, revision, what unblocks it |
| --- | --- | --- | --- |
| B1 (TOOL-LIFE-X independence) | Answered by an independent re-review: verdict ACCEPTED at `f3ae49ef4170dfcb3452483bccac1096dfdc1bcf` (two LOW residuals R-1, R-2). The review records no pass of the L3 physical file; at `5c10fa9d4` that file passed once, 19 of 19 (`PHYSICAL_RERUN_20261213.md`) | `INDEPENDENT_REVIEW_TOOL_LIFE_X_RECHECK.md` | Cancel finding F1 of `TOOL_LIFE_X_CANCEL_INDEPENDENT_VERDICT.md` is fixed at `5c10fa9d4` and awaits an independent look at that revision. Whether an AI-session reviewer of the same vendor meets the campaign meaning of independent is an Operator decision (not made here) |
| B2 (SKILL-X independence) | Answered by an independent re-review: verdict ACCEPTED at `91a3b0bad36b7a6f447063d165788cf335e8cca4` with residuals; the report states that the reviewer is an AI session, not a person or an external organisation | `INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md` | Same Operator decision on what counts as independent. Nothing technical is missing |
| B3 (currency, TOOL-LIFE-X and SKILL-X) | Open. Not run by this item: the 67-test TOOL-LIFE-X F8 inventory and the SKILL-X inventory | none yet | Input: the pinned inventories run once at the joint revision. Owner: the ECS-S6-01 executor, after `igx_goal test-claim`. Revision: the ECS-S6-01 joint revision (it must contain `5c10fa9d4`, or a successor of it). Unblocked by the ECS-S6-01 revision being fixed |
| B4 (DIST-SCALE-X independence and proof) | Open. `INDEPENDENT_REVIEW_DIST_SCALE_X.md` is NOT ACCEPTED; harness fixes are in `DIST_SCALE_X_FINDING_DISPOSITION.md`; targets that need neither a broker nor Docker have run (below) | `PHYSICAL_RERUN_20261213.md`, `evidence_dist_physical_20261213/`, `DIST_SCALE_X_FINDING_DISPOSITION.md` | See the split below. `ARCH_FREEZE_DELIVERY_SPECIFICATION.md` AFS-W6-03 sets the DIST-SCALE-X independent audit "at the scoped ceiling (no 14400 s soak)": the 14400 s soak is not a precondition of that audit and stays NOT PROVEN |
| B5 (ECS-S6-01 ancestry and currency) | Open | none | Owner: ECS-S6-01. After B3 and B4, record ancestry of each bound revision against the joint revision and re-check this file |

### B4 targets by what they need

- **Need RabbitMQ (and Celery), not Docker:** P2 WL-1/WL-2 L3/L4 (7 tests); WL-4 HTTP physical (3 tests); WL-6 retry storm and broker storm; `p5_resource_exhaustion.py`; WL-7 soak (also PostgreSQL; the 1 h run is not run at the corrected harness, the 4 h run is NOT PROVEN).
- **Need Docker, not RabbitMQ:** P4 PostgreSQL pause fault (F-STORAGE, `docker pause`).
- **Need both RabbitMQ and Docker:** P5 PostgreSQL pause and RabbitMQ outage (F7, F8); P6 chaos N-02 and N-03 (the other P6 chaos cases need RabbitMQ).
- **Need neither, and have now run (16 passed at `5c10fa9d4`, native PostgreSQL 17.6, out of profile):** P4 crash G-01..G-06, P4 restart H, WL-5 persistence heavy, WL-2 hot tenant P3, WL-3 hot key contention, P5 dimension J evidence contract. Valid manifests are in `evidence_dist_physical_20261213/manifests/`. They are not evidence for the locked profile.

### What remains, by kind

- **Technical (no input missing, can be done in the current environment):** none known for the targets above. Independent look at the cancel fix at `5c10fa9d4` (a review step, not code).
- **Infrastructure (needs a component the Operator freeze excludes):** RabbitMQ and Celery for the first and third group above; Docker for the second and third group; a locked-profile run (Docker `postgresql:16.6` + `rabbitmq:3.13-management`) of everything that ran only on native 17.6. Owner of the freeze: the Operator. Unblocked by lifting or scoping the freeze, or by a CI route (no workflow starts PostgreSQL or RabbitMQ today).
- **Operator decision (not made here):** whether AI-session reviews (B1, B2) satisfy independence; whether native PostgreSQL 17.6 evidence has any standing; how the WL-7 1 h and 4 h runs are treated (AFS-W6-03 already scopes the audit without the 14400 s soak); the open design items F12 and F6 of `DIST_SCALE_X_FINDING_DISPOSITION.md`.
