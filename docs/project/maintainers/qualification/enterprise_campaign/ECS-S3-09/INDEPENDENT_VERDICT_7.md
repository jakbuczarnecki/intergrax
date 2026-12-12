# ECS-S3-09 independent verdict 7: PR 1702 (workable blockers settled, after verdict 6)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (item ECS-S3-09).

## Subject and independence

- PR 1702, branch `goal-s309-u`, subject revision `6b282d8ea2708e2ca47182198798a7937f0fb06e` (equal to the PR head at the time of the check). One commit on `d0f2a205e`, 14 files.
- A separate agent session (role verifier). It produced none of the checked files. It may share a model family with the producer; this is an agent-session verdict, not a human acceptance and not a qualification status.

## Verdict (a): the PR as a truthful, mergeable record: PASS (with findings, none blocking)

Counts, impacts and earlier dispositions are as the record states. The builder reproduces its three outputs with no tracked change. One blocker (A7-033) is rejected as a blocker and two more carry an incomplete or stale required input (V7-2 to V7-4). One checklist inconsistency (V7-1) should be corrected before ARCH-FREEZE relies on the new sub-row table.

## Verdict (b): item Acceptance, read literally: NOT MET

| Acceptance clause | Result | Note |
|---|---|---|
| All 174 W4 rows carry a spec 1.8 disposition | NOT MET | 146 dispositions, 28 exact blockers; an exact blocker is not a disposition |
| The other rows are listed for their owning S5 task | MET | 12 of 12 match spec Appendix A.5; impacts equal the master matrix; a listing is not a disposition |
| 186 of 186 rows accounted | MET | |
| Earlier dispositions (34) unchanged | NOT MET | 29 unchanged, 5 superseded (A2-033, A2-036, A2-044, A2-046, A3-017); the same set as before this PR |
| No BLOCKS impact removed without D-2 | MET | no `arch_freeze_impact` value differs from the base; the 8 BLOCKS rows are intact |
| Every disposition independently verified | NOT MET at the subject revision | the 13 changed rows had no verdict; this file gives one but is not ingested into the accounting |

## No weakening

- Checklist: the status cell of every changed row is unchanged (TYP-01, TYP-03, PRD-06, PRD-11 gain text only); the new sub-rows are all `OPEN`; no PASS is added. The sub-row split itself is Operator decision DP-34 and DP-35.
- Accounting data: only blocker, closure correction and consequence route fields change. A5-005 and A5-008 move from BLOCKED to a disposition; their earlier blocker stays under `superseded`.
- Tests: the two removed lines are a count (44 to 37 blocker rows) and a placeholder revision; rejection cases are added.
- Product code under `intergrax/`, `agents/`, `applications/`: unchanged. `scripts/check_no_upward_application_imports.py` scans a wider set (all of `intergrax/` and `agents/`, by AST).

## Per-row findings: the 13 changed W4 rows

| Finding | Verdict | Basis |
|---|---|---|
| A2-033 | ACCEPT as exact blocker | decisions per register row are open or only recommended; reserved (D-2) |
| A2-036 | ACCEPT as exact blocker | H11 re-affirmation of the W5 signing session not recorded; the B6 `add6a6ce` relabel is present in the roadmap ledger |
| A2-044 | ACCEPT as exact blocker | original counts and file lists are not tracked; accepting the gap is D-2 |
| A2-046 | ACCEPT as exact blocker | run #4 selection not recorded; reconstruction is not presented as run #4 |
| A3-017 | ACCEPT as exact blocker | node map present (149, 102, 83, 68, 0); CE-02 assigned at HARNESS_FINAL line 314; row U remains. HRN-04 assignment is the producer's and HRN-07 has no node, both stated in the file |
| A3-023 | ACCEPT | REL-07 and REG-01..09 closer cells read; statuses unchanged; parser tests pass |
| A4-005 | ACCEPT | `tests/unit/test_dependency_governance.py` passed in this run |
| A5-005 | ACCEPT | `805c33854` is an ancestor of `b466e0a` and `b672811`, not of the earlier certification SHAs; the four ledger and matrix cells name the code-state SHAs |
| A5-008 | ACCEPT | the gate covers all of `intergrax/` and passes with its new cases; `8bfee643f` is an ancestor; see V7-5 |
| A6-005 | ACCEPT | cited `digests.py` lines and test names match; the S3-03 family-map file passed (5) |
| A8-005 | ACCEPT | cited owner-doc lines and the added pointer read; pruning of package lists not verified |
| A8-008 | ACCEPT | module table and scope note present; the heading still says "owner to confirm" |
| A8-012 | ACCEPT | PROOF_RECEIPTS lines 37-43 and AF-PKG-D7 match; the retention period stays open, as stated |

## Per-row findings: the 12 S5 rows

A0-007, A1-017, A2-001, A2-002, A2-017, A3-012, A3-021, A4-003, A4-004, A5-007, A7-005, A7-029: the listing is correct (owning task per Appendix A.5, impact per the master matrix). This accepts the listing only; dispositions are verified in ECS-S5-44. ECS-S5-03 already records a delivered fix for A4-003 and A4-004.

## Per-row findings: the 5 executed DP-34 consequences

| Finding | Verdict | Basis |
|---|---|---|
| A3-008 | ACCEPT | the nine rows are recorded as architecture-scoped conditions, one of the options of the recommendation |
| A3-010 | ACCEPT | `nexus_loop.py` returns the typed exposure; `ffc1d9485` and `2fbd21617` are ancestors; the dual-path test passes |
| A3-022 | ACCEPT | SEC-04..06 split, SEC-07 architecture-scoped |
| A3-025 | ACCEPT | every PRD row classified with a vehicle; PROD-Q-P3 `19a3b9a05` exists and is cited as supporting only |
| A7-019 | ACCEPT with V7-1 | all 14 rows split, both sub-rows `OPEN` |

## The 28 exact blockers and 9 routed consequences

Judged from the recorded required input, verdicts 5 and 6 and spot checks; not every cited source was re-read.

| Judgement | Rows |
|---|---|
| Blocked: freeze SHA or a certifying run or publication on it | A3-002, A3-014, A3-030, A7-035, A7-020 |
| Blocked: reserved decision (acceptance, exception, status, re-affirmation) | A1-011, A2-015, A2-029, A2-033, A2-036, A2-044, A2-046, A3-017, A7-008, A7-010, A7-014, A7-015, A7-017, A7-018, A7-023, A7-027 |
| Blocked: owner decision (weakest group: A5-006 is a schema choice) | A4-011, A5-006, A6-001, A8-014 |
| Blocked in part, text incomplete or stale | A3-001 (V7-2), A7-034 (V7-4) |
| Not blocked as worded | A7-033 (V7-3) |
| Routed, blocked: independent audit | A1-018 |
| Routed, blocked: live settings, `.github` or reserved activation | A2-037, A2-038, A3-007, A6-002, A6-006, A7-025 |
| Routed, blocked: owner scope or mapping decision | A2-040, A8-013 |

## Findings

| ID | Severity | Finding |
|---|---|---|
| V7-1 | MEDIUM | `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` line 68 still lists as live-scoped only PRD-01, PRD-02 and obligations within PRD-03, PRD-08 and SEC-04. The new table lets a live sub-row stay `OPEN` for further rows (REG-08, SEC-01/05/06/09, REL-03/05/08/09/10/11, PRD-04/11/12). DP-34 names that paragraph as the only Path B authority, so it should reference the table. The two statements now disagree about what may stay open at ARCH-FREEZE. |
| V7-2 | MEDIUM | A3-001 names three items: status qualifiers, a stale sentence, and a table broken "154 rows without a header". The sentence is fixed. The table is still broken: blank lines 182-198 cut it before `FRZ-STA-01`, and exactly 154 rows render without a header. Removing them changes no status. The blocker covers only the qualifier decision. |
| V7-3 | MEDIUM | A7-033 asks for a recorded owner confirmation and names ECS-S3-12 as consumer. ECS-S3-12 already records 1073 of 1073 rows CONFIRMED and its `INDEPENDENT_REVIEW.md` verdict is ACCEPTED. The finding's recommendation is "Register owners assign owners". The row can be dispositioned by evidence after mapping its 14 entries to register rows (mapping not verified here). The PT-Q13 audit at M3 is not part of that recommendation. |
| V7-4 | LOW | A7-034 asks for severity and reopen condition "per register row without them". Every register row has both fields; 37 rows are `UNRATED` and most reopen conditions are the default policy. The text should name the 37 rows (DP-02 triage by owners). ECS-S3-14 has produced its result without this input. |
| V7-5 | LOW | The new import scan skips relative imports (`node.level > 0`), so `from ..applications import x` inside `intergrax/` would pass. No such import exists today; the previous expression missed it too. |
| V7-6 | LOW | Pre-existing, not from this diff: `test_roadmap_replay_x_mechanical_exit_gates.py` fails 2 tests when it runs in one process after `test_roadmap_replay_x_closure_counter_integrity.py` without the b6_r2 file first (negative-control row `RX-BLK-NEG-01` leaks). Alone it passes (16). |
| V7-7 | INFO | The record still has a dangling sentence ("includes 0 rows that still carry an exact blocker ...: ."), present before this PR. OD-REM-06 C8 asks for every open FRZ criterion to be classified; the new section classifies the rows of these findings only. |

## Checks run

- Eleven named test files (s3_09 accounting, BND-03 gate, ent_audit_x family attribution, state_x catalog, s3_01, ebh_7 closure gates, two ebh_6 files, two replay-X files, dependency governance): 127 passed, 2 failed (V7-6); the failing file alone: 16 passed. S3-03 family map: 5 passed.
- `build_w4_accounting.py` rerun: no tracked change. Base and head data compared field by field.
- `gh pr checks 1702`: every check that ran passed.
- No C-RUN test-record: `igx_goal test-claim` was refused for this sub-agent.

## Not verified

- Broad or full-tier test runs; the producer's 88 and 180 test totals as such.
- Live settings, external audits, and the sources of blockers beyond those named above.
