# ECS-S3-09 - V-AUD final re-verification of the W4 accounting closure

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-09; 1.8; C-DSP, C-AUD, V-DSP, V-AUD).

## Identity and object

- Verifier: a separate AI agent session (`igx-implementer`, role verifier) started by the same orchestrator that started the producer. It produced none of the work. It may share a model family with the producer; no organisational or human independence is claimed.
- Object: PR 1661, branch `worktree-agent-a4f6f61d0c829a1e5`, head `b51082337e0d07efa56cbd9c1d4f5df80feb01ce` (producer commit `f9a3e0518` plus a merge of `development` at `609ff979b`). `origin/development` had moved to `16533be31`; the BLOCKS comparison below uses that version.
- Method: READ of every cited file, line and node; own recomputation (`.tmp/s/rc.py`, not committed); one rerun.
- Nothing was repaired. Dispositions, register, specification and rules are untouched. New verdict rows are appended to `V_AUD_VERDICTS.jsonl` (field `round: final_reverification`); earlier rows are unedited.

## Commands

| Command | Exit | Result |
|---|---|---|
| `uv run python scripts/hooks/igx_bounded.py run --name reverify-s3-09 ... pytest -p no:xdist -q <35 files>` (first attempt, venv without extras) | collection error | `fastmcp` missing; discarded, not evidence |
| `uv sync --extra dev --extra dev-unit-cert` | 0 | repo-defined certification environment (the producer's) |
| same pytest command, 35 explicit files (the files cited for the 11 rows, plus `tests/qualification/enterprise_campaign/s3_09/test_ecs_s3_09_w4_accounting.py`), at `b51082337e` | 0 | 372 passed, 0 failed, 2 warnings, 301 s |
| recomputation script over `W4_ACCOUNTING.jsonl` at HEAD, parent of the closure commit and `origin/development` | 0 | see Part B |

Not rerun: the 61-target set, the HARNESS_FINAL section 13 selection (it contains the failing `session_01` batch), the GR6 and npsc42 nodes.

## Part A - the 11 changed rows

| Finding | New disposition | Verdict | Reason |
|---|---|---|---|
| EQOA-A8-012 | DELIVERED_FIX | ACCEPTED | AF-PKG-D7 exists (`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` line 353, 2026-12-11): Operator accepts retention responsibility, period not decided, status DECIDED for the owner and OPEN for the period; it is a transcription, in force on merge, and is on `development`. `PROOF_RECEIPTS.md` lines 37-43 match the code (`document_store.py`: `ttl_seconds=None`, partition by `application_id`). The finding asked for tenant, retention, failure facts or an out-of-tenant-scope statement; the period remains open and is not claimed. |
| EQOA-A4-005 | REQUALIFICATION_RUN_PASS | ACCEPTED | `d7f35e9b5` is an ancestor of `4cc2afcb9` and of HEAD; `tests/unit/test_dependency_governance.py` (4 tests incl. `test_current_project_passes_dependency_governance`) passed in my rerun. |
| EQOA-A3-023 | CORRECTED_NOW | ACCEPTED | Checklist diff: FRZ-REL-07 closer cell gains TOOL-LIFE-X (REL-01/02/04 already had it); FRZ-REG-01..09 closer cells read QUAL-X CLOSED POPULATION A ONLY, rows kept OPEN, status column unchanged. The four cited parser files passed. |
| EQOA-A2-046 | REQUALIFICATION_RUN_PASS | REJECTED | The finding asks that seven failing tenant/identity tests, one GR6 test and the npsc42 failure be classified and owned. The producer's own appended note says the node ids and command of run #4 are unrecoverable, the failures "are still not classified one by one" and the note "adds no closure or independence claim". Files passing at a later head show the failures do not reproduce; they do not classify or own them. A scoped replacement is a valid scoped note, not a REQUALIFICATION_RUN_PASS for this finding. |
| EQOA-A2-044 | REQUALIFICATION_RUN_PASS | REJECTED | The producer states W4 T4-T9 name file groups without lists, so only T1-T3 and T10 were run, and the T11 totals (201) are not reproduced. The W6-record omission the finding also names is not corrected by a rerun. The retained log is an aggregate `-q` log; per-file results are not in it. Partial. |
| EQOA-A6-005 | DELIVERED_FIX | ACCEPTED | `digests.py` lines 31-58 hold 27 explicit attribution rows; `ENT-A-DUP-` goes to `FRZ-AUD-03` explicitly (no FRZ-DUP family exists in the acceptance matrix). Cited line numbers and all cited test nodes exist; they passed. `9e00819f6` is an ancestor. |
| EQOA-A8-005 | DELIVERED_EARLIER | ACCEPTED (scoped) | Six cited lines opened and match; owner pointer line added in `AGENT_CONTRACTS_AND_ASSEMBLY.md`; `PDC_OWNERSHIP_MATRIX.md` D1 rows and Locked header confirmed. Owner-versus-code mismatch beyond the cited items was not re-derived. |
| EQOA-A8-008 | DELIVERED_EARLIER | ACCEPTED (scoped) | `AUTONOMOUS_WORK.md` lines 139-154: all 27 example modules exist; `CAPABILITY_CATALOG_AND_DISCOVERY.md` line 204 points to the table. The table is a proposed grouping marked "owner to confirm", so this is a documentary scope delivery, not an owner decision. |
| EQOA-A2-033 | EXACT_BLOCKER | REJECTED (form) | No settling decision exists: I searched the AF decision register (AF-PKG-D1..D9 do not touch these rows), the EBH-5/6/7 registers and the ECS-S3-12 and ECS-S3-14 rows (owners confirmed, exception state NONE, no decision refs). The need for D-2 is right. But the blocker names no revision, which 1.8 requires. |
| EQOA-A2-036 | EXACT_BLOCKER | REJECTED (form) | The missing H11 re-affirmation is real. AF-PKG-D2 concerns the 28 historical tickets of the delegation verifier and does not name the W5 session. No D-n id exists for it and the blocker says so. No revision is named. |
| EQOA-A3-017 | EXACT_BLOCKER | REJECTED | No revision named. The unblocker is two alternatives with two owners. The finding also asks for per-row node ids for FRZ-HRN-03..07; the record says it "is not produced here". That is producible documentation work, needing no decision, so the blocker does not cover the whole finding. The row-U facts (no HTTP or MCP pause entry) are real. DP-38 only assigns FRZ-HRN-08 to PDC-X and settles nothing. |

Result: 6 ACCEPTED (A8-012, A4-005, A3-023, A6-005, A8-005, A8-008), 5 REJECTED (A2-046, A2-044, A2-033, A2-036, A3-017). The three blocker rejections are fixable by editing the blocker text (A3-017 also needs the node-id mapping or a stated reason it cannot be made).

## Part B - accounting as a whole (recomputed)

- 186 rows, 186 unique, no duplicate, none missing. Routes: 174 W4-routed (EQO-W4-02..05), 12 listed for S5 (ECS-S5-03: 2, -34: 2, -35: 1, -36: 1, -37: 1, -40: 5; ids A0-007, A1-017, A2-001, A2-002, A2-017, A3-012, A3-021, A4-003, A4-004, A5-007, A7-005, A7-029).
- Of the 174: 146 carry a 1.8 disposition, 28 are exact blockers (EXACT_BLOCKER 18, BLOCKED 10). The producer's 146/28 is correct.
- Impacts and severities of all 186 equal the master matrix on `origin/development`; the 8 BLOCKS_ARCH_FREEZE rows (A1-017, A2-001, A2-002, A2-017, A3-021, A4-003, A7-005, A7-029) are unchanged and all are among the 12 S5-listed rows. No BLOCKS impact was removed.
- Rows changed by the closure commit against its parent: exactly 11, the ones in `W4_CLOSURE_CORRECTIONS.jsonl`. The other 175 are byte-equal. No row accepted by an independent verdict changed silently: the 8 changed rows that had a verdict were REJECTED, the old state is kept in `superseded`, and `verification_state` is `PENDING_REVERIFICATION`.
- "34 earlier dispositions unchanged": 29 are unchanged, 5 changed (A2-033, A2-036, A3-017 to EXACT_BLOCKER; A2-044, A2-046 to REQUALIFICATION_RUN_PASS). Wording: "34 earlier dispositions unchanged". Read literally this is broken for 5 rows. The change is disclosed, reversible from `superseded`, and made because the earlier independent verification (V-6) had already failed these rows as "unchanged but failing". The spec cannot hold both "unchanged" and "every disposition independently verified" for these 9 rows. I do not weaken it: the criterion is NOT MET as worded, with that conflict recorded for the orchestrator. After this verdict two of the five (A2-044, A2-046) are in addition REJECTED on their merits.
- Independent verdict coverage of the 186: 163 rows carry a verdict from an earlier record (153 from `W4_INDEPENDENT_VERDICTS_S3_09.md` at `9ee4e6da5`, 10 from the ECS-S3-07 and ECS-S3-08 `V_AUD_INDEPENDENT_VERIFICATION.md`: A0-008, A1-007, A1-016, A2-013, A2-035, A3-013, A3-030, A4-008, A5-011, A5-013; I opened those files and each id is there). The 11 changed rows had none and now have mine above (6 accept, 5 reject). The 12 S5-listed rows have no independent verdict in this item; the acceptance text leaves them to ECS-S5-44. Rows with no accepted verdict now: the 5 rejected ones and the 12 S5-listed.
- Exact blockers as a disposition. Quoted wording:
  - 1.8: "Disposition | One of: delivered fix, completed requalification, settling owner decision, justified no-action, Operator-accepted limitation. An exact blocker is not a disposition."
  - ECS-S3-09 acceptance: "174/174 W4-routed findings dispositioned ... every disposition independently verified; exact blockers listed separately with owners."
  - Stage S3 exit: "each carry a disposition or an exact blocker naming a reserved decision".
  - ECS-S7-07 requirements: "an exact blocker is not a disposition for C01-C05"; C01 ("240 Campaign A findings dispositioned") lists ECS-S3-09. Return rule: "an exact blocker recorded in S3 or S5 is settled in ECS-S7-07 once its external input is recorded".
  - Decision: the stage exit lets the stage close with a blocker, and the return rule moves it to S7-07; the item's own acceptance counts dispositions, and 1.8 and S7-07 say a blocker is not one. So 28 exact blockers are valid as listed residue, not as part of "174/174 dispositioned". The item acceptance is not met (146/174), as the producer states. Moreover not all 28 meet the stage-exit condition "naming a reserved decision": for example A3-002 and A7-035 wait for the freeze SHA, A5-006, A3-014, A6-001, A7-010 and A8-014 name owner roles, not a reserved decision.

## Part C - run record

- `W4_CLOSURE_RUN_TARGETS.txt` has 61 lines, equal to the "61 targets" of the record; the log's last line is `1 failed, 592 passed, 2 warnings in 906.38s`, equal to the record; the single failure is `tests/qualification/session_01/test_session_01_qualification_batch.py::test_session_01_full_qualification_batch` (inner `test_unified_execution_entry_j3.py`). It is not cited as support for any accepted row. A3-017 mentions the "section 13 selection files" (which contain it) but is rejected here. The failure is not mine to fix.
- Weaknesses: the log is `-q`, so "passed in the run" per file is inferred (593 tests, one named failure) and not shown; no junit, no digests, no `test-record`, no clean-checkout statement (C-RUN asks for them); the run was on `4cc2afcb9` plus uncommitted doc edits. My rerun is at the head and passes (372 passed, exit 0), which supports the files cited for the accepted rows at the head.

## Per-criterion result

| Criterion | Result |
|---|---|
| 174/174 W4-routed dispositioned | NOT MET: 146/174; 28 exact blockers |
| 12 others listed with owning S5 task | MET |
| 186/186 accounted exactly once | MET |
| 34 earlier dispositions unchanged | NOT MET as worded (29/34); conflict with verification recorded |
| No BLOCKS impact removed without D-2 | MET (8 unchanged vs `development`) |
| Every disposition independently verified | NOT MET: 5 of the 11 rows rejected; 12 S5 rows deferred to ECS-S5-44 by the text |
| Exact blockers listed separately with owners | PARTLY MET: listed with owners; the three new blockers lack a revision (1.8), A3-017 incomplete |

## Overall verdict: FAIL

## Findings

| Id | Severity | Finding |
|---|---|---|
| F-1 | HIGH | Item acceptance "174/174 dispositioned" is not met: 28 exact blockers are not dispositions. The item cannot be accepted before ECS-S7-07 settles them (or the Operator reads the stage exit as sufficient). |
| F-2 | MEDIUM | A2-044 and A2-046 carry REQUALIFICATION_RUN_PASS on partial or non-classifying evidence; the producer's own text states the limits. The disposition should be a different kind or a blocker. |
| F-3 | MEDIUM | A2-033, A2-036, A3-017 blockers name no revision; A3-017 omits the node-id mapping, which needs no decision. |
| F-4 | MEDIUM | "34 earlier unchanged" broken for 5 rows; the criterion conflicts with independent verification of those rows. |
| F-5 | LOW | Run record lacks per-file results, digests, junit and test-record; run not from a clean checkout. |
| F-6 | LOW | Of the 28 blockers, several name an owner role or a freeze-SHA wait, not a reserved decision (stage-exit text). |
| F-7 | INFO | A8-008 table is a "proposed grouping, owner to confirm"; accepted only as documentary scope. |

## Not proven

- Content of the 163 earlier verdicts was not re-derived; only their existence and source files were checked.
- The 592-pass run of the producer was not reproduced; only the 35 cited files were.
- GR6 and npsc42 nodes (named by the A2-046 finding) and the section 13 selection were not rerun.
- A8-005: mismatches outside the cited items; the claim that no settling decision exists is bounded by the places I searched.
- The status of A2-015, A2-029 and the other previously accepted blockers beyond their existing verdicts.
