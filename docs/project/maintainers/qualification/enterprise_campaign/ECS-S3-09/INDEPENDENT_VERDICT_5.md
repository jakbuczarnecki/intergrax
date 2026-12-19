# ECS-S3-09 independent verdict 5: PR 1661 (W4 accounting closure, after the final re-verification)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-09; 1.6, 1.8; contracts C-DSP, C-AUD; evidence V-AUD).

## Overall verdict: FAIL

One changed row (EQOA-A2-044) does not meet the demanded correction, and one demanded correction (the weaknesses of the 14 ECS-S7-07 routes, F-6 of `V_AUD_FINAL_REVERIFICATION.md`) was not made. The accounting, the run evidence and the other four re-worked rows hold. Nothing was repaired by this verifier.

## Checked revision and identity

- Object: PR 1661, branch `worktree-agent-a4f6f61d0c829a1e5`, head `34d9ca80507508171f936860de82c32f78aabc32` (fetched with `git fetch origin pull/1661/head`, `git switch -C verify-s3-09-v5 FETCH_HEAD`, HEAD confirmed). The PR is OPEN, head equals this sha. Tested revision of the producer's run: `83ede9772d6b8bcdad344673460bc90692a9a460`, an ancestor of the head.
- Independence: a separate AI agent session (`igx-implementer`, role verifier). It produced none of the checked files and took part in no earlier round. It may share a model family with the producer; no organisational or human independence is claimed. This verdict is an agent-session verdict under Q2, not a human acceptance.
- Method: READ of every file named in the order; own recomputation in scratch scripts under the session scratchpad (not committed); one rerun of the accounting test and of the two failing W2 tests; a re-execution of the builder. No product file, record or register was edited.

## Commands run

| Command | Result |
|---|---|
| `uv run python docs/.../ECS-S3-09/build_w4_accounting.py` then `git status` | exit 0; no file changed: the committed `W4_ACCOUNTING.jsonl`, `W4_ACCOUNTING_SUMMARY.json`, `W4_ACCOUNTING_RECORD.md` are reproduced byte for byte (the builder has no `--check`; rebuild plus clean diff is the equivalent) |
| `uv run python -m pytest -p no:xdist -q tests/qualification/enterprise_campaign/s3_09/test_ecs_s3_09_w4_accounting.py` | 9 passed |
| `uv run python -m pytest -p no:xdist -q tests/unit/runtime/architecture/test_enterprise_scale_resilience_w2_dependency_isolation_inventory.py` at the head | 2 failed, 5 passed (same two as the producer) |
| `pytest --collect-only` on the 28 files of `FRZ_HRN_03_07_NODE_MAP.jsonl` | `host_01/test_host_01_gates.py` could not be imported here (`fastmcp` not installed in my environment); the node ids were checked against `run/final_junit.xml` instead (see point 2, A3-017) |
| sha256 check of `run/SHA256SUMS.txt` (file has CRLF line ends; checked with CR stripped) | all 6 files OK |

## Per point verdict

### Point 1: the 7 demanded corrections. FAIL

The final re-verification lists 5 rejected rows and findings F-1..F-7. I read the "7 corrections" as: (1) A2-046, (2) A2-044, (3) A2-033 revision, (4) A2-036 revision, (5) A3-017 revision, single unblocker and node-id mapping, (6) run evidence of F-5 (per-file results, digests, junit, test-record, clean checkout), (7) the blocker weaknesses of F-6 (owner roles instead of a reserved decision, rows without evidence). F-1 (174/174 not met) and F-4 (34 unchanged) are conflicts the producer states and cannot correct by editing; they are carried as findings below.

| # | Correction | Verdict | Evidence |
|---|---|---|---|
| 1 | A2-046 not a PASS; exact blocker | PASS | `W4_CLOSURE_CORRECTIONS.jsonl` row A2-046: `EXACT_BLOCKER`, owner Operator, revision `9c16dd418`; `W7_RUN4_RECONSTRUCTION.md:1-14` states it is not run #4; the reconstruction numbers (50 + 41 passed, 8 failed, theme split 5 + 2 + 1) match `run/w7_start_head_*.log` |
| 2 | A2-044 different kind or blocker | FAIL | the row keeps `REQUALIFICATION_RUN_PASS` and `blocker: null` (`W4_CLOSURE_CORRECTIONS.jsonl`, A2-044 `new_state`: "as far as producible" and "Confirmed evidence gap, not producible"). F-2 of the last verdict demanded another kind or a blocker; neither was made |
| 3 | A2-033 revision | PASS | blocker text names `9c16dd418843fd67dbedfb4460994870a55d3e5a`, one owner (Operator), D-2, consumers ECS-S3-14 and ECS-S7-07 |
| 4 | A2-036 revision | PASS | same; the missing D-n id is stated ("the specification gives no D-n id") |
| 5 | A3-017 revision, single route, node map | PASS | one revision, one unblocker (D-2 accepted limitation of row U), one owner (Operator); `FRZ_HRN_03_07_NODE_MAP.jsonl` with 149, 102, 83, 68, 0 nodes; all 402 node entries (264 unique) occur as passed testcases in `run/final_junit.xml` |
| 6 | Run evidence (F-5) | PASS with a gap | per-file results `run/PER_FILE_RESULTS.md`, junit, log and sha256 are present and consistent; clean worktree at start is stated and bounded ("a clean worktree of the branch, not a second clone"). `test-record` is not shown: the record says it "is made ... after this commit" (`W4_CLOSURE_RUN_RECORD.md:15`) while the PR body says it "was refused". See F-6 |
| 7 | Blocker weaknesses (F-6) | FAIL | `W4_CLOSURE_RUN_RECORD.md:47`: the 14 ECS-S7-07 routes "are unchanged here and still carry the weaknesses named in F-6". Not corrected; the producer says so |

### Point 2: changed rows and rows still pending. FAIL (one row)

Per row verdicts are in the next section. The row that fails is EQOA-A2-044; the remaining blocker rows are exact and hide no doable work; the six accepted rows are unchanged in content.

### Point 3: the 29 blockers. PASS with findings

- All 29 are in `W4_BLOCKER_CHECK.jsonl` (29 lines, ids equal to the 29 `EXACT_BLOCKER`/`BLOCKED` rows of the 174; `blocker_check` in each row equals the file entry; builder fails without a check). 21 reserved decisions, 8 external inputs; recount matches the summary.
- Sampled in depth against their sources (more than the required 10): A2-033 (EBH_5 register lines 11, 16, 17; EBH_6 line 12; EBH_7 line 8; register rows EDER-D-0159/-0160/-0161/-0162/-0166/-0765 exist, ECS-S3-14 rows show `exception_state` NONE, no decision refs, one `CANDIDATE_RECORD_REQUIRED`), A2-036 (transcription line 135 H11; IIAC closure matrix lines 63 and 84; signing session line 5; AF-PKG-D2 concerns the 28 historical tickets only), A2-046, A3-017 (HARNESS_FINAL lines 312-316 match), A4-011, A5-006, A5-008 (T-IGX-033-A is HELD by ACT-N11, a real external hold; the script scans a fixed root list, not all of `intergrax/`), A8-014, A3-001, A7-027 (shared with A2-033), A7-033, A1-011, A3-002, A2-015, A3-030.
- The D-n wording was compared with 1.7: D-2 (debt owners, a new exception, BLOCKS change, accepted limitation of a finding) fits A2-033, A2-046, A3-017, A1-011, A7-008, A7-014, A7-015, A7-018, A7-023, A7-033, A7-010. It does not literally fit A4-011 (layer-model owner), A5-006 (closure-row schema) and A8-014 (concern or satellite classification); these are owner-model decisions (finding class `OWNER_DECISION`), labelled D-2 in `W4_BLOCKER_CHECK.jsonl`. D-5 is used for "freeze SHA reached" (A3-002, A3-014, A7-035); the freeze SHA is an input, D-5 is the rung decision. Findings F-3, F-4.
- No blocker in the sample hides doable work for a repository agent, except as noted for A2-044 (not a blocker row). A3-001: the finding also names the stale L47 sentence and prose inside the table; the blocker covers only the status-column move. The stale sentence (checklist L47) no longer matches the text I read (the "remain OPEN" wording is gone), so I could not show it is still open; recorded under what I did not verify.

### Point 4: accounting. PASS

- Independent derivation: I parsed the A.5 table of the specification (`### A.5 Campaign A findings (240) -> task`, 240 ids, each once) and took ECS-S3-01..08 (174 ids) plus ECS-S5-03, -34, -35, -36, -37, -40 (12 ids). That is 186 ids. `W4_ACCOUNTING.jsonl` has the same 186 unique ids and the same owning task per id. I did not use the builder or `W4_186_ACCOUNTING.jsonl` for this.
- Severity and impact of all 186 equal `EQO_A_REM_MASTER_FINDING_MATRIX.jsonl` on `origin/development`; the 8 `BLOCKS_ARCH_FREEZE` ids (A1-017, A2-001, A2-002, A2-017, A3-021, A4-003, A7-005, A7-029) are all among the 12 S5-listed rows and unchanged.
- Against `origin/development` version of the file: 36 rows differ; 11 carry a `closure_correction` and keep the earlier state under `superseded` (checked per id: the superseded disposition equals the old one); the other 25 differ only by the added `blocker_check` field (all other fields equal). 175 of 186 rows keep their earlier content.
- Counts: 145 dispositions plus 29 exact blockers equal the 174 routed rows; 12 listed for S5; 34 earlier dispositions are 29 unchanged and 5 superseded (A2-033, A2-036, A2-044, A2-046, A3-017); the builder reproduces all three files byte for byte; the accounting test passes.
- Wording caveat: F-5.

### Point 5: run evidence. PASS

- `run/final_pytest.log`: "2 failed, 738 passed, 2 warnings in 624.00s"; `run/final_junit.xml`: 740 testcases, 2 failures, 0 errors, 0 skipped; both name the same two nodes. The sha256 sums match (6 of 6). `w6_contracts_junit.xml` is consistent with 9 passed. `PER_FILE_RESULTS.md` covers 84 modules and sums to 740.
- Selection: files cited by the changed rows are in `W4_CLOSURE_RUN_TARGETS.txt` (83 lines) and in the junit: A4-005 `test_dependency_governance` (6 passed), A6-005 and A3-023 parser files, A3-017 cancel-parity file, A2-046 candidate files, A2-044 W4, W5 and W6 files (W6 counts 9, 9, 7, 6, 11 and gate 10 equal the W6 note's 52).
- The 2 failures: both in `test_enterprise_scale_resilience_w2_dependency_isolation_inventory.py` (`test_integration_breaker_call_sites_are_bounded`, `test_llm_adapter_exposes_provider_dependency_seams`). I reproduced them at the head. The PR changes no product code and no test of that area (the only code-like change after the run is two `tests/qualification/roadmap_replay_x/` helper files from the merge of development; the PR diff against `origin/development` contains only `docs/` and one file under `tests/qualification/enterprise_campaign/s3_09/`); `git diff origin/development HEAD` over `intergrax/llm_adapters`, `intergrax/integrations` and that test file is empty. The drift predates the PR. No row relies on it: the test file, its inventory document and the code `circuit_breakers.py` / the LLM adapter appear in no row, correction, blocker check or verdict of the 186; no finding of the 186 mentions circuit breakers or dependency isolation (the only finding text that does, EQOA-A5-002, is Campaign B, outside the 186). Caveat: the file was added to the run targets as a candidate for the unrecoverable W4 T4-T9 lists, which is relevant for A2-044 (below).

### Point 6: other tracked documents. PASS

- `docs/project/architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md`: two added lines (owner pointer to `PDC_OWNERSHIP_MATRIX`, domain D1, "Locked, OD-PDC-ADR-01"), nothing removed.
- W6 and W7 records: one appended note each, nothing removed. W6 note counts equal the junit. The W7 note says the node ids cannot be recovered and the failures "do not reproduce at the current head"; true at that head; it still describes the earlier 592-run and says nothing of the reconstruction (the reconstruction lives in `W7_RUN4_RECONSTRUCTION.md`), a staleness, not a falsehood.
- Freeze checklist: 10 rows changed (REL-07 closer cell; REG-01..09 closer cells). The status column stays `OPEN`; the added closer text "QUAL-X (CLOSED - POPULATION A ONLY; this row kept OPEN, Population E rollup open)" repeats the state signed in `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md` (OD-QUALX-ACCEPT-2026-11-07, line 18 and 53). `TOOL-LIFE-X` as closer in REL-07 matches REL-01/02/04. No rung, status or reserved decision is set.

### Point 7: PR body. PASS with a discrepancy

The body (read with `gh pr view 1661`) matches the files for totals (186; 145 and 29; 8 BLOCKS; 29 and 5), the corrections, the 738/2 run and the J3 note. It says `igx_goal test-record` "was refused (stale lease, sub-agent)", which contradicts `W4_CLOSURE_RUN_RECORD.md:15` ("test-record is made ... after this commit"). The body is the accurate one.

## Per changed row verdict

| Row | Disposition at head | Verdict | Reason |
|---|---|---|---|
| EQOA-A2-033 | EXACT_BLOCKER | PASS | one owner (Operator), D-2 per register row, revision `9c16dd418`, consumers named; sources and the six register rows verified; no settling decision found; triage proposals are not decisions |
| EQOA-A2-036 | EXACT_BLOCKER | PASS | OD-ENT-08 is RECORDED, the H11 re-affirmation of the W5 signing session is not (transcription line 135); one owner, revision, route; no delegate can sign; no D-n id exists and the blocker says so |
| EQOA-A2-044 | REQUALIFICATION_RUN_PASS | FAIL | see below |
| EQOA-A2-046 | EXACT_BLOCKER | PASS (LOW remark) | the unrecoverable run #4 selection is a real gap; the reconstruction was done as far as producible and is not presented as run #4; GR6 and npsc42 parts of the finding were handled in the ECS-S3-05 residual run (`ECS_S3_05_RESIDUAL_NODES_RUN.md`) and are not part of the blocker. Remark: two unblock routes, both Operator decisions (accept the gap, or order a replay) |
| EQOA-A3-017 | EXACT_BLOCKER | PASS | node-id mapping for FRZ-HRN-03..07 produced and every node passed in the final run; the one open item is row U pause parity (no HTTP or MCP pause entry point, `HARNESS_FINAL...:312-316`), product work owned by PDC-X (FRZ-HRN-08, DP-38) that a decision, not this item, settles. Remark: HRN-04 nodes are the producer's own assignment (disclosed in the map; section 7 names no test) |
| EQOA-A3-023 | CORRECTED_NOW | PASS | checklist diff as described; status column unchanged |
| EQOA-A4-005 | REQUALIFICATION_RUN_PASS | PASS | `tests/unit/test_dependency_governance.py` 6 passed in the final run |
| EQOA-A6-005 | DELIVERED_FIX | PASS | `digests.py` lines 55-60, 72, 75, 175 match; `ENT-A-DUP-` goes to `FRZ-AUD-03`; the cited nodes passed |
| EQOA-A8-005 | DELIVERED_EARLIER | PASS (scoped) | content unchanged since the accepted verdict; owner pointer line present |
| EQOA-A8-008 | DELIVERED_EARLIER | PASS (scoped) | `AUTONOMOUS_WORK.md` line 139 table is "proposed grouping ... owner to confirm"; a documentary scope delivery only |
| EQOA-A8-012 | DELIVERED_FIX | PASS | AF-PKG-D7 at register line 353 (merged on `development`, `278a4d079`), `PROOF_RECEIPTS.md` lines 37-43; the retention period stays open and is not claimed |

### Why A2-044 fails

1. The final re-verification (F-2) said the disposition "should be a different kind or a blocker". The row keeps the same kind and has no blocker.
2. The row itself records a "confirmed evidence gap, not producible" (the T4-T9 and T11 file lists and the original W4/W5 counts 201/201 and 106/106). A gap with no owner, input or decision is neither a disposition nor an exact blocker (1.8). Per-file counts of the files that could be identified (for example the three W4 files give 6, 15, 8) do not reproduce 201 or 106; only the W6 count 52 is reproduced.
3. The producer itself added the W2 dependency isolation inventory to the targets as a candidate for the unrecoverable T4-T9 list; it fails (2 of 7). A pass claim for a list that is unknown and may contain a failing file cannot be made.
4. Fix: split it. W6 part: a disposition with the junit and the appended W6 note (verified, 52 passed). W4/W5 original counts: an exact blocker (owner, revision, D-2 accepted limitation of the evidence gap) or a justified limitation request, consumed by ECS-S7-07.

## Findings

| Id | Severity | Finding |
|---|---|---|
| V5-1 | MEDIUM, blocking | EQOA-A2-044 keeps REQUALIFICATION_RUN_PASS with an unowned, self-declared evidence gap and no blocker; F-2 not corrected (above) |
| V5-2 | MEDIUM, blocking | Demanded correction F-6 not made: the 14 ECS-S7-07 routes keep owner roles and four have no evidence file (`W4_CLOSURE_RUN_RECORD.md:47`). Also 10 of the 29 blocker texts carry no revision in the text (A2-015, A2-029, A3-001, A3-002, A3-030, A5-005, A5-008, A7-020, A7-033, A7-034, A7-035 per `W4_ACCOUNTING.jsonl`); the revision is only in `blocker_check` |
| V5-3 | MEDIUM | Consuming item: 19 of the 29 blocker texts name ECS-S3-09 as the item that consumes the decision; ECS-S3-09 is not a D-2 consumer in 1.7 (ECS-S3-06, S3-12, S3-14, S5-27, S5-40, S7-07). Owners are compound ("X / Y") in 14 of the 29, and `blocker.owner` differs from `blocker_check.owner` for several (A4-011, A8-014, A7-008, A7-010, A7-018, A7-023) |
| V5-4 | MEDIUM | D-2 label stretched over owner-model decisions (A4-011, A5-006, A8-014); D-5 used for "freeze SHA reached" (A3-002, A3-014, A7-035) |
| V5-5 | LOW | Totals wording: `rows_with_spec_1_8_disposition` = 157 of 186 and `w4_routed_with_disposition` = 174 count the 12 S5-listed rows and the 29 blockers respectively; the correct figures 145 and 29 are also stated, and the record says 174/174 is not claimed |
| V5-6 | LOW | `test-record` contradiction between the record and the PR body; no C-RUN test-record is shown for the final run |
| V5-7 | LOW | The FRZ-HRN node map lives only under ECS-S3-09; the HARNESS_FINAL record still says no per-row mapping was recorded; HRN-04 assignment is the producer's |
| V5-8 | INFO | Item acceptance criteria stay not met, as the producer states: 145 of 174 dispositioned (29 exact blockers, which are not dispositions); 29 of 34 earlier dispositions unchanged; every disposition independently verified is not reached (11 changed rows pending, 12 S5 rows left to ECS-S5-44). 145 includes DELIVERED_EARLIER, DEFECT_RECORD_* and CLOSED_WITH_EVIDENCE labels that are not literal 1.8 names; earlier verdicts accepted them and I did not reopen them |
| V5-9 | INFO | The two W2 inventory failures are pre-existing drift, unrelated to the 186 rows, owner outside this item |

## What I did not verify

- The content of the 163 earlier verdicts (existence only, as the last verifier did); the 6 rows accepted before (A3-023, A4-005, A6-005, A8-005, A8-008, A8-012) were re-checked for content change (none) and spot-checked at source, not re-derived end to end.
- I did not rerun the 83-target selection (about 10 minutes, broad); I relied on the junit and log, checked for internal consistency and checksum, and reran only the accounting test and the two failing tests. The junit is the producer's own artifact; a clean-clone rerun was not made.
- The 14 ECS-S7-07 routed blockers and 14 further blockers were sampled by text, not all read at their cited sources; 17 of the 29 were opened at source or finding text.
- `host_01` nodes could not be collected in my environment (missing `fastmcp`); I checked them in the producer's junit.
- Whether a stale sentence at checklist L47 (A3-001) is still present: the text I read at that line differs from the finding's description.
- The reconstruction of W7 run #4 was not rerun (it needs a separate detached worktree at `f972fecee`); I checked its logs and arithmetic.
- No Operator-reserved status was examined for correctness; none is set by this PR as far as I read.
