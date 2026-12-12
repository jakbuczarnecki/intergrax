# ECS-S3-09 independent verdict 6: PR 1661 (W4 accounting closure, after verdict 5)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-09; 1.7, 1.8; contracts C-DSP, C-AUD).

## Subject and independence

- PR 1661, branch `worktree-agent-a4f6f61d0c829a1e5`, subject revision `a57d9355fe5052c748596138bb46d16b99f959d8` (PR head confirmed by `gh pr view` before the work). Delta since verdict 5: commit `8dd702c2a` plus a merge of `development`.
- A separate agent session (`igx-implementer`, role verifier); it produced none of the checked files. It may share a model family with the producer; this is an agent-session verdict, not a human acceptance. No producer file was edited.
- Own work: scratch scripts under `.tmp/session/s3-09-v6/` (not committed); one run of `tests/qualification/enterprise_campaign/s3_09/test_ecs_s3_09_w4_accounting.py` (16 passed; run without `test-claim`, which a sub-agent cannot take); one rebuild with `build_w4_accounting.py` (no file changed, so the committed outputs are reproduced).

## Verdict (a): the PR as a truthful, mergeable record: PASS (with findings, none blocking)

The files say what the data shows, no status is changed, and the record itself says acceptance is not met. Findings V6-1..V6-3 are routing and wording defects to fix in a follow-up.

## Verdict (b): item Acceptance, read literally

| Clause | Result | Basis |
|---|---|---|
| 174/174 W4-routed findings dispositioned | NOT MET | 144 have a 1.8 disposition; 30 are exact blockers, and 1.8 says "an exact blocker is not a disposition". C-DSP allows a blocker in place of a disposition, but the Acceptance says "dispositioned". Met only when ECS-S7-07 turns the 30 into dispositions (needs Operator D-2/D-5 decisions, the freeze SHA, an independent audit) or the Operator accepts the limitations. |
| the 12 others listed with their owning S5 task | MET | 12 rows `LISTED_FOR_OWNING_S5_TASK`, each with an S5 owner (S5-03 2, S5-34 2, S5-35, S5-36, S5-37 1 each, S5-40 5). |
| 186/186 accounted exactly once | MET | 186 rows, 186 unique ids, 174 (ECS-S3-01..08) + 12. |
| 34 earlier dispositions unchanged | NOT MET | 29 unchanged, 5 changed to EXACT_BLOCKER (A2-033, A2-036, A2-044, A2-046, A3-017). |
| no BLOCKS impact removed without D-2 | MET | The 8 rows (A1-017, A2-001, A2-002, A2-017, A3-021, A4-003, A7-005, A7-029) are all still `BLOCKS_ARCH_FREEZE`; no `arch_freeze_impact` differs from verdict 5's revision `34d9ca8`. |
| every disposition independently verified | NOT MET | 23 rows have no independent verdict (11 changed rows pending re-verification, 12 S5 rows left to ECS-S5-44). |
| exact blockers listed separately with owners | MET, with V6-1..V6-3 | 30 + 14 blocker checks, one owner each, in separate files. |

## Per question

### 1. V5-1..V5-7

| # | Result | Decisive evidence |
|---|---|---|
| V5-1 A2-044 | Corrected | The only disposition change since verdict 5 is A2-044 `REQUALIFICATION_RUN_PASS` to `EXACT_BLOCKER`; blocker text: "Accepted limitation of the evidence gap: file lists and original counts (201/201 for W4, 106/106 for W5) ... never recorded ... Accountable owner: Operator. Consumed by: ECS-S7-07". The evidence file cited is the producer's own run record (self-citation, V6-4). |
| V5-2 routes and revision | Corrected | All 14 routes in `W4_ROUTE_BLOCKER_CHECK.jsonl` have an evidence file (all 44 evidence paths exist at this revision; one path exceeds the Windows relative-path limit but `git ls-files` and an absolute check confirm it). All 30 blocker texts contain revision `9c16dd418...`. |
| V5-3 consumer and owner | Corrected, one exception | No blocker names ECS-S3-09 as consumer; no compound owner; `blocker.owner` equals `blocker_check.owner` for all 30. Exception: V6-1. |
| V5-4 labels | Corrected | A4-011, A5-006, A8-014 now "Owner decision outside D-1..D-5"; A3-002, A3-014, A7-035 "External input: freeze SHA". |
| V5-5 totals | Corrected in the core figures (144 + 30 = 174), residual wording V6-3. |
| V5-6 test-record | Corrected as a statement | Record and PR body now both say it was refused (stale lease). No C-RUN test-record exists for the final run; the junit and digests in `run/` are the only evidence. |
| V5-7 node map | Corrected | The append-only pointer line is in `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`; the HRN-04 assignment is declared the producer's own. |

### 2. The 44 blocker rows

Every row has an existing evidence file, a required input, one owner, a revision and a consumer from `ECS-S3-12/14/ECS-S7-07`. Spot checks of the evidence (A3-030 evidence line 22, A3-014, A7-020, A5-005, A5-008) support the stated gap. Whether repository work could remove the blocker:

- Reserved or external (Operator signatures and decisions, GitHub settings, `.github`, an independent audit, the freeze SHA, a broad run): cannot be removed by repository work. Holds.
- A5-008 (extend `scripts/check_no_upward_application_imports.py` to all of `intergrax/`) and A5-005 (two ledger rows): the blockers are "ticket T-IGX-033-A held by ACT-N11" and "AF-CLOSE K4 change merged". The core rule says no ticket is needed; the work itself is ordinary or elevated repository change plus an independent audit. They are doable by repository work and are not missing an external input. Not changed by this PR, accepted in earlier rounds (V6-5).
- The five DP-34 rows (A3-008, A3-010, A3-022, A3-025, A7-019): the Operator has already decided the split (`OPERATOR_DECISIONS_EQOA_REMEDIATION.md` line 81: "split by checklist amendment into an architecture sub-row ... and a live sub-row (may stay OPEN under PROD-Q)", OD-REM-06 C8). What remains is an edit of the checklist. The producer's reason for not doing it ("changes PASS-SCOPED statuses, reserved") is not shown: a split that leaves both sub-rows OPEN changes no status, and this same PR edits the same checklist for A3-023 (rows FRZ-REL-07, FRZ-REG-01..09, statuses stay OPEN). The data therefore records an owner-program task as a blocker; no input is missing. I judge it a weak blocker (V6-2), not a false one: classifying each row as architecture or live needs a per-row judgement that the decision leaves to the ARCH-FREEZE owner program, and an arch sub-row marked PASS would be a status.

### 3. Recount

186 rows, each once; 174 (ECS-S3-01 1, -02 1, -03 1, -04 1, -05 91, -06 69, -07 5, -08 5) + 12. Of the 174: 144 dispositions (DELIVERED_EARLIER 70, SETTLING_OWNER_DECISION 45, CORRECTED_NOW 14, JUSTIFIED_NO_ACTION 5, DELIVERED_FIX 3, REQUALIFICATION_RUN_PASS 2, DEFECT_RECORD_D_S3_07 3, CLOSED_WITH_EVIDENCE 2) and 30 blockers (EXACT_BLOCKER 20, BLOCKED 10); the 30 ids equal the ids of `W4_BLOCKER_CHECK.jsonl`. Counting the 14 SETTLING_OWNER_DECISION rows whose execution is a blocker among the dispositions is allowed by 1.8 (a settling decision is a disposition). DEFECT_RECORD_* and CLOSED_WITH_EVIDENCE are not literal 1.8 names (accepted earlier, V5-8).

Earlier dispositions: 34, of which 29 DELIVERED_EARLIER and 5 EXACT_BLOCKER. Supersession justification: each of the five carries an independent REJECT in `V_AUD_VERDICTS.jsonl` (A2-033, A2-036, A2-044, A2-046, A3-017: "remedy_not_delivered", then again after the first requalification), and the old disposition stays visible under `superseded`. The specification has no sentence that allows changing an earlier disposition; the nearest are Requirements "corrections possible among the 57 delivered, exact blockers otherwise" and C-AUD (a rejected item is not closed). The Acceptance clause "34 unchanged" is therefore not met literally; keeping a rejected disposition unchanged would be the alternative.

BLOCKS: 8 intact (see above).

### 4. Documents outside ECS-S3-09

Checked every added or changed line outside the directory against development (`2e92d551b`): `AGENT_CONTRACTS_AND_ASSEMBLY.md` (one pointer line), `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` (note), `HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md` (note, says "adds no closure or independence claim"), `ENTERPRISE_RUNTIME_INTELLIGENCE_W6_PARENT_RECERTIFICATION.md` (note), the checklist (FRZ-REL-07 closer cell; FRZ-REG-01..09 closer cell text). No status cell changes: all rows stay OPEN, and the phrase "QUAL-X (CLOSED - POPULATION A ONLY ...)" already exists in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` and the roadmap. No qualification status is changed.

### 5. Builder mutations (in memory, `.tmp/session/s3-09-v6/mut.py`, `validate_check`)

Rejected: owner "Operator / HARNESS owner", consumer ECS-S3-09 and ECS-S3-05, missing evidence file, 7-character revision, empty required input, empty owner, non-list `consulted`, empty doable check. Accepted (bad shapes the producer does not claim to reject, but which bypass "one owner" and "real evidence"): owner "Operator or ARCH-FREEZE owner program", "Operator/HARNESS owner", "Operator + HARNESS owner"; evidence path `docs` (a directory); revision `0000...0` (a 40-digit non-existent sha). The consumer check is a set of three tasks, not a per-row fit (V6-1).

### 6. See the two verdicts above.

## Findings

| ID | Severity | Finding |
|---|---|---|
| V6-1 | MEDIUM | A7-035 (input: the freeze SHA) names ECS-S3-14 as consumer; S3-14 depends only on ECS-S3-12 and runs before any freeze candidate exists, so it cannot consume that input; ECS-S7-07 (freeze-SHA re-audits) can. A7-033 (owner assignment for register rows) fits ECS-S3-12 ("evidence-debt owner confirmation") better than S3-14. A7-034 is arguable. The builder only checks membership in three consumers. |
| V6-2 | MEDIUM | The five DP-34 rows and, less clearly, A5-005 and A5-008 are recorded as blockers although the missing item is repository work with an existing Operator decision (V6 question 2). They should be done by an owned task, or the record should state why the split is a status change. |
| V6-3 | LOW | Wording: the record and `s5_listed_with_spec_1_8_disposition` call the 12 S5 rows "12 dispositions"; they are `LISTED_FOR_OWNING_S5_TASK`, not a 1.8 disposition. The PR body says "The governance prepush check passed" while the run record says the prepush command was refused for the sub-agent (push-fast gate only); I could not verify the PR-body claim. |
| V6-4 | LOW | A2-044 and A3-017 cite the producer's own files as evidence (`W4_CLOSURE_RUN_RECORD.md`, node map); they support the gap statement but not independently. |
| V6-5 | LOW | The builder validation is weaker than the record says: owner separators `or`, `/`, `+`, a directory as evidence and a non-existent revision pass (mutations above). |
| V6-6 | INFO | Not met as the producer states: 174/174, 34 unchanged, every disposition verified. The two W2 inventory test failures are pre-existing and unrelated. |

## Not verified

- The run itself (738 passed, 2 failed) and the 83 targets were not rerun; I read the record, `run/` file names and verdict 5's checks only.
- The 11 changed rows (A8-012, A4-005, A3-023, A6-005, A8-005, A8-008 and the five blockers) were not re-verified one by one; their evidence (test results, FRZ node ids, junit) was not re-derived. Verdict 5 passed 10 of 11 before this delta.
- Whether the sub-agent prepush really passed for the PR body's claim; no C-RUN test-record exists.
- The 34 earlier dispositions were not recomputed from the `ECS-S3-05`/`ECS-S3-06` sources; I used the `ALREADY_CORRECTED_*` status in the accounting rows.
- Independence of the A2-044 evidence gap ("never recorded in tracked files", a negative claim) was not searched again by me.
