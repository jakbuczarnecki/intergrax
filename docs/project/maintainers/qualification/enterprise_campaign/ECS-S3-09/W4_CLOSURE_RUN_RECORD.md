# ECS-S3-09 closure of the rejected and unverified W4 rows: producer record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (item ECS-S3-09; sections 1.6, 1.8).

This is a producer record. It writes no independent verdict: every row changed here is marked `PENDING_REVERIFICATION` in `W4_ACCOUNTING.jsonl` and its old verdict is kept only as history under `superseded`. Row data: `W4_CLOSURE_CORRECTIONS.jsonl` (append-only; the ECS-S3-05 and ECS-S3-06 files and the earlier verdict records are unchanged). No finding, impact or qualification status is changed, and no decision is taken or signed.

## Final test run (evidence the corrected rows rely on)

- Revision: `83ede9772d6b8bcdad344673460bc90692a9a460` (this branch after merging `origin/development`, which holds PR 1665 and PR 1663). The worktree was clean (everything committed) when the run started; the later commit adds only the evidence files of `run/`, the W6 note, this record and the regenerated accounting. A clean checkout here means a clean worktree of the branch at that commit, not a second clone.
- Environment: `uv sync --extra dev --extra dev-unit-cert` (repo-defined certification environment), `pytest -p no:xdist`, one run, bounded (`igx_bounded.py`, task `s3-09-final4`), no broad run. Targets: the files and nodes of `W4_CLOSURE_RUN_TARGETS.txt` plus `tests/qualification/enterprise_campaign/s3_09/test_ecs_s3_09_w4_accounting.py`. The goal engine claim was made before the run (`test-claim`, answer `run`).
- Result: **738 passed, 2 failed, 2 warnings, 624 s** (`run/final_pytest.log`, junit `run/final_junit.xml`, per module `run/PER_FILE_RESULTS.md`, sha256 `run/SHA256SUMS.txt`). A second small run of `test_runtime_intelligence_contracts.py`: 9 passed (`run/w6_contracts_junit.xml`).
- Two earlier launch attempts (`s3-09-final2`, `s3-09-final3`) never started pytest (a path error in the launcher script); no number from them is cited anywhere.
- The 2 failures are in `tests/unit/runtime/architecture/test_enterprise_scale_resilience_w2_dependency_isolation_inventory.py`: `test_integration_breaker_call_sites_are_bounded` (source scan finds `IntegrationCircuitBreaker(` in `intergrax/integrations/registry/circuit_breakers.py`) and `test_llm_adapter_exposes_provider_dependency_seams` (expects `def _execute(` in the LLM adapter source). That file was added only as a candidate for the unrecoverable W4 T4-T9 lists; no row in this change relies on it, and my diff touches no product code, so the failures are pre-existing source drift of W2 inventory tests, owner: the ENTERPRISE-SCALE-RESILIENCE W2 owner (reported, not repaired). Its other 5 tests passed.
- `test_session_01_full_qualification_batch` (red in the first run at `4cc2afcb9`) is green now. It was red because its inner node `tests/integration/applications/test_unified_execution_entry_j3.py::test_worker_checkpoint_resume_via_queue_payload` raised `IntegrationConfigurationError: long-running notification requires an injected adapter or explicit notify_channel`: a defect of that J3 test on development (owner: the unified-execution-entry J3 owner), fixed by PR 1665 (`f2b0667c2`), which is in the tested revision. The old log `W4_CLOSURE_RUN_LOG.txt` and the earlier 61-target list are history of that first run.
- `igx_goal test-record` was refused: `igx_goal: stale lease: owner d23e3f3f-97ef-4539-b514-d75004691860 epoch 5; stand down` (a sub-agent does not hold the goal lease), so no C-RUN test-record exists for this run; the junit and digests in `run/` are the retained evidence, and the orchestrator holding the lease may record it from `run/final_junit.xml`.
- The governance prepush command was refused by the sub-agent hook (a command containing the tool name is blocked); the push-fast gate ran and passed on push.

## A2-046 reconstruction

`W7_RUN4_RECONSTRUCTION.md`: at the W7 START_HEAD `f972fecee` the identity and tenant files give 41 passed and 8 failed (plus 50 passed in B4); recorded run #4 was 80 passed and 7 failed. The 8 failures are classified by theme (BG-01 test drift, host task resume lineage, celery absent in the incomplete environment) and are green at the tested revision, but the reconstruction is not run #4, so A2-046 is an exact blocker (D-2, Operator) and not a requalification pass.

## Per row: old state, new state, evidence

Every changed row keeps its earlier disposition visible under `superseded` and names the verdicts that failed it under `closure_correction.failed_verdicts`; the changed rows are `PENDING_REVERIFICATION`, nothing here is a verdict.

| Finding | Old | New | Evidence |
|---|---|---|---|
| EQOA-A8-012 | EXACT_BLOCKER (stale), REJECTED | DELIVERED_FIX | PROOF_RECEIPTS.md lines 37-43; AF-PKG-D7 (register line 353) |
| EQOA-A4-005 | BLOCKED, REJECTED | REQUALIFICATION_RUN_PASS | `tests/unit/test_dependency_governance.py` passed in the final run |
| EQOA-A3-023 | DELIVERED_EARLIER, REJECTED | CORRECTED_NOW | Freeze acceptance checklist FRZ-REL-07 and FRZ-REG-01..09 closer cells; parsers passed |
| EQOA-A2-046 | DELIVERED_EARLIER then scoped pass, REJECTED twice | EXACT_BLOCKER, D-2 (Operator), revision `9c16dd418` | `W7_RUN4_RECONSTRUCTION.md`; run logs in `run/` |
| EQOA-A2-044 | DELIVERED_EARLIER then scoped pass, REJECTED twice, then verdict 5 | EXACT_BLOCKER (split inside one row): delivered inside it, the W6 part (six W6 files, 52 passed with the gate, junit `run/final_junit.xml`, append-only W6 note); blocked, the original W4 and W5 counts (201/201 and 106/106) and the file lists of W4 T4-T9, T11 and the W5 batch, which were never recorded in tracked files (searched the W4, W5 and W6 records, roadmap rows, tracked paths and `git log --all -S` at `9c16dd418`). Owner Operator, D-2 accepted limitation of the gap, consumer ECS-S7-07 | `run/PER_FILE_RESULTS.md`; W6 record note |
| EQOA-A6-005 | DELIVERED_FIX, unverified | DELIVERED_FIX, checkable | `digests.py`, six named test nodes passed |
| EQOA-A8-005 | DELIVERED_EARLIER, unverified | DELIVERED_EARLIER, checkable | per item file and line list |
| EQOA-A8-008 | DELIVERED_EARLIER, unverified | DELIVERED_EARLIER, checkable | AUTONOMOUS_WORK.md lines 139-154 |
| EQOA-A2-033 | DELIVERED_EARLIER (label), REJECTED | EXACT_BLOCKER, D-2 per register row, revision `9c16dd418` named | `W4_BLOCKER_CHECK.jsonl` |
| EQOA-A2-036 | DELIVERED_EARLIER (label), REJECTED | EXACT_BLOCKER, Operator re-affirmation H11 / DP-07, revision `9c16dd418` named | `W4_BLOCKER_CHECK.jsonl` |
| EQOA-A3-017 | DELIVERED_EARLIER (label), REJECTED | FRZ-HRN-03..07 node-id mapping produced (`FRZ_HRN_03_07_NODE_MAP.jsonl`: 149, 102, 83, 68, 0 nodes, collected at `e1214d12e`); one remaining item (row U pause and resume parity): one revision `9c16dd418`, one unblocker (D-2 accepted limitation), one owner (Operator; delivery stays with PDC-X under DP-38) | `W4_BLOCKER_CHECK.jsonl` |

HRN-04 has no test named in section 7, so its assignment of gate files is the producer's; HRN-07 is superseded and has no test.

## Totals (both stated)

From `W4_ACCOUNTING_SUMMARY.json`. 186 unique rows = 174 W4-routed + 12 S5-listed. Of the **174 W4-routed rows: 144 carry a spec 1.8 disposition and 30 are exact blockers**, listed separately (an exact blocker is not a disposition, so 174/174 dispositions is not claimed). The **12 S5-listed rows** (outside the 174) are 12 dispositions and 0 blockers; the 8 BLOCKS rows (A1-017, A2-001, A2-002, A2-017, A3-021, A4-003, A7-005, A7-029) are among them and unchanged. Earlier dispositions: 34 rows, **29 unchanged and 5 superseded** (A2-033, A2-036, A2-044, A2-046, A3-017); A8-005 and A8-008 keep their disposition and only gained checkable evidence.

## Blocker check (30 blockers of the 174 and the 14 routed to ECS-S7-07)

`W4_BLOCKER_CHECK.jsonl` (30) and `W4_ROUTE_BLOCKER_CHECK.jsonl` (the 14 settled decisions whose execution is an exact blocker routed to ECS-S7-07) give each row: revision `9c16dd418843fd67dbedfb4460994870a55d3e5a`, one existing evidence file, the required input, one accountable owner (consulted parties are listed apart; `blocker.owner` equals `blocker_check.owner`), the unblock route, and the consuming item (ECS-S3-14 for register rows A2-033, A7-027, A7-033, A7-034, A7-035; ECS-S7-07 otherwise; never ECS-S3-09). The builder fails otherwise, and `test_every_blocker_names_revision_evidence_one_owner_and_a_real_consumer` plus the parametrised rejection test check it. The four routes that had no evidence file now cite: A1-018 `DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md` (the handoff exists, no audit record does), A2-037 and A6-002 `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (OD-ENT-02 not satisfied by live branch protection), A3-007 the same register (AR-45/AR-50 trial ruleset only).

Labels: where the specification gives no D-n id the blocker says so. A4-011, A5-006, A8-014, A2-040, A8-013 and the five DP-34 classification routes are "owner decision outside D-1..D-5". A3-002, A3-014 and A7-035 state the input plainly: the freeze SHA recorded by the ARCH-FREEZE owner program (Campaign D, ECS-S7-05, runs on it), not D-5. Only the Operator-only items keep D-2 or D-5.

Doable-work check of the 14 routes: none hides work a repository agent can do. A1-018 needs an independent audit; A2-037, A2-038, A3-007, A6-002 are GitHub settings (D-5); A6-006 is a protected `.github` change; A7-025 is a signature; A2-040 is SKILL-X owner wording. Not done here, and why: the five DP-34 rows (A3-008, A3-010, A3-022, A3-025, A7-019) would need the per-row architecture or live classification of the freeze checklist, which OD-REM-06 assigns to the ARCH-FREEZE owner program and which changes PASS-SCOPED statuses of an ARCH-FREEZE-owned checklist (reserved class qualification statuses); A8-013 is an owner assignment of unmapped domains (D-2 class), executed by the same owner program.

## Node map (A3-017)

`FRZ_HRN_03_07_NODE_MAP.jsonl` was produced by this item. The HRN-04 assignment (gate files of harness_01, harness_02 and host_01) is the producer's own, because HARNESS_FINAL section 7 names no test for that row. HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md got one append-only pointer line that changes no status.

## Changes outside the directory and requests

- `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (A3-023), `HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md` (appended note), `AGENT_CONTRACTS_AND_ASSEMBLY.md` (one line).
- `enterprise_debt_register/register.jsonl` is not edited. A change is needed for the register rows of A2-033 (EDER-D-0159, -0160, -0161, -0162, -0166, -0765) only when the D-2 decision is taken; none now.
- `igx_gov tier --paths` could not be run: the sub-agent hook blocks every command containing that tool name.

## Closure after verdict 6 (V6-1..V6-5)

- A5-005 and A5-008: corrected and delivered in this change (`W4_CLOSURE_CORRECTIONS.jsonl`); the old blockers named a ticket and a change that core rules do not require.
- A3-008, A3-010, A3-022, A3-025, A7-019: the decided per-row classification is applied to the freeze acceptance checklist; every status stays `OPEN` or unchanged, no PASS.
- A7-035 consumer is ECS-S7-07, A7-033 consumer is ECS-S3-12; A2-044 and A3-017 cite evidence the producer did not write for this item.
- The producer does not verify these changes. Test results of this change are in the pull request description.
