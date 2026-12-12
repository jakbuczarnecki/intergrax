# ECS-S3-09 closure of the rejected and unverified W4 rows: producer record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (item ECS-S3-09; sections 1.6, 1.8).

This is a producer record. It writes no independent verdict: every row changed here is marked `PENDING_REVERIFICATION` in `W4_ACCOUNTING.jsonl` and its old verdict is kept only as history under `superseded`. Row data: `W4_CLOSURE_CORRECTIONS.jsonl` (append-only; the ECS-S3-05 and ECS-S3-06 files and the earlier verdict records are unchanged). No finding, impact or qualification status is changed, and no decision is taken or signed.

## Test run (evidence for A4-005, A2-044, A2-046, A6-005, A3-023, A3-017)

- Revision: `origin/development` `4cc2afcb9f384ca3ab8a3b541b22d408307167a2` plus the documentation edits of this change (docs only; no product code is touched).
- Environment: `uv sync --extra dev --extra dev-unit-cert` (repo-defined certification environment; a plain venv lacks `fastmcp`).
- Command: `uv run --no-sync pytest -p no:xdist -q --tb=short <61 targets>` (one run; targets in `W4_CLOSURE_RUN_TARGETS.txt`; directory runs are refused by the harness, so the HARNESS_FINAL section 13 directories are listed file by file).
- Result: 592 passed, 1 failed, 2 warnings, 906 s. Output: `W4_CLOSURE_RUN_LOG.txt`.
- The one failure, `tests/qualification/session_01/test_session_01_qualification_batch.py::test_session_01_full_qualification_batch`, runs a subprocess whose inner node `tests/integration/applications/test_unified_execution_entry_j3.py::test_worker_checkpoint_resume_via_queue_payload` raises `IntegrationConfigurationError: long-running notification requires an injected adapter or explicit notify_channel`. It is unreachable from this diff (documentation only) and is no node of any row here; it is reported as a pre-existing defect and not repaired (no baseline run was made). It bears on the HARNESS_FINAL section 13 session_01 selection, which is why A3-017 keeps its blocker rather than claiming that selection as green.
- `igx_goal test-record` was not run: the run was made without a junit file, and the tree changed afterwards.

## Per row: old state, new state, evidence

See `W4_CLOSURE_CORRECTIONS.jsonl` (fields `old_state`, `new_state`, `evidence`) for the full text with file and line. Summary:

| Finding | Old | New | Evidence |
|---|---|---|---|
| EQOA-A8-012 | EXACT_BLOCKER (stale), REJECTED | DELIVERED_FIX | PROOF_RECEIPTS.md lines 37-43; AF-PKG-D7 (register line 353); retention period stays an open item of AFS-W2-02 (D06), outside this row |
| EQOA-A4-005 | BLOCKED, REJECTED | REQUALIFICATION_RUN_PASS | `tests/unit/test_dependency_governance.py` passed at `4cc2afcb9` (contains fix `d7f35e9b5`) |
| EQOA-A3-023 | DELIVERED_EARLIER, REJECTED | CORRECTED_NOW | Freeze acceptance checklist: FRZ-REL-07 closer cell lists TOOL-LIFE-X; FRZ-REG-01..09 closer cell QUAL-X limited to Population A; checklist parsers passed |
| EQOA-A2-046 | DELIVERED_EARLIER with blocker, REJECTED | REQUALIFICATION_RUN_PASS (scoped replacement) | Run #4 selection unrecoverable (append-only W7 note); candidate files re-run, 0 failed |
| EQOA-A2-044 | DELIVERED_EARLIER with blocker, REJECTED | REQUALIFICATION_RUN_PASS (scoped replacement) | Named W4 T1-T3 and T10 files, W5 suite files and the six W6 files re-run, 0 failed; T4-T9 file lists and T11 totals are not reproduced |
| EQOA-A6-005 | DELIVERED_FIX, unverified | DELIVERED_FIX, checkable | `digests.py` lines 31-58, 60, 75, 175; six named test nodes, all passed |
| EQOA-A8-005 | DELIVERED_EARLIER, unverified | DELIVERED_EARLIER, checkable | Per item file and line list; pointer line added to AGENT_CONTRACTS_AND_ASSEMBLY.md |
| EQOA-A8-008 | DELIVERED_EARLIER, unverified | DELIVERED_EARLIER, checkable | AUTONOMOUS_WORK.md lines 139-154; CAPABILITY_CATALOG_AND_DISCOVERY.md line 204 |
| EQOA-A2-033 | DELIVERED_EARLIER (label), REJECTED | EXACT_BLOCKER, label corrected | Decision D-2, owner Operator, consumed by ECS-S3-14 and ECS-S7-07; no settling decision exists |
| EQOA-A2-036 | DELIVERED_EARLIER (label), REJECTED | EXACT_BLOCKER, label corrected | Operator re-affirmation H11 / DP-07 (reserved class qualification statuses), consumed by ECS-S7-07 |
| EQOA-A3-017 | DELIVERED_EARLIER (label), REJECTED | EXACT_BLOCKER, label corrected | Row U pause and resume parity: delivery under FRZ-HRN-08 (PDC-X) or D-4 / D-2 decision, consumed by ECS-S7-07 |

An exact blocker is not a spec 1.8 disposition and is not counted as one.

## How the totals meet each text

- Stage exit text: "a disposition or an exact blocker naming a reserved decision": every one of the 186 rows carries either a spec 1.8 disposition or an exact blocker with owner; A2-033, A2-036 and A3-017 now name the decision and the consuming task.
- Item acceptance (174/174 dispositioned, exact blockers listed separately): the count of rows with a spec 1.8 disposition and the list of exact-blocker rows are computed in `W4_ACCOUNTING_SUMMARY.json` (`rows_with_spec_1_8_disposition`, `rows_exact_blocker_listed_separately`) and shown in `W4_ACCOUNTING_RECORD.md`. Counted that way the acceptance is not met while exact-blocker rows remain; they are listed separately and wait for the decisions named above, settled by ECS-S7-07. This record does not turn an exact blocker into a pass (Q6).

Computed after the regeneration (`build_w4_accounting.py`): 186 rows, 186 unique; 174 W4-routed and 12 listed for S5 tasks. Of the 174 W4-routed rows, 146 carry a spec 1.8 disposition and 28 are exact-blocker rows (EXACT_BLOCKER 18 plus BLOCKED 10 in the whole table, the S5-listed rows carry neither), listed separately in the record. So the stage exit text is met (disposition or exact blocker for 174/174) and the item acceptance text (174/174 dispositioned) is not, until the named decisions are settled by ECS-S7-07. Independent verdicts now valid: 128 CONFIRMED and 35 CONFIRMED_SCOPED; the 8 REJECTED are gone from the count because their rows changed and wait for re-verification. The 8 BLOCKS_ARCH_FREEZE impacts are unchanged (A1-017, A2-001, A2-002, A2-017, A3-021, A4-003, A7-005, A7-029).

Earlier dispositions: 34 rows, 29 unchanged (DELIVERED_EARLIER). The 5 rows the brief names changed on purpose: A2-033, A2-036, A3-017 (label DELIVERED_EARLIER corrected to EXACT_BLOCKER) and A2-044, A2-046 (REQUALIFICATION_RUN_PASS).

## Re-check of the 14 consequence routes to ECS-S7-07

All 14 (A1-018, A2-037, A2-038, A2-040, A3-007, A3-008, A3-010, A3-022, A3-025, A6-002, A6-006, A7-019, A7-025, A8-013) name the missing input, what unblocks it and an owner. Remaining weaknesses, not changed here (the routes are in the builder table, settled by ECS-S7-07):

- Named decision id: A2-037, A2-038, A3-007, A6-002 name D-5. A6-006 (.github automation) and A7-025 (delegation re-affirmation) name an Operator-authorized action without an id.
- Owner is a role, not a person: ARCH-FREEZE (A3-008, A3-010, A3-022, A3-025, A7-019, A8-013), SKILL-X owner (A2-040), DIST-SCALE-X stage owner (A1-018). A3-008/010/022/025 and A7-019 need a checklist amendment (DP-34 sub-row split), a producible document change rather than an Operator decision.
- No evidence file: A1-018, A2-037, A3-007, A6-002.

## Changes outside the directory and requests

- `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (A3-023), `HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md` (appended note), `AGENT_CONTRACTS_AND_ASSEMBLY.md` (one line).
- `enterprise_debt_register/register.jsonl` is not edited. A change is needed for the register rows of A2-033 (EDER-D-0159, -0160, -0161, -0162, -0166, -0765) only when the D-2 decision is taken; none now.
- `igx_gov tier --paths` could not be run: the sub-agent hook blocks every command containing that tool name.
