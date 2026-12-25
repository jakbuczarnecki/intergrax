> Transcribed from the auditor's final message, 2026-12-23.
> "transcribed verbatim; the transcriber changed no word"
# Independent stage audit: HARNESS-W7 and HARNESS-W8

- **Item:** AFS-W7-05-P38
- **Auditor role:** independent, read-only stage auditor (AI sub-agent).
- **Independence statement:** I authored none of the records judged here and none of the code under them. I was launched by the session that runs the ARCH-FREEZE goal, so this is independence of authorship, not of organisation.
- **Changes made:** none to files or git state.
- **Audit tree:** `D:/Projekty/intergrax/.claude/worktrees/agent-ae4731b86e48c982b`. All paths below are relative to it.
- **Audit SHA:** `ea0ab5511c5356aaa8b5d58704fc849427259295`
- **Date:** 2026-12-23

**Shorthands**

| Short form | Path |
|---|---|
| Q | `docs/project/maintainers/qualification/` |
| W7 | Q`HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md` |
| W8 | Q`HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md` |
| RM | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` |
| REG | Q`enterprise_debt_register/register.jsonl` |

This document gives one verdict per stage. It declares no certification and no G6 or IIAC PASS, and it closes no register row.

## 1. Result

- **HARNESS-W7: REJECT.** The 20 HOST-01 gates pass. Two statements in the record are false at this SHA, and "IN-SCOPE BLOCKER = 0" is unsupported.
- **HARNESS-W8: NOT DETERMINABLE.** The 22 BG-01 gates pass and no W8 claim was found false. The record's other test runs and its Pyright result have no evidence at this SHA.

## 2. Commands

| Command | Exit | Result |
|---|---|---|
| `git rev-parse HEAD` | 0 | `ea0ab5511c5356aaa8b5d58704fc849427259295`, as expected |
| `git status --short` (before the tests, after them, and at the end) | 0 | empty each time |
| `uv run --no-sync python -m pytest tests/qualification/host_01 -q --tb=short` | 0 | 20 passed, 0 failed, 0 skipped, 47.04 s |
| `uv run --no-sync python -m pytest tests/qualification/bg_01 -q --tb=short` | 0 | 22 passed, 0 failed, 0 skipped, 9.07 s |

- Each test command ran exactly once, serially, without xdist and without `-p no:cacheprovider`. No other test was run.
- The interpreter was the audit tree's own `.venv` (Python 3.12.11), and `intergrax` was imported from the audit tree.
- Static checks used read-only `git grep`, `git show`, `git diff`, `git log`, `git merge-base`, `grep` and `sed`. Their exit codes were not recorded one by one.

**SHA of the earlier figures.** The recorded `host_01` 20 and `bg_01` 22 figures were taken at M3 = `026479a835588a281517cf302e390e6770b725bc` (Q`arch_freeze_program/w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md:126,140,158,161`). My runs reproduce both counts at the audit SHA. The M3 results of other gates cannot be carried over, because files such as `intergrax/queueing/worker/execution.py` and `host_task.py` changed after M3.

## 3. HARNESS-W7 claims

"Not run" means the check was outside the two permitted test commands.

| Claim | Source | Verified | Evidence |
|---|---|---|---|
| HOST-Q1..Q12 PASS, 20 passed | W7:77-90, :114-119, :237 | yes | `host_01` run, exit 0; depth limits in section 7 |
| Host execution graph and surface inventory | W7:21-47 | yes, for the core symbols | `intergrax/runtime/execution/host_task.py:502`; `intergrax/runtime/governance/default_root_execution_launcher.py:43`; `intergrax/runtime/interactions/task_executor.py:26`; `intergrax/runtime/task/host_task_execution_run_adapter.py:21` |
| Six static violation counts are 0 | W7:66-73 | yes | Source search found no production host violation. `UnifiedTaskRunner` is constructed only in `intergrax/eval/nexus_eval_runner.py:49` and `intergrax/experiments/workflow.py:257` |
| Legacy `run_async` is definition only; HTTP uses `run_async_task_executor` | W7:92-94 | yes | `intergrax/applications/_shared/async_task_dispatch.py:100`; `harness_task_routes.py:13-15,197` |
| **`run_async_task_executor` requires `InMemoryAsyncTaskIndex` at runtime, and the protocol seam serves only the legacy enqueue** | W7:98 | **no, false at this SHA** | `async_task_dispatch.py:116-130` has no such check and calls `store.enqueue_task_executor`. `async_task_index_protocol.py:18` declares that method. `async_task_index_resolver.py:20-45` returns the SQLite index for product and strict hosts |
| Tenant 16Q PASS | W7:100-102 | no, in part | HOST-Q10 is green in the run. The cited B4 smoke is run #4, which had 7 unidentified failures; B4 was not run here |
| Pyright: 30 pre-existing, 0 new | W7:104-110 | no | not run |
| Secondary runs #2, #3 and #4 | W7:114-119 | no | not run; run #4's node ids and command were never recorded |
| BG-01 import drift and UE-9A missing symbol are tracked debt | W7:136-137 | yes, since resolved | no `execution_wiring` import in `tests/qualification/bg_01`; `test_ue_9a_background_identity_redelivery.py:79` |
| Architecture documents reconciled | W7:123-125, :154-162 | yes | `docs/project/architecture/TIER3_APPLICATION_ENVIRONMENT.md:41,108,186,274,470-484`; `APPLICATION_HOSTING.md:172,195` |
| **IN-SCOPE BLOCKER = 0** | W7:144, :252 | **no, unsupported** | W7:144 itself says the 7 failures of run #4 are unclassified, so zero cannot be shown |
| R1 and R2 production change = 0 | W7:181, :243 | yes | the stage diffs contain documents and gate tests only, no production Python |
| Exactly one demo path is allowlisted | W7:208-243 | yes, statically | `test_npsc4_1_execution_boundary_hardening_gate.py:94-97`, negative cases :236-239 |
| **The demo CLI is `intergrax/cli/external_work.py`** | W7:223 | **no, false at this SHA** | no reference to `offline_demo` remains anywhere under `intergrax/`; the importer is `applications/governed_contractor_application/host/cli_commands.py:33` |
| The production composition does not import `offline_demo` | W7:224 | yes, statically | zero occurrences in `production_external_work_composition.py`; the GR6 test was not run |
| R1 and R2 secondary gate results (NPSC4.1, GR6 11 passed and 1 failed, the "15 passed" set) | W7:171-177, :236-239 | no | not run. The "15 passed" set now has more test definitions, so that count no longer reproduces |

Both false statements were true at `5d5442dae7`, the commit that wrote the W7 record. They became false through later code changes. For W7:98 that change is `a7982d37503b7d5486ecdb38d338cb552a5c7ce7` (2026-12-08).

### Effect of the W7 run-4 gap

**The gap does affect W7 stage claims.**

- **Affected:** W7:119 (the run itself), W7:102 (Tenant 16Q cites that smoke), and W7:144 and :252 (IN-SCOPE BLOCKER = 0).
- **Not affected:** the 20-passed `host_01` claim, and no W8 claim directly.
- **Not recoverable:** Q`enterprise_campaign/ECS-S3-09/W7_RUN4_RECONSTRUCTION.md` obtained 91 passed and 8 failed. That does not match the recorded 80 and 7, so it does not identify the failures.
- **Later green runs:** the B4 and UE-9A runs are replacement evidence at other SHAs. They do not classify the original 7.

## 4. HARNESS-W8 claims

| Claim | Source | Verified | Evidence |
|---|---|---|---|
| BG-Q1..Q15 PASS, 22 passed | W8:65-85 | yes | `bg_01` run, exit 0; depth limits in section 7 |
| Background graph and inventory; transport id is not the canonical id | W8:21-55 | yes, for the core symbols | `intergrax/runtime/task/nexus_worker_execution.py:101`; `intergrax/runtime/background_execution/transport_ref.py:12`; `reentry_admission.py:116` |
| Three drift fixes | W8:57-63 | yes | `tests/fixtures/harness_host_task_execution.py:28,77`; explicit authority imports at `test_background_execution_bootstrap.py:56`, `test_ue_11e_redelivery_recovery.py:64`, `test_ue_9a_background_identity_redelivery.py:79` |
| Identity and retry matrices | W8:87-101 | yes, to the depth of the gates | BG-Q gates green; re-entry admission is called at `intergrax/queueing/worker/dispatcher.py:331,597` and `intergrax/queueing/providers/broker_worker_base.py:219` |
| Tenant 16Q: 15 PASS, #14 N/A | W8:103-122 | in part | mismatch refusal in `nexus_worker_execution.py` (about :211-222) and `bootstrap.py:40-60`; empty tenant refused in `transport_ref.py:20-29`. The 16 answers were not each proven separately |
| Replaceability | W8:133-135 | yes | BG-Q8 green, using a fake synchronous queue |
| Pyright: 4 errors, 0 new | W8:137-143 | no | not run |
| Runs #2 (21 passed) and #3 (4 passed) | W8:145-152 | no | not run; the number of test definitions matches |
| Run #4: 39 passed, 1 failed (`test_npsc42_orchestration_backend_access_confined_to_allowlist`) | W8:145-152 | no | not run. My equivalent source search found one candidate file outside the execution package, `harness_host_runtime.py`, and the gate names that file at `test_npsc4_2_residual_compatibility_gate.py:278`. This suggests a pass but does not prove one |
| IN-SCOPE BLOCKER = 0, unclassified = 0 | W8:190-195 | no | depends on the run #4 failure. The record does not say where, when or by whom it was resolved |
| New global FRZ PASS = 0 | W8:180 | yes | consistent with RM:485 |
| W7 is "CLOSED" / "independently closed" | W8:12, :17 | no | no supporting audit artefact was found; see section 5 |

The npsc42 node is recorded as passing at `3b074fe1987ef0beaa81454a4059437c3467915f` (Q`enterprise_campaign/ECS-S3-05/ECS_S3_05_RESIDUAL_NODES_RUN.md`). That was an implementer run, and the commit is not an ancestor of the audit SHA. The run record says its code was identical to `e4f72c4ec`, which is an ancestor. Neither fact is a result at the audit SHA.

## 5. Roadmap claims

| Line | Claim | Supported | Finding |
|---|---|---|---|
| RM:484 (W7) | CLOSED, "exact-SHA audit accepted @ `5d5442dae7…`" | no | No audit artefact was found. That SHA is the producer commit that wrote the W7 record |
| RM:485 (W8) | CLOSED, same wording @ `3a9b58e6fa1e14ddc9786bd9a447a1d76552d196` | no | No audit artefact was found. That SHA is the W8 producer commit |
| RM:484, :485 | no independent acceptance stamp inside the qualification record; not global FRZ closure; new global FRZ PASS = 0 | yes | W7:3 and W8:3 both say READY FOR AUDIT |
| RM:2109 (W7) | "CLOSED / independently accepted" | no | the row's own annotation says the record does not support it; the annotation is accurate |
| RM:2110 (W8) | "CLOSED / independently accepted" | no | same |

- This audit does not supply the missing support for CLOSED on either stage.
- For EDER-D-0524 and EDER-D-0528, I observe that RM:484 and RM:485 do state that no independent acceptance stamp exists inside the qualification record. The rows cite RM:482 and :483, which are outdated line numbers. Any status change belongs to the register process.
- EDER-F-0075 is an accepted exception, not a closure. Its reopen trigger includes reliance on the W7 or W8 closure.

## 6. What would change the verdicts

**HARNESS-W7**
1. Correct W7:98 and W7:223, or mark them as historical.
2. Withdraw "IN-SCOPE BLOCKER = 0", or support it with a documented replacement run and a ruling on the 7 unidentifiable failures.
3. Run the secondary gates and Pyright at one named SHA.
4. Repeat the independent audit.

**HARNESS-W8**
1. Run the gates of W8 runs #2, #3 and #4, including the npsc42 node, and Pyright at one named SHA.
2. Record how the npsc42 failure was resolved.
3. Repeat the independent audit.

## 7. Limitations

- **Tests not run:** NPSC4.1, NPSC4.2, UE-11GP, EBH-4-R1, EBH-2F-R1, GR6, B4 tenant isolation, background bootstrap, UE-9A, UE-11E and worker governance admission. I found no result for them at the audit SHA in the records I searched.
- **Pyright was not run.**
- **Shallow `host_01` gates:** HOST-Q3 and Q4 are source-text searches, and part of Q1 is textual. Q2 and Q9 patch `TaskBoundAgenticDelegate.execute`. The frozen regression-path test only checks that paths start with `tests/`.
- **Shallow `bg_01` gates:** part of BG-Q1, one BG-Q6 test, one BG-Q10 test and BG-Q11 are textual. BG-Q4 patches the delegate, BG-Q8 uses a fake queue, and BG-Q12 scans only a few composition files. The frozen regression-path test only checks path prefixes.
- **No live infrastructure:** nothing here proves behaviour with a real broker, a real worker process or a real model.
- **Absence of an audit artefact** means that none was found among tracked files at this SHA. An audit held outside the repository would not be visible to me.
- **Not read:** the bodies of delivery specification section 1.8a and task AFS-W2-03.

## 8. Verdicts

**HARNESS-W7: REJECT**

Failed claims:
1. W7:98, the `InMemoryAsyncTaskIndex` runtime requirement: false at this SHA.
2. W7:223, the demo CLI location: false at this SHA.
3. W7:144 and :252, "IN-SCOPE BLOCKER = 0": unsupported, because the 7 failures of run #4 are unclassified.

Also unverified: W7:102 in part, the secondary runs and Pyright. HOST-Q1..Q12 with 20 passed is verified within the depth limits in section 7.

**HARNESS-W8: NOT DETERMINABLE**

Missing evidence at `ea0ab5511c5356aaa8b5d58704fc849427259295`:
1. Results of W8 runs #2, #3 and #4, in particular `test_npsc42_orchestration_backend_access_confined_to_allowlist`, which is red in the record.
2. The Pyright result.
3. A record of how the npsc42 failure was resolved.

BG-Q1..Q15 with 22 passed and the three drift fixes are verified within the depth limits in section 7.

DONE: HARNESS-W7 REJECT, HARNESS-W8 NOT DETERMINABLE, host_01 20/0, bg_01 22/0