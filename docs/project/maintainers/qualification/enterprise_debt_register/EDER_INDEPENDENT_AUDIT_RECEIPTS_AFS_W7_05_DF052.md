# EDER independent audit receipts: 34 rows (AFS-W7-05, DF-052)

| Field | Value |
| --- | --- |
| **Date** | 2026-12-23 |
| **Audit SHA** | `c153ffcd6dfe9a598ae2f860dc5200fa8ec85179` |
| **Auditor group 1** | sub-agent `a8d6469b2af84d03a` (12 rows) |
| **Auditor group 2** | sub-agent `adc88e0561dcc555c` (11 rows) |
| **Auditor group 3** | sub-agent `aecc83c734eac6b46` (11 rows) |
| **Independence** | Three independent read-only sub-agent auditors of session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`. None is the applying session `local_c5060c4a-b621-4b84-8571-5809de57e900`. None edited the register. |
| **Transcription** | Transcribed verbatim by the AFS-W7-05-P33 implementer from the auditors' final messages; the auditors were read-only and wrote no file. Only the opening paragraph of each message, which explains why no file was written, is reduced to one sentence. |
| **Specification** | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` |

## Auditors' own deviations (as they state them)

- Group 1: two single test files run with `-p no:cacheprovider -o addopts=""` (strict flags and the `importlib` import mode dropped); a first attempt at each file exited 4; four gitignored directories created under `build/pytest` in the audit tree and not removed.
- Group 2: no pytest run.
- Group 3: four pytest invocations of one gate file against a limit of three; the interpreter was called directly instead of `uv run`; the passing run overrode the project's `addopts`.

## Summary

Totals: 34 rows, 23 PASS, 10 FAIL, 1 NOT DETERMINABLE.

| Row | Verdict | Group |
| --- | --- | --- |
| EDER-D-0524 | FAIL | 1 |
| EDER-D-0528 | FAIL | 1 |
| EDER-D-0532 | FAIL | 1 |
| EDER-D-0456 | FAIL | 1 |
| EDER-D-0458 | FAIL | 1 |
| EDER-D-0403 | FAIL | 1 |
| EDER-D-0514 | PASS | 1 |
| EDER-D-0517 | PASS | 1 |
| EDER-D-0081 | FAIL | 1 |
| EDER-D-0206 | PASS | 1 |
| EDER-D-0210 | PASS | 1 |
| EDER-D-0237 | NOT_DETERMINABLE | 1 |
| EDER-D-0376 | FAIL | 2 |
| EDER-D-0518 | PASS | 2 |
| EDER-D-0523 | PASS | 2 |
| EDER-D-0248 | PASS | 2 |
| EDER-D-0257 | FAIL | 2 |
| EDER-D-0259 | PASS | 2 |
| EDER-D-0390 | PASS | 2 |
| EDER-D-0402 | PASS | 2 |
| EDER-D-0435 | PASS | 2 |
| EDER-D-0509 | PASS | 2 |
| EDER-D-0515 | PASS | 2 |
| EDER-D-0521 | PASS | 3 |
| EDER-F-0037 | PASS | 3 |
| EDER-F-0051 | PASS | 3 |
| EDER-F-0061 | PASS | 3 |
| EDER-D-0202 | PASS | 3 |
| EDER-D-0203 | PASS | 3 |
| EDER-D-0405 | FAIL | 3 |
| EDER-D-0441 | PASS | 3 |
| EDER-D-0443 | PASS | 3 |
| EDER-D-0444 | PASS | 3 |
| EDER-D-0445 | PASS | 3 |

---

## Auditor message, group 1 (verbatim)

# EDER row audit, group 1: receipts

The auditor wrote no file and returned the receipts inline.

| Field | Value |
|---|---|
| Date | 2026-12-23 |
| Audit SHA | `c153ffcd6dfe9a598ae2f860dc5200fa8ec85179` (HEAD of the audit tree, confirmed at the end) |
| Group | 1 (12 rows) |
| Role | independent read-only auditor commissioned by the campaign orchestrator session |
| Statement | I edited no register file and I am not the applying session. |

**Paths.** All paths are relative to `D:/Projekty/intergrax/.claude/worktrees/agent-a26d09046dc20a520`.
- `RM` = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `Q` = `docs/project/maintainers/qualification`
- `RUL` = `Q/enterprise_debt_register/OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md`

**Findings that apply to all rows**
- **Ruling:** `RUL:153` closes these rows as fixed (CLOSED, CLOSED_VERIFIED), not as accepted limitations. An accepted limitation on another row does not cover them.
- **Ancestry:** `git merge-base --is-ancestor` to the audit SHA exits 0 for the closing SHA `3e1a49f3fe` and for G2 `bcb4452930`.
- **Drift:** the product tree has moved since G2 (193 files, +5119/-1559). The rows' "product tree identical to G2" was said of `604b20de79` and does not hold at the audit SHA.

**Test runs and a side effect**
- I ran two single test files, with `-p no:cacheprovider -o addopts=""`. That drops the repository's strict flags and its `importlib` import mode.
- My first attempt at each file exited 4 on the `cache_dir` option, before any test ran.
- The repository's pytest plugin created four gitignored directories in the audit tree: `build/pytest/34648-0409ffe4`, `61360-115104cd`, `36584-993d8d44` and `55756-9eaaac36`. I did not remove them. `git status --short` is empty.

## EDER-D-0524
**Debt:** the HARNESS-W7 record says READY FOR AUDIT while the roadmap says CLOSED / independently accepted.
**Claim:** RM:484 says there is no independent acceptance stamp, and RM:398 lists W7 as qualified CLOSED.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Literal condition | RM:484 says "no independent acceptance stamp inside that qual record" | met |
| 2 | Is the mismatch gone? | `Q/HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md:3` "READY FOR AUDIT (… not closure)"; RM:484 "[x] CLOSED"; RM:2109 "CLOSED / independently accepted", annotated as not supported, "status text unchanged" | no |
| 3 | Audit owed | RM:400: DP-09 "still asks for an artefact or an audit for HARNESS-W7 … this note supplies neither" | open |
| 4 | Ruling on the same defect | EDER-F-0074 (W7/W8 closed in the roadmap, records still READY FOR AUDIT) is EXCEPTION_ACCEPTED at `RUL:424`: "status wording differs between records and roadmap" | the ruling treats it as unfixed; that exception does not name this row |

**EDER-D-0524 receipt: FAIL.** The row is closed as fixed, but the record still says READY FOR AUDIT (`:3`) against CLOSED at RM:484 and RM:2109, and the audit DP-09 requires is still missing. It returns to TRIAGED / TRIAGE_PENDING. Held-path change needed: no.

## EDER-D-0528
**Debt:** the HARNESS-W8 record says READY FOR AUDIT while the roadmap says CLOSED.
**Claim:** RM:485 says there is no stamp, RM:398 lists W8 as qualified CLOSED, and the record status "matches".

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Literal condition | RM:485 has the no-stamp wording | met |
| 2 | Is the mismatch gone? | `Q/HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md:3` READY FOR AUDIT; RM:485 "[x] CLOSED"; RM:2110 "CLOSED / independently accepted", annotated as not supported | no |
| 3 | Other text | `docs/project/maintainers/plans/BACKGROUND_TASKS.md:33` "BG-01 CLOSED", annotated as not independently accepted | mismatch persists |
| 4 | Audit owed, and ruling | RM:400 also names W8; EDER-F-0074 covers W8 as an exception | open, exception on another row |

**EDER-D-0528 receipt: FAIL.** The claim that the status "matches" is contradicted by RM:485 and RM:2110 (CLOSED) against record `:3` (READY FOR AUDIT), and the DP-09 audit is missing. It returns to TRIAGED / TRIAGE_PENDING. Held-path change needed: no.

## EDER-D-0532
**Debt:** the SCHED-01 record itself still reads READY FOR AUDIT.
**Claim:** RM:486 and the record both read READY FOR AUDIT, with no stamp claimed.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Literal condition | RM:486 and RM:2111 say not stage CLOSED; `Q/HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md:3` READY FOR AUDIT | met |
| 2 | Is the debt removed? | The record status is unchanged, and that status is the debt | no |
| 3 | Consistency | RM:398 lists SCHED-01 under "Qualified CLOSED"; `plans/BACKGROUND_TASKS.md:34` says "SCHED-01 CLOSED" | contradicts "not CLOSED" |
| 4 | Audit | `Q/enterprise_campaign/ECS-S4-01/V_AUD_INDEPENDENT_AUDIT.md`: ACCEPT 15/15 at `e299006f2`, one-shot resume only. RM:486 does not cite it, and RM:400 still asks for one | exists, not linked |
| 5 | Ruling on the same defect | EDER-D-0246 is EXCEPTION_ACCEPTED at `RUL:257`: "SCHED-01 record still READY FOR AUDIT without acceptance." | treated as unfixed; does not name this row |

**EDER-D-0532 receipt: FAIL.** The record is still READY FOR AUDIT (`:3`), RM:398 and the plan contradict "not CLOSED", and the ruling accepts this defect only for EDER-D-0246. It returns to TRIAGED / TRIAGE_PENDING. Held-path change needed: no; citing the ECS-S4-01 audit and aligning the statuses is documentation work.

## EDER-D-0456
**Debt:** the HIST04 dossier says audited and closure signed, but the roadmap row TRACE-X-P5-R2-P3-R1(x7) still says READY FOR AUDIT.
**Claim:** RM:496 cites the accepted audit, so the "document mismatch [is] removed".

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Audit exists | `Q/enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md:96` ACCEPTED at `a3ca48420` | yes |
| 2 | Row "updated to the accepted state" (condition) | RM:496 "**[ ] OPEN RESIDUAL — READY FOR AUDIT** … no signed roadmap closure — scope remains open" | not met |
| 3 | Other text | RM:337: the row remains OPEN RESIDUAL, and freeze counters treat it as open | contradicts closure |

**EDER-D-0456 receipt: FAIL.** The condition requires the accepted state, but RM:496 and RM:337 still say OPEN RESIDUAL, READY FOR AUDIT. It returns to TRIAGED / TRIAGE_PENDING. Held-path change needed: no.

## EDER-D-0458
**Debt:** the same mismatch for TRACE-X-P5-R2-P4-R1(x6).
**Claim:** RM:505 cites ACCEPTED SCOPED, so the "document mismatch [is] removed".

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Audit exists | `AUDIT_REPORT.md:97` ACCEPTED SCOPED (PASS_SCOPED); Redis variants blocked on environment, MEDIUM finding B-F1 | yes, scoped |
| 2 | Row "updated to the accepted state" (condition) | RM:505 "**[ ] OPEN RESIDUAL — READY FOR AUDIT** … scope remains open" | not met |
| 3 | Other text | RM:337, as for EDER-D-0456 | contradicts closure |

**EDER-D-0458 receipt: FAIL.** The condition requires the accepted state, but RM:505 and RM:337 still say OPEN RESIDUAL, READY FOR AUDIT. It returns to TRIAGED / TRIAGE_PENDING. Held-path change needed: no.

EDER-D-0449 and EDER-D-0450 are tracked together with these two rows and closed on the same citations. They are outside my group but should be re-checked.

## EDER-D-0403
**Debt:** QUAL-X-P0 audit erratum F-00, F-02 and F-03, with F-01 acknowledged.
**Claim:** the inventory and the roadmap record the erratum.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Erratum recorded | `Q/QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md:3`; RM:582 includes "F-01 acknowledged" | met |
| 2 | Script repaired | `scripts/maintenance/check_architecture_boundary_chaos.py:30` uses `resolve_script`; commit `4a2cc5466f` (2026-12-07); all five child scripts exist | met by reading |
| 3 | "a recorded run of the repaired script is attached or the row says none exists" | The row's `closure_evidence` and bucket record say neither | not met |
| 4 | Search for a run | The only recorded runs found are failures from before the repair, e.g. `Q/iiac_evidence/PDC-X/P7-00/logs/boundary_and_maintenance_gates.log:27-34` (exit 1). `Q/enterprise_campaign/ECS-S5-15/evidence/P05A.out` only quotes decision text | no run of the repaired script |

**EDER-D-0403 receipt: FAIL.** The erratum and the repair hold, but no run is attached and the row does not say that none exists. It returns to TRIAGED / TRIAGE_PENDING. Held-path change needed: no; attach a run or add the statement. A new run could expose a further fault, which I did not test.

## EDER-D-0514
**Debt:** the INT-CONFIG-REAL-X audit report is not in the repository.
**Claim:** the stated basis is the ROADMAP-REPLAY-X class-A L2 parent replay, and no audit report is claimed.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Basis stated | RM:399 names INT-CONFIG-REAL-X | met |
| 2 | Basis exists | `Q/ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md:63`: A, RULE-MANDATORY-PARENT, L2_PARENT_REPLAY | met |
| 3 | No audit report claimed | RM:396 calls "independently accepted" historical wording, "not evidence of independence" | met |
| 4 | Authority | DP-09 (`Q/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md:69`) names this stage and accepts the replay as basis. The file is an unsigned transcription | matches |
| 5 | Counter-evidence | HARNESS-W4 has the same RM:399 basis, but EDER-D-0525 was ruled an exception, not a fix | inconsistent ruling; does not change this row's condition |

**EDER-D-0514 receipt: PASS.** The condition is met and DP-09 accepts the replay for this stage; the accepted limit is that no independent audit report exists and none may be claimed.

## EDER-D-0517
**Debt:** there is no AW-7C audit report in the repository.
**Claim:** the same as EDER-D-0514.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Basis stated | RM:399 names AW-7C | met |
| 2 | Basis exists | `Q/ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md:78`: A, RULE-MANDATORY-PARENT, L2_PARENT_REPLAY | met |
| 3 | No audit report claimed | RM:2105 still reads "CLOSED / independently accepted"; RM:396 covers that wording | met through RM:396 |
| 4 | Authority | DP-09 names AW-7C; same unsigned-transcription caveat and same EDER-D-0525 inconsistency | matches |

**EDER-D-0517 receipt: PASS.** The condition is met and DP-09 accepts the replay for AW-7C; the accepted limit is that no independent audit report exists.

## EDER-D-0081
**Debt:** Q-11, the root cause of F-015 (configuration conflict or code defect), and whether the test was green at the accepted P2-C SHA.
**Claim:** Q-11 records "F-015 was a code defect fixed by T-IGX-032-A", and the wiring is fixed.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Code fix | `intergrax/skills/skill_execution_pinning_wiring.py:34-41`: KV is authoritative; unit tests assert it (read, not run) | met |
| 2 | Q-11 states "code defect" | `Q/historical_certification_campaign/HISTORICAL_REMAINING_EXACT_BLOCKERS.md:27` still shows TO_SCHEDULE. Its annotation points to a plan and a handoff and never states the conclusion. `:20` says code defect only as "Worker thesis (not independently audited)" | not met |
| 3 | Q-11 records whether the test was green at the accepted SHA | Not in `:27`. The answer is in `Q/historical_certification_campaign/audits/q11/Q11_REPORT.md`: 6/6 at `8e43b1604` by recorded evidence, own re-run inconclusive. Q-11 does not link that report | not met |
| 4 | Independent audit | `Q/arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0070_AUDIT.md` section 2 confirms mechanism and fix (7 passed at M3). The row does not cite it | exists, not linked |

**EDER-D-0081 receipt: FAIL.** The fix is real, but the cited Q-11 entry (`:27`) states neither the code-defect conclusion nor the result at the accepted SHA. It returns to TRIAGED / STALE_SNAPSHOT_REVERIFY. Held-path change needed: no; updating Q-11 to cite the two existing reports should settle it.

## EDER-D-0206
**Debt:** the global NPSC allowlist gate was retained as FAIL.
**Claim:** the gate test passes.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Gate run | `tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py` at the audit SHA: 27 passed, 0 skipped, exit 0 | pass |
| 2 | Test drift | File unchanged since G2 | none |
| 3 | Independent read of the allowlist | My own scan finds one use outside `intergrax/runtime/execution/`, `intergrax/applications/_shared/harness_host_runtime.py:706`, which is allowlisted. History read from `edc69d530b` to `b7b6dce705` | consistent |
| 4 | Earlier record | `Q/enterprise_campaign/ECS-S3-05/ECS_S3_05_RESIDUAL_NODES_RUN.md`: passed at `3b074fe19` (implementer run) | agrees |

**EDER-D-0206 receipt: PASS.** The gate passes at the audit SHA in my own run, and the allowlist matches the code.

Not part of the condition: four accessor entries in the allowlist match nothing, and RM:589, 666 and 725 still carry the older "FAIL retained" DUP-X text.

## EDER-D-0210
**Debt:** a direct import cycle through `integrations._shared.health`.
**Claim:** IntegrationProfile is imported only under TYPE_CHECKING, and EBH-3 is CLOSED.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Import form | `intergrax/integrations/_shared/health.py:20-21` under TYPE_CHECKING; registry imports are inside functions (`:72`, `:106`, `:126-127`); unchanged since G2 | met |
| 2 | Fresh import | `python -B -c "import intergrax.integrations._shared.health"`: exit 0 | met |
| 3 | EBH-3 gate | `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py`: 20 passed, 0 skipped, exit 0; includes the fresh-interpreter import test | pass |
| 4 | EBH-3 acceptance | RM:2106 "CLOSED / independently accepted"; RM:396 and RM:399 limit this to the parent replay, which DP-09 accepts for EBH-3 | met with that limit |

**EDER-D-0210 receipt: PASS.** The cycle is gone and the gate passes in my own run; the accepted limit is that EBH-3 acceptance rests on the DP-09 replay, not on an independent audit.

## EDER-D-0237
**Debt:** Q2-D1, a type mismatch at the terminal-store call in `nexus_loop.py`.
**Claim:** the call now passes an ExecutionTerminalPersistenceCapability.

| # | Check | Finding | Result |
|---|---|---|---|
| 1 | Call site | `intergrax/runtime/nexus/nexus_loop.py:503-508` narrows through `terminal_capability_from_task_checkpoint_store` before `wire_execution_terminal_store` | met |
| 2 | Types | In `intergrax/runtime/execution/execution_terminal/persistence.py` the helper returns `ExecutionTerminalPersistenceCapability \| None` and the parameter has that type; protocol at `intergrax/contracts/execution_terminal.py:70` | match by reading |
| 3 | "pyright is clean on that call site" at the closing SHA | The row only states a pyright 1.1.411 result at `ef4d216c0`, with no log. `Q/arch_freeze_program/eder_triage/EDER_INDEPENDENT_AUDIT_WAVE_A_AFS_W2_03_P42.md:34` notes "no type-check record for nexus_loop.py" | not evidenced |
| 4 | Own run | Not done: I found no cached pyright package, so a run would probably have needed a download | missing |

**EDER-D-0237 receipt: NOT DETERMINABLE.** The fix looks correct by reading, but the condition requires a clean pyright result and none is preserved. Missing evidence: a stored pyright log for `intergrax/runtime/nexus/nexus_loop.py` at an exact SHA, which any session with pyright installed can produce.

---

## Summary

| Row | Verdict | Reason |
|---|---|---|
| EDER-D-0524 | FAIL | W7 record READY FOR AUDIT, roadmap CLOSED; DP-09 audit missing |
| EDER-D-0528 | FAIL | Same for W8 |
| EDER-D-0532 | FAIL | SCHED-01 record still READY FOR AUDIT; RM:398 and the plan say CLOSED |
| EDER-D-0456 | FAIL | RM:496 still OPEN RESIDUAL, not the accepted state |
| EDER-D-0458 | FAIL | RM:505 still OPEN RESIDUAL, not the accepted state |
| EDER-D-0403 | FAIL | No run of the repaired script attached, and the row does not say so |
| EDER-D-0514 | PASS | Replay basis stated and accepted by DP-09; no audit report exists |
| EDER-D-0517 | PASS | Same for AW-7C |
| EDER-D-0081 | FAIL | Code fixed, but Q-11 lacks the conclusion and the accepted-SHA result |
| EDER-D-0206 | PASS | Gate: 27 passed at the audit SHA |
| EDER-D-0210 | PASS | Cycle removed; gate: 20 passed at the audit SHA |
| EDER-D-0237 | NOT DETERMINABLE | No preserved pyright result for the call site |

**Counts:** 4 PASS, 7 FAIL, 1 NOT DETERMINABLE.
**FAIL rows needing a held-path change:** none. All seven can be repaired through documents, register edits, a recorded run or an audit.

DONE: 4 PASS, 7 FAIL, 1 NOT DETERMINABLE

---

## Auditor message, group 2 (verbatim)

The auditor wrote no file and returned the receipts inline.

# EDER row audit receipts, group 2

| Field | Value |
|---|---|
| Date | 2026-12-23 |
| Audit SHA | `c153ffcd6dfe9a598ae2f860dc5200fa8ec85179` |
| Audit tree | `D:/Projekty/intergrax/.claude/worktrees/agent-a26d09046dc20a520` |
| Group | 2 (11 rows) |
| Role | independent read-only auditor commissioned by the campaign orchestrator session |
| Statement | I edited no register file. I am not the applying session (`local_c5060c4a-b621-4b84-8571-5809de57e900`). |

**Path abbreviations** (relative to the audit tree)
- `RM` = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `Q` = `docs/project/maintainers/qualification`
- `PDC` = `Q/platform_domain_completeness`

**Checks common to all rows**
- **Ancestry:** `git merge-base --is-ancestor <sha> HEAD` gave exit 0 for `3e1a49f3fe` (closed_at_sha), `604b20de79`, `bcb4452930` and `26e8fa20c6`.
- **Tree identity:** `git diff --stat 604b20de79 bcb4452930` over the product paths is empty, as the b2 records claim.
- **Ruling:** `OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md:153` lists all 11 rows as FIXED. It accepts no limitation for any of them.

## EDER-D-0376

- **Debt:** the P2-C HTTP evidence is only a "partial log".
- **Claim:** 7 passed at the G2 replay (log `.tmp/session/w203f-b1/b.log`); "partial log" at RM:2256 is superseded.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Test file exists with 7 cases | `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`: 7 tests, unchanged since `3e1a49f3fe` | OK |
| 2 | Recorded full run | `Q/enterprise_campaign/ECS-S1-03/EVIDENCE.md:13`: 13 passed, exit 0 (7 of these cases plus s1_03). The G2 log is not in the main checkout's `.tmp/session`. | OK, log not seen |
| 3 | "partial log" superseded | RM:2256 still reads "P2-C HTTP 6/6 @ `8e43b1604` (partial log)", with no annotation | Contradicted |
| 4 | Closure condition: "the roadmap row cites the full run" | RM:2256 cites no 7-passed or 13-passed run | Not met |
| 5 | Supersession recorded elsewhere | `Q/PROD_Q_R1_R7_Q_P2_STRICT_PRODUCTION_INTEGRATED_E2E.md:165`, `:230`, `:249`, `:291` and `:391` still say partial log | None found |

**EDER-D-0376 receipt: FAIL.** The claim `"partial log" at ...ROADMAP.md:2256 superseded` is contradicted by RM:2256, which still says "(partial log)" and cites no full run; the row returns to its prior state.

Repair needs a held-path change: no. It is a documentation annotation on RM:2256 citing the full run.

## EDER-D-0518

- **Debt:** EBH-3 gate coverage is narrower than the claim. The original note (`Q/enterprise_quality_oversight/campaign_a/A2/cert_rows.jsonl`, EBH-3, Q03) says the gate scans only `intergrax/`.
- **Claim:** the gate scans intergrax, agents and applications, asserts it, and passed.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Scan roots | `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py:22` lists all three; the scan loop at `:54` uses them | OK |
| 2 | Coverage asserted | `:162-167` asserts agents and applications are scanned | OK |
| 3 | Gate can fail | Negative probes at `:184`, `:300`, `:318` | OK |
| 4 | Passes in CI | Run 51301277970 at ancestor `e3f3b16b2f`, shard governance-quality: 1977 passed, no failures; tests of this file appear in its durations list. The overall run failed on other shards. | OK |
| 5 | Holds at the audit SHA | Product files changed after `e3f3b16b2f`. My in-memory replay of the import scan and the single-definition check covered intergrax 5455, agents 160 and applications 446 files: 0 violations. | OK |
| 6 | Remaining limit | `:24` names `scripts`, `testing_support` and `platform_proofs` as uncovered. The closure condition asks only for the three roots. | Within condition |

**EDER-D-0518 receipt: PASS.** The gate now scans all three roots the condition names; the uncovered non-product roots are declared in the gate and lie outside the condition.

## EDER-D-0523

- **Debt:** the EBH-4 zero-leakage scope is unverified for `agents/` and `applications/`.
- **Claim:** the EBH-4 R1 gate passed at the G2-identical tree; the sibling EBH-3 gate scans all three roots.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Roots of this gate | `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py:20`: intergrax, applications, agents | OK |
| 2 | Scan not blinded by checkout path | Skip directories match relative parts only (`:40-41`); tests at `:186` and `:194` | OK |
| 3 | Empty scan fails | `:47` raises; test at `:203` | OK |
| 4 | `from intergrax.runtime import nexus` detected | Parametrized test at `:220` | OK |
| 5 | Passes in CI | Same shard as D-0518; both zero-leakage tests appear in the durations list | OK |
| 6 | Holds at the audit SHA | In-memory replay: intergrax 7213, applications 446, agents 160 files; 0 nexus import violations and 0 NexusLoop constructions outside the allowed zone | OK |

**EDER-D-0523 receipt: PASS.** The gate itself covers `agents/` and `applications/`, and both limits noted in the earlier reading are fixed in the current file.

## EDER-D-0248

- **Debt:** `PytestUnhandledThreadExceptionWarning` in `test_retry_storm_caps_provider_calls`.
- **Claim:** 8 passed (with the NPSC allowlist test), no unhandled-thread warning.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Cause fixed | `tests/unit/llm_adapters/test_enterprise_scale_resilience_w2_c_retry_containment.py:149`: `_worker` catches `(Transient, LLMRateLimitError)` | OK |
| 2 | Other exceptions reaching the thread | `intergrax/llm_adapters/contracts/call_config.py:39`: breaker threshold defaults to 0, so no circuit-open error. `resilience.py` re-raises the last error when the retry budget is exhausted. | None found |
| 3 | Drift since closing | No commits to the test file or `intergrax/llm_adapters`; empty diff for `intergrax/runtime/resilience` | OK |
| 4 | Recorded runs | `Q/QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md`, R3 record (from `:1185`): full module 7 passed, 0 warnings. The bucket record reports the later 8 passed. | OK |
| 5 | Roadmap wording | RM:2075 carries an annotation that the debt was fixed in the test | OK |
| 6 | Inventory wording | `:2348` treats it as "corrected historical debt"; catalog `_p4_determinism_environment_catalog.py:96-97` is updated. Older sections `:1499`, `:1544` and `:1658` still say TRACKED FREEZE DEBT. | Updated; stale lines remain |

**EDER-D-0248 receipt: PASS.** The worker catches every exception I found reachable, and the roadmap and inventory both record the fix. I did not rerun the file and found no CI run of it.

FRZ-REG-06 stays OPEN as a separate checklist row.

## EDER-D-0257

- **Debt:** D1-D8 plus cross-domain and global certification not closed.
- **Claim:** RM:595 is CLOSED (PASS_SCOPED at `969cbd964c67`); "RM:1974-1976 exit criteria D1-D8 each independently accepted".

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | PDC-X row and global audit | RM:595 is `[x] CLOSED`, PASS_SCOPED; `969cbd964c67` and `feaa2a87` are ancestors (exit 0) | OK |
| 2 | RM:1976 shows acceptance | It states the rule ("CLOSED only when all hold"), not a result | Does not show it |
| 3 | D1-D8 independent verdicts | `PDC/PDC_P7_D<n>_AUDIT_REPORT.md`: seven are PARTIAL and D5 is FAIL. `PDC/PDC_DOMAIN_CERTIFICATION_MATRIX.md` upgrades none of them. | Contradicted |
| 4 | Exit criteria met | `PDC/PDC_FINAL_ACCEPTANCE_REPORT.md:13`: "not met literally"; `:15`: 13 rows stay PARTIAL | Contradicted |
| 5 | Cross-domain accepted | `PDC/PDC_ROADMAP_CLOSURE_TEXT.md:28`: the PASS is "UNVERIFIED" | Not shown |
| 6 | Operator acceptance | `PDC/operator_decisions/OD-PDC-X-CLOSE.md:48`: the Operator signed the scoped closure with these facts disclosed | Accepts the stage closure; not cited by this row |

**EDER-D-0257 receipt: FAIL.** The claim "exit criteria D1-D8 each independently accepted" is contradicted by `PDC_FINAL_ACCEPTANCE_REPORT.md:13` and the P7 reports (seven PARTIAL, D5 FAIL); the row returns to its prior state.

Repair needs a held-path change: no. The stage closure itself is signed, so the likely repair is to rest the row on OD-PDC-X-CLOSE and have its owner restate the closure condition.

## EDER-D-0259

- **Debt:** the P8 global audit was PARTIAL at `cba32d24`.
- **Claim:** RM:595 is CLOSED, independently audited, PASS_SCOPED at `969cbd964c67`.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Later verdict recorded | `PDC/PDC_INDEPENDENT_AUDIT.md`, section 15 (from `:428`): PASS_SCOPED at `969cbd964`; the section 1 note says it supersedes the earlier states | OK |
| 2 | Roadmap agrees | RM:595 | OK |
| 3 | Ancestry | `cba32d24`, `d39a520dd`, `969cbd964c67`: exit 0 | OK |
| 4 | Limits accepted | Section 15 rests on `DELEGATION-PDC-EXCEPTIONS.md`: G-05 residual, E1 to E11, G-10 residual, G-28 | Accepted by the Operator |

**EDER-D-0259 receipt: PASS.** The PARTIAL verdict is superseded by the recorded PASS_SCOPED, limited to the scoped rows and the Operator-accepted exceptions.

The evidence string also cites the D1-D8 exit criteria, as in D-0257. This row's condition does not depend on that part, and I do not confirm it.

## EDER-D-0390

- **Debt:** the section C reconciliation row says READY FOR AUDIT.
- **Claim:** RM:2263 now reads OPEN RESIDUAL - READINESS ONLY, and the label is gone.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Row text | RM:2263: "OPEN RESIDUAL — READINESS ONLY", "not a live slice closure" | OK |
| 2 | Old label | READY FOR AUDIT is absent from the row | OK |
| 3 | Line reference | The condition names L2256; the row, identified by name, is at 2263 | Line drift only |
| 4 | Linked record | `Q/PROD_Q_R1_R7_Q_SECTION_C_REMAINING_GATES_RECONCILIATION.md:5` still says READY FOR AUDIT | Outside the condition |

**EDER-D-0390 receipt: PASS.** The roadmap row reads as the condition requires.

## EDER-D-0402

- **Debt:** QUAL-X-P1 is still named as the next child.
- **Claim:** the inventory records P1 execution, QUAL-X is CLOSED (Population A), and the wording is history.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Successor-wording note | RM:394 (the condition says 392): "Next ..." wording records the state at publication | OK |
| 2 | P1 execution record | QUAL-X inventory `:185`, with gate changes and a pytest result | OK |
| 3 | Parent state | RM:583: `[x] CLOSED — POPULATION A ONLY`, independently accepted | OK |
| 4 | SHA in the P1 heading | `a70b68cf947b` is an ancestor (exit 0). Its subject is the P0 commit; the next inventory commit, `30a3e437e1`, looks like the P1 change. | Label imprecise |
| 5 | Note's reach | The note names `[x] CLOSED` section 3 rows and section 5 ledger rows. RM:2268 is a ledger row; RM:582 is `[ ] INDEPENDENTLY VERIFIED - SCOPED`, so there the P1 record carries the point. | OK |

**EDER-D-0402 receipt: PASS.** P1 was executed and recorded, so the "next child" wording is history.

## EDER-D-0435

- **Debt:** the wave 1 row says READY FOR INDEPENDENT AUDIT with no audit result.
- **Claim:** RM:2043 is INDEPENDENTLY ACCEPTED (SCOPED) at G6 audit `3d96691f1b02`, closure doc `950097ea4bcf`.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Row text | RM:2043 records both SHAs and the closure matrix, and marks the old text "Historical state at submission" | OK |
| 2 | Matrix agrees | `Q/ARCH_FREEZE_INDEPENDENT_AUDIT_AND_CLOSURE_MATRIX.md`, WAVE1-B0-B4 row | OK |
| 3 | Ancestry | Both SHAs: exit 0; `950097ea4b` is "record G6 wave-1 scoped independent acceptance" | OK |
| 4 | Line reference | The condition says 2041; the row is at 2043 | Line drift only |

**EDER-D-0435 receipt: PASS.** The row records the audit result, SHA and closure document; the acceptance is scoped.

## EDER-D-0509

- **Debt:** the GOV-X1 record says READY FOR AUDIT while the roadmap says CLOSED.
- **Claim:** line 3 carries a status-owner note that supersedes those lines.

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Note | `Q/GOV_X1_GOVERNANCE_AUTHORITY_BOUNDARY_RECERTIFICATION.md:3`: the roadmap row owns the status; READY FOR AUDIT lines are historical and superseded | OK |
| 2 | Old lines | `:64-69`, covered by the note | OK |
| 3 | Roadmap | RM:463: `[x] CLOSED` at `27af801b` (ancestor, exit 0) | OK |
| 4 | Drift | File unchanged since closing | OK |

**EDER-D-0509 receipt: PASS.** The note resolves the conflict and matches the roadmap.

## EDER-D-0515

- **Debt:** the AW-7C record says READY FOR AUDIT / not CLOSED.
- **Claim:** line 3 carries a status-owner note (AW-7C is `[x] CLOSED` at `2fab207f3e85`).

| # | Check | Finding at the SHA | Result |
|---|---|---|---|
| 1 | Note | `Q/AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md:3` supersedes the CURRENT / READY FOR AUDIT / BLOCKED lines | OK |
| 2 | Stage row | RM:481: `[x] CLOSED` at `2fab207f3e85` | OK |
| 3 | Ledger row | RM:2105: CLOSED / independently accepted, same SHA | OK |
| 4 | Ancestry and drift | `2fab207f3e85`: exit 0; file unchanged since closing | OK |

**EDER-D-0515 receipt: PASS.** The note supersedes the old status lines and matches both roadmap rows.

# Summary

| Row | Verdict | Reason |
|---|---|---|
| EDER-D-0376 | FAIL | RM:2256 still says "(partial log)" and cites no full run |
| EDER-D-0518 | PASS | Gate scans all three roots; passed in CI at an ancestor, replay clean at the audit SHA |
| EDER-D-0523 | PASS | Gate covers agents and applications; same evidence |
| EDER-D-0248 | PASS | Thread exceptions are caught; judged by reading, not rerun |
| EDER-D-0257 | FAIL | D1-D8 were not each accepted: seven PARTIAL, D5 FAIL |
| EDER-D-0259 | PASS | PARTIAL superseded by the recorded PASS_SCOPED |
| EDER-D-0390 | PASS | Row relabelled; old label gone |
| EDER-D-0402 | PASS | P1 executed and recorded; wording is history |
| EDER-D-0435 | PASS | Audit result, SHA and closure document recorded |
| EDER-D-0509 | PASS | Status-owner note matches the roadmap |
| EDER-D-0515 | PASS | Status-owner note matches the roadmap |

**Counts:** 9 PASS, 2 FAIL, 0 NOT DETERMINABLE.

**FAIL rows needing a held-path change:** none. Both repairs are documentation or register changes only.

DONE: 9 PASS, 2 FAIL, 0 NOT DETERMINABLE

---

## Auditor message, group 3 (verbatim)

The auditor wrote no file and returned the receipts inline.

# EDER row audit receipts, group 3

| Field | Value |
| --- | --- |
| Date | 2026-12-23 |
| Audit SHA | `c153ffcd6dfe9a598ae2f860dc5200fa8ec85179` (`git rev-parse HEAD`, clean `git status --short`) |
| Audit tree | `D:/Projekty/intergrax/.claude/worktrees/agent-a26d09046dc20a520` |
| Group | 3 (11 rows) |
| Role | independent read-only auditor commissioned by the campaign orchestrator session |
| Statement | I edited no register file and no other repository file. I am not the applying session `local_c5060c4a-b621-4b84-8571-5809de57e900`. |

**Abbreviations**
- `M/` = `docs/project/maintainers/`
- `Q/` = `M/qualification/`
- `RM` = `M/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `REG` = `Q/enterprise_debt_register/register.jsonl`
- `V` = `Q/arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md`
- `R6` = `Q/arch_freeze_program/w6_audits/OPERATOR_DELEGATED_RULINGS_2026-12-17_W6.md`

**Common checks (all rows)**

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| C1 | Closing and evidence SHAs are in history | `git merge-base --is-ancestor <sha> c153ffcd6d` exits 0 for `3e1a49f3fe`, `604b20de79`, `bcb4452930`, `26e8fa20c6`, `43ae435243`, `00234f0a3b`, `60e71d74a0`, `622085aa2a` | OK |
| C2 | Authorizing ruling | `Q/enterprise_debt_register/OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md:153` lists all 11 rows as fixed (CLOSED, CLOSED_VERIFIED). None is an accepted residual, so each needs its closure condition met. | OK |
| C3 | W6 rulings are in force | `R6`, section "Ratification": the #2167 merge was automated and did not meet the record's own acceptance condition. The Operator ratified it in chat on 2026-12-18, and the rulings count from then. That section is the only difference from the file version `V` pinned (`git diff 43ae435243 HEAD`). | OK; the chat itself was not seen by me |

## EDER-D-0521
**Debt** (`REG:760`): the EBH-4 record header says BLOCKED and its final line says READY FOR AUDIT.
**Claim:** a non-author reads line 3 and confirms that the status owner note supersedes both.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Note at line 3 | `Q/EBH_4_COMMUNICATION_COMPOSITION_BYPASS_CERTIFICATION.md:3` names the roadmap row as owner, `[x] CLOSED` @ `33490b6aa0`. It says lines reading READY FOR AUDIT or BLOCKED are historical and superseded. | OK |
| 2 | Lines it must cover | BLOCKED at :12-17; READY FOR AUDIT at :447 and :1393. All are below line 3. | OK |
| 3 | Roadmap agrees | `RM:483` `[x] CLOSED` at the same SHA, which is an ancestor | OK |

**EDER-D-0521 receipt: PASS.** I read line 3 as a non-author, and the note supersedes both stale statuses and matches the roadmap.

## EDER-F-0037
**Debt** (`REG:37`): records of closed stages still show a pre-acceptance status.
**Claim:** the records carry a status owner note pointing to the roadmap (three records cited).

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Three cited records | Note at line 3 of `Q/GOV_X1_GOVERNANCE_AUTHORITY_BOUNDARY_RECERTIFICATION.md`, `Q/AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md` and the EBH-4 record | OK |
| 2 | Other two stages in the finding | Note at line 3 of `M/architecture/INT_CONFIG_REAL_X_EXISTING_CAPABILITY_CONFIGURATION_REALIZATION.md` and `M/architecture/S24_GAP_04_EXTERNAL_CONTRACT_SEMANTIC_COMPATIBILITY.md` | OK |
| 3 | Roadmap rows | `RM:463`, `:464`, `:472`, `:481`, `:483` match the notes | OK |

**EDER-F-0037 receipt: PASS.** All five records named in the finding carry the note; limit: the notes make no claim that independent audit records exist for those stages.

## EDER-F-0051
**Debt** (`REG:51`): the matrix lacks an evidence SHA for FRZ-TRC-11, and the P6 record names a module under the wrong directory.
**Claim:** the matrix and checklist cite the same SHA and existing paths.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Same SHA | `Q/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:80` and `Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:189` both cite `69d8b111e8d2f6717b75d866d3738a0106d00304`, an ancestor | OK |
| 2 | Paths exist | `Q/TRACE_X_P6_RESTART_RESUME_TERMINAL_CAUSALITY_CERTIFICATION.md:147` gives `intergrax/runtime/cancellation/resume_admission.py` and `intergrax/runtime/background_execution/reentry_admission.py`; both exist | OK |
| 3 | Residue | Matrix :390 still says the matrix lacks an evidence SHA for this row, though the same line gives the SHA | Stale text, not blocking |

**EDER-F-0051 receipt: PASS.** The SHAs agree and the paths exist; one stale remark remains at matrix line 390.

## EDER-F-0061
**Debt** (`REG:61`): the decision register contradicts the roadmap closure of EVOL-X and ENT-AUDIT-X.
**Claim:** the register states a disposition for each decision.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Rows 25-31 of `Q/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | OD-IC-01 COMPLETE. OD-EVOL-11, OD-EVOL-FORMAL and OD-ENT-00 SUPERSEDED by IIAC. OD-ENT-01 EXECUTED. OD-ENT-02 COMPENSATING, live enforcement not in place. OD-ENT-08 COMPLETE. | OK |
| 2 | Row 32 | OD-ARCH-FREEZE-01: no decision, OPEN. The finding itself expected this. | OK |

**EDER-F-0061 receipt: PASS.** Every decision has a stated disposition and none contradicts the EVOL-X or ENT-AUDIT-X closure.

## EDER-D-0202
**Debt** (`REG:441`): G-06, operator scoped acceptance with no external Protocol 03 audit in the repository.
**Claim:** `V` A2 and ruling R-W6-03-F03 record that no external Protocol 03 audit exists.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Cited verdict | No "Protocol 03" or "G-06" text anywhere in `V` | Citation not supported |
| 2 | Cited ruling | `R6:42` covers "the code-level criteria of TOOL-LIFE-X" only, not DIST-SCALE-X | Citation wrong |
| 3 | Condition: AFS-W6-03 records it | `Q/arch_freeze_program/afs_w6_03/AFS_W6_03_AUDIT_PACKAGE.md:14`: "CLOSED - OPERATOR SCOPED ACCEPTANCE, no external audit in repo (G-06)", "no (not independent)" | OK |
| 4 | Package is part of the W6-03 record | `V:5` pins it by sha256 `0551c529...`, equal to the file at the audit SHA | OK |
| 5 | Consistency | `Q/DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:12` and `RM:586` say the same | OK |

**EDER-D-0202 receipt: PASS.** The closure condition is met by the AFS-W6-03 audit package, line 14; the row's `closure_evidence` cites the wrong places and should be corrected.

## EDER-D-0203
**Debt** (`REG:442`): an independent exact-SHA audit was authorised at `1786a7fc`, but no result was found.
**Claim:** `V` A2 is an independent verdict on DIST-SCALE-X at an exact pin.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Verdict exists at an exact SHA | `V:238`, A2, pin `622085aa2a`: CLOSED at the narrowed scope of R-W6-03-DSX only | OK |
| 2 | Independence | Auditor session `local_11da1461-1388-444e-977b-5f04f703d652`, distinct roles stated (`V:19`) | OK as recorded |
| 3 | Scope limit accepted | `R6:58`, R-W6-03-DSX. Rows 3, 6, 7, 9 and 13 are inside, as SCOPED. Rows 1, 2, 4, 5, 8, 10, 11, 12 and 16 are NOT PROVEN and excluded, including WL-7 at any duration. | OK |
| 4 | Audited records unchanged | sha256 of the correction and reconciliation records equal the A2 pins | OK |

**EDER-D-0203 receipt: PASS.** The independent exact-SHA verdict exists, limited to the narrowed scope that R-W6-03-DSX accepts.

## EDER-D-0405
**Debt** (`REG:644`): an independent P5 audit is a precondition for QUAL-X-FINAL, and the row records none.
**Claim:** "QUAL-X-P5 row carries audit annotation (AUD-QUALX PASS_SCOPED) and states no audit record for the row alone; QUAL-X CLOSED at :583".
**Condition:** a linked independent G6 audit record of QUAL-X-P5, or an Operator exception that the AUD-QUALX replay stands in. The "Next" text must also be aligned to that record.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | P5 audit record linked | `RM:2269`: "no audit record is cited for this row alone" | Not met |
| 2 | Operator exception | None found in the W2-03 ruling, the W6 rulings, `Q/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`, the signature records or `Q/iiac_evidence`. OD-QUALX-ACCEPT accepts the QUAL-X parent closure, and OD-QUALXP0 covers P0; neither names P5. | Not met |
| 3 | Substance of the replay | `Q/iiac_evidence/QUAL-X/audit/AUD-QUALX/AUDIT_REPORT.md` ran the P5 manifest's module list at `d9ea0d6e87` (630 passed). It would support an exception, but nobody recorded one. | Context only |
| 4 | "Next" text | `RM:2269` marks it historical and points to the parent row, not to a P5 record or exception | Not aligned |
| 5 | Inventory | `Q/QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md:687` READY FOR AUDIT; `:731` "independent audit pending" | Contradicts closure |

The row returns to its prior state. Repair needs a held-path change: **no**. It needs an Operator exception or a P5 audit record, plus the roadmap wording.

**EDER-D-0405 receipt: FAIL.** The closure evidence itself admits that no P5 audit record exists, and I found no Operator exception that accepts the AUD-QUALX replay in its place.

## EDER-D-0441
**Debt** (`REG:680`): the carrier-count gate was re-pinned 819 to 831 after FINAL.
**Claim:** the reclassification test gives 19 passed, and the pin chain runs 819, 831, ..., 890.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Pin at the audit SHA | `tests/qualification/tenant_x/_replay_x_carrier_reconciliation.py`: 891, one more than the claim. `d00a209a9f` added the classified `KafkaEnvelope` carrier after the closing SHA. | OK |
| 2 | Chain classified | 891 discovered = 800 + 19 + 75 - 3; `replay_carrier_delta_violations` returns an empty list | OK |
| 3 | The 831 step | Commit `817d41db1b` re-pins 819 to 831. The current file no longer contains the number 831; its comment gives "Was 819" and an older sum. | OK, comment residue |
| 4 | Gate passes | `test_tenant_x_replay_carrier_reclassification.py`: 19 passed, exit 0, at the audit SHA | OK |
| 5 | Re-qualification carried | `M/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md:856-859`: AFS-W5-01 scope includes TENANT-X carrier reclassification | OK |

**EDER-D-0441 receipt: PASS.** At `c153ffcd6d` the whole pin chain is classified and the gate passes; the pin is now 891, not 890.

## EDER-D-0443
**Debt** (`REG:682`): the TOOL-LIFE-X re-audit was authorised, but no result is recorded in the row.
**Claim:** `V` A1 closes TOOL-LIFE-X, and AUD-TOOLLIFE2 closes F-01 and F-02.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Roadmap cites both re-audits | `RM:585` cites AUD-TOOLLIFE2 and ECS-S5-42 DS-3, both CONDITIONAL | OK |
| 2 | Later independent re-audit | `V` A1, pin `60e71d74a0`: CLOSED at the code-level criteria. The label differs from the condition's "PASS_SCOPED", but this is a scoped pass. | OK |
| 3 | F-01 and F-02 | `Q/iiac_evidence/TOOL-LIFE-X/audit/AUD-TOOLLIFE2/AUDIT_REPORT.md:116-117` CLOSED | OK |
| 4 | Limits stated by A1 | Not claimed: F-12, the L3/TL11 replay, stability under repetition, mutation testing | Named |

**EDER-D-0443 receipt: PASS.** The roadmap cites both conditional results, and a later independent re-audit closed the family at code-level scope.

## EDER-D-0444
**Debt** (`REG:683`): F-03, no external review artefact exists in the repository.
**Claim:** resolved by ruling R-W6-03-F03.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Ruling covers this item | `R6:42` accepts the W6-03 audit plus DS-3 as the independent review artifact for TOOL-LIFE-X code-level criteria. It also rules that a distinct AI auditor session satisfies RM@499 independence. | OK |
| 2 | Ruling in force | Ratified 2026-12-18 (C3) | OK |
| 3 | Applied by the auditor | `V` A1.1 marks F-03 "Resolved" | OK |

**EDER-D-0444 receipt: PASS.** The Operator ruling settles F-03 for this family; limit: there is still no human or third-party external review.

## EDER-D-0445
**Debt** (`REG:684`): F-04, exit criteria 7 and 8 were narrowed.
**Claim:** resolved by ruling R-W6-03-F04.

| # | Check | Finding | Result |
| --- | --- | --- | --- |
| 1 | Ruling covers this item | `R6:50` approves the narrowing of exit criteria 7 and 8 via OD-EC7 | OK |
| 2 | Ruling in force | Ratified 2026-12-18 (C3) | OK |
| 3 | Record unchanged | `Q/TOOL_LIFE_X_R4_OD_EC7_RECORD.md` sha256 `ff824176...` equals the A1 pin | OK |
| 4 | Limit | That record says it is "Not equivalent to EC8/24 recovery PASS" | Named |

**EDER-D-0445 receipt: PASS.** The Operator ruled on the narrowing of both criteria; limit: EC8 / scenario 24 recovery is not proven by this record.

# Summary

| Row | Verdict | Reason |
| --- | --- | --- |
| EDER-D-0521 | PASS | Line 3 note supersedes both stale statuses |
| EDER-F-0037 | PASS | All five records carry the note |
| EDER-F-0051 | PASS | Same SHA, paths exist; stale remark at matrix :390 |
| EDER-F-0061 | PASS | Every decision has a disposition |
| EDER-D-0202 | PASS | Condition met by the W6-03 package; cited evidence is wrong |
| EDER-D-0203 | PASS | Independent verdict exists, at the accepted narrowed scope |
| EDER-D-0405 | FAIL | No P5 audit record and no Operator exception found |
| EDER-D-0441 | PASS | Chain classified, gate 19 passed; pin now 891 |
| EDER-D-0443 | PASS | Later independent re-audit closed it at code-level scope |
| EDER-D-0444 | PASS | F-03 settled by ratified ruling |
| EDER-D-0445 | PASS | F-04 settled by ratified ruling |

**Counts:** 10 PASS, 1 FAIL, 0 NOT DETERMINABLE.

**FAIL rows needing a held-path change:** none.

**For your attention**
- **EDER-D-0202 is a judgement call.** I passed it because the condition is met, although neither cited source supports it. If you hold closures strictly to their cited evidence, treat it as FAIL until the citation is fixed.
- **Test runs deviated from the brief.** I made four pytest invocations of the one carrier gate file, against a limit of three. The first three stopped on configuration errors before running any test. I called the interpreter directly instead of `uv run`, with bytecode and cache writing off. The passing run also overrode the project's `addopts`. The tree was clean at the last status check.

DONE: 10 PASS, 1 FAIL, 0 NOT DETERMINABLE
