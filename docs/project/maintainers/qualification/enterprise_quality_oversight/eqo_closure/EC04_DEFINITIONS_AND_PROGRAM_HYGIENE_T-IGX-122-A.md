# EC04 R15-R18/R20 definitions and EC program hygiene (T-IGX-122-A)

Snapshot SHA: `3f24b7bdbba173e84004735a81b23fd6ae892cbd` (tree `2e79c9ba4c8f0b11914236ec1f3202d91f1d53f2`), 2026-12-04. This record attests no gate and closes no roadmap row.

## 1. EC04 requirement definitions (EC-P-17)

Source: the EC-ACCELERATION-04 "strict contract recovery" Operator prompt of 2026-11-28, kept only in a local Cursor transcript outside the repository (session `4cf3956d-bdb5-4c0f-9168-0209d0f1b438`, SHA-256 of the first transcript line `4a7c6505fad774e1639836e30acb5c7b5a3f5c4e4ac45af524ed9810da954415`). A 2026-11-29 prompt (session `3a6fa30d-dbbb-4805-a060-a773a5053122`) repeats the same titles and forbids changing the meaning of the IDs. The original text is Polish; below is an English rendering.

| ID | Title | Source named by the prompt | Acceptance oracle | Disposition |
|----|-------|----------------------------|-------------------|-------------|
| EC04-R15 | Risk-based evidence reuse | `EQO_INTEGRATED_REQUALIFICATION_PLAN.md`, IGX-SDD evidence reuse contract | Every reused evidence item is marked REUSED, INVALIDATED, REEXECUTED or REVALIDATION_REQUIRED. REUSED needs matching oracle identity, code, dependencies, configuration, environment, test inputs, provenance and qualification policy; doubt means revalidation. | NOT_RUN |
| EC04-R16 | Campaign C qualification | EQO Campaign C canonical plan | 18/18 certification layers accounted; real change-impact classification; authorized targeted replays executed; FULL_REQUAL_REQUIRED kept where required; formal PT-Q gates stay with their owner. | NOT_RUN |
| EC04-R17 | W2/W3 closure readiness | Canonical WBS and B-1 plan | 13 W2 tasks, 12 W3 workstreams, 51 B-1 findings; DES/EXE/EVD/DIS/AUD/COR/DRV/CLS; real evidence or an exact blocker per item; acceptance artifacts meet the literal criteria. | NOT_RUN |
| EC04-R18 | Canonical roadmap accounting | `EQO_MASTER_COMPLETION_WBS.json` | Exactly 151 task IDs; exact dependencies; C01-C25 matrix; no fictitious status promotion; changes against the previous checkpoint accounted. | NOT_RUN |
| EC04-R20 | Evidence and delivery measurements | IGX-SDD EVC/DMC | One consolidated report with all 20 requirement results, real gate results, residuals, measurement sources and complete `delivery_metrics`; missing measurements stay explicitly UNAVAILABLE. | UNSUBSTANTIATED |

R20: the delta-01 PASS comes from a requirement matrix that `ARCHITECTURE_RECOVERY_PACKAGE_0.json` (AUD-EC04-07) marks invalidated, and a 2026-11-29 prompt states R20 is not PASS without a DMC and a correct requirement matrix. The PASS is not carried.

The "R01-R18" mention in `PLAN_T-IGX-099-A.md` is not shown to use this numbering; no mapping is claimed.

## 2. SCHED-01 independent audit commission (EC-P-19)

Run by: a new Operator-started chat, role `independent-quality-auditor` (`agent-env/rules/intergrax-independent-audit.md`), which neither implemented, tested, reviewed nor orchestrated SCHED-01.

Subject: roadmap row HARNESS-RESIDUAL / SCHED-01; record `docs/project/maintainers/qualification/HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md`; evidence pin `433ff5fb97262c4bad84ea2a4173dc3711d7aa08` (ancestor of the snapshot SHA).

**Audit target is the snapshot SHA, not the pin: the product surface changed after the pin.** `git diff --stat 433ff5fb9..3f24b7bdb` over `intergrax/runtime/long_running/{models,scheduled_resume,scheduler,scheduler_claim,store}.py`, `intergrax/runtime/execution/host_task.py` and `intergrax/runtime/task/task.py` shows 7 files, +782/-422 (includes mechanical formatting). Commits: `89f7f0fe9`, `2fbd21617`, `7c72873bb`, `584c84168`, `ce6fbf67c`, `f01721ac6`, `52f35a41f`, `88d72cd72`, `6a8252548`, `0413a3f68`, `71562caa9`, `272f0af9c`. `tests/qualification/sched_01` changed too (`0413a3f68`, `91d8cd051`). An earlier campaign note of "no drift" checked `intergrax/runtime/scheduling`, a path that does not exist.

Scope:
1. Replay gates SCHED-Q1..Q15 (`tests/qualification/sched_01`) on a detached worktree at the snapshot SHA; report real exit codes per gate.
2. Review the post-pin commits above against: one-shot delayed resume; durable WHEN-to-resume only; execution only through `HostTaskExecutionPort`.
3. Negative controls: duplicate resume, lease/fencing loss, recovery after restart, idempotency.
4. Derive the product path list independently; the list above comes from the imports of the qualification tests and may be incomplete.

Output: auditor-owned record with verdict PASS / FAIL / PASS-SCOPED, exact SHA and tree, findings. No global FRZ PASS. Roadmap change only after the verdict.

## 3. Closed-row sweep, roadmap lines 388-553 (EC-P-22)

Method: every table row containing `CLOSED` in the range; every hex commit reference in it tested with `git merge-base --is-ancestor` against the snapshot SHA.

- 129 rows, 242 commit references: all exist and are ancestors. No contradiction found by this check.
- 16 rows cite no commit; this check cannot verify them.
- Weaker than plain CLOSED, not to be used as unqualified predecessors: TRACE-X child rows at :451 and :460 (open residual, no independent verdict at the row SHA), superseded rows at :462-:463, and the mixed history row at :448.
- Not checked: audit records behind each row; EQO wave manifests beyond a search (no SCHED-01 or TRACE-X mention in the execution checkpoint or wave 14 manifest). UNKNOWN U10 stays open.

## 4. External gate snapshot, one read at 2026-12-04T17:39+01:00 (EC-P-21)

| Gate | Observed | Owner |
|------|----------|-------|
| EVOL-X A-11 (T-IGX-101-A) | ticket lifecycle `plan_approved`; no completed green regression-gate run among the 6 latest `development` runs read (pending, in progress or cancelled) | EVOL-X roadmap; re-confirm on the acceptance SHA |
| ARCH-FREEZE (:549) | open, `FINAL / MANDATORY` | Arch-Freeze roadmap |
| TRACE-X residuals (:451, :460) | `READY FOR AUDIT`, no independent verdict at the row SHAs (`5f348257e`, `fcfd59e37`) | recommended: the Operator as accountable owner (author of both commits); close through an independent audit commission, no EC implementation task (decision D-S7-2) |
