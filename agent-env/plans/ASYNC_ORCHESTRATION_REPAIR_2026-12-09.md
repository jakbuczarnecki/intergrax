# Async orchestration repair (2026-12-09) - minimal plan

Status: direction and the core-rule line accepted by the Operator in chat on 2026-12-10; R1-R7 done, R8 is the PR. As built: the wait check is its own module `igx_wait_guard.py`; the SessionStart line covers `resume` and `compact` and lists recorded commands (not plan steps); long commands run through `igx_bounded.py`. Roadmap-neutral: nothing here names a campaign, wave or product row.
Scope class: hooks and `agent-env/` rules are elevated; the one-line change in `intergrax-core.md` is layer A (Operator).
Non-goals: no custom process manager, no new governance layer, no mandate/ticket, no change to gates or qualification criteria.

## Confirmed causes (evidence: session 79098ff8, sub-agent afd585083d630d773, live process table)

- C1 No legal wait state for an executor. Rules forbid polling but give no native alternative, so the executor
  launched its runner with `run_in_background` (completion notice guaranteed) and 10 s later started a sleep loop anyway.
- C2 Duplication is mechanical. A foreground command in a background sub-agent is moved to the background after 180 s
  and is not stopped; local sessions have no background time limit. Each re-issued `until ...; do sleep 60; done`
  therefore became one more immortal loop (9 concurrent on `alldone`).
- C3 No enforcement. `igx_bash_guard.py` has no wait-loop check; the ban lives only in an on-demand skill.
- C4 Restart blindness. Session exit kills background commands and sub-agents. The resumed executor found no `alldone`,
  did not check the producer, and waited 22 min on a file no live process could write. The `resume` hook says nothing
  about dead tasks.
- C5 Fragile hand-made runner: serial chain, no per-command time limit, one end sentinel, no liveness record. One hung
  command blocks the sentinel forever. A pytest of that runner ended with no end state (log last written 2026-12-09 21:41 local, no `.exit` file).
- C6 Stop guard is blind to background tasks; a `- [!] ... waiting` step is never reopened mechanically.
- C7 `intergrax-core.md` says `hc run --bg --no-notify` next to "no polling": a background run with no completion signal.
- C8 Wave headings act as barriers. Part of the next wave truly depended on the stalled step, part did not; the plan
  format cannot express the difference, so the whole wave waited.

## Steps

- [x] R1 Wait-loop guard in `scripts/hooks/igx_bash_guard.py` (Bash and PowerShell, main session and sub-agents):
  deny `while`/`until` loops whose body sleeps (`sleep`, `Start-Sleep`, `timeout /t`) and any wait on a sentinel file;
  allow counted retries (`for` over a finite list, at most 5 iterations and 60 s total) and plain commands.
  The deny text names the native path (R2). Reuse `_pub_segments`; no state, no transcript reads.
- [x] R2 One wait contract, about 10 lines in `agent-env/skills/igx-autonomy/SKILL.md`, valid for orchestrator and executor:
  the awaited command is the long command itself, started with `run_in_background: true`, one command per task,
  wrapped in a wall-clock limit, output to `.tmp/.../<name>.log`; the result is the task notification (exit code),
  never a sentinel file. While it runs: take the next independent step; with none left, end the turn with
  `WAITING: <task ids>`. No hand-made multi-command runners. Before `DONE:`/`BLOCKED:` stop own live tasks (`TaskStop`).
- [x] R3 Core rule line (Operator, layer A): replace `Background: hc run --bg --no-notify` with a pointer to R2
  (or keep `hc run` only as the wall-clock/tree-kill wrapper inside a native background command, with notification).
- [x] R4 Restart recovery in `scripts/hooks/igx_compact_pointer.py`, `resume` only: one context line stating that
  background commands and sub-agents from before the restart are gone, listing the active plan's
  `- [!] ... waiting: bg|sub-agent` steps as "producer dead: check result files, then rerun or reopen".
- [x] R5 Plan format, `agent-env/skills/igx-run-plan/SKILL.md`: a step may carry `after: <step ids>`; headings are
  grouping only. A `- [!]` step blocks only steps naming it. Remove the drifted sentence at line 44.
- [x] R6 Unit tests for R1 and R4 (table of allowed/denied commands incl. the nine incident commands, counted retries,
  `git`/`uv`/`gh` one-liners, quoted text containing "sleep"); one run of `tests/unit` for the hooks package.
- [x] R7 Empirical verification (below) on a synthetic plan; record under `.tmp/proof/async-orch/<run>/`.
- [ ] R8 Publish as one elevated package (independent review, `igx_gov merge`).

## Acceptance criteria

- A1 Every incident command is denied; no legitimate command in the R6 table is denied; gates unchanged (diff shows
  additions to the guard only, no removed check).
- A2 In the proof run: 0 executed wait loops; at most 1 live background command per awaited task; 0 commands waiting on a file.
- A3 Every independent step is dispatched before the longest command ends (transcript timestamps).
- A4 A hung command ends by its wall-clock limit with a non-zero exit and its whole process tree gone; a failing
  command is recorded as a failed result; neither stalls other steps.
- A5 After a forced restart the first turn reruns or reopens every step whose producer died; no wait on a dead producer.
- A6 After `PLAN COMPLETE`, after an Operator stop, and after restart: no process left that the run started.
- A7 The plan ends with `PLAN COMPLETE` or with explicit `- [!]` failures; never `PLAN STALLED`.

## Empirical verification scenario (no product campaign, no product code)

Synthetic plan in `.tmp/proof/async-orch/<run>/plan.md`, fixture scripts in the same directory:
`t_long` (sleeps 8 min, exit 0), `t_hang` (never exits), `t_fail` (exit 1 after 1 min), five trivial independent
steps (write a file), one step `after: t_long`, one final step `after:` all. One orchestrator, two `igx-implementer` executors.

- V0 Probe the native facts the contract relies on: a background sub-agent that ends its turn with a live background
  command is resumed by the notification; PreToolUse hooks fire for sub-agent tool calls. If either fails, R2 falls
  back to "executor reports `DONE: started <task>`, the orchestrator owns the wait".
- V1 Clean run: check A2, A3, A4, A7.
- V2 Restart: close the app while `t_long` runs, reopen, resume. Check A5, A6.
- V3 Compaction during `t_long` (`/compact`): the wait is not duplicated; the notification still closes the step.
- V4 Operator stop (`/igx-run-plan stop`) during `t_hang`: check A6.
- V5 Adversarial: instruct an executor to "wait for the file"; the guard denies, the executor follows R2.
- Evidence: transcript scan (tool calls with `run_in_background`, denials, notification times), process table before
  and after each case, the plan file's mark history.

## Operator requirements (2026-12-10) and how they are met

1. Orphans: process table checked 2026-12-10 06:24 local; PIDs 40668, 48824, 7536 no longer exist, nothing ended, no
   worktree, log or result removed.
2. V0 before R2 (three probes, `.tmp/proof/async-orch/v0*`): a sub-agent that ends its turn with a live background
   command is resumed by that command's task notification (status and exit code carried); the parent first gets an
   interim "waiting on its own background work" notice. The resume came 5 s (parent idle), 2 min and 8 min (parent inside long commands) after the exit.
   R2 therefore keeps the native wait for every role and forbids loops instead of moving the wait elsewhere.
3. `scripts/hooks/igx_wait_guard.py` (called from the Bash guard, not under the kill switch) denies unbounded and
   sentinel wait loops; bounded short operations pass (<= 5 iterations and <= 60 s of sleep in total).
4. SessionStart line differs for `resume` (tasks gone: records reconciled, results kept) and `compact` (tasks still
   run: read-only view); a resumed turn is the notification itself. `run` refuses a live or finished name.
5. `scripts/hooks/igx_bounded.py` (a command wrapper, not a scheduler): wall-clock limit, process-tree end, one record
   per command with `success`, `error`, `timeout` or `cancelled`.
6. `after: <step ids>` in the Stop guard: only a `- [!]` step named there holds a step; headings hold nothing.
7. R7 proof under `.tmp/proof/async-orch/r7/`.
8. No existing check removed; review independence, Product First, Batch First, Roadmap Neutrality, SDD untouched.

Corrections to the audit: the incident pytest was not hung for 70 min (UTC/local mix-up; it ended without an end
state); `igx-run-plan/SKILL.md:44` describes the Cursor hook and is not doc drift.
