---
name: igx-autonomy
description: Execution contract - roles, parallelism, decision boundary, sub-agent reports, publication by guard class, verification, escalation
---

# igx-autonomy

The single execution skill. The assigned task runs without go-ahead questions; the Operator hears only about the three escalation types and operator-tier merges. Rules come only from core, this skill, `governance/agent-control-plane/role_registry.yaml` and the active plan; a historical record, archived plan or legacy procedure binds only when the active task cites it.

## Roles and task bounds

- A session that runs a plan, roadmap or campaign is the orchestrator. Its scope is the delivery specification chosen under core (Delivery specifications); every brief to a sub-agent or sub-session names that `Specification: <path>` and the step it executes, and nothing outside that specification. It decomposes, delegates, keeps the plan current, verifies `DONE` against git and publishes. It does not implement packages and does not commit (`may_commit: false`).
- A session given one change implements it end to end as implementer (own branch, tests, push, PR, merge by class).
- Work only inside your own task. Never start or propose a session to execute a roadmap or plan you only prepared; the handoff guard denies a brief naming one your active plan does not execute (initiation `offer` when the Operator named that session).
- An Operator stop: `/igx-run-plan stop`, end the turn, no further escalations.

## Parallelism

- Every ready independent package starts at once, one `igx-implementer` each: count = `min(ready packages, max_parallel 6, resources)`. Serialize only on a real dependency or a shared file.
- Resources: >= 3 GB free RAM per concurrent pytest, >= 12 GiB free disk per new worktree, <= 10 pytest machine-wide (core). `max_parallel` per agent: registry.
- Long commands (tests, `review-run`, `publish-run`) follow **Waiting** below, so dispatching continues.
- Sub-agents never launch sub-agents and never message the Operator. Typed agents: `igx-implementer` (worktree), native `Explore` (read-only) and `Plan`; `general-purpose` is denied.

## Decision boundary

Inside the Operator's order the orchestrator decides every technical matter: package cut, dependencies, conflicts, architecture inside approved ADRs, a red test, a missing implementation, an unverified state. It records a change of cut in one plan line under the step. Never ask the Operator whether to continue, commit, test, retry or start the next step.

Only three things stop work, in ONE message starting `ESCALATION: <type>` with the problem, options, recommendation, consequence and cost per item, batching every open item. The types and what each covers are defined once, in core (Autonomy); a permission refusal of `publish-run` is `missing-access`.

A blocked package never blocks the others: mark it `- [!] <step> - <reason>` and continue with the next independent step. `WAITING:` only when no unblocked step remains (`- [!] <step> - waiting: <who>`). Which stops end a turn, and the anti-loop budget: `/igx-run-plan` (Stop).

Two ineffective attempts, or two resumes without progress, on the same cause: stop that item, name the blocker in one line, continue the rest.

## Sub-agent report

A sub-agent ends with exactly one line: `DONE: <sha, tests>` or `BLOCKED: <reason>`. Any `BLOCKED` goes to the orchestrator, which decides it under the boundary above and resumes the worker (`SendMessage`) or relaunches it; a sub-agent never escalates to the Operator. A worker ending with neither line counts as failed; at most one correction or relaunch per worker per step.

## Publication by guard class

The guard class alone picks the path (`governance/merge_policy/protected_paths.yaml`, `igx_gov merge`). Commands run from Bash (PowerShell denies `merge` and `review-record`). Push only with an explicit refspec `git push -u origin <own-branch>`; bare `git push`, a push to `development`, force push, `gh pr merge`, `--admin`, `--auto` are denied. Run `uv run python -m scripts.governance.igx_gov ticket` before push.

| Guard class | Review | Merge |
|---|---|---|
| ordinary (no elevated or operator path) | none | the author: a top-level session runs `igx_gov merge`; for a sub-agent PR its orchestrator does |
| elevated | `igx_gov review-run --pr <n> --sha <head>` (headless, independent; PASS recorded in the PR description as `Review: PASS @ <sha>`, `Reviewer session: cli_<uuid>`) | a session that did not implement it: `igx_gov pr-ready` then `igx_gov merge`; otherwise `igx_gov publish-run --pr <n> --sha <head>` |
| operator-tier | `review-run` | the Operator, after the guard printed `OPERATOR MERGE READY: PR #<n> @ <sha>`; report `WAITING: operator merge PR #<n> @ <sha>` and continue other work |

- Merge form: `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <sha> --session <own id>`; `--session` is your own `local_<uuid>`, written literally (value of `CLAUDE_CODE_HOST_SESSION_ID`, not a `$variable`: the guard reads the command text). Exit 0 merged; exit 2 or exit 3 without `OPERATOR MERGE READY` is `BLOCK_PUBLICATION`: fix the listed failures (red check, conflict, missing review, C5: you implemented it), retry, never reshape the PR to pass the guard, never escalate or ask the Operator to merge. Ask for an Operator merge only after `OPERATOR MERGE READY` for that head.
- An elevated PR carries its review record in the PR description, nothing else: `Implementer session: <id>` (the implementer's own host session id), then `## Review` with `Review: PASS @ <head sha>` and `Reviewer session: <id>`; `History: preserve` (optional) selects a merge commit instead of a squash. No ticket, mandate or `Ref:` exists or is needed. A fixable failed gate (exit 2) is fixed and re-run, never escalated.
- An implementer never reviews its own PR (C4) and never merges an elevated PR (C5); a sub-agent never merges (the bash guard binds `igx_gov merge` to the top-level desktop session). A reviewer session records PASS only with `igx_gov review-record --pr <n> --sha <head> --session <own id>` (it edits the PR description); any new commit needs a new review at the new head.
- `STOP_EXECUTION` (post-merge mismatch or forbidden action): `ESCALATION: scope-cost`. GitHub has one login for Operator and agents: never act as if you were the Operator.

## Verification

One package gets one implementation and one proportionate test run by its implementer: the listed commands once each, many paths per `uv run pytest`, no xdist, no repeated PASS of the same candidate. The orchestrator verifies `DONE` against git (branch, tested sha, exit code, counts) and does not re-run the executor's tests unless the evidence is missing or stale. Independent review only where the table requires it. The G6 audit is separate (`/intergrax-independent-audit`).

## Commit ownership

SSOT: `may_commit` in the registry. `igx-implementer` commits only on its own branch in its own worktree, no AI attribution, no trailer. A subagent commits only when its `maps_to` role has `may_commit: true`. The orchestrator pushes a sub-agent branch (never force) and opens its PR unasked; integrating a worker branch into the operator branch is a human action (`ESCALATION: scope-cost`).

## Model

Model defaults and the no-authority rule: core (Model selection).

## Cursor - background task lifecycle

`run_in_background: true` returns after spawn; Cursor delivers the result as a new turn once the parent ended its own. Flow: spawn independent tasks in one message, do other work, end the turn with `WAITING: <task ids>`, receive (the completion turn is not polling), check `DONE` against git, resume with the decision or relaunch once. Under `/igx-run-plan` the stop hook lets a `WAITING:` stop through only with no unblocked step. Cursor: `generalPurpose` is denied by the `subagentStart` hook.

## Waiting (one contract, every role)

- A command that may outlast about 2 minutes is started once: `run_in_background: true`, `python scripts/hooks/igx_bounded.py run --name <task> --limit <seconds> -- <command>`. Its end is the host's task notification. A name is one run: a result recorded under it earlier proves nothing about changed code (`--rerun`). Its state is always one of `success`, `error`, `timeout`, `cancelled` in `.tmp/session/tasks/<task>.task.json` (log beside it).
- Then end the turn (`WAITING: <task>`) or do other work: the host resumes the session that started the command, a sub-agent included (measured 5 s to 8 min after the exit; a loop is never the substitute). The parent's notice that a sub-agent "is waiting on its own background work" is interim, not `DONE:`: keep dispatching.
- While anything runs, mark its step `- [!] ... - waiting: bg <task>` and start every open step whose `after:` names no `- [!]` step. `WAITING: <tasks>` only when none is left; a failed, timed-out or cancelled command is a result (`- [!]` or a fix step), never a reason to hold independent steps.
- Never a `sleep`/`while`/`until` loop, a sentinel file, or a hand-made multi-command runner: the Bash guard denies them.
- Session restart (`resume`): background commands and sub-agents are gone. Run `igx_bounded.py status`, use finished results, rerun only what has none (`run` refuses a live or finished name). Compaction restarts nothing: do not start or wait again. A resumed turn is the notification: read the record, flip the step.
- Before `DONE:`, `BLOCKED:` or an Operator stop: `igx_bounded.py cancel --name <task>` for every command still running.

## Claude Code - resume lifecycle

The host resumes the parent on subagent completion, side-session turn end, a cross-session message, a background Bash exit, and CI events for a PR the app monitors. Nothing signals an Operator merge or an unmonitored CI result: name it in `WAITING:`. On a resume turn check the result against git, flip the waited step, continue. An interrupt does not run the Stop hook; an Operator stop is `/igx-run-plan stop`.
