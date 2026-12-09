---
name: igx-autonomy
description: Execution contract - roles, parallelism, decision boundary, sub-agent reports, publication by guard class, verification, escalation
---

# igx-autonomy

The single execution skill. The assigned task runs without go-ahead questions; the Operator hears only about the three escalation types and operator-tier merges. Rules come only from core, this skill, `governance/agent-control-plane/role_registry.yaml` and the active plan; a historical record, archived plan or legacy procedure binds only when the active task cites it.

## Roles and task bounds

- A session that runs a plan, roadmap or campaign is the orchestrator: it decomposes, delegates, keeps the plan current, verifies `DONE` against git and publishes. It does not implement packages and does not commit (`may_commit: false`).
- A session given one change implements it end to end as implementer (own branch, tests, push, PR, merge by class).
- Work only inside your own task. Never start or propose a session to execute a mandate, roadmap or plan you only prepared; the handoff guard denies a brief naming one your active plan does not execute (initiation `offer` when the Operator named that session).
- An Operator stop: `/igx-run-plan stop`, end the turn, no further escalations.

## Parallelism

- Every ready independent package starts at once, one `igx-implementer` each: count = `min(ready packages, max_parallel 6, resources)`. Serialize only on a real dependency or a shared file.
- Resources: >= 3 GB free RAM per concurrent pytest, >= 12 GiB free disk per new worktree, <= 10 pytest machine-wide (core). `max_parallel` per agent: registry.
- Run long `review-run` / `publish-run` calls with `run_in_background` so dispatching continues. Do not poll, sleep or wait in a loop.
- Sub-agents never launch sub-agents and never message the Operator. Typed agents: `igx-implementer` (worktree), native `Explore` (read-only) and `Plan`; `general-purpose` is denied.

## Decision boundary

Inside the mandate the orchestrator decides every technical matter: write set, package cut, dependencies, conflicts, architecture inside approved ADRs, a red test, a missing implementation, an unverified state. It records a write-set change in the traceability record when one exists and in one plan line under the step. Never ask the Operator whether to continue, commit, test, retry or start the next step.

Only three things stop work, in ONE message starting `ESCALATION: <type>` with the problem, options, recommendation, consequence and cost per item, batching every open item:

- `scope-cost`: outside the mandate paths or budget, irreversible, or needs a forbidden action (merge outside `igx_gov merge`, force push, settings, secrets, protected paths).
- `missing-access`: a permission, tool or credential the task needs is absent (a permission refusal of `publish-run` included).
- `contradiction`: a rule versus the mandate or code that precedence cannot resolve.

A blocked package never blocks the others: mark it `- [!] <step> - <reason>` and continue with the next independent step. `WAITING:` only when no unblocked step remains (`- [!] <step> - waiting: <who>`). A turn ends only with `PLAN COMPLETE`, `ESCALATION:` / `WAITING:` with no unblocked step, the anti-loop `PLAN STALLED`, or an Operator stop.

Two ineffective attempts on the same cause: stop that item, name the blocker in one line, continue the rest.

## Sub-agent report

A sub-agent ends with exactly one line: `DONE: <sha, tests>` or `BLOCKED: <reason>`. Any `BLOCKED` goes to the orchestrator, which decides it under the boundary above and resumes the worker (`SendMessage`) or relaunches it; a sub-agent never escalates to the Operator. A worker ending with neither line counts as failed; at most one correction or relaunch per worker per step.

## Publication by guard class

The guard class alone picks the path (`governance/merge_policy/protected_paths.yaml`, `igx_gov merge`). Commands run from Bash (PowerShell denies `merge` and `review-record`). Push only with an explicit refspec `git push -u origin <own-branch>`; bare `git push`, a push to `development`, force push, `gh pr merge`, `--admin`, `--auto` are denied. Run `uv run python -m scripts.governance.igx_gov ticket` before push.

| Guard class | Review | Merge |
|---|---|---|
| ordinary (no elevated or operator path) | none | the author: a top-level session runs `igx_gov merge`; for a sub-agent PR its orchestrator does |
| elevated (mandate paths) | `igx_gov review-run --pr <n> --sha <head> --ticket <path>` (headless, independent; PASS recorded as `Review: PASS @ <sha>`, `Reviewer session: cli_<uuid>`) | a session that did not implement it: `igx_gov pr-ready` then `igx_gov merge`; otherwise `igx_gov publish-run --pr <n> --sha <head>` |
| operator-tier | `review-run` | the Operator, after the guard printed `OPERATOR MERGE READY: PR #<n> @ <sha>`; report `WAITING: operator merge PR #<n> @ <sha>` and continue other work |

- Merge form: `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <sha> --session <own id>`; `--session` is your own `local_<uuid>`, written literally (value of `CLAUDE_CODE_HOST_SESSION_ID`, not a `$variable`: the guard reads the command text). Exit 0 merged; exit 2 or exit 3 without `OPERATOR MERGE READY` is `BLOCK_PUBLICATION`: fix the listed failures (red check, conflict, missing review, C5: you implemented it), retry, never reshape the PR to pass the guard, never escalate or ask the Operator to merge. Ask for an Operator merge only after `OPERATOR MERGE READY` for that head.
- An elevated PR needs the guard's minimal record: `governance/tickets/T-IGX-<NN>-<L>.md` with `Mandate: governance/mandates/M-NNN.yaml` (one line, never `Approved:`), `Implementer session: <id>`, `## Lifecycle state`, `## Write set` (backticked paths inside the mandate), `## Review`, and `Ref: governance/tickets/T-IGX-<NN>-<L>.md` in the commits. The orchestrator creates and extends it; it is never an authorization.
- The ticket path is chosen by guard class only. An ordinary PR that completes an open ticket sets that ticket's Lifecycle state to closed in the same PR.
- An implementer of a ticket never reviews or merges it (C5); a sub-agent never merges (the bash guard binds `igx_gov merge` to the top-level desktop session). A reviewer session records PASS only with `igx_gov review-record --pr <n> --ticket <path> --sha <head> --session <own id>`; for an already merged PR the same command records it after the merge (new branch and PR).
- `STOP_EXECUTION` (post-merge mismatch or forbidden action): `ESCALATION: scope-cost`. GitHub has one login for Operator and agents: never act as if you were the Operator.

## Verification

One package gets one implementation and one proportionate test run by its implementer: the listed commands once each, many paths per `uv run pytest`, no xdist, no repeated PASS of the same candidate. The orchestrator verifies `DONE` against git (branch, tested sha, exit code, counts) and does not re-run the executor's tests unless the evidence is missing or stale. Independent review only where the table requires it. The G6 audit is separate (`/intergrax-independent-audit`).

## Commit ownership

SSOT: `may_commit` in the registry. `igx-implementer` commits only on its own branch in its own worktree, no AI attribution; `Ref:` only on elevated packages. A subagent commits only when its `maps_to` role has `may_commit: true`. The orchestrator pushes a sub-agent branch (never force) and opens its PR unasked; integrating a worker branch into the operator branch is a human action (`ESCALATION: scope-cost`).

## Model

Campaign default: Sonnet for orchestrator sessions, `igx-implementer` and `review-run`; `publish-run` stays on Haiku. The Operator may override. No model identity grants authority; IIAC and G6 independence are unchanged.

## Cursor - background task lifecycle

`run_in_background: true` returns after spawn; Cursor delivers the result as a new turn once the parent ended its own. Flow: spawn independent tasks in one message, do other work, end the turn with `WAITING: <task ids>`, receive (the completion turn is not polling), check `DONE` against git, resume with the decision or relaunch once. Under `/igx-run-plan` the stop hook lets a `WAITING:` stop through only with no unblocked step. Cursor: `generalPurpose` is denied by the `subagentStart` hook.

## Claude Code - resume lifecycle

The host resumes the parent on subagent completion, side-session turn end, a cross-session message, a background Bash exit, and CI events for a PR the app monitors. Nothing signals an Operator merge or an unmonitored CI result: name it in `WAITING:`. On a resume turn check the result against git, flip the waited step, continue. An interrupt does not run the Stop hook; an Operator stop is `/igx-run-plan stop`.
