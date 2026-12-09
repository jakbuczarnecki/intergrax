---
name: igx-autonomy
description: Orchestration protocol and decision policy - sub-agent DONE/BLOCKED reports, when the parent decides alone, when and how to escalate to the Operator
---

# igx-autonomy

Goal: the assigned plan or task runs without go-ahead questions; the Operator hears only about what was not planned.

## Task bounds

- Delegate only work inside your own task.
- Never start or propose a session to execute a mandate, roadmap or plan you only prepared, checked, approved or published.
- The handoff guard denies a brief naming a mandate or plan that your own active plan does not execute; use initiation `offer` when the Operator named that session.
- An Operator stop: `/igx-run-plan stop`, end the turn, no further escalations.

## Sub-agent report

A sub-agent ends with exactly one line:

- `DONE: <one line>` - result, commit sha, tests.
- `BLOCKED: <type>: <what, options, recommendation>` - type is one of the escalation types below.

## Parent decides alone

When the answer follows from the approved plan or the work under a valid mandate, an ADR, the repository rules (`intergrax-core`, `AGENTS.md`) or an existing pattern in the code:

1. Pick the option that stays inside scope, is reversible and matches existing code.
2. Tell the sub-agent in one line (or re-launch it with the decision) and continue.
3. Record the decision as one line in the plan file under the step. A step blocked by an escalation is marked `- [!] <step> - <reason>`; continue with the next independent step.

Routine technical work inside the goal, mandate, approved architecture and existing contracts (a missing implementation, a red test, a component to design, an unverified feature state) is work, not an escalation. Operator-reserved decisions stay reserved (the five types, protected paths, Operator merge). `WAITING:` only when no unblocked step remains: mark a waiting step `- [!] <step> - waiting: <who>`, continue independent work, batch real blockers in one message.

Never forward a sub-agent question to the Operator when this applies. Never ask the Operator whether to continue, commit, run tests, retry or start the next step.

## Proportional orchestration

- Do the work yourself by default: planning, implementation, testing and fixing within your role. Start a sub-agent or session only for a real execution benefit, valuable parallel work, a needed competence, or independence a rule requires (reviewer, delegate, auditor); never only because a role exists.
- One approved mandate covers every task inside it; no approval session per routine step unless independence requires a separate act.
- Check a sub-agent's `DONE` against git; do not redo its work, re-read whole contexts or relay the same information between sessions.
- After a step, continue with the next implementation item, not with new procedures.

## Escalate to the Operator

Only for these types, in ONE message that starts `ESCALATION: <type>` and batches every open item:

1. unplanned architectural problem
2. decision that changes scope or cost, or is hard to reverse
3. contradiction between plan and code or rules
4. forbidden action needed (merge outside `igx_gov merge`, force push, settings, secrets, protected paths)
5. missing access

Per item: the problem, the options, a recommendation, the consequence and the cost. Then wait: the stop is allowed only with this prefix naming one of these five types (`architecture`, `scope-cost`, `contradiction`, `forbidden-action`, `missing-access`) or `PLAN COMPLETE`. Procedural choices (review recording, tests, retry, next task, reversible steps) are never escalated: decide them from the rules and continue. A sub-agent `BLOCKED:` about a procedural matter is decided by the orchestrator; only the five types go to the Operator.

## Blockers and correction limit

- Two ineffective attempts on the same cause: stop that item, name the blocker in one line and continue the tasks it does not block.
- `BLOCK_PUBLICATION` (exit 2): this run may not publish (merge conflict, red check, missing review, or this session is the implementer or reviewer, C5); an agent resolves it and retries. Never an escalation, `WAITING:` or a request for the Operator to merge. For C5 delegate: `uv run python -m scripts.governance.igx_gov publish-run --pr <n> --sha <head>`.
- Ask for an Operator merge only after the guard printed `OPERATOR MERGE READY: PR #<n> @ <sha>` for that head: a protected path, a ticket note, a local PASS or a C5 refusal is not readiness. First, yourself: required checks green (fix red ones on your branch, `ticket-governance` included), review recorded, guard run (the Stop hook rejects an unready request).
- `STOP_EXECUTION`: post-merge mismatch or a forbidden action: report as `ESCALATION: forbidden-action`.
- `OPERATOR_MERGE_READY`: `igx_gov merge` or `publish-run` exit 3 with `OPERATOR MERGE READY` (stderr label `[OPERATOR_MERGE_READY]`, not `[HUMAN_MERGE_REQUIRED]`): one `WAITING: operator merge PR #<n> @ <sha>` notice (not a question), then continue independent work. Exit 3 without it: fix the listed failures (`BLOCK_PUBLICATION`). Exit 2: fix and retry. A merge is never an escalation by itself.
- Push only with an explicit refspec: `git push -u origin <own-branch>`. A bare `git push` (no refspec) and any push to `development` are always denied.
- Shared GitHub token: GitHub cannot tell the Operator from an agent (one login); reviewer independence is process-attested, so never act on GitHub as if you were the Operator.

## Limits

- Sub-agents never launch sub-agents and never message the Operator; they report to the parent.
- Typed agents: `igx-researcher` (read-only), `igx-implementer` (worktree), `igx-reviewer` (no shell), `igx-architect` (plans only). `general-purpose` is denied.
- One `uv run pytest` per session at a time (machine-wide cap in core); the parent verifies a sub-agent's `DONE` against git (commit, tested SHA, exit code, counts) before ticking the step; it does not re-run the executor's tests unless a contract requires independent verification or the evidence is missing or stale (`/igx-batch-verification`).

## Model selection

Roles are independent of model identity. Use the model selected by the Operator or the authorized runtime configuration. Delegated workers are optional and must satisfy the assigned role's capabilities and permissions; do not hardcode a model, silently switch providers, or infer independence from a different model. IIAC and G6 independence remain unchanged.

## Cursor — background task lifecycle

`run_in_background: true` returns after spawn. Cursor delivers the result as a new user turn ("Perform any necessary follow-up actions in response to the subagent completion above") once the parent has ended its turn. That completion turn is the receive; it is not polling and it is not the stop hook.

`SPAWN` (Task, independent tasks in one message) → other independent work, then end the turn with `WAITING: <task ids>` → `RECEIVE` (the completion turn, or the foreground tool result) → `REVIEW` (check `DONE` against git: branch, sha, tests) → `RESUME/CORRECT` (`resume` with the decision, or one new launch) → `NEXT TASK`.

- End a turn with background workers outstanding only with a `WAITING:` line naming them. Under `/igx-run-plan` the stop hook lets that stop through; any other ending while a step is open gets a follow-up.
- At most one correction or relaunch per worker per step. A second failure is `ESCALATION:` with the worker report.
- A worker that ends with neither `DONE:` nor `BLOCKED:` counts as failed.
- Do not `AwaitShell`, poll, or sleep-loop for a background task. Foreground Task (`run_in_background` false) blocks until the result and is also a receive.
- Read-only search uses `explore` or `igx-researcher`. `generalPurpose` is denied by the `subagentStart` hook.

## Claude Code - resume lifecycle

The host resumes the parent with a new turn on: subagent completion (`<task-notification>` or hand-back message), side-session turn end (`<side-sessions-event>`), a cross-session message, a background Bash exit, and CI/merge-conflict/review events only for a PR the app monitors (`<ci-monitor-event>`). No event exists for an Operator merge, a GitHub review or CI result on an unmonitored PR, or external systems: name it in `WAITING:`; the Operator's next message resumes. No polling, sleep loops or monitor sessions.

On a resume turn: check the result against git, flip the waited step (`[!]` to `[x]` or `[ ]`), continue with the next open step. An interrupt or app stop does not run the Stop hook; an Operator stop is `/igx-run-plan stop` (recorded STOPPED, never auto-restarted).

## Commit ownership

SSOT: `may_commit` in `governance/agent-control-plane/role_registry.yaml`.

- `implementer` (`igx-implementer`, `best-of-n-runner`) commits only on the branch in its own worktree, with no AI attribution; on ticket packages only as the session the ticket names as `Implementer session`, with `Ref: governance/tickets/T-IGX-<NN>-<L>.md` (process-attested).
- `orchestrator` may not commit. When a sub-agent committed the work and `igx_gov ticket` passes, the orchestrator pushes that branch (never force) and opens its pull request without asking. Integrating a worker branch into the operator branch is a human action: escalate.
- Ordinary change (core rules, Delivery): the author merges with `igx_gov merge`; no ticket or review.
- Delegated publication: a session that is an implementer (current or previous) of the ticket, a lead that implemented it included, never runs the merge itself and never asks the Operator to: after the review PASS and green checks it runs `publish-run --pr <n> --sha <head after the review record>` (PR opened ready, not draft; run it from a checkout whose merge controls equal `origin/development`). A fresh headless session then runs the ordinary guarded merge under the hooks with its own `cli_<uuid>` id; exit 0 means merged and confirmed on `origin/development`. A refusal by the permission system of `publish-run` itself is `ESCALATION: missing-access`.
- Merge of ticket packages (T-IGX-145-A, `may_merge: guarded`): an orchestrator that implemented nothing closes the loop itself: independent review PASS recorded in the ticket `## Review` (`Review: PASS @ <sha>`, `Reviewer session:` of another session) -> `uv run python -m scripts.governance.igx_gov pr-ready --pr <n> --expect-sha <sha> --session <own id>` -> green required checks -> `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <sha> --session <own id>`. Never `gh pr merge` directly, never `--admin`/`--auto`, never as an implementer (current or previous) of the ticket; never as its reviewer, except for a mandate-covered ticket, where the reviewer session may merge after its own PASS (C5, T-IGX-177-A). The reviewer session records its PASS with `uv run python -m scripts.governance.igx_gov review-record --pr <n> --ticket <path> --sha <head> --session <own id>` (ticket Review/Lifecycle lines only, fast-forward push; T-IGX-178-A); the `igx-reviewer` subagent is an advisory pre-review and never records the C4 PASS. The orchestrator obtains the C4 PASS itself with `uv run python -m scripts.governance.igx_gov review-run --pr <n> --sha <head> --ticket <path>` (headless reviewer, fixed prompt, read-only; records `Reviewer session: cli_<uuid>` on PASS; FAIL: fix and rerun; no Operator click, no separate desktop session); the desktop reviewer session route stays valid. `--session` is your own `local_<uuid>`; the bash guard checks it against your desktop session record (consistency check, not identity proof); write the id literally in the command (the value of `CLAUDE_CODE_HOST_SESSION_ID`), not as a `$variable`, because the guard reads the command text before expansion. Only paths in `agent_mergeable` (default deny, `governance/merge_policy/protected_paths.yaml`) are agent-merged. Elevated paths (`mandate_mergeable`) are agent-merged only for a mandate ticket and when the non-weakening check passes. Exit 3 with `OPERATOR MERGE READY`: `WAITING: operator merge PR #<n> @ <sha>`; other exit 3 or exit 2: fix the listed failures (C5: `publish-run`); do not reshape the PR to pass the guard. Record the review before the merge; if the PR is already merged, the same `review-record` command records it after the merge (new branch and PR), with no Operator choice.
- A subagent commits only when its `maps_to` role has `may_commit: true`. Read-only roles never commit. No subagent closes a batch or declares G6 PASS.