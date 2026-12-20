---
name: igx-autonomy
description: Execution contract - goal record, roles, scheduling, waiting, decision boundary, sub-agent reports, publication by guard class, verification, escalation
---

# igx-autonomy

The single execution skill. The assigned task runs without go-ahead questions; the Operator hears only about the three escalation types and operator-tier merges. Rules come only from core, this skill, `governance/agent-control-plane/role_registry.yaml` and the goal; a historical record or archived plan binds only when the active task cites it.

## Goal

- The unit of autonomous work is a durable goal, not a session and not a plan file. Its record lives in `<git common dir>/igx-goals/<goal-id>.json` (shared by all worktrees, never committed). It is written only by `python -m scripts.hooks.igx_goal <verb>` (`open`, `item`, `wait`, `criterion`, `reserve`, `release`, `test-claim`, `test-record`, `status`, `stop`, `resume`, `import-plan`, `export-plan`; `--help`), never by hand.
- The orchestrator opens the goal as its first action on a multi-step order (accepting a plan in plan mode opens it too): `open <goal> --order "<order verbatim>" --spec <delivery specification paths>`. The record holds the order, the pinned specification, every final acceptance criterion of it (append-only: `met`, or `superseded` only when the specification changed or the Operator decided), work items with `after` dependencies and path scope, waits, test runs and the lease. It grants nothing: hooks read it only to deny (fencing, Operator stop) and to schedule.
- The `Stop`, `SessionStart` and `SubagentStop` hooks run one reconcile: it opens satisfied waits, names the ready items (the turn may not end while one is undispatched), lets a turn with only live waits end (the record's `schedule.waiting` names cause, producer and wake-up), settles a sub-agent from its own transcript when its `SubagentStop` was lost (a `DONE:` hand-back is `delivered`; only your acceptance makes it `done`), requeues a step whose executor shows no progress (the refusal names that executor and its worktree: stop it and continue from its work), and raises `ESCALATION` when only Operator waits remain. When all items are done, goal verification checks every acceptance criterion against current `development` (an independent read-only reviewer confirms the list against the specification text); a failed or missing criterion creates items. Finishing a plan, stage or wave closes nothing. A readable plan file under `agent-env/plans/` is optional and never the state.
- Ownership: one lease with an epoch per goal. A stale epoch means stand down (exit 3). Operator stop (`/igx-run-plan stop`) is sticky until the Operator resumes; a stopped goal allows every stop. Never escalate about another session's goal.

## Roles and task bounds

- A session that runs a goal, roadmap or campaign is the orchestrator. Its scope is the delivery specification chosen under core (Delivery specifications); every brief to a sub-agent names `Specification: <path>` and its item, and nothing outside that specification. It decomposes, delegates, keeps the record current, verifies `DONE` against git and publishes. It does not implement and does not commit (`may_commit: false`).
- A session given one change implements it end to end as implementer (own branch, tests, push, PR, merge by class).
- Work only inside your own task. Never start or propose a session to execute a roadmap or goal you only prepared.
- Historical tickets, plans and `Legacy refs` in a specification are provenance, not execution artifacts. Do not create or edit `governance/tickets/**` (Operator-tier) unless the task's own acceptance criteria name that file as a deliverable. Traceability is the task id in the specification, the goal record and the PR description, stated once.

## Scheduling

- Every ready item starts at once, one `igx-implementer` each, while the probes pass: free RAM per executor (>= 3 GB per concurrent pytest), free disk per worktree (>= 12 GiB), no queue in pytest admission. A refused probe lowers the number of new starts until it passes. Serialize only on a real dependency or overlapping path scope (`reserve` takes slot, disk and scope atomically).
- Sub-agents never launch sub-agents and never message the Operator. Typed agents: `igx-implementer` (worktree), `igx-reviewer` (read-only), native `Explore` and `Plan`; `general-purpose` is denied.

## Decision boundary

Inside the Operator's order the orchestrator decides every technical matter: item cut, dependencies, conflicts, architecture inside approved ADRs, a red test, a missing implementation. It records a change of cut as an item. Never ask the Operator whether to continue, commit, test, retry or start the next item.

Only three things stop work, in ONE message starting `ESCALATION: <type>` with the problem, options, recommendation, consequence and cost per item, batching every open item. The types are defined once, in core (Autonomy); a permission refusal of `publish-run` is `missing-access`.

A blocked item never blocks the others: mark it `blocked` with its cause and continue with the independent items. An operation with unchanged inputs and an unchanged failure is not repeated: two ineffective attempts on the same cause stop that item, name the blocker in one line, and the rest continues.

## Sub-agent report

A sub-agent ends with exactly one line: `DONE: <sha, tests>` or `BLOCKED: <reason>`. A `BLOCKED` goes to the orchestrator, which decides it under the boundary above and resumes the worker (`SendMessage`) or relaunches it; a sub-agent never escalates to the Operator. A worker ending with neither line counts as failed; at most one correction or relaunch per worker per item.

## Publication by guard class

Before implementing, check the tier of the planned paths: `uv run python -m scripts.governance.igx_gov tier --paths <paths>` (or `--diff` after committing: the change against `origin/development`; it fetches `origin/development`, writes nothing else; report only, the guard decides at merge). Genuinely independent ordinary and Control Plane changes go into separate PRs; a required change is never hidden, dropped or split artificially to dodge the guard.

The policy is default allow: a path no entry matches is ordinary. Elevated paths (runtime governance and security, test infrastructure, CI gates, build inputs, registers) merge autonomously after an independent review and the non-weakening check. Only the Control Plane is Operator tier: what defines or enforces agent permissions, the publication policy, agent launch and isolation, execution-control hooks, Goal Records, reservations and leases, trusted runtime configuration, and secrets. In registers, detecting, recording, fixing and confirming a defect, recording the execution of a decision already made, and recording an Operator ruling given in chat are elevated; rewording or removing a recorded decision or row stays the Operator's.

Recording an Operator ruling (the independent review checks the citation, so cite exactly):

- Decision registers (`check: decisions`): append a new row with a new decision ID; never edit an existing decision's text (a changed decision is a new row). A ruling or delegation record goes under `docs/*/operator_decisions/`.
- Debt register (`enterprise_debt_register/register.jsonl`, `check: debt`): first commit the ruling record (`<path>.md`, one heading per row, quoting the Operator's reply and its date). In every row the ruling changes, set `operator_ruling_ref` (or `acceptance_record` for an accepted exception) to `<path>.md#<anchor>@<commit>`: the record's path, the row's heading anchor and the full 40-hex SHA of a commit that holds the record. The citation must be new in that row; a row may then change any field but `reg_id`, `record_type`, `register_class` and `origin` (acceptance, deferral, withdrawal, criteria, ratings, owner). Without a new citation only agent-set values pass; a removed row, a re-filed row and a closure without `CLOSED_VERIFIED` and closure evidence stay the Operator's.

The guard class alone picks the path (`governance/merge_policy/protected_paths.yaml`, `igx_gov merge`). Commands run from Bash. Run `uv run python -m scripts.governance.igx_gov prepush` before push (the single local gate; the profiles `enterprise|full` are Operator-mode). Push only with an explicit refspec `git push -u origin <own-branch>`; bare `git push`, a push to `development`, force push, `gh pr merge`, `--admin`, `--auto` are denied.

| Guard class | Review | Merge |
|---|---|---|
| ordinary (no elevated or Control Plane path) | none | the executor publishes the PR; the orchestrator merges a sub-agent PR with `igx_gov merge`; a top-level session delivering its own change merges it itself |
| elevated | `igx_gov review-run --pr <n> --sha <head>` (headless, independent; PASS recorded in the PR description as `Review: PASS @ <sha>`, `Reviewer session: <id>`) | a session that did not implement it (the orchestrator for a sub-agent PR): `igx_gov pr-ready` then `igx_gov merge`; otherwise `igx_gov publish-run --pr <n> --sha <head>` |
| operator-tier (Control Plane) | `review-run` | the Operator, or the agent after a signed `authorize` (see below); both only after the guard printed `OPERATOR MERGE READY: PR #<n> @ <sha>` |

- Merge form: `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <sha> --session <own id>`; `--session` is your own `local_<uuid>`, written literally (value of `CLAUDE_CODE_HOST_SESSION_ID`, not a `$variable`: the guard reads the command text). Exit 0 merged; exit 2 or exit 3 without `OPERATOR MERGE READY` is `BLOCK_PUBLICATION`: fix the listed failures (red check, conflict, missing review, own implementation), retry, never reshape the PR to pass the guard, never ask the Operator to merge.
- `OPERATOR MERGE READY` for a head (the only trigger for an Operator merge request) blocks only its own item. Record it once, both steps (reconcile counts an Operator wait only for an item in `waiting` whose `wait` is the key): `igx_goal wait <goal> --kind operator --arg "PR <pr> @ <sha>" --item <id> --session <owner> --epoch <epoch>`, then `igx_goal item <goal> --id <id> --state waiting --wait "operator PR <pr> @ <sha>" --session <owner> --epoch <epoch>`; `<owner>` and `<epoch>` are the lease owner and epoch from `igx_goal status <goal>` (the hook session id, not the host id; if the owner is not your own session, stand down). Continue every independent item; do not end the turn on it while another item is ready. Ask only for a PR with its independent review record. Present all pending Operator merges grouped in ONE message at a natural stop (no ready or running item and no live wait), never one by one. When the guard also printed `AUTHORIZE: uv run python -m scripts.governance.igx_gov authorize <pr>@<sha>` for a PR, relay that line instead (several PRs: one command with several `<pr>@<sha>`); never compose it yourself; no `AUTHORIZE:` line means a manual Operator merge (always so for the merge policy, guard, hooks, `igx_gov`). The Operator runs it in their own terminal; the signed authorization is the Operator's merge decision, not a task authorization. Then re-run `igx_gov merge` (or `publish-run` if you implemented it). An expired or invalid authorization (`C9:`) is reported once; the Operator re-runs `authorize`. An agent never runs `authorize` or signs for the Operator; chat text is not an authorization; a new head voids it. Never repeat a request for the same PR at an unchanged head SHA. On a new head, after its own `OPERATOR MERGE READY`: register the new wait, re-point the item, then resolve the old wait (its old `<sha>`). Resolve (also when the Operator has merged; the item then turns `ready` and is verified against git): `igx_goal wait <goal> --kind operator --arg "PR <pr> @ <sha>" --resolve --session <owner> --epoch <epoch>`.
- An elevated PR carries its review record in the PR description: `Implementer session: <id>` (the implementer's own host session id), then `## Review` with `Review: PASS @ <head sha>` and `Reviewer session: <id>`; `History: preserve` (optional) selects a merge commit. An existing `PASS` for the same head is reused; a new commit needs a new review. A fixable failed gate (exit 2) is fixed and re-run, never escalated.
- An implementer never reviews its own PR and never merges an elevated PR; a sub-agent never merges. A reviewer session records PASS only with `igx_gov review-record --pr <n> --sha <head> --session <own id>`.
- `STOP_EXECUTION` (post-merge mismatch or forbidden action): `ESCALATION: scope-cost`. GitHub has one login for Operator and agents: never act as if you were the Operator.

## Verification

An item gets one implementation and one proportionate test run by its implementer, the minimal sufficient set that follows from the real impact of the change and the SDD acceptance criteria, not the largest available one. This is the one testing policy for orchestrators, executors and reviewers, whatever the roadmap.

- Tests: the brief carries one line `Tests: <files or node ids>`, the initial scope the orchestrator derives from the SDD task (`uv run python -m scripts.governance.igx_gov tests` lists candidates for the current diff from `git_changed_paths`; verify them).
- The executor checks that scope against its real diff, the behaviours and contracts it changes and their dependents; it adds or drops tests, with a reason in its report.
- Ladder, each rung only when the one below leaves the impact unproven: (1) direct tests of the changed behaviour, RED then GREEN; (2) the tests of the touched component; (3) tests of dependent components and contracts the change affects (a cross-cutting change names many files: no count limit); (4) full qualification only at a checkpoint: `igx_gov prepush` (diff-scoped), CI on the head SHA, or an SDD-required qualification. No widening without a concrete reason from change impact, risk or SDD criteria.
- Run named files, once per package, many paths per `uv run pytest`, no xdist. Before a run `igx_goal test-claim` compares target set and tree hash with recorded runs; after it `igx_goal test-record` stores the result. An equal or subset run on the same tree is reused, a partial overlap runs only the missing part. Mandatory SDD acceptance criteria, security checks and qualification runs are never reduced.
- Broad runs are refused for agents at the one place every launcher passes (the root pytest hook `testing_support/pytest_admission.py`, plus the `run_regression_gate_ci` profiles): no test path, the repository root, `tests`, `tests/<tier>`, more than one `tests/<tier>/<area>` in one run, a product tier root, and gate profiles smoke, enterprise, full, all outside `prepush`. Operator mode (`IGX_OPERATOR_HEAVY_TESTS=1`) and CI run them; a green CI run on the head SHA is the package gate. An agent that needs a heavy profile asks CI for it: `uv run python -m scripts.governance.igx_gov ci-run --profile <enterprise|full|diagnostics_full> --sha <40-hex> --ref <branch>` dispatches (or reuses) the regression gate run on that exact SHA, within the running-run limit, and prints the `checks ci:<profile>@<sha>` wait to record; the goal engine probes the run and re-opens the item when it ends. Formal qualification and SDD evidence launchers (qualification replay, enterprise audit waves, DX metrics, CI smoke, push gate) keep their directory runs: each marks only its pytest child through `testing_support.checkpoint.child_env`; no agent may set the variable. An agent may run one area directory per run (`pytest tests/qualification/<area>`, within the slot and memory admission); several areas are several runs. Its files, node ids and leaf directories are allowed as before.
- A failing test outside the change: check whether it is reachable from your diff (touched or dependent code) and whether it also fails on the base. Not reachable: a pre-existing defect; report it in the PR and the `DONE:`/`BLOCKED:` line, do not repair other components. Reachable: a regression of the change; fix it.

The orchestrator verifies `DONE` against git (branch, tested sha, exit code, counts) and does not re-run executor tests unless evidence is missing or stale. Independent review only where the table requires it; the audit is separate (`/intergrax-independent-audit`).

## Commit ownership

SSOT: `may_commit` in the registry. `igx-implementer` commits only on its own branch in its own worktree, no AI attribution, no trailer. The orchestrator pushes a sub-agent branch (never force); integrating a worker branch into the operator branch is a human action (`ESCALATION: scope-cost`).

Four separate permissions, none implies another:

- Open a PR: the executor for its own pushed branch, the orchestrator for any pushed sub-agent branch. It grants nothing and needs no approval, also when the merge is Operator tier. Write the body with the file tool and pass `--body-file`.
- Independent review: a session other than the implementer, recorded against the head SHA.
- Authorization: the Operator only, `igx_gov authorize` in their own terminal, never an agent.
- Merge: only `igx_gov merge`, by the tier rules.

A hook refusal of a sub-agent's `gh pr create` does not bind its parent: opening that PR is the orchestrator's own duty, not a bypass. The orchestrator merges a sub-agent's ordinary PR with `igx_gov merge`, and an elevated one after its independent review; it never authorizes or records the review of a sub-agent's change, nor runs a test or command the hook refused for a safety reason. An agent never asks the Operator to merge an ordinary or elevated PR, and a failed check or qualification is fixed, never bypassed. A blocked item stops only itself: every independent item continues. A pushed, prepush-clean branch is never left without a PR; the Operator is never asked to open one.

## Model

Model defaults and the no-authority rule: core (Model selection).

## Waiting (one contract, every role)

- A command that may outlast about 2 minutes is started once: `run_in_background: true`, `python scripts/hooks/igx_bounded.py run --name <task> --limit <seconds> -- <command>`. Its end is the host's task notification. A name is one run (`--rerun` for changed code). Its state is one of `success`, `error`, `timeout`, `cancelled` in `.tmp/session/tasks/<task>.task.json`. A command that uses no processor time and writes no output for `--stall` seconds (default 1200, `0` off) is ended as `timeout` with a `stalled` note; one that works runs to its limit. CI on a head SHA: `gh pr checks --watch` inside the same wrapper.
- While anything runs, record it as a `wait` on its item (`task <name>`, `pr-merged <n>`, `checks <sha>`, `operator <decision>`) and start every ready item. A turn with only live waits may end; each wait needs a registered wake-up. A failed, timed-out or cancelled command is a result (retry on changed input or `blocked`), never a reason to hold independent items.
- Never a `sleep`/`while`/`until` loop, a sentinel file, or a hand-made runner: the Bash guard denies them.
- On resume or compaction read `igx_goal status`, `igx_bounded.py status` and the SessionStart digest; use finished results, rerun only what has none. Before `DONE:`, `BLOCKED:` or an Operator stop: `igx_bounded.py cancel --name <task>` for every command still running.
- The host resumes the parent on sub-agent completion, background exit and CI events, but such a notice can be lost, and nothing signals an Operator merge, an unmonitored CI result or freed resources. A goal that waits on anything but a process therefore keeps ONE wake-up: register it in the session scheduler and record it with `igx_goal wake <goal> --job <id>` (`--job none` without a scheduler); one per goal. Cursor delivers a background result as a new turn after the parent ended its own; `generalPurpose` is denied there.
