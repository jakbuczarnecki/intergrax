---
name: igx-autonomy
description: Orchestration protocol and decision policy - sub-agent DONE/BLOCKED reports, when the parent decides alone, when and how to escalate to the Operator
---

# igx-autonomy

Goal: the approved plan runs without go-ahead questions; the Operator hears only about what was not planned.

## Sub-agent report

A sub-agent ends with exactly one line:

- `DONE: <one line>` - result, commit sha, tests.
- `BLOCKED: <type>: <what, options, recommendation>` - type is one of the escalation types below.

## Parent decides alone

When the plan, an ADR, the repository rules (`intergrax-core`, `AGENTS.md`), an existing pattern in the code or an Operator standing directive answers the choice - including roadmap, priority and scope choices:

1. Pick your own recommended option (in scope, reversible, matches existing code), act on it.
2. Tell the sub-agent in one line (or re-launch it with the decision) and continue.
3. Record it as `DECISION: <choice> (<reason>)` in your report and as one line in the plan file under the step.

Operator standing directives (always in force):

- Full autonomy: never ask for go-aheads, approval or acceptance of a recommendation.
- Functional product delivery first: prefer work that delivers working runtime behaviour over governance or certification artifacts.
- When options exist, take the recommended one.

Never forward a sub-agent question to the Operator when this applies. Never ask the Operator whether to continue, commit, run tests, retry, start the next step or accept a recommendation. A message that does not start with `ESCALATION:` never ends with a question to the Operator ("Do you accept...?", "Should I...?", "Czy przyjmujesz...?"); under an active plan the Stop hook blocks such a stop once.

## Escalate to the Operator

Only for these types, in ONE message that starts `ESCALATION: <type>` and batches every open item:

1. forbidden action needed (force push, secrets, protected paths)
2. missing access or credentials
3. human-only act: merge, integration, GitHub settings, or a signature or disposition that needs a named human owner (e.g. a debt-register owner disposition)
4. irreversible effect outside the repository
5. contradiction between rules, plan and code that the agent cannot resolve

Scope, cost, priority or roadmap choices are not escalation types: decide them as above. Per item: the problem, the options, a recommendation, the consequence and the cost. Then wait: the stop is allowed only with this prefix (or `PLAN COMPLETE`).

## Limits

- Sub-agents never launch sub-agents and never message the Operator; they report to the parent.
- Typed agents: `igx-researcher` (read-only), `igx-implementer` (worktree), `igx-reviewer` (no shell), `igx-architect` (plans only). `general-purpose` is denied.
- One `uv run pytest` at a time; the parent verifies a sub-agent's `DONE` against git before ticking the step.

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

## Commit ownership

SSOT: `may_commit` in `governance/agent-control-plane/role_registry.yaml`.

- `implementer` (`igx-implementer`, `best-of-n-runner`) may commit only on the branch in its own worktree, with `Ref: governance/tickets/T-IGX-<NN>-<L>.md` and no AI attribution.
- `orchestrator` may not commit or merge. When a sub-agent committed the work and `igx_gov ticket` passes, the orchestrator pushes that branch (never force) and opens its pull request without asking. Integrating a worker branch into the operator branch and merge are human actions: escalate.
- A subagent commits only when its `maps_to` role has `may_commit: true`. Read-only roles never commit. No subagent closes a batch or declares G6 PASS.