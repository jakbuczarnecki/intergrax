# Agent autonomy

How agents execute an approved plan without go-ahead questions and come back to the Operator only for what was not planned. Everything lives in the repository; nothing is installed per developer. Works in plain Claude Code; see the Cursor section for the differences.

## Rules (always on)

`agent-env/rules/intergrax-core.md`, section Autonomy, is loaded in every session:

- Execute the approved plan step by step. Never ask "shall I continue / commit / run tests / start the next step". Decide from the plan, ADRs, repository rules or existing code.
- Stop only with a message that starts `ESCALATION: <type>` (types below), batching all open items with options, a recommendation, the consequence and the cost.
- When the plan is finished print `PLAN COMPLETE` and a short summary.
- Commit rights are `may_commit` in `governance/agent-control-plane/role_registry.yaml`. The implementer commits on its worktree branch. The orchestrator does not. Once `igx_gov ticket` passes, the orchestrator pushes the own branch (never force) and opens the PR unasked, and merges only through `igx_gov merge` (independent review recorded). Force push, integrating a worker branch and GitHub settings stay with the human.

## Escalation types

1. `scope-cost`: outside the mandate paths or budget, irreversible, or a forbidden action is needed (merge outside `igx_gov merge`, force push, settings, secrets, protected paths)
2. `contradiction`: a rule versus the mandate, plan or code that precedence cannot resolve
3. `missing-access`

Architecture inside approved ADRs is an orchestrator decision, not an escalation (EXEC-CONTRACT-SIMPLIFY).

## Subagent turn limits (Claude Code)

`maxTurns` in `agent-env/agents/`: implementer 150, reviewer 60. It is a ceiling, not a target.

1. On a stop at `maxTurns`, resume the SAME subagent with `SendMessage` (keeps context, worktree and results). No replacement subagent; the parent does not redo the work. This applies only to turn-limit stops; other failures follow `igx-autonomy` (resume, or one new launch).
2. A turn limit is never task completion and never waives a quality gate (`igx_gov ticket`, listed tests, independent review).
3. An incomplete change to a protected mechanism (hooks, merge guard, settings, rules, agent definitions, policy) is not pushed as done, not integrated and not merged until it is complete and independently reviewed.
4. Resume cost counts toward the active budget. After two resumes without progress on the same cause, escalate with `ESCALATION:`. A turn-limit stop follows the two-attempt rule per cause; after two resumes without progress, name the blocker (`STOP_EXECUTION` for that item) and continue unblocked work.
5. No new orchestrator, scheduler, recovery subsystem or hook.

## Running a plan (Claude Code)

1. Write the plan as markdown with `- [ ]` step lines (a plan from plan mode in `agent-env/plans/` works).
2. Start: `/igx-run-plan <plan.md>`. It runs `python scripts/hooks/igx_stop_guard.py start <plan.md>`, which writes the path into `.tmp/session/autonomy/active-plan` (untracked).
3. The agent ticks `- [x]` as steps finish and stops only with `ESCALATION:` or `PLAN COMPLETE`.
4. End early: `/igx-run-plan stop` (or delete the active-plan file). `status` shows the next open step.

## What the Stop hook does

`scripts/hooks/igx_stop_guard.py`, registered for `Stop` in `.claude/settings.json`, stdlib only, fails open on any error, `IGX_HOOKS=off` disables it. Without an active plan it allows every stop. With one it checks, in this order:

| Input | Result |
|-------|--------|
| `status` is `error` or `aborted` (Cursor native payload) | allowed, plan kept |
| no non-empty `last_assistant_message` (the Cursor native payload has none) | allowed, an escalation cannot be told apart |
| starts `WAITING:` | allowed when no unblocked open step remains; otherwise blocked and counted, naming the step |
| starts `ESCALATION: <type>` | allowed with a valid type (`scope-cost`, `contradiction`, `missing-access`) when no unblocked open step remains; otherwise blocked and counted (mark the step `- [!]` and continue); an invalid type is blocked and counted |
| starts `PLAN COMPLETE` | allowed and active plan cleared only when every step is done; refused with an open or `- [!]` step |
| no open step left | allowed, active plan cleared |
| starts `PLAN STALLED:` | allowed (the anti-loop release, not completion) |
| anything else, open step remains | blocked and counted; the reason names the next open step |

Claude Code output is `decision: block` + `reason` only. For a Cursor native payload the script emits `followup_message` only, never both keys, but `.cursor/hooks.json` does not register it: the Cursor `stop` event runs the IGX-SDD adapter `igx_sdd_cursor_stop.cmd` instead. Loop limit: one budget (`MAX_BLOCKS` = 3) counts every non-final stop without a checkbox change; the third is answered with a request to end with `PLAN STALLED: <open steps>`, which then passes, so a stuck session cannot spin forever. `stop_hook_active` turns are counted by the same limit instead of being allowed outright (that would block only once).

Verified with real `claude -p` runs (model sonnet): with two open steps and a first reply that was only a question, the hook blocked it, the agent created both files, ticked both steps and ended with `PLAN COMPLETE`; a plan whose first step needed `git push` ended with an `ESCALATION:` of the then valid type and was not blocked (types since reduced to three). Evidence under `.tmp/session/token-diet/stoprun_*.jsonl` of the session that built it.

## Orchestration

Skill `/igx-autonomy` (name-only) holds the protocol. Sub-agents (`igx-implementer`) end with exactly `DONE: <line>` or `BLOCKED: <reason>` and report to the parent. The parent decides every `BLOCKED` under the mandate, resumes or relaunches the worker, and escalates to the Operator only with the three types above, in one message.

## Cursor vs Claude Code

| Piece | Claude Code | Cursor (checked with `cursor-agent`) |
|-------|-------------|--------------------------------------|
| core rule (no questions, `ESCALATION:`, `PLAN COMPLETE`) | yes | yes, via `.cursor/rules/intergrax-core.mdc` |
| typed agents with `DONE:`/`BLOCKED:` | yes | yes, via `.cursor/agents/` |
| `/igx-run-plan`, `/igx-autonomy` skills | yes | Cursor: `/igx-run-plan` aliases the optional `/igx-native-run-plan` (software factory runbook, only on explicit Operator request); `/igx-autonomy` is a generated stub to the canonical skill. Not exercised in the IDE: `NOT_VERIFIED` |
| Stop hook that blocks questions | yes (`Stop`, `decision: block`, `igx_stop_guard.py`) | no: `stop` in `.cursor/hooks.json` runs `scripts/hooks/igx_sdd_cursor_stop.cmd` (IGX-SDD adapter, inactive without an SDD session). The optional factory hook `scripts/hooks/igx_factory_stop.py` is not registered. Text rules only; live firing in the IDE stays `NOT_VERIFIED` |
| `generalPurpose` denied | `permissions.deny` | `PARTIAL`: `.cursor/hooks.json` `subagentStart` (`^(generalPurpose|general-purpose|GeneralPurpose)$`, `failClosed`) runs `igx_subagent_guard.py`; whether the event fires is `NOT_VERIFIED` (earlier CLI check: native hooks did not fire) |

`PARTIAL` and `NOT_VERIFIED` stay until a probe shows the hook call, exactly one follow-up and no continuation after `ESCALATION:`, `error` or `aborted`. A missing probe is neither parity nor a failure; the text rules (Autonomy) apply either way and never allow asking for permission to take the next step.

In Cursor, normal authorized execution follows `.cursor/rules/igx-cursor-direct-execution.mdc` and the shared Autonomy text; the software factory (`/igx-native-run-plan`, see [CURSOR_SOFTWARE_FACTORY.md](../devos/CURSOR_SOFTWARE_FACTORY.md)) is optional tooling on explicit Operator request, never a prerequisite. The Claude `igx_stop_guard.py` and everything above is unchanged.

### Shared and per-tool

- **Shared:** the `agent-env/` SSOT, the same skill and role ids, the same guard scripts, Autonomy text, ticket `Ref` trailers, push of the own branch and PR creation after `igx_gov ticket`, merge only by `igx_gov merge`; force push and integration escalate.
- **Claude Code only:** expanded `@` imports in `CLAUDE.md`, model slugs, `tools` / `effort` / `maxTurns` / `isolation: worktree`, `permissions.deny`, `skillOverrides`.
- **Cursor only:** the inlined `.mdc` body, `readonly` and `model: inherit` in the agents, the `subagentStart`, `beforeShellExecution`, `stop` and `beforeSubmitPrompt` entries in `.cursor/hooks.json`, scanning `.claude/skills` next to `.cursor/skills`.
- **Not enforced in Cursor until a probe says otherwise:** `permissions.deny`, worktree isolation of the implementer, per-role model choice, a live stop hook, a live `subagentStart`.
- **Text only:** escalation, edit scope, English-only VCS text, independence of the G6 audit.

## Nothing to install

Rules, skills, agents, the hook and its registration are tracked files. The active-plan state is under `.tmp/` (gitignored). Needs only `python` on the path, like the read and bash guards.
