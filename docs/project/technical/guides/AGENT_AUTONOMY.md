# Agent autonomy

Pointer document. The rules are stated once and are not restated here:

- Always-on core, sections Autonomy, Delivery and Test budget: [`intergrax-core.md`](../../../../agent-env/rules/intergrax-core.md).
- Execution contract (goal record, reconcile, scheduling, waiting, publication by guard class, verification): [`igx-autonomy`](../../../../agent-env/skills/igx-autonomy/SKILL.md).
- Operator start, stop and resume of a goal: [`igx-run-plan`](../../../../agent-env/skills/igx-run-plan/SKILL.md).
- Commit rights: `may_commit` in [`role_registry.yaml`](../../../../governance/agent-control-plane/role_registry.yaml).

## Reference facts (not rules)

- Sub-agent turn limits: `maxTurns` in `agent-env/agents/` (implementer 150, reviewer 60) is a ceiling, not a target. A stop at the limit is not completion: resume the same sub-agent with `SendMessage`, keep every quality gate, never report `DONE` for unfinished work. An unfinished change to a protected mechanism (hooks, merge guard, settings, rules, agent definitions, policy) is not pushed as done and not merged.
- Agents preload the skills they are told to follow through the native `skills:` field of their definition (`igx-implementer`: `igx-autonomy`, `igx-worktree`; `igx-reviewer`: `igx-autonomy`).
- Goal state lives in `<git common dir>/igx-goals/`, outside Git; the Stop, SessionStart and SubagentStop hooks run reconcile over it (`scripts/hooks/igx_goal.py`, `igx_reconcile.py`, `igx_bounded.py`). Hook registrations: `.claude/settings.json`.

## Cursor vs Claude Code

| Piece | Claude Code | Cursor |
|-------|-------------|--------|
| core rule | yes | yes, via `.cursor/rules/intergrax-core.mdc` |
| typed agents with `DONE:`/`BLOCKED:` | yes | yes, via `.cursor/agents/` |
| `/igx-run-plan`, `/igx-autonomy` | yes | `/igx-run-plan` aliases the optional `/igx-native-run-plan` (software factory runbook, only on explicit Operator request); `/igx-autonomy` is a generated stub to the canonical skill |
| Stop hook with goal reconcile | yes | no: `stop` in `.cursor/hooks.json` runs `scripts/hooks/igx_sdd_cursor_stop.cmd` (IGX-SDD adapter); text rules only, live firing `NOT_VERIFIED` |
| `generalPurpose` denied | `permissions.deny` | `PARTIAL`: `subagentStart` hook, firing `NOT_VERIFIED` |

`PARTIAL` and `NOT_VERIFIED` stay until a probe shows the hook call; a missing probe is neither parity nor a failure and the text rules apply either way. In Cursor, normal authorized execution follows `.cursor/rules/igx-cursor-direct-execution.mdc` and the shared Autonomy text; the software factory ([CURSOR_SOFTWARE_FACTORY.md](../devos/CURSOR_SOFTWARE_FACTORY.md)) is optional tooling.
