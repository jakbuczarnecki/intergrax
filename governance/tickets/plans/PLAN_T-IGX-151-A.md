# PLAN T-IGX-151-A - Autonomous decisions instead of acceptance questions

Base: `development` @ 7b31cddc0. Branch: `claude/friendly-blackwell-a22fc5`.

## Evidence (2026-12-05)

- Orchestrator sessions still end turns with acceptance questions to the Operator about roadmap and scope
  choices ("Do you accept this recommendation?"). Escalation type "decision that changes scope or cost, or is
  hard to reverse" in `igx-autonomy` and `intergrax-core` is broad enough to justify them.
- The Stop hook lets `PLAN COMPLETE` and a fully ticked plan through, so a closing question after the last step
  is never caught.

## Steps

- [x] 1. `agent-env/skills/igx-autonomy/SKILL.md`: answered choices (plan, ADRs, rules, Operator standing
  directives: full autonomy, functional delivery first, take the recommended option) are decided by the agent
  and recorded as `DECISION: <choice> (<reason>)`. Escalation types narrowed to forbidden action, missing access
  or credentials, human-only acts (merge, integration, GitHub settings, named-owner signatures or dispositions),
  irreversible effects outside the repository and unresolvable rule/plan/code contradictions. Closing questions
  without the `ESCALATION:` prefix banned.
- [x] 2. `agent-env/rules/intergrax-core.md` Autonomy section: the same in two short bullets.
- [x] 3. `scripts/hooks/igx_stop_guard.py`: with an active plan, a message whose last three non-empty lines
  contain one ending in `?` and that does not start with `ESCALATION:` is blocked once (also after
  `PLAN COMPLETE` or the last ticked step); the repeat stop is let through and the plan cleared as before. With
  open steps the existing loop-limited block gains the autonomy reason. No active plan: unchanged.
- [x] 4. Unit tests in `tests/unit/governance/test_stop_guard.py`.
- [x] 5. `sync_agent_env.py` adapters; re-pin the three changed paths in `test_claude_surface_unchanged.py`.

## Verification

`uv run pytest tests/unit/governance/test_stop_guard.py tests/unit/governance/test_cursor_stop_guard.py
tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_agent_env_sync.py -q`;
`uv run python -m scripts.governance.igx_gov ticket`.
