# PLAN T-IGX-147-A - Orchestrator handoff only on real exhaustion, successor always top-level

Base: `development` @ 9b061ff77. Branch: `claude/orch-handoff-fix-21ec1f`.
Commissioned 2026-12-05 by the orchestrator session `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` on an Operator
report (labelled English rendering): "orchestrators hand off too early or in a loop instead of moving the roadmap
forward; successors are spawned as sub-sessions, which is a cardinal error".

## Evidence (transcript scan 2026-12-04/05, aggregates only)

- No rule under `agent-env/` defines an orchestrator handoff. The thresholds come from ad-hoc handoff documents in
  the main checkout (untracked): `ARCH_FREEZE_ORCHESTRATOR_HANDOFF.md` ("Context target 100k", hand off above 140k),
  `IX_ORCH_HANDOFF_2026-12-05.md` (above 100k: `/compact` or a fresh orchestrator), and the 90% text of
  `scripts/hooks/igx_context_budget.py` ("continue after compaction or in a fresh session").
- These thresholds cannot be met: a fresh session starts at 71-86k context and crosses 100k within 1-10 calls;
  auto-compaction fires at about 161-168k (53 transcripts, `CLAUDE_CODE_AUTO_COMPACT_WINDOW=200000`).
- ARCH-FREEZE chain: the first orchestrator ran 1114 calls (2 PRs) and spawned a linked continuation at 132k. Four
  pasted orchestrators followed within 8 minutes (7-28 calls, 0 PRs). The next ran 119 calls (0 PRs) and handed off
  again at 157k; detach happened 3 calls later.
- EC chain: the orchestrator ran 92 calls (0 PRs), proposed a successor at 164k and detached afterwards. Four
  successors followed in 25 minutes (19-39 calls, 1 commit, 0 PRs) and stayed in the linked family.
- First-generation orchestrators on 2026-12-04 ran 445-1114 calls with 5-8 PRs each.
- `start_session` always creates a linked session; only `detach_session` moves it to top level, and it is not
  available in unattended sessions. `hand_off_to_session` creates a fork.

## Steps

1. `agent-env/rules/intergrax-orchestrator-handoff.md` (new, `loading: explicit`): a handoff is allowed only when
   all hold: context >= 150k, >= 2 auto-compactions, post-compaction context >= 120k; >= 3 roadmap results; >= 150
   assistant calls (never the first or only action); handoff-document context figures are void. Minimal package
   (`.tmp/session/handoff/<roadmap>-<stamp>.md`, <= 60 lines, state-file pointer plus delta). Successor top-level:
   `hand_off_to_session`, forks and linked successors forbidden; route A = `start_session` fresh + `detach_session`
   in the next call + `get_session` check; route B (default when A is unavailable) = write the handoff file and stop
   with `ESCALATION: missing access - open a new top-level orchestrator session with: <file>`.
2. `agent-env/rules/intergrax-core.md`: two-bullet section "Orchestrator handoff" pointing to the rule.
3. `scripts/hooks/igx_orch_handoff_guard.py` (new PreToolUse hook): for a successor-orchestrator start, deny
   `hand_off_to_session`, `context: "fork"`, a prompt without a valid handoff file, or a measured context below 150k;
   on allow, remind to detach. Ordinary sessions are untouched; `IGX_HOOKS=off` disables it; errors never block.
4. `.claude/settings.json`: register the hook for `mcp__ccd_session__start_session|mcp__ccd_session__hand_off_to_session`
   with the existing runpy launcher (existing groups unchanged).
5. `scripts/hooks/igx_context_budget.py`: the 90% reminder no longer suggests a fresh session; it points to the rule.
6. `uv run python scripts/governance/sync_agent_env.py` regenerates the adapters.

## Write set (exact)

- `agent-env/rules/intergrax-orchestrator-handoff.md`
- `agent-env/rules/intergrax-core.md`
- `scripts/hooks/igx_orch_handoff_guard.py`
- `scripts/hooks/igx_context_budget.py`
- `.claude/settings.json`
- `tests/unit/governance/test_igx_orch_handoff_guard.py`
- generated: `CLAUDE.md`, `AGENTS.override.md`, `.cursor/rules/intergrax-core.mdc`,
  `.cursor/rules/intergrax-orchestrator-handoff.mdc`, `.claude/skills/intergrax-orchestrator-handoff/SKILL.md`,
  `.codex/plugin/skills/codex-intergrax-orchestrator-handoff/SKILL.md`,
  `.codex/plugin/skills/codex-intergrax-orchestrator-handoff/agents/openai.yaml`
- `governance/tickets/T-IGX-147-A.md`, this plan

## Tests

| Test | RED before | GREEN after |
|------|------------|-------------|
| `test_igx_orch_handoff_guard.py` (10 tests: handoff file limits, fork/hand-off deny, missing or bad file deny, low measured context deny, valid fresh start allowed with detach reminder, ordinary sessions untouched, registration, rule text) | module missing | pass |
| `test_igx_context_budget.py`, `test_team_token_settings.py` | pass | pass (existing hooks preserved) |

## Verification

`uv run pytest tests/unit/governance/test_igx_orch_handoff_guard.py tests/unit/governance/test_igx_context_budget.py tests/unit/governance/test_team_token_settings.py -q`;
`uv run python -m scripts.governance.igx_gov ticket`.

## Not changed

The untracked handoff documents in the main checkout (they still carry 100k/140k figures; the rule voids them, and
editing them is an Operator decision). `intergrax/`, `agents/`, `applications/`, T-IGX-145-A and T-IGX-146-A files.
