# T-IGX-178-A | mandate model corrections (reviewer route, migration, history, sources, stop guard)

## Scope

Corrections to the T-IGX-177-A mandate model, no new subsystem:

1. Reviewer route: `igx_gov review-record` is the reviewer's only write (ticket `## Review` / `## Lifecycle state`
   lines, one ticket-only commit on top of the reviewed head, pushed without force); `pr-ready` and `merge` run with
   the merging session's own id. Role registry, `igx-reviewer`, `igx-autonomy`, `igx-devos-github-pr-workflow`,
   `igx-devos-role-reviewer` and the bash guard agree; the C4 guarantee is kept and tested.
2. Base ticket to mandate migration: a base `Mandate:` line cannot be dropped or changed; an implementer handover
   needs the recorded `Previous implementer sessions:` history; C4/C5 apply to every implementer of the base and
   head ticket.
3. C7: a mandate ticket is squash-merged by default and merge-committed with `History: preserve`.
4. Mandate sources at the trusted ref: requirement paths exist, `version` is a 40-hex ancestor commit that holds the
   path, `budget.policy` exists; `budget.limits` is documented as a process limit only.
5. Stop guard: another session cannot replace or clear a live plan (`--session`/`--takeover`), the active plan is
   looked up only up to the nearest `.git` (worktree isolation), and a Claude Code `ExitPlanMode` PostToolUse hook
   autostarts an accepted multi-step plan (Cursor parity documented: no autostart there).

## Test contract

- `uv run pytest` over `tests/unit/governance/test_mandate_gate.py`, `test_agent_merge_guard.py`,
  `test_stop_guard.py`, `test_bash_guard.py`, `test_review_record.py`, `test_claude_surface_unchanged.py` and the
  agent-env / settings tests touched by the change.
- `uv run python scripts/governance/sync_agent_env.py --check`; `uv run python scripts/governance/verify_trusted_policy_pin.py`.
- Always-loaded L0 stays <= 8192 bytes.

## Write set

- `scripts/governance/agent_merge.py`, `mandate.py`, `ticket_approval.py`, `verify_ticket_approvals.py`,
  `scripts/governance/igx_gov/cli.py`, `scripts/governance/igx_gov/review_record.py` (new)
- `scripts/hooks/igx_bash_guard.py`, `scripts/hooks/igx_stop_guard.py`, `.claude/settings.json`
- `governance/agent-control-plane/role_registry.yaml`, `governance/agent-control-plane/adapters/`,
  `governance/TRUSTED_POLICY_PIN.yaml`
- `agent-env/agents/igx-reviewer.md` and its generated adapters (`.claude/agents/`, `.cursor/agents/`,
  `.codex/agents/`)
- `agent-env/skills/igx-autonomy/`, `igx-devos-github-pr-workflow/`, `igx-devos-role-reviewer/`, `igx-run-plan/`
- `governance/mandates/README.md`, `governance/tickets/README.md`,
  `docs/project/technical/guides/EXEC_ENV_WAVE_FLOW.md`
- `tests/unit/governance/test_mandate_gate.py`, `test_stop_guard.py`, `test_bash_guard.py`,
  `test_review_record.py` (new), `test_claude_surface_unchanged.py`, `test_agent_merge_guard.py`,
  `tests/unit/governance/fixtures/team_settings_base.json`
- this ticket

## Out of scope

Roadmaps, historical tickets and records, real mandate files, CI workflow files, GitHub settings, always-loaded L0
rules, `intergrax/`, `agents/`, `applications/`, merge (Operator: protected paths).

## Lifecycle state

plan_pending
