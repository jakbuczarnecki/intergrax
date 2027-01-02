# agent-env - shared agent environment (Cursor · Claude Code)

Single source of truth for everything an AI coding agent needs that is **not** tool-specific. The tool folders `.cursor/`, `.claude/` and `.codex/` contain thin adapters that point here. How this environment fits the whole delivery system: [`ARCHITECTURE.md`](../docs/project/technical/devos/ARCHITECTURE.md).

```text
agent-env/
  rules/<id>.md            canonical rules (frontmatter: description, loading)
  skills/<id>/SKILL.md     canonical skills (frontmatter: name, description)
  agents/<id>.md           canonical subagent definitions (igx-implementer, igx-reviewer (Cursor integrator gate), sfx-* scenario factory)
  plans/                   optional readable plans (plan-mode output); goal state is the goal record, not a plan file
AGENTS.md                  tool-neutral project stub (Claude imports it via CLAUDE.md)
CLAUDE.md                  Claude-only rules + generated import block
.cursor/rules/<id>.mdc     GENERATED  Cursor rule  -> @agent-env/rules/<id>.md
.cursor/skills/<id>/       GENERATED  Cursor skill -> agent-env/skills/<id>/SKILL.md
.claude/agents/<id>.md     GENERATED  Claude Code subagent <- agent-env/agents/<id>.md
.cursor/agents/<id>.md     GENERATED  Cursor subagent (model: inherit, readonly derived from the tool list)
.codex/agents/<id>.toml    GENERATED  Codex typed profile (+ .codex/plugin/skills/*, AGENTS.override.md)
.claude/skills/<id>/       GENERATED  Claude skill -> agent-env/skills/<id>/SKILL.md (+ one per non-always-on rule)
.claude/settings.json      Claude shared settings (plansDirectory, attribution off, ask/deny permissions)
.cursorignore, .cursorindexingignore   Cursor-only settings; must stay at the repo root
```

## Rules and how each tool loads them

`loading` in the rule frontmatter drives the adapters:

| `loading` | Cursor | Claude Code |
|-----------|--------|-------------|
| `cursor-always` | `.mdc`, `alwaysApply: true` | not imported (Cursor-only) |
| `always` | `.cursor/rules/<id>.mdc`, `alwaysApply: true` | `@agent-env/rules/<id>.md` import block in `CLAUDE.md` |
| `explicit` | `.mdc`, `alwaysApply: false` (use `@`) | skill `/<id>` (the adapter carries `disable-model-invocation` only when the canonical frontmatter sets it) |
| `auto` | `.mdc`, `alwaysApply: false` (agent decides) | skill `/<id>`, model may invoke |

| Rule | `loading` |
|------|-----------|
| `intergrax-core` | always |
| `intergrax-english-only-commits` | always |
| `igx-cursor-direct-execution` | cursor-always |
| `igx-cursor-progress-reporting` | cursor-always |
| `intergrax-iteration`, `intergrax-ci-hotfix` | explicit |
| `intergrax-independent-audit`, `intergrax-env-vendor-qualification`, `intergrax-scenario-factory`, `intergrax-ui-components` | auto |
| `loading: retired` (tombstone, no adapters) | `intergrax-token-budget`, `intergrax-test-process-budget`, `intergrax-session-artifacts`, `intergrax-git-branch-safety`, `intergrax-no-ai-attribution`, `intergrax-hep-step`, `intergrax-micro-implement`, `igx-enterprise-delivery`, `intergrax-agent-roles` (EXEC-CONTRACT-SIMPLIFY) |

**Old rule -> new section (W1-P01):** token-budget -> core "Token use"; test-process-budget -> core "Test budget"; session-artifacts -> core "Session artifacts"; git-branch-safety -> core "Branch safety"; no-ai-attribution -> core "Attribution"; env-vendor-qualification -> on-demand skill, core "Environment (C10/C15)" keeps a 2-line note. Worktree rules from `CLAUDE.md` -> skill `igx-worktree`.

**Always-on extract (Cursor).** Cursor does not expand `@` inside a rule body, so the generator inlines the text between `<!-- igx:active:start -->` and `<!-- igx:active:end -->` of every `loading: always` rule into its `.mdc` (a short always-on rule without markers is inlined whole; a long one without markers fails the generator). The extract is a projection of the SSOT, not a second source of law: edit only `agent-env/rules/`, re-run the sync, and the combined always-on `.mdc` bodies are capped at 6 KB by `scripts/ci/check_cursor_token_setup.py` (not by the generator). Skills with `disable-model-invocation: true` in the canonical frontmatter (the `sfx-*` skills) carry the flag in both the `.cursor` and `.claude` adapters. `igx-run-plan` has no such flag in its canonical frontmatter; `.claude/settings.json` `skillOverrides` makes it (and the `sfx-*` entry points) user-invocable only for Claude Code, and Cursor gets a generated alias that points at `igx-native-run-plan`.

**Size gates** (`sync_agent_env.py --check`): L0 (CLAUDE.md + AGENTS.md + always-on rules) <= 8 KB, CLAUDE.md <= 25 lines, AGENTS.md <= 60 lines, descriptions <= 300 chars, skill body <= 120 lines unless listed in `size_exemptions.yaml`, agent body <= 40 lines. Agent definitions list the skills they must follow in a native `skills:` preload (`igx-implementer`: `igx-autonomy`, `igx-worktree`; `igx-reviewer`: `igx-autonomy`).

The execution skill `igx-autonomy` is routed to roles by [`governance/agent-control-plane/skill_routing_registry.yaml`](../governance/agent-control-plane/skill_routing_registry.yaml) and exist in both tools under the same id.

## Workflow

- **Add or change a rule/skill:** edit only `agent-env/`, then `uv run python scripts/governance/sync_agent_env.py`. Never edit generated adapters (they carry a `GENERATED` marker; hand-written files in `.cursor/` / `.claude/` are left alone).
- **Check for drift (CI, `igx_gov doctor`):** `uv run python scripts/governance/sync_agent_env.py --check`.
- **New skill:** also add it to `skill_routing_registry.yaml` and a role's `allowed_skills` (`verify_agent_skills.py`).
- Rule text is written in Cursor vocabulary (`@file`, `Task`, `explore`); the mapping to Claude Code is in `CLAUDE.md`.

## Legacy paths

Older evidence documents (`docs/project/maintainers/qualification/**`, `governance/tickets/plans/**`) still cite the former locations; they are historical and are not rewritten:

| Former | Now |
|--------|-----|
| `.cursor/rules/<id>.mdc` | `agent-env/rules/<id>.md` |
| `.cursor/skills/<id>/SKILL.md` | `agent-env/skills/<id>/SKILL.md` |
| `.cursor/plans/` | `agent-env/plans/` |

## Rollback of the goal record

Goal state lives outside Git (`<git common dir>/igx-goals/`, shadow records in `igx-goals-shadow/`); the mode is `IGX_GOAL_MODE` (`on` is the default and makes the goal record decide, `shadow` lets the old guard decide while the new code compares, `off` disables the new code). To go back to the plan guard:

1. Back up `.tmp/session/autonomy/` (active-plan pointer, `stop-state.json`, `stopped-plans.json`) and the goal directory first; do not delete either.
2. Set `IGX_GOAL_MODE=off` (or `shadow`; unset means `on`) in the environment or `.claude/settings.json` env; the old plan guard decides again.
3. Turn each live goal into a plan: `python -m scripts.hooks.igx_goal export-plan <goal> --out agent-env/plans/<name>.md` (writes the checkbox plan and the active or stopped pointer; a failed item returns as a blocked `- [!]` step). Importing that plan again (`import-plan`) gives an equivalent record.
4. Code: revert the merge commit of the change (`git revert -m 1 <sha>`); hook registrations and `role_registry.yaml` are untouched by the switch, so no policy revert is needed.
5. Durable state stays readable: nothing in the goal directory is needed by the old guard, and nothing is migrated back automatically.
