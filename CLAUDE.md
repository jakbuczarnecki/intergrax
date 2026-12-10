# Intergrax - Claude Code rules

@AGENTS.md

Rules, skills and plans live in [`agent-env/`](agent-env/README.md) (single source of truth, shared with Cursor); `.claude/` and `.cursor/` hold only generated adapters. Multi-step orders run as goals (`/igx-autonomy`, `/igx-run-plan`). Worktrees: skill `/igx-worktree`. Subagents: `Agent` tool (`igx-implementer`, native `Explore`/`Plan`; `general-purpose` is denied); separate worktree = `isolation: worktree`.

<!-- BEGIN agent-env:generated (scripts/governance/sync_agent_env.py) - do not edit; edit agent-env/rules/ and re-run -->
@agent-env/rules/intergrax-core.md
@agent-env/rules/intergrax-english-only-commits.md
On-demand rules (skills, canonical text in `agent-env/rules/`): `/intergrax-ci-hotfix`, `/intergrax-env-vendor-qualification`, `/intergrax-independent-audit`, `/intergrax-iteration`, `/intergrax-orchestrator-handoff`, `/intergrax-scenario-factory`
<!-- END agent-env:generated -->
