# T-IGX-415-A | Execution Environment: raise the parallel igx-implementer limit from 2 to 6

Mandate: governance/mandates/M-000.yaml
Implementer session: local_ad858da3-878b-453c-91c5-ae68c80a4512

## Scope

Operator chat task (English rendering): raise the maximum number of `igx-implementer` agents working in parallel from
2 to 6 per orchestrator, as an experimental upper bound without a prior resource benchmark. The role registry stays
the only canonical source of the limit. Limits of other roles (including `best-of-n-runner`), the pytest budget and
admission, the RAM floor, worktree isolation, disjoint write sets and guarded merge are unchanged.

The Codex total child cap in `.codex/config.toml` is raised from 3 to 6, otherwise Codex could not reach the limit.
The two regenerated adapter fragments also pick up role descriptions that were already stale on `development`.
Protected paths: the Operator merges this PR.

## Write set

- `governance/agent-control-plane/role_registry.yaml`
- `governance/agent-control-plane/adapters/`
- `governance/TRUSTED_POLICY_PIN.yaml`
- `governance/tickets/T-IGX-415-A.md`
- `agent-env/skills/igx-devos-parallel-orchestration/SKILL.md`
- `.agents/skills/igx-autonomy/SKILL.md`
- `.codex/AGENTS.md`, `.codex/README.md`, `.codex/config.toml`, `.codex/agents/igx-implementer.toml`
- `.cursor/skills/igx-native-run-plan/SKILL.md`
- `AGENTS.override.md`, `GEMINI.md`
- `docs/project/technical/devos/AGENT-ARCHITECTURE.md`, `PARALLEL-EXECUTION.md`, `CURSOR_SOFTWARE_FACTORY.md`
- `tests/unit/governance/test_agent_role_routing.py`, `test_codex_agent_env.py`, `test_claude_surface_unchanged.py`

## Test contract

`uv run pytest` on the governance tests for role routing, Codex and agent-env adapters and the Claude surface pins;
`uv run python scripts/governance/sync_agent_env.py --check`.

## Lifecycle state

quality_gate
