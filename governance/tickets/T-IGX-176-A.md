# T-IGX-176-A | targeted correction: merge-commit tree check, SDD activation source, canonical consistency

## Scope

F01: `verify_merge_commit` compares the merge commit tree with the clean `git merge-tree --write-tree` result of the
fetched base and the head (parents check unchanged). F03: IGX-SDD activates only from the Operator's authorization,
never from roadmap, ticket or plan text alone. F04: the Stop hook allows `WAITING:`; canonical texts agree on
orchestrator publication, pytest limits, branch currency and the Stop hook. Exact write set and tests are in the plan.

## Plan digest

Plan digest: c807c701db042d629e63254806b61d8402493e4cfdf7062be0c5f9325b7f3176
Plan: governance/tickets/plans/PLAN_T-IGX-176-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_agent_merge_verify_git.py tests/unit/governance/test_stop_guard.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_agent_env_sync.py tests/unit/governance/test_codex_agent_env.py -q`.
- `uv run python scripts/governance/verify_trusted_policy_pin.py`.
- `uv run python scripts/governance/sync_agent_env.py --check`.

## Out of scope

Merge policy yaml, C1-C8 logic, `agent-env/rules/intergrax-core.md`, roadmaps, historical tickets and records, CI
workflows, GitHub settings, `intergrax/`, `agents/`, `applications/`, merge.

## Lifecycle state

plan_pending
