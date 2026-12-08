# T-IGX-416-A | Precise protected-path classification for environment templates and local fixtures

Implementer session: local_ad858da3-878b-453c-91c5-ae68c80a4512

## Authorization

No mandate: the write set is outside `M-000` (merge policy and guard tests are protected paths). The ticket is a
plain record that authorizes nothing; the change takes effect only by the Operator's own merge of the pull request.

## Scope

Operator order "EXECUTION ENVIRONMENT - PROTECTED PATHS PRECISION": ordinary product and test changes must merge to
`development` without an Operator merge only because of a file name.

- `[!d]*.env*` becomes a glob set with the same matches except names ending exactly in `.env.example`.
- `**/conftest.py` becomes the global, suite-wide, qualification, governance and script fixtures only.
- Other broad entries are unchanged: on the open PRs they match real security, policy and sandbox code.
- No change of the guard code, mandates, protected_paths, tiers or ticket requirements.

## Write set

- `governance/merge_policy/protected_paths.yaml`
- `tests/unit/governance/test_agent_merge_guard.py`
- `governance/tickets/T-IGX-416-A.md`

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py -q`
- `uv run python scripts/governance/sync_agent_env.py --check`

## Lifecycle state

draft
