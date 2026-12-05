# T-IGX-144-A | Make the held-path freeze git-failure test location-independent (CI hotfix)

## Scope

Fix the `governance-fast` failure of `test_git_failure_is_an_error` in
`tests/unit/governance/test_pfp_post_freeze_policy_gate.py`. The fixture directory `plain` sits under pytest
basetemp, which the repo conftest places inside the checkout, so git discovers the parent repository and the guard
exits 0 instead of 2. The test now writes a dangling `.git` file (`gitdir: missing-gitdir`) into `plain` so git
discovery fails deterministically. The assertion (exit code 2) and the guard stay unchanged. No product path, no
`agent-env/` edits.

Origin: orchestrator session commissioned this CI hotfix on Operator request 2026-12-05 ("prepare the fix for
point 1").

Renumbered from T-IGX-143-A to T-IGX-144-A on 2026-12-05 because of an ID collision with the T-IGX-143-A merged in PR 913.

Write set: `tests/unit/governance/test_pfp_post_freeze_policy_gate.py`, this ticket and its plan.

## Plan digest

Plan digest: 57912ac0c79725abedd49955866714e9c8e750e6b6b338f5d40e1f95dc78b31e
Plan: governance/tickets/plans/PLAN_T-IGX-144-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, `scripts/governance/verify_held_path_freeze.py` (the guard),
the repo conftest and its basetemp placement, other tests, GitHub settings, merge.

## Checkpoint

2026-12-05: `test_pfp_post_freeze_policy_gate.py` in one pytest process with basetemp inside a checkout: 64 passed.

## Lifecycle state

quality_gate
