# T-IGX-157-A | governance-fast informational for development, required for main

## Scope

The Operator removes `Regression gate / governance-fast` from the required checks of ruleset 26771061 (`development`);
`main` (ruleset 20844442) keeps it. This ticket aligns the repo-side merge controls so agents no longer wait for or
require that job when merging into `development`: new `informational_checks` list in the merge policy and its reader
in `agent_merge.py` (fail-closed, `expected_red` unchanged), the docs profile of `igx_integrator.py`, the matching
docs and tests. The job itself still runs on every PR. Exact write set and tests are in the plan.

## Plan digest

Plan digest: 2b43bd98a7c4c5fbb1baf221f9219a13e69f6c3adf363b8d92e159563ecd08b3
Plan: governance/tickets/plans/PLAN_T-IGX-157-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_cursor_integrator.py tests/unit/governance/test_claude_surface_unchanged.py -q` plus the trusted policy pin tests.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`.github/`, GitHub rulesets and settings, speeding up `governance-fast` (T-IGX-156-A), `intergrax/`, `agents/`,
`applications/`, `main` protection, merge.

## Lifecycle state

plan_pending
