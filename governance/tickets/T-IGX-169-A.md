# T-IGX-169-A | slow non-required checks informational for development

## Scope

Add `Regression gate / evol-x-b4-preflight` and `Enterprise audit (ENT-AUDIT-X) / ent-audit-fast` to
`informational_checks` in `governance/merge_policy/protected_paths.yaml`. Both run on every PR, are slow (~8 and
~11-17 min), are not required on `development` and are not in `required_checks`, but a pending one still blocks
`igx_gov merge` (C3). C3 stays fail-closed for every other non-green check. Test coverage in
`test_agent_merge_guard.py`. Exact write set and tests are in the plan.

## Plan digest

Plan digest: 43adfe4ccd351ebf8a8b874411552b9797baa6dd582eef81d3e0207dad615139
Plan: governance/tickets/plans/PLAN_T-IGX-169-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py -q`.

## Out of scope

`.github/`, GitHub rulesets and settings, `scripts/governance/agent_merge.py`, speeding up either job, `intergrax/`,
`agents/`, `applications/`, any other check, merge.

## Lifecycle state

plan_pending
