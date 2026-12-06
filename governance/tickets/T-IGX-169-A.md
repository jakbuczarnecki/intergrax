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

## Approved

Approved: operator-delegate @ 2026-12-06T11:46:25+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_EXEC_ENV_WAVE_1.md@8befb120d8f18038aede86dfd044883339e11277
Delegate session: local_253bc932-6cab-4c6f-935f-1474765f4eb9

Implementer session: local_296b9c25-ed52-4c84-8582-a59bf58b6e5a

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py -q`.

## Out of scope

`.github/`, GitHub rulesets and settings, `scripts/governance/agent_merge.py`, speeding up either job, `intergrax/`,
`agents/`, `applications/`, any other check, merge.

## Review

Review: PASS @ 54f05fa3fd4d1c74c943f8dd2a6ab0d065d11931
Reviewer session: local_facf9ef3-de69-4aa7-b6ef-7e195d8929c0

## Lifecycle state

plan_approved
