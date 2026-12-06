# T-IGX-170-A | EXEC-ENV wave 1 closure (D-4, D-5, D-7, D-8, D-9, D-10)

## Scope

Close EXEC-ENV decision wave 1 records: the D-9 commit-right sentence in the role registry, decision register rows
transcribed from the 2026-12-06 Operator chat decision (D-4/F07 with the A6 text, D-5/F06, D-10/F08, D-8), the
closure of T-IGX-152-A (D-7), and the DoD-1..DoD-7 evidence of the wave. Exact write set, step 0 and tests are in the
plan (section 6).

## Plan digest

Plan digest: 545b3c0d231b3140d0c6e9542b1810675422fa7b01f42fd1055c87496b32ce6b
Plan: governance/tickets/plans/PLAN_T-IGX-170-A.md

## Approved

Approved: operator-delegate @ 2026-12-06T11:45:03+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_EXEC_ENV_WAVE_1.md@8befb120d8f18038aede86dfd044883339e11277
Delegate session: local_253bc932-6cab-4c6f-935f-1474765f4eb9

Implementer session: local_e5198970-57e0-4c2f-899c-ffac5ece2ba5

The write set includes protected paths (`governance/agent-control-plane/`, `docs/*decision_register*`), so the PR
is Operator-merged.

## Test contract

- `uv run python scripts/governance/verify_ticket_approvals.py --ticket governance/tickets/T-IGX-170-A.md`
- `uv run python scripts/governance/validate_policy_registry.py`
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`

## Out of scope

Product paths (`intergrax/`, `agents/`, `applications/`), `.github/`, `scripts/`, rulesets and GitHub settings.

## Checkpoint

- Wave PR (records and ticket scaffolds, Operator-merged): this ticket and plan, T-IGX-171-A, T-IGX-172-A with plans,
  and the wave record `DELEGATION_RECORD_EXEC_ENV_WAVE_1.md`.
- DoD evidence (DoD-1..DoD-7, plan section 3): to be recorded here after the wave steps run.

## Lifecycle state

plan_approved
