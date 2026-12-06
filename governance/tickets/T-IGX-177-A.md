# T-IGX-177-A | mandate-level authorization (Product First execution architecture)

## Scope

A routine product package inside an Operator-approved mandate (`governance/mandates/M-NNN.yaml` on
`origin/development`) merges through `igx_gov merge` without an approval block, a Delegate session, an exact-ID
delegation record or a plan published beforehand. Everything else stays fail-closed; the legacy approval path keeps
working for tickets already on `origin/development`, and a new ticket without a mandate is Operator-merged. The Stop
hook refuses an early `PLAN COMPLETE`, supports blocked `- [!]` steps and binds the plan to its owner session. Exact
write set and tests are in the plan.

## Plan digest

Plan digest: fe58c2ee291463575d687578c268883587352f54273ff92e40464b846319e19d
Plan: governance/tickets/plans/PLAN_T-IGX-177-A.md

## Test contract

- `uv run pytest tests/unit/governance -q`.
- `uv run python scripts/governance/sync_agent_env.py --check`; `uv run python scripts/governance/verify_trusted_policy_pin.py`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Roadmaps, historical tickets and records, exceptions files, any real mandate file, skill renames, CI workflows,
GitHub settings, `intergrax/`, `agents/`, `applications/`, merge (Operator).

## Lifecycle state

plan_pending
