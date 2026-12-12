# T-IGX-120-A - Durable tenant-scoped execution metrics store

## Scope

See [`plans/PLAN_T-IGX-120-A.md`](plans/PLAN_T-IGX-120-A.md).

## Plan digest

Plan digest: e4324327e882c175f7d04be455f9c296009f630ed8aa14bbbb79007613a04f21

Plan: governance/tickets/plans/PLAN_T-IGX-120-A.md

## Write set

```text
intergrax/runtime/governance/sqlite_execution_metrics_store.py
tests/unit/runtime/governance/test_sqlite_execution_metrics_store.py
tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py
governance/tickets/T-IGX-120-A.md
governance/tickets/plans/PLAN_T-IGX-120-A.md
```

## Test contract

- Plan tests including the STATE-X closed-world gate, `uv run ruff check` on changed paths, `git diff --check`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

As in the plan. No G6, IIAC or FRZ verdict.

## Approved

Approved: operator-delegate @ 2026-12-05T07:02:29+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_T-IGX-120-A.md@c9f497fc1e40a3e74a8e173ac97f0c2de9d81b77
Delegate session: local_e188756e-30c2-44cb-99ca-87209a49356d

Implementer session: local_58295274-983c-4f0d-ae83-e8c262b498ab

Correction note dated 2026-12-05: the `Delegate session:` line and the `Implementer session:` field above were added
after the merge of PR 910. The approval record failed `verify_ticket_approvals` at the time of that merge. This
correction does not make that merge correctly approved. The plan digest, the `Approved:` line and its date are
unchanged. Commission: section 5 of the delegation record on the current tree (added after the sha referenced above).

## Lifecycle state

plan_approved
