# T-IGX-120-B - GCA strict host governance scope for host smoke 3/3

## Scope

See [`plans/PLAN_T-IGX-120-B.md`](plans/PLAN_T-IGX-120-B.md).

## Plan digest

Plan digest: 1c2fa241e1fbe670e03277d2fe8712840b42fad6c9425198fd3298a357e63ffe

Plan: governance/tickets/plans/PLAN_T-IGX-120-B.md

## Write set

```text
applications/governed_contractor_application/host/factory.py
applications/governed_contractor_application/host/governed_contractor_host_runtime_composition.py
applications/governed_contractor_application/host/settings.py
applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py
applications/governed_contractor_application/tests/host/**
agents/external_contractor_adapter/tests/test_strict_host_dependency_injection.py
governance/tickets/T-IGX-120-B.md
governance/tickets/plans/PLAN_T-IGX-120-B.md
```

## Test contract

- Plan tests, `uv run ruff check` on changed paths, `git diff --check`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

As in the plan. No G6, IIAC or FRZ verdict.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
