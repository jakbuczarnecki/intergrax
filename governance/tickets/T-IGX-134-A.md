# T-IGX-134-A - Durable replay stores and fail-closed post-run governance

## Scope

See [`plans/PLAN_T-IGX-134-A.md`](plans/PLAN_T-IGX-134-A.md).

## Plan digest

Plan digest: 04294d22c1fde7ec9f8a0f4bd02d3448a62aa44cac3a6b1e7bc14f8f0d6110b3

Plan: governance/tickets/plans/PLAN_T-IGX-134-A.md

## Write set

```text
intergrax/runtime/replay/sqlite_replay_stores.py
intergrax/runtime/governance/post_run_governance_binding.py
intergrax/runtime/nexus/nexus_loop.py
intergrax/runtime/execution/host_orchestration_loop_init_spec.py
intergrax/runtime/execution/host_orchestration_environment_spec_builder.py
intergrax/runtime/execution/environment_orchestration_materialization.py
intergrax/applications/_shared/harness_host_runtime.py
tests/unit/runtime/replay/test_sqlite_replay_stores.py
tests/unit/runtime/nexus/test_nexus_loop_post_run_governance_binding.py
tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py
governance/tickets/T-IGX-134-A.md
governance/tickets/plans/PLAN_T-IGX-134-A.md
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
