# T-IGX-242-A | persist the direct-path run before strict post-run governance reads it (EC-06)

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development 5617c23b5

## Scope

Post-run governance reads the run through `SQLiteRunTraceStore.read_run`, which raises `Run not found` without a `runs` row. `TaskBoundAgenticDelegate` never wrote it, so every strict direct run failed closed, ALLOW included.

Change: when governance is bound and the agent result is terminal, the delegate writes the run trace and finalizes the run once, inside the fail-closed block of the binding, before the run record save and evaluation. A write failure refuses the run.

## Test contract

- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`
- `tests/unit/runtime/governance/test_post_run_governance_binding.py`
- `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`
- `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py`

## Write set

- `governance/tickets/T-IGX-242-A.md`
- `intergrax/runtime/execution/host_task.py`
- `intergrax/runtime/execution/nexus_host_execution.py`
- `intergrax/runtime/governance/post_run_governance_binding.py`
- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`
- `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`

## Out of scope

- Replay step mapping and the `max_steps` rule (separate package).

## Lifecycle state

quality_gate

## Review

Independent review pending.
