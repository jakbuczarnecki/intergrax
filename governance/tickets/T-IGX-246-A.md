# T-IGX-246-A | restore the Nexus encapsulation gate for the strict post-run governance composition

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development e972a6408

## Scope

`applications/governed_contractor_application/host/strict_post_run_governance_composition.py` (PR #1016) imports `SQLiteRunTraceStore` from `intergrax.runtime.nexus`, which fails the EBH-4-R1 Nexus encapsulation gate.

Change: build the trace store through the Execution Engine factory `create_sqlite_run_trace_store`, as other applications already do. Behavior and the gate are unchanged.

## Test contract

- `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py`
- `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py`
- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`

## Write set

- `governance/tickets/T-IGX-246-A.md`
- `applications/governed_contractor_application/host/strict_post_run_governance_composition.py`

## Out of scope

- The ALLOW-path refusal of the strict post-run smoke (T-IGX-242-A, PR #1087) and the max_steps block (T-IGX-243-A, PR #1095).

## Lifecycle state

quality_gate

## Review

Independent review pending.
