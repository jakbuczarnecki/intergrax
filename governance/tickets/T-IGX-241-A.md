# T-IGX-241-A | restore the Nexus encapsulation gate for the queue worker bootstrap (EC-01, EC-20)

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development 2d119ca2d

## Scope

`intergrax/runtime/task/worker_bootstrap.py` imported the retention sweep task name from `intergrax.runtime.nexus.artifacts.retention`, which fails the EBH-4-R1 Nexus encapsulation gate.

Change: the single definition of `ARTIFACT_RETENTION_SWEEP_TASK_NAME` moves to `intergrax.contracts.task_artifacts`; the Nexus retention module and the worker bootstrap import it from there. The value and the gate are unchanged.

## Test contract

- `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py`
- `tests/unit/runtime/task/test_worker_retention_composition.py`, `tests/unit/runtime/task/test_retention_sweep_trigger_and_evidence.py`
- `tests/qualification/pdc_x/p6_repair/test_p6r_d8_worker_bootstrap.py`, `tests/qualification/pdc_x/d8/test_d8_retention.py`

## Write set

- `governance/tickets/T-IGX-241-A.md`
- `intergrax/contracts/task_artifacts.py`
- `intergrax/runtime/nexus/artifacts/retention.py`
- `intergrax/runtime/task/worker_bootstrap.py`

## Out of scope

- The other EC-01/EC-20 evidence and the COMPAT-X changes of T-IGX-185-A (PR #1021).

## Lifecycle state

quality_gate

## Review

Independent review pending.
