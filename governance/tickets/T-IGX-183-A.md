# T-IGX-183-A | ARCH-FREEZE known-red residue (agent-executable reds)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
History: preserve

## Scope

Fix the known-red tests whose root cause is clear and whose fix weakens no gate:

- RuntimeEvent execution-id gate still pointed at `intergrax/agents/uaep.py`, moved to
  `intergrax/runtime/nexus/uaep/uaep_executor.py`.
- `runtime/execution` imported `RuntimeEventPersistence`; the host internal composition now holds the
  evidence persistence port.
- Nexus worker and queue dispatcher imported the optional `celery` package at module import time.

Not in scope: the known-red register (read-only), the publication spine budget, the strict scenario
composition fixture, the KR-15 compat_x inventory drift.

## Test contract

- `uv run pytest tests/unit/runtime/events/test_evidence_persistence_boundary.py tests/unit/runtime/architecture/test_ue_9b_runtime_event_execution_id_gate.py tests/unit/runtime/task/test_nexus_worker_governance_admission.py`

## Write set

- `tests/unit/runtime/architecture/test_ue_9b_runtime_event_execution_id_gate.py`
- `intergrax/runtime/execution/harness_host_internal_composition.py`
- `intergrax/applications/_shared/harness_host_composition.py`
- `intergrax/runtime/task/worker_bootstrap.py`
- `intergrax/queueing/worker/dispatcher.py`
- `governance/tickets/T-IGX-183-A.md`

## Lifecycle state

quality_gate

## Review

Pending independent review.

Review: PASS @ 4993031c6c720e541bdc8546c6ff438dda07f869
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
