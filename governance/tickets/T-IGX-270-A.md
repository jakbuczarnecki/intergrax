# T-IGX-270-A | EC-21 / EC-22 defects and evidence: scheduler notification loss and KV pin retry block

Mandate: governance/mandates/M-003.yaml
Implementer session: local_0dc738d1-e908-4814-a40c-3b93f86c92de

## Scope

- Scheduler: a notification delivery failure no longer loses a due resume (a missing notifier stays fail-closed).
- Integration pin stores: an index entry whose subject row was never written no longer blocks the retry that writes it.
- Evidence: stronger SCHED gates, stored v1 execution-intent projection tests, a dated EC-21/EC-22 evidence receipt,
  one broken documentation link.

## Test contract

- `uv run pytest -p no:xdist tests/qualification/sched_01 tests/unit/runtime/long_running`
- `uv run pytest -p no:xdist tests/unit/applications/integrations tests/unit/integrations/test_trace_x_p5_r2_p3_configured_relational_execution.py`
- `uv run pytest -p no:xdist tests/unit/tools/test_marketplace_tool_execution_intent_v1_projection.py`

## Write set

- `intergrax/runtime/long_running/scheduler.py`
- `intergrax/applications/_shared/integrations/persistence.py`
- `intergrax/integrations/contracts/execution_integration_configuration_pinning.py`
- `intergrax/integrations/execution_bound_integration_resolution.py`
- `intergrax/integrations/execution_integration_configuration_pin_reconciliation.py`
- `tests/qualification/sched_01/catalog.py`
- `tests/qualification/sched_01/test_sched_01_gates.py`
- `tests/unit/applications/integrations/test_trace_x_p5_r2_p2_persistence.py`
- `tests/unit/integrations/test_trace_x_p5_r2_p3_configured_relational_execution.py`
- `tests/unit/tools/test_marketplace_tool_execution_intent_v1_projection.py`
- `docs/project/maintainers/qualification/EC21_EC22_EVIDENCE_RECEIPT.md`
- `docs/project/maintainers/qualification/TRACE_X_P5_R2_P3_R1_R1_R1_R1_R1_R1_R1_TARGET_COMPATIBILITY_AND_INTENT_IDENTITY_FINAL_RECONCILIATION.md`
- `governance/tickets/T-IGX-270-A.md`

## Out of scope

- Closing roadmap rows or campaign registers; the two pre-existing red tests named in the receipt.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
