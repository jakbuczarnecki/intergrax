# T-IGX-188-A | runtime event and scenario contracts: memory admission evidence

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

`build_scenario_runtime_from_environment` accepts optional platform-owned `memory_admission_evidence`, passes it to
`wire_application_environment`, and keeps it across scenario rebuilds. Without it STRICT organization memory
admission still fails closed (`ORG_STORE_NOT_DURABLE`). Production code creates no evidence.

Follow-up (orchestrator decision under M-002):

- Publication spine budget is 59, equal to the member count, recorded in ADR-OBS-003 and OBSERVABILITY.md. The TRACE-X
  P4-R1 authority makes the 59th member a spine value.
- `build_scenario_production_runtime` passes the evidence through; scenario rebuilds keep `document_store`.
- Profile and diagnostic readiness tests: test-setup defects (undefined helper name, missing strict backends). A STRICT
  build without a document store is denied by the profile revision requirement before diagnostics are checked.
- EX-L-13 step events were already fixed by PR #1008.
- Bridged `LLM_CALL` is unchanged: `runtime_inspection/model_projection.py` projects every `LLM_CALL` event and ACP routing
  rule evidence (`record_acp_routing_rule_evaluation`) is emitted through the bridge as `LLM_CALL`.

## Test contract

- `uv run pytest tests/unit/applications/test_scenario_runtime_baseline.py tests/unit/applications/test_scenario_runtime_profiles.py tests/unit/applications/test_diagnostic_readiness_composition.py tests/unit/runtime/events/test_spine_consolidation.py`

## Write set

- `intergrax/applications/_shared/scenario_runtime_baseline.py`
- `intergrax/applications/_shared/scenario_runtime_profiles.py`
- `intergrax/runtime/events/spine_consolidation.py`
- `tests/unit/applications/scenario_runtime_test_support.py`
- `tests/unit/applications/test_scenario_runtime_baseline.py`
- `tests/unit/applications/test_scenario_runtime_profiles.py`
- `tests/unit/applications/test_diagnostic_readiness_composition.py`
- `tests/unit/runtime/events/test_spine_consolidation.py`
- `docs/project/architecture/OBSERVABILITY.md`
- `docs/project/technical/adr/entries/2026-06-17/ADR-OBS-003.md`
- `governance/tickets/T-IGX-188-A.md`

## Out of scope

TRACE-X event design, PDC register verdicts, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
