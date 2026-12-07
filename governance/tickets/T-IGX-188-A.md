# T-IGX-188-A | runtime event and scenario contracts: memory admission evidence

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

`build_scenario_runtime_from_environment` accepts optional platform-owned `memory_admission_evidence`, passes it to
`wire_application_environment`, and keeps it across scenario rebuilds. Without it STRICT organization memory
admission still fails closed (`ORG_STORE_NOT_DURABLE`). Production code creates no evidence.

Two further defects of the same package were examined and need no code change here:

- Publication spine budget (59 > 58): stays red. Moving `INTEGRATION_CONFIGURATION_PROVENANCE_REQUIREMENT_COMMITTED`
  to `DOMAIN_SIGNAL` is not supported: the TRACE-X P4-R1 reconstruction authority locks it as a new
  `RuntimeEventType` spine value, and `DOMAIN_SIGNAL` delivery is best-effort while the requirement is critical.
- EX-L-13 step events: already fixed by PR #1008 (the named finalized-trace test passes). Bridged `LLM_CALL`
  (`llm_call.v1` from the trace bridge against strict `llm_call.v3`) stays open.

## Test contract

- `uv run pytest tests/unit/applications/test_scenario_runtime_baseline.py` (strict cases red before the change)

## Write set

- `intergrax/applications/_shared/scenario_runtime_baseline.py`
- `tests/unit/applications/test_scenario_runtime_baseline.py`
- `governance/tickets/T-IGX-188-A.md`

## Out of scope

Spine budget value, TRACE-X event design, bridged `LLM_CALL` semantics, `build_scenario_production_runtime`, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
