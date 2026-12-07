# T-IGX-202-A | trace bridge model-call diagnostics and TRACE-X surfaces (KR-20)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- No trace diagnostic bridges to LLM_CALL: call_recorded, adapter_returned and core_llm diagnostics with
  finish_reason become platform.diagnostic.trace signals. llm_call.v3 evidence stays with the model-call recorder.
- KR-20 TRACE-X model-call surface classification: not done yet.

## Test contract

- `uv run pytest tests/unit/architecture/test_rw_gates_trace_bridge_schema.py tests/unit/runtime/events/test_trace_bridge.py`

## Write set

- `intergrax/runtime/events/trace_bridge.py`
- `tests/unit/architecture/test_rw_gates_trace_bridge_schema.py`
- `tests/unit/runtime/events/test_trace_bridge.py`
- `governance/tickets/T-IGX-202-A.md`

## Out of scope

Contracts, spine members, register rows, mandate-excluded paths, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending.
