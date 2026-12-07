# T-IGX-195-A | non-model-call trace diagnostics are not LLM_CALL (EX-L-13)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Residual of EX-L-13 (commit `dc8ab5ade`): the trace bridge emitted `LLM_CALL` for diagnostics that are not model
invocations. Contract: `LLM_CALL` is written as `llm_call.v3` only (`runtime_event_payload_policy.py`), recorded by
`llm_call_recording.py` with the model input hash and context reference (TRACE-X-P4).

Delivered: routing rule, routing attempt (failed failover try), catalog miss and the historical `critic.l1_judge`
diagnostics bridge to `domain_signal` with kind `platform.diagnostic.trace`. No new spine member, no contract change.

Consumers of `LLM_CALL` checked:

- `runtime_inspection/model_projection.py` and `model_context_attribution.py` filter on the type; no code change, they
  stop seeing the diagnostics.
- ACP routing bridge: unchanged code; its event is now a diagnostic signal, the values are in `trace_payload`.
- Replay reads `TraceEvent` records (`trace_replay_bridge.py`), not runtime events; no change.
- No cost or strict-policy reader of runtime `LLM_CALL` events found.
- Delivery priority of the moved events changes from IMPORTANT to BEST_EFFORT, as for other diagnostics.

Real model calls keep emitting `LLM_CALL` through `llm_call_recording.py`.

## Finding state

No PDC register row or FRZ status is changed. Open: the `call_recorded` and `adapter_returned` model-call
diagnostics (and `core_llm` with `finish_reason`) still bridge to `LLM_CALL` with a payload the write guard rejects.

## Test contract

- `uv run pytest tests/unit/architecture/test_rw_gates_trace_bridge_schema.py tests/unit/runtime/events
  tests/unit/agents/authoring/test_acp_routing_trace_bridge.py
  tests/acceptance/llm_routing/test_catalog_miss_trace_e2e.py tests/unit/runtime/replay
  tests/qualification/inspect_01 -p no:xdist` (the new assertions are red before the bridge change)

## Write set

- `intergrax/runtime/events/trace_bridge.py`
- `tests/unit/architecture/test_rw_gates_trace_bridge_schema.py`
- `tests/unit/runtime/events/test_trace_bridge.py`
- `tests/unit/runtime/events/test_observability_emission_coverage.py`
- `tests/unit/agents/authoring/test_acp_routing_trace_bridge.py`
- `tests/acceptance/llm_routing/test_catalog_miss_trace_e2e.py`
- `governance/tickets/T-IGX-195-A.md`

## Out of scope

PDC register verdicts, the llm_call contract, new event types, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
