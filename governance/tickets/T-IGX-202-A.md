# T-IGX-202-A | trace bridge model-call diagnostics and TRACE-X surfaces (KR-20)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- No trace diagnostic bridges to LLM_CALL: call_recorded, adapter_returned and core_llm diagnostics with
  finish_reason become platform.diagnostic.trace signals. llm_call.v3 evidence stays with the model-call recorder.
- KR-20 TRACE-X reds: register the two forwarding `stream_with_tools` wrappers (not adapter calls), drop the
  orphan Claude row, resync production composition sites (line drift; three agent stubs consolidated into
  `build_stub_agent_runtime_context`).
- The ADAS search budget admission is renamed to `admit_search_root`: `admit_root_execution` is the
  effective-profile execution admission verb and the search policy is not a profile surface.

## Test contract

- `uv run pytest tests/unit/architecture/test_rw_gates_trace_bridge_schema.py tests/unit/runtime/events/test_trace_bridge.py`
- `uv run pytest tests/qualification/trace_x tests/unit/runtime/adaptive/agent_design_search tests/integration/runtime/adaptive/agent_design_search`

## Write set

- `intergrax/runtime/events/trace_bridge.py`
- `tests/unit/architecture/test_rw_gates_trace_bridge_schema.py`
- `tests/unit/runtime/events/test_trace_bridge.py`
- `intergrax/runtime/adaptive/agent_design_search/search_policy.py`
- `intergrax/runtime/adaptive/agent_design_search/search_controller.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py`
- `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py`
- `tests/qualification/trace_x/_trace_x_p4_model_surface_registry.py`
- `tests/qualification/trace_x/_trace_x_p4_production_composition_registry.py`
- `governance/tickets/T-IGX-202-A.md`

## Out of scope

Contracts, spine members, register rows, mandate-excluded paths, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ bc16ce52b0d48b4993eb677c9398ae95cbf4d26a
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
