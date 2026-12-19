# T-IGX-298-A | Finish a deferred persisted trace through the neutral orchestration session

Mandate: governance/mandates/M-000.yaml
Implementer session: local_64984126-e4aa-477f-a419-3971ed4119cf

## Scope

Operator order (English rendering of BV-04): bring the existing scenario "AI Incident Investigation with Independent
Verification" to an executable, independently verified public Scenario Proof; platform changes outside the scenario
directory go as separate standard product packages.

Scenario composition roots can hold and take a deferred persisted trace through
`ApplicationHostOrchestrationSession.trace_lifecycle`, but cannot finish it: the only finisher is
`NexusLoop.finalize_deferred_persisted_trace`, and `ScenarioRuntimeComposition` no longer exposes the Nexus loop
(port boundary). The incident scenario still calls `platform.nexus_loop` (`scenario.py:415`), which is the first cause
of its 75 red tests and of the red canonical proof run. This package adds the missing port method; re-adding the Nexus
loop to the composition stays rejected.

- `HostOrchestrationApplicationWiringTarget.finalize_deferred_persisted_trace(deferred)` (contract).
- `EnvironmentOrchestrationMaterialization` delegates it to the private Nexus backend.
- `HostOrchestrationTraceLifecycleControl` delegates it to its target.

The scenario call site moves to the port in the separate package T-IGX-297-A (mandate M-008, scenario directory).

## Test contract

- `uv run pytest tests/unit/runtime/execution/test_t_igx_298_a_trace_finalize_port.py tests/unit/platform_proofs/scenarios/ai_incident_investigation`
  (new tests pass; the scenario suite stays at 75 failed / 212 passed until T-IGX-297-A, unchanged causes).

## Write set

- `governance/tickets/T-IGX-298-A.md`
- `intergrax/contracts/host_orchestration_application_wiring_target.py`
- `intergrax/runtime/execution/application_host_orchestration_session.py`
- `intergrax/runtime/execution/environment_orchestration_materialization.py`
- `tests/unit/runtime/execution/test_t_igx_298_a_trace_finalize_port.py`

## Out of scope

- Any file under `platform_proofs/` (M-008, T-IGX-297-A).
- The RAG LLM resolution in `wire_application_environment` when a scenario passes an LLM override.

## Lifecycle state

quality_gate

## Review


Review: PASS @ a0c67a1f5543b58e8d1fc118b71be7462903644a
Reviewer session: local_f82e9822-316c-461b-b3cd-48c4415d692a
