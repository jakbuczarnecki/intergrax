# T-IGX-192-A | known-red rows KR-03, KR-04, KR-07, KR-26, KR-28 (second batch)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Root fixes for known-red register rows (`known_red_register.v1.json`):

- KR-03: the strict reference harness could not declare TOOL dependency-concurrency admission, so no strict context
  could be built. `LabHarnessContext` now carries the declared configuration (from the environment profile); without a
  declaration strict mode still fails closed.
- KR-04: ACP token-budget tests bind the admitted governance identity that PRE_MODEL governance requires.
- KR-07: tool wiring handed consumers the vendor document-store integration instead of its `DocumentStore`.
- KR-26: `verify_b5_publication_tree` accepts the closed set `qualification_at_<TES>` / `freeze_normal_at_<TES>`.
- KR-28: acceptance tests patch the canonical adapter factory; routing hooks and the model-routing qualifier now see
  the evaluating adapter behind the model-call evidence wrapper.

KR-20, KR-23 and KR-27 are measured only (result in the PR body). The register itself is not changed.

## Test contract

- `uv run pytest tests/unit/agents/test_reference_harness_strict.py tests/unit/agents/test_acp_token_budget_enforcement.py tests/unit/agents/test_acp_token_budget_reactions.py tests/unit/agents/test_acp_token_usage_metering.py tests/acceptance/llm_routing/test_mid_run_budget_routing_e2e.py tests/acceptance/llm_routing/test_production_metering_routing_e2e.py tests/unit/runtime/nexus/test_routing_hooks_through_evidence_wrapper.py tests/unit/tools/test_document_store_surface_wiring.py tests/qualification/ent_audit_x/unit/test_b5_publication_verifier.py`

## Write set

- `agents/model_routing_qualifier/steps/model_routing_job.py`
- `intergrax/agents/reference_harness.py`
- `intergrax/applications/_shared/integration_tool_wiring.py`
- `intergrax/applications/_shared/lab_harness_context.py`
- `intergrax/platform/enterprise_audit/validators.py`
- `intergrax/runtime/execution/agent_runtime_context.py`
- `intergrax/runtime/execution/lab_reference_agent_runtime.py`
- `intergrax/runtime/llm/model_call_runtime_evidence_adapter.py`
- `intergrax/runtime/nexus/engine/runtime_state.py`
- `intergrax/tools/registry/wiring.py`
- `tests/acceptance/llm_routing/test_mid_run_budget_routing_e2e.py`
- `tests/acceptance/llm_routing/test_production_metering_routing_e2e.py`
- `tests/integration/applications/architecture/harden_1c_restart_proof_worker.py`
- `tests/qualification/ent_audit_x/unit/test_b5_publication_verifier.py`
- `tests/unit/agents/conftest.py`
- `tests/unit/agents/test_acp_token_budget_enforcement.py`
- `tests/unit/agents/test_acp_token_budget_reactions.py`
- `tests/unit/agents/test_acp_token_usage_metering.py`
- `tests/unit/agents/test_reference_harness_strict.py`
- `tests/unit/runtime/nexus/test_routing_hooks_through_evidence_wrapper.py`
- `tests/unit/tools/test_document_store_surface_wiring.py`
- `governance/tickets/T-IGX-192-A.md`

## Out of scope

KR-15..19 and KR-24, `intergrax/runtime/events/`, golden-dataset/eval and history admission code, register rows,
live vendors, Docker, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
