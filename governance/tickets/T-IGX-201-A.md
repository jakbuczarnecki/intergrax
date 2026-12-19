# T-IGX-201-A | governance wiring tests and explicit side-effect port for hosted lab agents

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- `test_agent_runtime_governance_wiring.py`: 7 pre-existing failures; the registry helper now declares the skill profile
  that composition-bound registration requires.
- `test_runtime_context_agent_runtime_governance.py`: close the built tool invoker so the run exits.
- `harden_2a_concurrency_proof_worker.py`: two broken import statements (syntax errors).
- Harness host: resolve the side-effect authorization port before agent builders run and pass it explicitly to hosted
  lab agents. No allow default; without a port strict composition still fails closed.
- `test_secrets_not_in_evidence`: set a test Qdrant tenant id (test setup; the provider requires it).

## Test contract

- `uv run pytest tests/unit/applications/test_agent_runtime_governance_wiring.py tests/unit/runtime/governance/test_runtime_context_agent_runtime_governance.py tests/unit/applications/test_hosted_lab_agent_side_effect_port.py tests/unit/platform_proofs/scenarios/verified_product_identification/test_storage_bootstrap_operator.py`

## Write set

- `applications/attestation_demo/host/factory.py`
- `applications/intergrax_assistant_application/host/factory.py`
- `applications/lab_application/host/factory.py`
- `intergrax/applications/_shared/application_composition_context.py`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/applications/_shared/lab_harness_context.py`
- `intergrax/runtime/execution/lab_reference_agent_runtime.py`
- `tests/integration/applications/architecture/harden_2a_concurrency_proof_worker.py`
- `tests/unit/applications/test_agent_runtime_governance_wiring.py`
- `tests/unit/applications/test_hosted_lab_agent_side_effect_port.py`
- `tests/unit/platform_proofs/scenarios/verified_product_identification/test_storage_bootstrap_operator.py`
- `tests/unit/runtime/governance/test_runtime_context_agent_runtime_governance.py`
- `governance/tickets/T-IGX-201-A.md`

## Out of scope

Files of open PR #1028, mandate-excluded paths, register rows, live vendors, Docker, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 937f8ce1ef8895f38943a7aba10c63317475a2af
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
