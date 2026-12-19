# T-IGX-215-A: clear LKW red tests by common root cause (ARCH-FREEZE)

Mandate: governance/mandates/M-002.yaml

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- Host composition gaps fixed in the product: tenant-scoped RAG LLM adapter wiring, LKW `log` notification channel binding, host tenant and sandbox root in `.env.example`, model runtime proof composition.
- LKW tests brought to the current fail-closed contracts through one shared composition helper; no skips, xfails or loosened assertions.

## Test contract

- `uv run pytest applications/local_workspace_application tests/unit/applications/local_workspace_application -q`

## Write set

- `applications/local_workspace_application/.env.example`
- `applications/local_workspace_application/host/environment_profile.py`
- `applications/local_workspace_application/model_runtime_proof/runtime.py`
- `applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py`
- `applications/local_workspace_application/tests/background_ingest/test_background_ingest_handler.py`
- `applications/local_workspace_application/tests/background_ingest/test_background_ingest_worker_handler.py`
- `applications/local_workspace_application/tests/file_watcher/test_execution_identity.py`
- `applications/local_workspace_application/tests/host/test_connected_source_host_wiring.py`
- `applications/local_workspace_application/tests/host/test_deployment_operations.py`
- `applications/local_workspace_application/tests/host/test_execution_surface_convergence.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_canonical_execution.py`
- `applications/local_workspace_application/tests/host/test_lkw_fastapi_lifecycle.py`
- `applications/local_workspace_application/tests/host/test_lkw_production_host_bootstrap.py`
- `applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py`
- `applications/local_workspace_application/tests/host/test_local_workspace_environment_profile.py`
- `applications/local_workspace_application/tests/host/test_local_workspace_host_smoke.py`
- `applications/local_workspace_application/tests/host/test_local_workspace_observability_export_settings.py`
- `applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py`
- `applications/local_workspace_application/tests/host/test_slack_companion_lifecycle.py`
- `applications/local_workspace_application/tests/host/test_task_executor.py`
- `applications/local_workspace_application/tests/hosting/test_hosted_foreground.py`
- `applications/local_workspace_application/tests/lkw_ac3_projection.py`
- `applications/local_workspace_application/tests/lkw_test_composition.py`
- `applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py`
- `applications/local_workspace_application/tests/serving/test_lkw_fastapi_public_surface.py`
- `applications/local_workspace_application/tests/serving/test_lkw_intake_execution_identity.py`
- `applications/local_workspace_application/tests/test_evidence_slice.py`
- `applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py`
- `applications/local_workspace_application/tests/test_lkw_evidence_metadata.py`
- `applications/local_workspace_application/tests/test_lkw_sentry_proof_endpoint.py`
- `applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py`
- `applications/local_workspace_application/tests/workspaces/test_knowledge_access_indexed_live_reuse_proof.py`
- `applications/local_workspace_application/tests/workspaces/test_knowledge_intake_foundation.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_file_intake.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_hardening.py`
- `applications/local_workspace_application/tests/workspaces/test_scoped_ask_service.py`
- `applications/local_workspace_application/tests/workspaces/test_source_candidate_intake.py`
- `applications/local_workspace_application/tests/workspaces/test_source_list_safe_projection.py`
- `applications/local_workspace_application/tests/workspaces/test_tenant_connection_product_orchestration.py`
- `applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py`
- `applications/local_workspace_application/tests/workspaces/test_web_url_ingestion.py`
- `applications/local_workspace_application/tests/workspaces/test_workspace_lifecycle.py`
- `governance/tickets/T-IGX-215-A.md`
- `intergrax/applications/_shared/environment_wiring.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_authority.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_bootstrap_conformance.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_constructor_seam.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_queue_dependencies.py`
- `tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof.py`
- `tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py`
- `tests/unit/applications/local_workspace_application/test_lkw_host_runtime_composition_authority.py`

## Out of scope

- Wiring `memory_admission_evidence` and `agent_contract_authority` into the LKW product host (follow-up).
- Execution Environment, `agent-env/`, `platform_proofs/`.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 1de9de94c042d6c288f3697481c4464a7b080153
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Reviewed PR: #1059 merged as 78e10d66a3645d158d1c7062e3b0ac2923056b3c
