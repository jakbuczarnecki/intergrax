# T-IGX-203-A | ARCH-FREEZE EX-D7-03: durable producer identity

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

The three remaining durable queue producers set `TaskRequest.identity` from their real caller context, or fail
closed with `producer_identity_required`. No identity is minted or defaulted.

- Queued host adapter: `ExecutionRequest.user_id`, trace from `metadata["request_id"]`.
- Vendor knowledge sync: originating principal carried on the job (`origin_principal_id`, `origin_trace_id`), so
  continuation and recovery keep it; jobs without it are refused.
- `message_bus.enqueue` tool: principal of the bound governed execution task of the same tenant.

## Test contract

- `uv run pytest tests/unit/queueing/test_rw_recovery_producer_identity.py tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py tests/unit/runtime/vendor_knowledge`

## Write set

- `applications/local_workspace_application/.env.example`
- `applications/local_workspace_application/background_ingest/enqueue.py`
- `applications/local_workspace_application/docker/file-watcher-e2e.compose.yml`
- `applications/local_workspace_application/file_watcher/runtime.py`
- `applications/local_workspace_application/file_watcher/sidecar.py`
- `applications/local_workspace_application/host/factory.py`
- `applications/local_workspace_application/host/settings.py`
- `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py`
- `applications/local_workspace_application/serving/background_task_proof_routes.py`
- `applications/local_workspace_application/serving/knowledge_connected_source_routes.py`
- `applications/local_workspace_application/serving/workspace_routes.py`
- `applications/local_workspace_application/tests/background_ingest/test_background_ingest_enqueue.py`
- `applications/local_workspace_application/tests/background_ingest/test_originating_principal.py`
- `applications/local_workspace_application/tests/background_ingest/test_producer_principal.py`
- `applications/local_workspace_application/tests/conftest.py`
- `applications/local_workspace_application/tests/file_watcher/test_runtime.py`
- `applications/local_workspace_application/tests/file_watcher/test_sidecar.py`
- `applications/local_workspace_application/tests/host/test_file_watcher_settings.py`
- `applications/local_workspace_application/tests/workspaces/test_connected_source_recovery.py`
- `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py`
- `applications/local_workspace_application/workspaces/connected_source_sync_service.py`
- `applications/local_workspace_application/workspaces/connected_source_wiring.py`
- `applications/local_workspace_application/workspaces/knowledge_intake.py`
- `applications/local_workspace_application/workspaces/models.py`
- `applications/local_workspace_application/workspaces/request_principal.py`
- `applications/local_workspace_application/workspaces/service.py`
- `applications/local_workspace_application/workspaces/sync_enqueue.py`
- `governance/tickets/T-IGX-203-A.md`
- `intergrax/runtime/task/queued_host_task_execution_adapter.py`
- `intergrax/runtime/vendor_knowledge/sync_jobs.py`
- `intergrax/runtime/vendor_knowledge/sync_task.py`
- `intergrax/tools/providers/message_bus/service.py`
- `tests/unit/queueing/test_rw_recovery_producer_identity.py`
- `tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_convergence.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_jobs.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_runtime.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_task.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_worker.py`

`WorkspaceOperation.originating_principal_id` is stamped from the authenticated request. Records without it, and
operations created outside an HTTP request, are refused (`originating_principal_required`).

## Out of scope

Binding a governed task for further tool call paths, register status changes, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ d143aecfcc8e6e88a09dd5bd2a4a122fb5f9f7d4
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
Reviewed PR: #1034 merged as 2f24e3782b4235bf31318957131e948ca3049a60
