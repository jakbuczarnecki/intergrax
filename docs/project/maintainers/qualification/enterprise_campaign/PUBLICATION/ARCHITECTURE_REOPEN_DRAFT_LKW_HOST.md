# Architecture Reopen Record - LKW_HOST

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `c410fc49e24dc8bb1d31e8384d80171322b1c426`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0005. Freeze remains in force for all unaffected surfaces.

## Trigger and scoped surface

Trigger: Identity semantics of the host principal and composition-root behaviour change; messages on the unsuffixed topic are no longer consumed.

Change: The Local Workspace host acts as a service principal for one tenant, recovers only covered tenants, refuses startup on uncovered retention, and uses tenant-suffixed Kafka topics and groups.

Surfaces: Production composition roots; identity authority. Exactly these 48 held paths; `intergrax/runtime/execution` is not among them.

- `applications/local_workspace_application/.env.example`
- `applications/local_workspace_application/README.md`
- `applications/local_workspace_application/background_ingest/handler.py`
- `applications/local_workspace_application/docker/docker-compose.kafka.yml`
- `applications/local_workspace_application/docker/file-watcher-e2e.compose.yml`
- `applications/local_workspace_application/docs/LKW_7_FILE_WATCHER_VERIFICATION.md`
- `applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md`
- `applications/local_workspace_application/file_watcher/sidecar.py`
- `applications/local_workspace_application/host/artifact_retention.py`
- `applications/local_workspace_application/host/background_worker_constructor.py`
- `applications/local_workspace_application/host/background_worker_factory.py`
- `applications/local_workspace_application/host/factory.py`
- `applications/local_workspace_application/host/kafka_topic_setup.py`
- `applications/local_workspace_application/host/message_bus_wiring.py`
- `applications/local_workspace_application/host/recovery_tenants.py`
- `applications/local_workspace_application/model_runtime_proof/stages.py`
- `applications/local_workspace_application/scripts/run-lkw-background-task-proof.bat`
- `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py`
- `applications/local_workspace_application/scripts/run-lkw-file-watcher-e2e-proof.py`
- `applications/local_workspace_application/serving/tenant_authority.py`
- `applications/local_workspace_application/serving/workspace_routes.py`
- `applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py`
- `applications/local_workspace_application/tests/file_watcher/test_sidecar.py`
- `applications/local_workspace_application/tests/host/test_connected_source_host_wiring.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py`
- `applications/local_workspace_application/tests/host/test_lkw_host_ingestion_recovery_tenant.py`
- `applications/local_workspace_application/tests/host/test_lkw_http_host_message_bus.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py`
- `applications/local_workspace_application/tests/host/test_lkw_publish_only_bus.py`
- `applications/local_workspace_application/tests/host/test_lkw_retention_schedule_close.py`
- `applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py`
- `applications/local_workspace_application/tests/host/test_slack_companion_lifecycle.py`
- `applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py`
- `applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py`
- `applications/local_workspace_application/tests/workspaces/test_connected_source_materializer.py`
- `applications/local_workspace_application/tests/workspaces/test_hybrid_ask_execution.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py`
- `applications/local_workspace_application/tests/workspaces/test_sync_worker_tenant_binding.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `applications/local_workspace_application/workspaces/ask_service.py`
- `applications/local_workspace_application/workspaces/document_indexing.py`
- `applications/local_workspace_application/workspaces/hybrid_ask_execution.py`
- `applications/local_workspace_application/workspaces/ingestion_recovery.py`
- `applications/local_workspace_application/workspaces/repository.py`
- `applications/local_workspace_application/workspaces/sync_runtime.py`

## Affected invariants

INV-2, INV-8; REL-7. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Hosts of different tenants shared a topic and group, and startup recovery touched other tenants' rows.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) One deployment per broker: rejected, not enforceable. (b) Hand a foreign record to its owner: removed in FIXO. (c) Tenant-suffixed topic and bound recovery: chosen.

## Compatibility and migration

Topic and consumer group names change; drain the old topic first and create the new one. Operators must list covered tenants.

## Recertification scope

Gate families 13, 8 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Application test files listed in the classification summary and the Kafka proof.

Existing check: AI sessions. FIXF (`b56cb484e4`), FIXG (`0ba068ebe0`), FIXJ (`a175ad647b`), FIXM (`b2ffb31304`), FIXO (`e31f284a23`), SCH2 (`807539b774`).

Open: `sidecar.py`, worker constructor and factory, compose file and README changed after every checked revision; no check found for `tenant_authority.py` and the execution call sites. Operator runbook for the topic change.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: revert the group's changes to the `G2` blobs with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must pass the group tests before it is merged; IDENTITY underlies TOOL_AUTHORIZATION and cannot be reverted alone.
