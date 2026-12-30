# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP18 production delta dispositions: the product paths of ECS-S5-42-FIXE to FIXJ.

One path-exact row per path, head = fa1087beec. Each description was written from the diff. The witness is a test
file that exists and is the one that exercises the change (for a documentation or settings-example path, the
tests of the behaviour it describes). Which of them were run is recorded in ``REPIN_18.md``; a row is not a
``witness=PASS`` claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# The last product commit of ECS-S5-42-FIXJ.
ECS_S2_01_RP18_QUALIFICATION_HEAD: Final[str] = "fa1087beec4d9fc53c3cf33bf36ee1c9720795cf"

ECS_S2_01_RP18_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/attestation_demo/pyproject.toml",
        "c0974cee95: the dependency on Intergrax-ai declares the llm-ollama extra.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/dispute_sim_application/pyproject.toml",
        (
            "00a005f899, c0974cee95: the llm-cohere-native, observability-otlp and rag-langchain-embeddings "
            "extras are declared next to vector-qdrant."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/governed_contractor_application/pyproject.toml",
        "c0974cee95: the integrations-postgresql and observability-otlp extras are declared next to vector-qdrant.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/intergrax_assistant_application/pyproject.toml",
        "c0974cee95: the dependency on Intergrax-ai declares the llm-ollama extra.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/lab_application/pyproject.toml",
        "c0974cee95: the dependency on Intergrax-ai declares the llm-ollama extra.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/legal_application/pyproject.toml",
        "c0974cee95: the llm-cohere-native extra is declared.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/local_workspace_application/pyproject.toml",
        "c0974cee95: the observability-otlp extra is declared.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/poc_template_application/pyproject.toml",
        "c0974cee95: the dependency on Intergrax-ai declares the llm-ollama extra.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/research_application/pyproject.toml",
        "00a005f899: the observability-otlp and rag-langchain-embeddings extras are declared.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/legal_application/.env.example",
        (
            "00a005f899: the comments state how the LLM provider is selected: LEGAL_LLM_PROVIDER, else "
            "INTERGRAX_LLM_*, else the host refuses to start."
        ),
        "applications/legal_application/tests/host/test_legal_llm_selection.py",
    ),
    (
        "applications/legal_application/docs/BUILD_AND_DEPLOY.md",
        (
            "00a005f899: the build notes state the LLM selection order, that only llm-ollama is installed for "
            "it, and that the MCP extra is not declared."
        ),
        "applications/legal_application/tests/host/test_legal_llm_selection.py",
    ),
    (
        "applications/legal_application/host/settings.py",
        "00a005f899: legal_llm_provider is optional with no ollama default.",
        "applications/legal_application/tests/host/test_legal_llm_selection.py",
    ),
    (
        "applications/legal_application/host/wiring.py",
        (
            "00a005f899: the legal host binds LEGAL_LLM_PROVIDER and LEGAL_LLM_MODEL into its manifest and "
            "environment profile, falling back to INTERGRAX_LLM_*."
        ),
        "applications/legal_application/tests/host/test_legal_llm_selection.py",
    ),
    (
        "applications/legal_application/tests/host/test_legal_llm_selection.py",
        (
            "00a005f899: new test file: the selected provider and model reach the host; no selection and an "
            "unknown provider are refused."
        ),
        "applications/legal_application/tests/host/test_legal_llm_selection.py",
    ),
    (
        "applications/local_workspace_application/.env.example",
        (
            "0ba068ebe0, fa1087beec: comments name the per-tenant Kafka topic and consumer group and the "
            "settings a strict or product host accepts only for its own tenant."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py",
    ),
    (
        "applications/local_workspace_application/README.md",
        (
            "0ba068ebe0, fa1087beec: the page states that a host serves one tenant, that hosts of different "
            "tenants must not share a Kafka topic or group (documented only, not enforced) and the file watcher "
            "refusal."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py",
    ),
    (
        "applications/local_workspace_application/host/factory.py",
        "acfa19f27d: a fail-closed host passes its bound tenant to the managed workspace routes.",
        "applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py",
    ),
    (
        "applications/local_workspace_application/serving/workspace_routes.py",
        (
            "acfa19f27d, 0ba068ebe0, fa1087beec: the host tenant reaches the sync worker and ingestion recovery; "
            "a bound host refuses a recovery list, a Slack tenant or an enabled file watcher of another tenant."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py",
    ),
    (
        "applications/local_workspace_application/workspaces/sync_runtime.py",
        (
            "c0974cee95: the sync worker claims and recovers only the host tenant, unless the host also recovers "
            "other tenants."
        ),
        "applications/local_workspace_application/tests/workspaces/test_sync_worker_tenant_binding.py",
    ),
    (
        "applications/local_workspace_application/workspaces/ingestion_recovery.py",
        "0ba068ebe0: ingestion recovery of a bound host scans only its tenant; one line reformatted.",
        "applications/local_workspace_application/tests/host/test_lkw_host_ingestion_recovery_tenant.py",
    ),
    (
        "applications/local_workspace_application/workspaces/repository.py",
        (
            "0ba068ebe0: the active ingestion locator scan takes an optional tenant, skips foreign rows and "
            "pages past them."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_host_ingestion_recovery_tenant.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_connected_source_host_wiring.py",
        "0ba068ebe0: test file: adjusted to the host tenant refusal of the recovery settings.",
        "applications/local_workspace_application/tests/host/test_connected_source_host_wiring.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
        "fa1087beec: test file: a job of a covered foreign tenant fails and runs nothing.",
        "applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_host_ingestion_recovery_tenant.py",
        (
            "0ba068ebe0: new test file: a bound host recovers only its own operations and reaches them behind "
            "foreign rows."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_host_ingestion_recovery_tenant.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py",
        (
            "acfa19f27d, 0ba068ebe0, fa1087beec: new test file: the composed host binds its worker and refuses "
            "foreign recovery and watcher tenants."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_slack_companion_lifecycle.py",
        "0ba068ebe0: test file: adjusted to the host tenant refusal of the recovery settings.",
        "applications/local_workspace_application/tests/host/test_slack_companion_lifecycle.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
        (
            "00a005f899, acfa19f27d: test file: the two-tenant node fails without the store tenant filter and "
            "checks which worker takes a queued job."
        ),
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_sync_worker_tenant_binding.py",
        "c0974cee95: new test file: a bound sync runtime does not claim a foreign tenant job.",
        "applications/local_workspace_application/tests/workspaces/test_sync_worker_tenant_binding.py",
    ),
    (
        "intergrax/integrations/_shared/p2/clients.py",
        (
            "59c9700b83, be2022a332: DynamoDBDocumentStore serves the query contract with cursors, writes floats "
            "as Decimal and reads consistently; a conditional subclass implements put-if-absent, "
            "replace-if-match and delete-if-match."
        ),
        "tests/unit/queueing/test_document_store_queue_on_dynamodb.py",
    ),
    (
        "intergrax/integrations/_shared/p2/factories.py",
        (
            "59c9700b83, be2022a332: the DynamoDB factory derives the cursor codec from region and table and "
            "picks the conditional store when the table offers conditional writes; a failed condition returns "
            "False."
        ),
        "tests/unit/queueing/test_document_store_queue_on_dynamodb.py",
    ),
    (
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        (
            "c0974cee95, 59c9700b83: the worker takes an optional tenant for claim and recovery and refuses a "
            "blank or padded one."
        ),
        "tests/unit/queueing/test_document_store_worker_tenant_binding.py",
    ),
    (
        "intergrax/queueing/providers/document_store/document_store_task_queue.py",
        (
            "c0974cee95, 59c9700b83, be2022a332, fa1087beec: tenant claim, recovery and delayed promotion read "
            "only own rows; recovery takes a tenant; enqueue refuses an empty or padded tenant."
        ),
        "tests/unit/queueing/test_document_store_queue_tenant_scans.py",
    ),
    (
        "intergrax/runtime/task/worker_bootstrap.py",
        (
            "fa1087beec: the retention sweep schedule strips tenant ids before the blank check, so a padded id "
            "no longer reaches enqueue."
        ),
        "tests/unit/runtime/task/test_retention_sweep_trigger_and_evidence.py",
    ),
    (
        "intergrax/runtime/vendor_knowledge/sync_runtime.py",
        "c0974cee95: the vendor knowledge sync worker is bound to its tenant.",
        "tests/unit/runtime/vendor_knowledge/test_sync_runtime.py",
    ),
)
