# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501 -- SEAM_INVENTORY keys are exact "<path>::<symbol>" data.

"""FRZ-DEBT-03 — inventory of temporary compatibility seams in the frozen scope.

A seam found by the detection rules below must be listed in ``SEAM_INVENTORY``
with a named owner ticket; every other seam fails the gate. Detection is static
(AST plus module path); no product code is imported.

1. module path: a ``compat`` path segment, or a module stem ending in
   ``_compat`` or equal to ``legacy_bridge``;
2. a top-level or class-level ``def``/``class`` name carrying the ``compat``
   token or ``legacy_compatible``;
3. a module, class or function docstring naming a compatibility shim, seam or
   temporary compat.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

FROZEN_SCOPE: tuple[str, ...] = ("intergrax/",)

# Seams measured in the frozen scope when the gate was introduced. Value: the owner
# ticket that keeps the seam or removes it. Move an entry to the removing ticket when
# one exists; delete it together with the seam. Adding an entry admits new debt.
_OWNER_T_IGX_051_H = "T-IGX-051-H"

SEAM_INVENTORY: dict[str, str] = {
    "intergrax/rw_debt03_seed/adapter.py::rw_debt03_seed_compat": _OWNER_T_IGX_051_H,
    "intergrax/applications/_shared/roster_agent_contract_authority.py::materialize_manifest_contract_authority_lab_compat": _OWNER_T_IGX_051_H,
    "intergrax/applications/_shared/wiring.py::invoke_legacy_compatible_agent_factory": _OWNER_T_IGX_051_H,
    "intergrax/compat/__init__.py": _OWNER_T_IGX_051_H,
    "intergrax/compat/langchain/__init__.py": _OWNER_T_IGX_051_H,
    "intergrax/compat/langchain/documents.py": _OWNER_T_IGX_051_H,
    "intergrax/context/providers/legacy_bridge.py": _OWNER_T_IGX_051_H,
    "intergrax/context/providers/legacy_bridge.py::fragments_from_session_history": _OWNER_T_IGX_051_H,
    "intergrax/contracts/execution/suspended_operation/authority_scope_compat.py": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/billing_meter/stripe/bundle.py::create_stripe_billing_meter": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/browser_automation/apify/bundle.py::create_apify_browser_automation": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/browser_automation/browserbase/bundle.py::create_browserbase_browser_automation": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/browser_automation/firecrawl/bundle.py::create_firecrawl_browser_automation": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/browser_automation/playwright/bundle.py::create_playwright_browser_automation": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/browser_automation/selenium/bundle.py::create_selenium_browser_automation": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/argocd/bundle.py::create_argocd_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/azure_pipelines/bundle.py::create_azure_pipelines_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/buildkite/bundle.py::create_buildkite_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/circleci/bundle.py::create_circleci_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/codecov/bundle.py::create_codecov_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/github_actions/bundle.py::create_github_actions_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/gitlab_ci/bundle.py::create_gitlab_ci_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ci_cd/jenkins/bundle.py::create_jenkins_ci_cd": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/cloud_platform/azure/bundle.py::create_azure_cloud_platform_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/cloud_platform/kubernetes/bundle.py::create_kubernetes_cloud_platform": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/cloud_platform/localstack/bundle.py::create_localstack_cloud_platform": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/collaboration_suite/google_workspace/bundle.py::create_google_workspace_collaboration_suite": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/crm/hubspot/bundle.py::create_hubspot_crm": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/crm/salesforce/bundle.py::create_salesforce_crm": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/document_parser/docling/bundle.py::create_docling_document_parser_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/document_parser/llamaparse/bundle.py::create_llamaparse_document_parser": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/document_parser/openpyxl/bundle.py::create_openpyxl_document_parser_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/document_parser/pymupdf/bundle.py::create_pymupdf_document_parser_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/document_parser/whisper/bundle.py::create_whisper_document_parser_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/document_store/cassandra/bundle.py::create_cassandra_document_store_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/document_store/mongodb/bundle.py::create_mongodb_document_store_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/feature_flag/launchdarkly/bundle.py::create_launchdarkly_feature_flag": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/feature_flag/statsig/bundle.py::create_statsig_feature_flag": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/feature_flag/unleash/bundle.py::create_unleash_feature_flag": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/graph_store/arangodb/bundle.py::create_arangodb_graph_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/graph_store/falkordb/bundle.py::create_falkordb_graph_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/graph_store/memgraph/bundle.py::create_memgraph_graph_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/graph_store/neo4j/bundle.py::create_neo4j_graph_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/graph_store/neptune/bundle.py::create_neptune_graph_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/graph_store/orientdb/bundle.py::create_orientdb_graph_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/identity_provider/auth0/bundle.py::create_auth0_identity_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/identity_provider/clerk/bundle.py::create_clerk_identity_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/identity_provider/keycloak/bundle.py::create_keycloak_identity_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/identity_provider/okta/bundle.py::create_okta_identity_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/identity_provider/workos/bundle.py::create_workos_identity_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/issue_tracker/asana/bundle.py::create_asana_issue_tracker": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/issue_tracker/azure_devops/bundle.py::create_azure_devops_issue_tracker": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/issue_tracker/bitbucket/bundle.py::create_bitbucket_issue_tracker": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/issue_tracker/github/bundle.py::create_github_issue_tracker": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/issue_tracker/linear/bundle.py::create_linear_issue_tracker": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/issue_tracker/servicenow/bundle.py::create_servicenow_issue_tracker": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/issue_tracker/zendesk/bundle.py::create_zendesk_issue_tracker": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/key_value_cache/elasticache/bundle.py::create_elasticache_key_value_cache": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/key_value_cache/memcached/bundle.py::create_memcached_key_value_cache": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/key_value_cache/redis/bundle.py::create_redis_key_value_cache_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/key_value_cache/upstash_redis/bundle.py::create_upstash_redis_key_value_cache": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/confluent/bundle.py::create_confluent_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/nats/bundle.py::create_nats_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/pubsub/bundle.py::create_pubsub_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/pulsar/bundle.py::create_pulsar_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/redpanda/bundle.py::create_redpanda_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/service_bus/bundle.py::create_service_bus_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/sqs/bundle.py::create_sqs_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/temporal/bundle.py::create_temporal_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/message_bus/upstash_qstash/bundle.py::create_upstash_qstash_message_bus": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/ml_inference_host/replicate/bundle.py::create_replicate_ml_inference_host": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/model_serving_runtime/ollama/bundle.py::create_ollama_model_serving_runtime": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/discord/bundle.py::create_discord_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/email_smtp/bundle.py::create_email_smtp_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/grafana_oncall/bundle.py::create_grafana_oncall_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/incident_io/bundle.py::create_incident_io_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/mailgun/bundle.py::create_mailgun_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/mailpit/bundle.py::create_mailpit_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/opsgenie/bundle.py::create_opsgenie_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/sendgrid/bundle.py::create_sendgrid_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/telegram/bundle.py::create_telegram_catalog_factory": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/notification_channel/twilio/bundle.py::create_twilio_notification_channel": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/backblaze_b2/bundle.py::create_backblaze_b2_object_storage": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/cloudflare_r2/bundle.py::create_cloudflare_r2_object_storage": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/filesystem/bundle.py::create_filesystem_object_storage": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/gcs/bundle.py::create_gcs_object_storage": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/google_drive/bundle.py::create_google_drive_object_storage": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/huggingface_hub/bundle.py::create_huggingface_hub_object_storage": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/minio/bundle.py::create_minio_object_storage": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/object_storage/s3/bundle.py::create_s3_object_storage_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/arize/bundle.py::create_arize_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/clickhouse/bundle.py::create_clickhouse_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/datadog/bundle.py::create_datadog_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/grafana/bundle.py::create_grafana_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/helicone/bundle.py::create_helicone_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/honeycomb/bundle.py::create_honeycomb_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/influxdb/bundle.py::create_influxdb_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/langfuse/bundle.py::create_langfuse_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/loki/bundle.py::create_loki_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/mlflow/bundle.py::create_mlflow_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/newrelic/bundle.py::create_newrelic_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/opentelemetry_collector/bundle.py::create_opentelemetry_collector_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/otel/bundle.py::create_otel_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/phoenix/bundle.py::create_phoenix_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/posthog/bundle.py::create_posthog_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/sentry/bundle.py::create_sentry_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/signoz/bundle.py::create_signoz_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/splunk/bundle.py::create_splunk_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/tempo/bundle.py::create_tempo_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/observability_backend/wandb/bundle.py::create_wandb_observability_backend": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/azure_sql/bundle.py::create_azure_sql_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/bigquery/bundle.py::create_bigquery_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/cloud_sql/bundle.py::create_cloud_sql_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/databricks/bundle.py::create_databricks_relational_store_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/duckdb/bundle.py::create_duckdb_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/motherduck/bundle.py::create_motherduck_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/mssql/bundle.py::create_mssql_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/mysql/bundle.py::create_mysql_relational_store_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/neon/bundle.py::create_neon_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/oracle/bundle.py::create_oracle_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/postgresql/bundle.py::create_postgresql_relational_store_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/snowflake/bundle.py::create_snowflake_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/supabase/bundle.py::create_supabase_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/relational_store/timescaledb/bundle.py::create_timescaledb_relational_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/rerank_provider/cohere_rerank/bundle.py::create_cohere_rerank_rerank_provider_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/rerank_provider/jina_rerank/bundle.py::create_jina_rerank_rerank_provider_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/sandbox_host/daytona/bundle.py::create_daytona_sandbox_host": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/sandbox_host/modal/bundle.py::create_modal_sandbox_host": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/algolia/bundle.py::create_algolia_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/arxiv/bundle.py::create_arxiv_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/bing/bundle.py::create_bing_search_provider_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/brave/bundle.py::create_brave_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/exa/bundle.py::create_exa_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/google_cse/bundle.py::create_google_cse_search_provider_integration": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/perplexity/bundle.py::create_perplexity_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/semantic_scholar/bundle.py::create_semantic_scholar_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/serpapi/bundle.py::create_serpapi_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/search_provider/tavily/bundle.py::create_tavily_search_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/secrets_store/aws_secrets_manager/bundle.py::create_aws_secrets_manager_secrets_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/secrets_store/azure_key_vault/bundle.py::create_azure_key_vault_secrets_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/secrets_store/doppler/bundle.py::create_doppler_secrets_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/secrets_store/gcp_secret_manager/bundle.py::create_gcp_secret_manager_secrets_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/secrets_store/infisical/bundle.py::create_infisical_secrets_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/secrets_store/vault/bundle.py::create_vault_secrets_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/security_scanner/semgrep/bundle.py::create_semgrep_security_scanner": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/security_scanner/snyk/bundle.py::create_snyk_security_scanner": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/security_scanner/trivy/bundle.py::create_trivy_security_scanner": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/speech_provider/deepgram/bundle.py::create_deepgram_speech_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/speech_provider/elevenlabs/bundle.py::create_elevenlabs_speech_provider": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/inmemory/bundle.py::create_inmemory_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/lancedb/bundle.py::create_lancedb_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/milvus/bundle.py::create_milvus_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/pgvector/bundle.py::create_pgvector_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/pinecone/bundle.py::create_pinecone_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/qdrant/bundle.py::create_qdrant_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/typesense/bundle.py::create_typesense_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vector_store/weaviate/bundle.py::create_weaviate_vector_store": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/vision_serving/triton/bundle.py::create_triton_vision_serving": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/wiki_knowledge/notion/bundle.py::create_notion_wiki_knowledge": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/wiki_knowledge/sharepoint/bundle.py::create_sharepoint_wiki_knowledge": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/wiki_knowledge/wikipedia/bundle.py::create_wikipedia_wiki_knowledge": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/workflow_orchestrator/airbyte/bundle.py::create_airbyte_workflow_orchestrator": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/workflow_orchestrator/airflow/bundle.py::create_airflow_workflow_orchestrator": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/workflow_orchestrator/n8n/bundle.py::create_n8n_workflow_orchestrator": _OWNER_T_IGX_051_H,
    "intergrax/integrations/providers/workflow_orchestrator/prefect/bundle.py::create_prefect_workflow_orchestrator": _OWNER_T_IGX_051_H,
    "intergrax/llm_adapters/providers/_langchain_compat.py": _OWNER_T_IGX_051_H,
    "intergrax/llm_adapters/providers/openai_compat_factory.py::create_openai_compat_adapter": _OWNER_T_IGX_051_H,
    "intergrax/llm_adapters/providers/registrations/openai_compat_registrations.py::_register_openai_compat_adapter": _OWNER_T_IGX_051_H,
    "intergrax/rag/document_loaders/compat/legacy_runtime_document.py": _OWNER_T_IGX_051_H,
    "intergrax/runtime/registry/semver_compat.py": _OWNER_T_IGX_051_H,
}

_OWNER_PATTERN = re.compile(r"T-IGX-\d{3}-[A-Z]+")
_NAME_PATTERN = re.compile(r"(^|_)compat($|_)|legacy_compatible", re.IGNORECASE)
_DOCSTRING_PATTERN = re.compile(r"compatibility\s+shim|compatibility\s+seam|temporary\s+compat", re.IGNORECASE)

_Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _scope_files(root: Path) -> list[str]:
    """Tracked ``*.py`` files of a git checkout; every ``*.py`` of a plain tree."""
    if (root / ".git").exists():
        listing = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--", *FROZEN_SCOPE],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
        paths = [entry for entry in listing.split("\0") if entry]
    else:
        paths = [found.relative_to(root).as_posix() for scope in FROZEN_SCOPE for found in (root / scope).rglob("*.py")]
    return sorted(path for path in paths if path.endswith(".py") and (root / path).is_file())


def _is_seam_module(path: str) -> bool:
    parts = path.split("/")
    stem = parts[-1].removesuffix(".py")
    return "compat" in parts[:-1] or stem == "compat" or stem.endswith("_compat") or stem == "legacy_bridge"


def _has_seam_docstring(node: ast.Module | _Definition) -> bool:
    docstring = ast.get_docstring(node)
    return docstring is not None and _DOCSTRING_PATTERN.search(docstring) is not None


def _definitions(node: ast.AST, prefix: str, local: bool) -> Iterator[tuple[str, _Definition, bool]]:
    """Yield (qualified name, node, is function-local) for every definition under ``node``."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _Definition):
            name = f"{prefix}{child.name}"
            yield name, child, local
            yield from _definitions(child, f"{name}.", local or not isinstance(child, ast.ClassDef))
        else:
            yield from _definitions(child, prefix, local)


def find_seams(root: Path) -> set[str]:
    """Keys of every seam in the frozen scope: ``<path>`` or ``<path>::<symbol>``."""
    seams: set[str] = set()
    for path in _scope_files(root):
        tree = ast.parse((root / path).read_text(encoding="utf-8-sig"), filename=path)
        if _is_seam_module(path) or _has_seam_docstring(tree):
            seams.add(path)
        for name, node, local in _definitions(tree, "", False):
            named = not local and _NAME_PATTERN.search(node.name) is not None
            if named or _has_seam_docstring(node):
                seams.add(f"{path}::{name}")
    return seams


def check_seams(root: Path, inventory: Mapping[str, str]) -> list[str]:
    seams = find_seams(root)
    problems = [f"SEAM_NOT_INVENTORIED: {key}" for key in seams - inventory.keys()]
    problems.extend(f"SEAM_INVENTORY_STALE: {key}" for key in inventory.keys() - seams)
    problems.extend(
        f"SEAM_OWNER_MISSING: {key}" for key, owner in inventory.items() if _OWNER_PATTERN.fullmatch(owner) is None
    )
    return sorted(problems)


def main() -> int:
    problems = check_seams(REPO_ROOT, SEAM_INVENTORY)
    if problems:
        print("compatibility seams: FAIL")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("compatibility seams: OK")
    print(f"inventoried seams: {len(SEAM_INVENTORY)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
