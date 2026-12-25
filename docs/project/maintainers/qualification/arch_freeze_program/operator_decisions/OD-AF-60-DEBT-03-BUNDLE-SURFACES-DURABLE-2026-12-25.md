# DECISION - OD-AF-60 (AFS-W7-05) FRZ-DEBT-03 bundle surfaces durable

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-60-DEBT-03-BUNDLE-SURFACES-DURABLE-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (FRZ-DEBT-03, finding `DEBT03-UNRATIFIED-BUNDLE-SHIMS`) |
| **Basis** | One message of the Operator in the orchestrator's chat, 2026-12-25T07:31:02.138Z, given as the answer to the orchestrator's closing question. Answer, question and defining passage (Polish, verbatim) under **Operator's words**, **Question** and **Defining passage**. |
| **Date** | 2026-12-25, Operator chat |
| **Transcribed by** | AFS-W7-05-P196 recorder, on the orchestrator's instruction. Recorded by the delegate; the Operator's words are the decision and are not widened. |

## Status

RATIFIED (the 156 listed surfaces only): Operator chat message 2026-12-25T07:31:02.138Z. Publication of this record is not evidence.

## Operator's words

The decision, 2026-12-25T07:31:02.138Z (Polish, verbatim):

```text
Ratyfikuję jako trwałe
```

## Question

The orchestrator's question that the Operator answered, not the Operator's words (Polish, verbatim):

```text
Czy ratyfikujesz 156 funkcji `bundle.py::create_*` jako powierzchnie trwałe?
```

## Defining passage

The passage of the same orchestrator message that defines the subject, not the Operator's words (Polish, verbatim):

```text
Część F1: 156 funkcji `bundle.py::create_*` w inwentarzu tymczasowych szwów. Wszystkie są używane (1882 odwołania w 523 plikach). Zamyka ją Twoja ratyfikacja jako powierzchni trwałych (rekomenduję) albo ich usunięcie; bez odpowiedzi wpisuję F1 do zapisu końca fazy 1 jako czekającą na Twoją decyzję i niczego nie usuwam.
```

## Decided

- The 156 functions `bundle.py::create_*` that are keys of `SEAM_INVENTORY` in `scripts/maintenance/check_compatibility_seam_inventory.py` are ratified as durable (permanent) surfaces.
- Requirement FRZ-DEBT-03, finding `DEBT03-UNRATIFIED-BUNDLE-SHIMS` (F1).
- The set is the same at `development` `b495a373f10abb02d249cb781af67e8290e2fd3a` and at `d78848dbb84d42dcd05dba04723edc623646031c`.

## Not decided

It ratifies no SHA, no pin, no verdict and no PASS of FRZ-DEBT-03 or of any other row. It covers exactly the 156 listed functions: not the other entries of the inventory, not finding F2 (surfaces outside the inventory), and no surface added later. The verdict on FRZ-DEBT-03 stays with the row auditor at the SHA its task requires.

## Delegate's note (not part of the decision)

Following the form of OD-AF-35 O4 (permanent surfaces, no code change) no code is changed for this ratification.

## Appendix: Ratified surfaces (156)

```text
intergrax/integrations/providers/billing_meter/stripe/bundle.py::create_stripe_billing_meter
intergrax/integrations/providers/browser_automation/apify/bundle.py::create_apify_browser_automation
intergrax/integrations/providers/browser_automation/browserbase/bundle.py::create_browserbase_browser_automation
intergrax/integrations/providers/browser_automation/firecrawl/bundle.py::create_firecrawl_browser_automation
intergrax/integrations/providers/browser_automation/playwright/bundle.py::create_playwright_browser_automation
intergrax/integrations/providers/browser_automation/selenium/bundle.py::create_selenium_browser_automation
intergrax/integrations/providers/ci_cd/argocd/bundle.py::create_argocd_ci_cd
intergrax/integrations/providers/ci_cd/azure_pipelines/bundle.py::create_azure_pipelines_ci_cd
intergrax/integrations/providers/ci_cd/buildkite/bundle.py::create_buildkite_ci_cd
intergrax/integrations/providers/ci_cd/circleci/bundle.py::create_circleci_ci_cd
intergrax/integrations/providers/ci_cd/codecov/bundle.py::create_codecov_ci_cd
intergrax/integrations/providers/ci_cd/github_actions/bundle.py::create_github_actions_ci_cd
intergrax/integrations/providers/ci_cd/gitlab_ci/bundle.py::create_gitlab_ci_ci_cd
intergrax/integrations/providers/ci_cd/jenkins/bundle.py::create_jenkins_ci_cd
intergrax/integrations/providers/cloud_platform/azure/bundle.py::create_azure_cloud_platform_integration
intergrax/integrations/providers/cloud_platform/kubernetes/bundle.py::create_kubernetes_cloud_platform
intergrax/integrations/providers/cloud_platform/localstack/bundle.py::create_localstack_cloud_platform
intergrax/integrations/providers/collaboration_suite/google_workspace/bundle.py::create_google_workspace_collaboration_suite
intergrax/integrations/providers/crm/hubspot/bundle.py::create_hubspot_crm
intergrax/integrations/providers/crm/salesforce/bundle.py::create_salesforce_crm
intergrax/integrations/providers/document_parser/docling/bundle.py::create_docling_document_parser_integration
intergrax/integrations/providers/document_parser/llamaparse/bundle.py::create_llamaparse_document_parser
intergrax/integrations/providers/document_parser/openpyxl/bundle.py::create_openpyxl_document_parser_integration
intergrax/integrations/providers/document_parser/pymupdf/bundle.py::create_pymupdf_document_parser_integration
intergrax/integrations/providers/document_parser/whisper/bundle.py::create_whisper_document_parser_integration
intergrax/integrations/providers/document_store/cassandra/bundle.py::create_cassandra_document_store_integration
intergrax/integrations/providers/document_store/mongodb/bundle.py::create_mongodb_document_store_integration
intergrax/integrations/providers/feature_flag/launchdarkly/bundle.py::create_launchdarkly_feature_flag
intergrax/integrations/providers/feature_flag/statsig/bundle.py::create_statsig_feature_flag
intergrax/integrations/providers/feature_flag/unleash/bundle.py::create_unleash_feature_flag
intergrax/integrations/providers/graph_store/arangodb/bundle.py::create_arangodb_graph_store
intergrax/integrations/providers/graph_store/falkordb/bundle.py::create_falkordb_graph_store
intergrax/integrations/providers/graph_store/memgraph/bundle.py::create_memgraph_graph_store
intergrax/integrations/providers/graph_store/neo4j/bundle.py::create_neo4j_graph_store
intergrax/integrations/providers/graph_store/neptune/bundle.py::create_neptune_graph_store
intergrax/integrations/providers/graph_store/orientdb/bundle.py::create_orientdb_graph_store
intergrax/integrations/providers/identity_provider/auth0/bundle.py::create_auth0_identity_provider
intergrax/integrations/providers/identity_provider/clerk/bundle.py::create_clerk_identity_provider
intergrax/integrations/providers/identity_provider/keycloak/bundle.py::create_keycloak_identity_provider
intergrax/integrations/providers/identity_provider/okta/bundle.py::create_okta_identity_provider
intergrax/integrations/providers/identity_provider/workos/bundle.py::create_workos_identity_provider
intergrax/integrations/providers/issue_tracker/asana/bundle.py::create_asana_issue_tracker
intergrax/integrations/providers/issue_tracker/azure_devops/bundle.py::create_azure_devops_issue_tracker
intergrax/integrations/providers/issue_tracker/bitbucket/bundle.py::create_bitbucket_issue_tracker
intergrax/integrations/providers/issue_tracker/github/bundle.py::create_github_issue_tracker
intergrax/integrations/providers/issue_tracker/linear/bundle.py::create_linear_issue_tracker
intergrax/integrations/providers/issue_tracker/servicenow/bundle.py::create_servicenow_issue_tracker
intergrax/integrations/providers/issue_tracker/zendesk/bundle.py::create_zendesk_issue_tracker
intergrax/integrations/providers/key_value_cache/elasticache/bundle.py::create_elasticache_key_value_cache
intergrax/integrations/providers/key_value_cache/memcached/bundle.py::create_memcached_key_value_cache
intergrax/integrations/providers/key_value_cache/redis/bundle.py::create_redis_key_value_cache_integration
intergrax/integrations/providers/key_value_cache/upstash_redis/bundle.py::create_upstash_redis_key_value_cache
intergrax/integrations/providers/message_bus/confluent/bundle.py::create_confluent_message_bus
intergrax/integrations/providers/message_bus/nats/bundle.py::create_nats_message_bus
intergrax/integrations/providers/message_bus/pubsub/bundle.py::create_pubsub_message_bus
intergrax/integrations/providers/message_bus/pulsar/bundle.py::create_pulsar_message_bus
intergrax/integrations/providers/message_bus/redpanda/bundle.py::create_redpanda_message_bus
intergrax/integrations/providers/message_bus/service_bus/bundle.py::create_service_bus_message_bus
intergrax/integrations/providers/message_bus/sqs/bundle.py::create_sqs_message_bus
intergrax/integrations/providers/message_bus/temporal/bundle.py::create_temporal_message_bus
intergrax/integrations/providers/message_bus/upstash_qstash/bundle.py::create_upstash_qstash_message_bus
intergrax/integrations/providers/ml_inference_host/replicate/bundle.py::create_replicate_ml_inference_host
intergrax/integrations/providers/model_serving_runtime/ollama/bundle.py::create_ollama_model_serving_runtime
intergrax/integrations/providers/notification_channel/discord/bundle.py::create_discord_notification_channel
intergrax/integrations/providers/notification_channel/email_smtp/bundle.py::create_email_smtp_notification_channel
intergrax/integrations/providers/notification_channel/grafana_oncall/bundle.py::create_grafana_oncall_notification_channel
intergrax/integrations/providers/notification_channel/incident_io/bundle.py::create_incident_io_notification_channel
intergrax/integrations/providers/notification_channel/mailgun/bundle.py::create_mailgun_notification_channel
intergrax/integrations/providers/notification_channel/mailpit/bundle.py::create_mailpit_notification_channel
intergrax/integrations/providers/notification_channel/opsgenie/bundle.py::create_opsgenie_notification_channel
intergrax/integrations/providers/notification_channel/sendgrid/bundle.py::create_sendgrid_notification_channel
intergrax/integrations/providers/notification_channel/telegram/bundle.py::create_telegram_catalog_factory
intergrax/integrations/providers/notification_channel/twilio/bundle.py::create_twilio_notification_channel
intergrax/integrations/providers/object_storage/backblaze_b2/bundle.py::create_backblaze_b2_object_storage
intergrax/integrations/providers/object_storage/cloudflare_r2/bundle.py::create_cloudflare_r2_object_storage
intergrax/integrations/providers/object_storage/filesystem/bundle.py::create_filesystem_object_storage
intergrax/integrations/providers/object_storage/gcs/bundle.py::create_gcs_object_storage
intergrax/integrations/providers/object_storage/google_drive/bundle.py::create_google_drive_object_storage
intergrax/integrations/providers/object_storage/huggingface_hub/bundle.py::create_huggingface_hub_object_storage
intergrax/integrations/providers/object_storage/minio/bundle.py::create_minio_object_storage
intergrax/integrations/providers/object_storage/s3/bundle.py::create_s3_object_storage_integration
intergrax/integrations/providers/observability_backend/arize/bundle.py::create_arize_observability_backend
intergrax/integrations/providers/observability_backend/clickhouse/bundle.py::create_clickhouse_observability_backend
intergrax/integrations/providers/observability_backend/datadog/bundle.py::create_datadog_observability_backend
intergrax/integrations/providers/observability_backend/grafana/bundle.py::create_grafana_observability_backend
intergrax/integrations/providers/observability_backend/helicone/bundle.py::create_helicone_observability_backend
intergrax/integrations/providers/observability_backend/honeycomb/bundle.py::create_honeycomb_observability_backend
intergrax/integrations/providers/observability_backend/influxdb/bundle.py::create_influxdb_observability_backend
intergrax/integrations/providers/observability_backend/langfuse/bundle.py::create_langfuse_observability_backend
intergrax/integrations/providers/observability_backend/loki/bundle.py::create_loki_observability_backend
intergrax/integrations/providers/observability_backend/mlflow/bundle.py::create_mlflow_observability_backend
intergrax/integrations/providers/observability_backend/newrelic/bundle.py::create_newrelic_observability_backend
intergrax/integrations/providers/observability_backend/opentelemetry_collector/bundle.py::create_opentelemetry_collector_observability_backend
intergrax/integrations/providers/observability_backend/otel/bundle.py::create_otel_observability_backend
intergrax/integrations/providers/observability_backend/phoenix/bundle.py::create_phoenix_observability_backend
intergrax/integrations/providers/observability_backend/posthog/bundle.py::create_posthog_observability_backend
intergrax/integrations/providers/observability_backend/sentry/bundle.py::create_sentry_observability_backend
intergrax/integrations/providers/observability_backend/signoz/bundle.py::create_signoz_observability_backend
intergrax/integrations/providers/observability_backend/splunk/bundle.py::create_splunk_observability_backend
intergrax/integrations/providers/observability_backend/tempo/bundle.py::create_tempo_observability_backend
intergrax/integrations/providers/observability_backend/wandb/bundle.py::create_wandb_observability_backend
intergrax/integrations/providers/relational_store/azure_sql/bundle.py::create_azure_sql_relational_store
intergrax/integrations/providers/relational_store/bigquery/bundle.py::create_bigquery_relational_store
intergrax/integrations/providers/relational_store/cloud_sql/bundle.py::create_cloud_sql_relational_store
intergrax/integrations/providers/relational_store/databricks/bundle.py::create_databricks_relational_store_integration
intergrax/integrations/providers/relational_store/duckdb/bundle.py::create_duckdb_relational_store
intergrax/integrations/providers/relational_store/motherduck/bundle.py::create_motherduck_relational_store
intergrax/integrations/providers/relational_store/mssql/bundle.py::create_mssql_relational_store
intergrax/integrations/providers/relational_store/mysql/bundle.py::create_mysql_relational_store_integration
intergrax/integrations/providers/relational_store/neon/bundle.py::create_neon_relational_store
intergrax/integrations/providers/relational_store/oracle/bundle.py::create_oracle_relational_store
intergrax/integrations/providers/relational_store/postgresql/bundle.py::create_postgresql_relational_store_integration
intergrax/integrations/providers/relational_store/snowflake/bundle.py::create_snowflake_relational_store
intergrax/integrations/providers/relational_store/supabase/bundle.py::create_supabase_relational_store
intergrax/integrations/providers/relational_store/timescaledb/bundle.py::create_timescaledb_relational_store
intergrax/integrations/providers/rerank_provider/cohere_rerank/bundle.py::create_cohere_rerank_rerank_provider_integration
intergrax/integrations/providers/rerank_provider/jina_rerank/bundle.py::create_jina_rerank_rerank_provider_integration
intergrax/integrations/providers/sandbox_host/daytona/bundle.py::create_daytona_sandbox_host
intergrax/integrations/providers/sandbox_host/modal/bundle.py::create_modal_sandbox_host
intergrax/integrations/providers/search_provider/algolia/bundle.py::create_algolia_search_provider
intergrax/integrations/providers/search_provider/arxiv/bundle.py::create_arxiv_search_provider
intergrax/integrations/providers/search_provider/bing/bundle.py::create_bing_search_provider_integration
intergrax/integrations/providers/search_provider/brave/bundle.py::create_brave_search_provider
intergrax/integrations/providers/search_provider/exa/bundle.py::create_exa_search_provider
intergrax/integrations/providers/search_provider/google_cse/bundle.py::create_google_cse_search_provider_integration
intergrax/integrations/providers/search_provider/perplexity/bundle.py::create_perplexity_search_provider
intergrax/integrations/providers/search_provider/semantic_scholar/bundle.py::create_semantic_scholar_search_provider
intergrax/integrations/providers/search_provider/serpapi/bundle.py::create_serpapi_search_provider
intergrax/integrations/providers/search_provider/tavily/bundle.py::create_tavily_search_provider
intergrax/integrations/providers/secrets_store/aws_secrets_manager/bundle.py::create_aws_secrets_manager_secrets_store
intergrax/integrations/providers/secrets_store/azure_key_vault/bundle.py::create_azure_key_vault_secrets_store
intergrax/integrations/providers/secrets_store/doppler/bundle.py::create_doppler_secrets_store
intergrax/integrations/providers/secrets_store/gcp_secret_manager/bundle.py::create_gcp_secret_manager_secrets_store
intergrax/integrations/providers/secrets_store/infisical/bundle.py::create_infisical_secrets_store
intergrax/integrations/providers/secrets_store/vault/bundle.py::create_vault_secrets_store
intergrax/integrations/providers/security_scanner/semgrep/bundle.py::create_semgrep_security_scanner
intergrax/integrations/providers/security_scanner/snyk/bundle.py::create_snyk_security_scanner
intergrax/integrations/providers/security_scanner/trivy/bundle.py::create_trivy_security_scanner
intergrax/integrations/providers/speech_provider/deepgram/bundle.py::create_deepgram_speech_provider
intergrax/integrations/providers/speech_provider/elevenlabs/bundle.py::create_elevenlabs_speech_provider
intergrax/integrations/providers/vector_store/inmemory/bundle.py::create_inmemory_vector_store
intergrax/integrations/providers/vector_store/lancedb/bundle.py::create_lancedb_vector_store
intergrax/integrations/providers/vector_store/milvus/bundle.py::create_milvus_vector_store
intergrax/integrations/providers/vector_store/pgvector/bundle.py::create_pgvector_vector_store
intergrax/integrations/providers/vector_store/pinecone/bundle.py::create_pinecone_vector_store
intergrax/integrations/providers/vector_store/qdrant/bundle.py::create_qdrant_vector_store
intergrax/integrations/providers/vector_store/typesense/bundle.py::create_typesense_vector_store
intergrax/integrations/providers/vector_store/weaviate/bundle.py::create_weaviate_vector_store
intergrax/integrations/providers/vision_serving/triton/bundle.py::create_triton_vision_serving
intergrax/integrations/providers/wiki_knowledge/notion/bundle.py::create_notion_wiki_knowledge
intergrax/integrations/providers/wiki_knowledge/sharepoint/bundle.py::create_sharepoint_wiki_knowledge
intergrax/integrations/providers/wiki_knowledge/wikipedia/bundle.py::create_wikipedia_wiki_knowledge
intergrax/integrations/providers/workflow_orchestrator/airbyte/bundle.py::create_airbyte_workflow_orchestrator
intergrax/integrations/providers/workflow_orchestrator/airflow/bundle.py::create_airflow_workflow_orchestrator
intergrax/integrations/providers/workflow_orchestrator/n8n/bundle.py::create_n8n_workflow_orchestrator
intergrax/integrations/providers/workflow_orchestrator/prefect/bundle.py::create_prefect_workflow_orchestrator
```
