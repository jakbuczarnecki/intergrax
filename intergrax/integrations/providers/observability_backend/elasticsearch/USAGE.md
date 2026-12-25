# Elasticsearch (elasticsearch)

Category: `observability_backend`

## Single public entrypoint

- **`ElasticsearchObservabilityIntegration`** in `integration.py` is the only public provider class.
- Legacy catalog factories are compatibility shims delegating to `ElasticsearchObservabilityIntegration`.
- Contract factory: `create_elasticsearch_observability_backend_integration()`.

## Log search

`ElasticsearchObservabilityIntegration` implements `LogSearchBackend.search_logs()` (tools `logs.search`, `logs.tail`). The query is a `query_string` expression, run against the configured index and sorted by the configured timestamp field, newest first.
