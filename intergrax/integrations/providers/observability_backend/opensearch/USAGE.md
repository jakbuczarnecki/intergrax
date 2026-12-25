# Opensearch (opensearch)

Category: `observability_backend`

## Single public entrypoint

- **`OpensearchObservabilityIntegration`** in `integration.py` is the only public provider class.
- Legacy catalog factories are compatibility shims delegating to `OpensearchObservabilityIntegration`.
- Contract factory: `create_opensearch_observability_backend_integration()`.

## Log search

`OpensearchObservabilityIntegration` implements `LogSearchBackend.search_logs()` (tools `logs.search`, `logs.tail`). The query is a `query_string` expression, run against the configured index and sorted by the configured timestamp field, newest first.
