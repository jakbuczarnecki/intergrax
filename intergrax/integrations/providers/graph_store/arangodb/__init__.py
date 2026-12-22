# © Artur Czarnecki. All rights reserved.

"""ArangoDB graph_store integration."""

from intergrax.utils.lazy_export import export_from_bundle

__all__ = [
    "ARANGODB_GRAPH_STORE_PROVIDER_ID",
    "ArangoDbGraphStoreIntegration",
    "ArangoDbGraphStoreIntegrationConfig",
    "ArangoDbGraphStoreClient",
    "create_arangodb_graph_store",
    "create_arangodb_graph_store_integration",
    "register_arangodb_integration",
]

_BUNDLE_EXPORTS = frozenset(
    {
        "create_arangodb_graph_store",
        "create_arangodb_graph_store_integration",
    }
)

_INTEGRATION_EXPORTS = frozenset(
    {
        "ARANGODB_GRAPH_STORE_PROVIDER_ID",
        "ArangoDbGraphStoreIntegration",
        "ArangoDbGraphStoreIntegrationConfig",
        "ArangoDbGraphStoreClient",
    }
)


def __getattr__(name: str):
    if name == "register_arangodb_integration":
        from intergrax.integrations.providers.graph_store.arangodb.register import register_arangodb_integration

        return register_arangodb_integration
    if name in _BUNDLE_EXPORTS:
        from intergrax.integrations.providers.graph_store.arangodb import bundle as _bundle

        return export_from_bundle(_bundle, name, _BUNDLE_EXPORTS)
    if name in _INTEGRATION_EXPORTS:
        from intergrax.integrations.providers.graph_store.arangodb import integration as _integration

        return export_from_bundle(_integration, name, _INTEGRATION_EXPORTS)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
