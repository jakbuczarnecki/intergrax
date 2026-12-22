# © Artur Czarnecki. All rights reserved.

"""OrientDB graph_store integration."""

from intergrax.utils.lazy_export import export_from_bundle

__all__ = [
    "ORIENTDB_GRAPH_STORE_PROVIDER_ID",
    "OrientDbGraphStoreIntegration",
    "OrientDbGraphStoreIntegrationConfig",
    "OrientDbGraphStoreClient",
    "create_orientdb_graph_store",
    "create_orientdb_graph_store_integration",
    "register_orientdb_integration",
]

_BUNDLE_EXPORTS = frozenset(
    {
        "create_orientdb_graph_store",
        "create_orientdb_graph_store_integration",
    }
)

_INTEGRATION_EXPORTS = frozenset(
    {
        "ORIENTDB_GRAPH_STORE_PROVIDER_ID",
        "OrientDbGraphStoreIntegration",
        "OrientDbGraphStoreIntegrationConfig",
        "OrientDbGraphStoreClient",
    }
)


def __getattr__(name: str):
    if name == "register_orientdb_integration":
        from intergrax.integrations.providers.graph_store.orientdb.register import register_orientdb_integration

        return register_orientdb_integration
    if name in _BUNDLE_EXPORTS:
        from intergrax.integrations.providers.graph_store.orientdb import bundle as _bundle

        return export_from_bundle(_bundle, name, _BUNDLE_EXPORTS)
    if name in _INTEGRATION_EXPORTS:
        from intergrax.integrations.providers.graph_store.orientdb import integration as _integration

        return export_from_bundle(_integration, name, _INTEGRATION_EXPORTS)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
