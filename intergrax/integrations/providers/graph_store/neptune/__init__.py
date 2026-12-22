# © Artur Czarnecki. All rights reserved.

"""Amazon Neptune graph_store integration."""

from intergrax.utils.lazy_export import export_from_bundle

__all__ = [
    "NEPTUNE_GRAPH_STORE_PROVIDER_ID",
    "NeptuneGraphStoreIntegration",
    "NeptuneGraphStoreIntegrationConfig",
    "NeptuneGraphStoreClient",
    "create_neptune_graph_store",
    "create_neptune_graph_store_integration",
    "register_neptune_integration",
]

_BUNDLE_EXPORTS = frozenset(
    {
        "create_neptune_graph_store",
        "create_neptune_graph_store_integration",
    }
)

_INTEGRATION_EXPORTS = frozenset(
    {
        "NEPTUNE_GRAPH_STORE_PROVIDER_ID",
        "NeptuneGraphStoreIntegration",
        "NeptuneGraphStoreIntegrationConfig",
        "NeptuneGraphStoreClient",
    }
)


def __getattr__(name: str):
    if name == "register_neptune_integration":
        from intergrax.integrations.providers.graph_store.neptune.register import register_neptune_integration

        return register_neptune_integration
    if name in _BUNDLE_EXPORTS:
        from intergrax.integrations.providers.graph_store.neptune import bundle as _bundle

        return export_from_bundle(_bundle, name, _BUNDLE_EXPORTS)
    if name in _INTEGRATION_EXPORTS:
        from intergrax.integrations.providers.graph_store.neptune import integration as _integration

        return export_from_bundle(_integration, name, _INTEGRATION_EXPORTS)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
