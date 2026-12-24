# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tier-3 integration catalog bootstrap helpers (Phase P-Ext.1.11)."""

from __future__ import annotations

from intergrax.core.catalog_bootstrap import bootstrap_catalogs
from intergrax.core.plugin_env import discover_plugins_enabled, resolve_entry_point_discovery
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.integrations.registry.bootstrap import IntegrationPreset


def bootstrap_application_integration_catalog(
    *,
    integration_preset: IntegrationPreset = "full",
    discover_entry_points: bool | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool | None = None,
) -> None:
    """
    Register shipped integration catalog (and optional entry-point plugins).

    Prefer this over bare ``register_default_integrations()`` in Tier-3 hosts.

    ``require_plugin_provenance=None`` means the caller states no posture: entry points are
    discovered only with a ``plugin_provenance`` policy (PDC-D6-R016).
    """
    if require_plugin_provenance is None:
        require_plugin_provenance = True
        discover = resolve_entry_point_discovery(
            discover_entry_points,
            plugin_provenance=plugin_provenance,
            require_plugin_provenance=require_plugin_provenance,
        )
    else:
        discover = discover_plugins_enabled() if discover_entry_points is None else discover_entry_points
    bootstrap_catalogs(
        register_shipped=True,
        integration_preset=integration_preset,
        discover_entry_points=discover,
        discover_tool_entry_points=False,
        discover_skill_entry_points=False,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )
