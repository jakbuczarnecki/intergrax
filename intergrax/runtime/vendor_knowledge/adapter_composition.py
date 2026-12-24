# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Canonical contribution-driven composition of Vendor Knowledge adapters."""

from __future__ import annotations

from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.runtime.vendor_knowledge.contribution_catalog import (
    build_default_vendor_knowledge_contribution_catalog,
    build_vendor_knowledge_adapter_registry,
)
from intergrax.runtime.vendor_knowledge.registry import KnowledgeAdapterRegistry


def build_default_vendor_knowledge_adapter_registry(
    *,
    discover_entry_points: bool = False,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> KnowledgeAdapterRegistry:
    """Build the deterministic registry from the canonical contribution catalog."""
    catalog = build_default_vendor_knowledge_contribution_catalog(
        discover_entry_points=discover_entry_points,
        plugin_provenance=plugin_provenance,
        require_plugin_provenance=require_plugin_provenance,
    )
    return build_vendor_knowledge_adapter_registry(catalog)


__all__ = ["build_default_vendor_knowledge_adapter_registry"]
