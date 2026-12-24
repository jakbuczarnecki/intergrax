# © Artur Czarnecki. All rights reserved.

"""Entry-point registry for public ``ToolInvocationPattern`` plugins."""

from __future__ import annotations

from intergrax.core.plugins.admission import PluginProvenanceAdmission, require_entry_point_admitted
from intergrax.core.plugins.discovery import (
    EP_TOOL_INVOCATION_PATTERNS,
    get_entry_point_spec,
    instantiate_entry_point_target,
    iter_entry_point_specs,
    load_entry_point_value,
)
from intergrax.tools.invocation_pattern.contracts import ToolInvocationPattern


def load_tool_invocation_pattern(
    pattern_id: str,
    *,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    require_plugin_provenance: bool = True,
) -> ToolInvocationPattern | None:
    """Load a pattern by entry-point name from ``intergrax.tool_invocation_patterns``."""
    spec = get_entry_point_spec(EP_TOOL_INVOCATION_PATTERNS, pattern_id)
    if spec is None:
        return None
    require_entry_point_admitted(
        spec,
        provenance=plugin_provenance,
        require_provenance=require_plugin_provenance,
    )
    loaded = load_entry_point_value(spec.value)
    instance = instantiate_entry_point_target(loaded)
    if not isinstance(instance, ToolInvocationPattern):
        raise TypeError(f"Tool invocation entry point {spec.name!r} must return ToolInvocationPattern")
    return instance


def list_tool_invocation_pattern_ids() -> tuple[str, ...]:
    """Return registered entry-point pattern ids (sorted)."""
    return tuple(spec.name for spec in iter_entry_point_specs(EP_TOOL_INVOCATION_PATTERNS))
