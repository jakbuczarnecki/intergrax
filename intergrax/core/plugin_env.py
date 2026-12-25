# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Environment flags for Tier-0 plugin catalog discovery."""

from __future__ import annotations

import logging
import os

INTERGRAX_DISCOVER_PLUGINS_ENV = "INTERGRAX_DISCOVER_PLUGINS"


def discover_plugins_enabled() -> bool:
    """True when ``INTERGRAX_DISCOVER_PLUGINS`` is set to a truthy value."""
    value = os.environ.get(INTERGRAX_DISCOVER_PLUGINS_ENV, "").strip().lower()
    return value in ("1", "true", "yes", "on")


def discover_plugins_admitted(plugin_provenance: object | None) -> bool:
    """Discovery switch for helpers that bootstrap catalogs without a host environment.

    Such a helper cannot tell a LAB host from a STRICT one, so it discovers entry points only
    with a provenance policy; without one nothing is imported (PDC-D6-R016).
    """
    if not discover_plugins_enabled():
        return False
    if plugin_provenance is None:
        logging.getLogger(__name__).warning(
            "entry-point discovery skipped: this catalog bootstrap has no plugin provenance policy"
        )
        return False
    return True


def resolve_entry_point_discovery(
    discover_entry_points: bool | None,
    *,
    plugin_provenance: object | None,
    require_plugin_provenance: bool,
) -> bool:
    """Discovery switch for builders whose caller may leave ``discover_entry_points`` unset.

    An explicit value is returned unchanged. Unset: with ``require_plugin_provenance`` entry
    points are discovered only with a provenance policy; without it the environment flag decides.
    """
    if discover_entry_points is not None:
        return discover_entry_points
    if require_plugin_provenance:
        return discover_plugins_admitted(plugin_provenance)
    return discover_plugins_enabled()
