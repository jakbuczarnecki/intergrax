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
