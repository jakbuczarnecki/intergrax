# © Artur Czarnecki. All rights reserved.

"""Resolve a platform-owned port to the implementation the distribution binds to it.

Tier-0 declares the port; the distribution metadata (``pyproject.toml``) names the
implementation. Only the platform distribution may bind such a port, so an installed
third-party package cannot replace or extend it.
"""

from __future__ import annotations

from intergrax.core.plugins.discovery import EntryPointSpec, iter_entry_point_specs, load_entry_point_value
from intergrax.core.plugins.errors import PluginLoadError

_PLATFORM_DISTRIBUTION = "intergrax-ai"


def _normalized(distribution: str | None) -> str:
    return (distribution or "").replace("_", "-").lower()


def is_first_party_entry_point(spec: EntryPointSpec) -> bool:
    """True when the platform distribution publishes ``spec``; decided by distribution name only."""
    return _normalized(spec.distribution) == _PLATFORM_DISTRIBUTION


def load_first_party_binding(group: str) -> object:
    """Return the single platform implementation bound to ``group``; fail closed otherwise."""
    values = {
        spec.value for spec in iter_entry_point_specs(group) if _normalized(spec.distribution) == _PLATFORM_DISTRIBUTION
    }
    if len(values) != 1:
        raise PluginLoadError(
            f"expected exactly one platform binding for {group!r}, found {len(values)} "
            "(reinstall the platform distribution, for example with 'uv sync')"
        )
    return load_entry_point_value(values.pop())


__all__ = ["is_first_party_entry_point", "load_first_party_binding"]
