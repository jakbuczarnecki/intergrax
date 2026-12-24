# © Artur Czarnecki. All rights reserved.

"""Resolve a platform-owned port to the implementation the distribution binds to it.

Tier-0 declares the port; the distribution metadata (``pyproject.toml``) names the
implementation. Only the platform distribution may bind such a port, so an installed
third-party package cannot replace or extend it.

An entry point is first-party only when its distribution name is the platform name and its group,
name and value are exactly one of the entry points the platform itself declares, listed in this
module. The distribution name alone is written by the publisher and proves nothing. So a foreign
distribution that reports the platform name can at most repeat one of the platform's own
declarations. Limit: an installed distribution that writes files into the platform's own package
directory, or code that already runs in the process, is outside what this recognition detects.
"""

from __future__ import annotations

from intergrax.core.plugins.discovery import EntryPointSpec, iter_entry_point_specs, load_entry_point_value
from intergrax.core.plugins.errors import PluginLoadError

_PLATFORM_DISTRIBUTION = "intergrax-ai"

# (group, name, value) of every ``intergrax.*`` entry point in ``pyproject.toml``; a test keeps them equal.
_PLATFORM_ENTRY_POINTS = frozenset(
    {
        (
            "intergrax.cli.platform_commands",
            "applications",
            "intergrax.applications.cli.command_set:APPLICATION_CLI_COMMANDS",
        ),
        (
            "intergrax.scaffold.package_writer",
            "applications",
            "intergrax.applications.scaffold_support.package_emit:write_scaffold_package_json",
        ),
        (
            "intergrax.context",
            "builtin",
            "intergrax.context.providers.builtin:BuiltinContextPlugin",
        ),
    }
)


def _normalized(distribution: str | None) -> str:
    return (distribution or "").replace("_", "-").lower()


def is_first_party_entry_point(spec: EntryPointSpec) -> bool:
    """True when ``spec`` carries the platform name and repeats a platform declaration exactly.

    Nothing is imported. See the module docstring for the rule and its limit.
    """
    return (
        _normalized(spec.distribution) == _PLATFORM_DISTRIBUTION
        and (spec.group, spec.name, spec.value) in _PLATFORM_ENTRY_POINTS
    )


def load_first_party_binding(group: str) -> object:
    """Return the single platform implementation bound to ``group``; fail closed otherwise."""
    values = {spec.value for spec in iter_entry_point_specs(group) if is_first_party_entry_point(spec)}
    if len(values) != 1:
        raise PluginLoadError(
            f"expected exactly one platform binding for {group!r}, found {len(values)} "
            "(reinstall the platform distribution, for example with 'uv sync')"
        )
    return load_entry_point_value(values.pop())


__all__ = ["is_first_party_entry_point", "load_first_party_binding"]
