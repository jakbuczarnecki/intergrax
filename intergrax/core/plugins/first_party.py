# © Artur Czarnecki. All rights reserved.

"""Resolve a platform-owned port to the implementation the distribution binds to it.

Tier-0 declares the port; the distribution metadata (``pyproject.toml``) names the
implementation. Only the platform distribution may bind such a port, so an installed
third-party package cannot replace or extend it.

An entry point is first-party only when its distribution name is the platform name, its target
module is ``intergrax`` or lies below it, and that module is found inside the directory tree of
the running ``intergrax`` package. The distribution name alone is written by the publisher and
proves nothing. So a foreign distribution that reports the platform name can at most name an
object reachable as an attribute of a module the platform ships (including names that module
imports). Limit: an installed distribution that writes files into the platform's own package
directory, or code that already runs in the process, is outside what this recognition detects.
"""

from __future__ import annotations

from importlib.machinery import PathFinder
from pathlib import Path

import intergrax
from intergrax.core.plugins.discovery import EntryPointSpec, iter_entry_point_specs, load_entry_point_value
from intergrax.core.plugins.errors import PluginLoadError

_PLATFORM_DISTRIBUTION = "intergrax-ai"


def _normalized(distribution: str | None) -> str:
    return (distribution or "").replace("_", "-").lower()


def _ships_in_platform_package(module: str) -> bool:
    """True when ``module`` is found inside the running package; the target is never imported."""
    root, *parts = module.split(".")
    if root != intergrax.__name__ or not all(part.isidentifier() for part in parts):
        return False
    try:
        directory = Path(intergrax.__file__).resolve().parent
        search = list(intergrax.__path__)
        name = root
        for part in parts:
            name = f"{name}.{part}"
            found = PathFinder.find_spec(name, search)
            if found is None or found.origin is None or not Path(found.origin).resolve().is_relative_to(directory):
                return False
            search = list(found.submodule_search_locations or ())
    except Exception:
        return False
    return True


def is_first_party_entry_point(spec: EntryPointSpec) -> bool:
    """True when ``spec`` carries the platform name and targets a module the platform ships.

    See the module docstring for the rule and its limit.
    """
    if _normalized(spec.distribution) != _PLATFORM_DISTRIBUTION:
        return False
    return _ships_in_platform_package(spec.value.partition(":")[0].strip())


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
