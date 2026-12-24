# © Artur Czarnecki. All rights reserved.

"""Resolve a platform-owned port to the implementation the distribution binds to it.

Tier-0 declares the port; the distribution metadata (``pyproject.toml``) names the
implementation. Only the platform distribution may bind such a port, so an installed
third-party package cannot replace or extend it.

An entry point is first-party only when its distribution name is the platform name, its target
module is ``intergrax`` or lies below it, that module is found inside the directory tree of the
running ``intergrax`` package, and its attribute part, if any, is one name that the module's own
source binds at top level by a class, function or assignment statement (not by an import). The
distribution name alone is written by the publisher and proves nothing. So a foreign distribution
that reports the platform name can at most name a platform module or an object that module
defines at its top level. Limit: an installed distribution that writes files into the platform's
own package directory, or code that already runs in the process, is outside what this
recognition detects.
"""

from __future__ import annotations

import ast
from importlib.machinery import PathFinder
from importlib.metadata import EntryPoint
from pathlib import Path

import intergrax
from intergrax.core.plugins.discovery import EntryPointSpec, iter_entry_point_specs, load_entry_point_value
from intergrax.core.plugins.errors import PluginLoadError

_PLATFORM_DISTRIBUTION = "intergrax-ai"


def _normalized(distribution: str | None) -> str:
    return (distribution or "").replace("_", "-").lower()


def _platform_module_file(module: str) -> Path | None:
    """Return the file of ``module`` inside the running package, or ``None``; nothing is imported."""
    root, *parts = module.split(".")
    if root != intergrax.__name__ or not all(part.isidentifier() for part in parts):
        return None
    origin = Path(intergrax.__file__).resolve()
    directory = origin.parent
    search = list(intergrax.__path__)
    found_file: Path | None = origin
    for part in parts:
        # The bare part name: a directory without ``__init__.py`` needs no imported parent this way.
        found = PathFinder.find_spec(part, search)
        if found is None:
            return None
        found_file = None if found.origin is None else Path(found.origin).resolve()
        if found_file is not None and not found_file.is_relative_to(directory):
            return None
        locations = found.submodule_search_locations or ()
        search = [entry for entry in locations if Path(entry).resolve().is_relative_to(directory)]
    return found_file


def _defines(source: Path, name: str) -> bool:
    """True when the ``.py`` file binds ``name`` at top level by a statement other than an import."""
    if source.suffix != ".py":
        return False
    for node in ast.parse(source.read_bytes()).body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            targets = [node.name]
        elif isinstance(node, ast.Assign):
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        else:
            continue
        if name in targets:
            return True
    return False


def is_first_party_entry_point(spec: EntryPointSpec) -> bool:
    """True when ``spec`` carries the platform name and targets an object the platform defines.

    See the module docstring for the rule and its limit.
    """
    if _normalized(spec.distribution) != _PLATFORM_DISTRIBUTION:
        return False
    try:
        target = EntryPoint(name="", group="", value=spec.value)
        source = _platform_module_file(target.module)
        # A dotted attribute never equals a bound name, so it is refused by ``_defines``.
        return source is not None and (not target.attr or _defines(source, target.attr))
    except Exception:
        return False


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
