# © Artur Czarnecki. All rights reserved.

"""Tier-0 port for emitting ``package.json`` of a scaffolded application (APP-EVOL-7)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, cast

from intergrax.core.plugins.first_party import load_first_party_binding
from intergrax.scaffold.agent_catalog import ScaffoldAgentSpec
from intergrax.scaffold.application_names import ScaffoldApplicationNames

SCAFFOLD_PACKAGE_WRITER_GROUP = "intergrax.scaffold.package_writer"


class ScaffoldPackageWriter(Protocol):
    def __call__(
        self,
        target: Path,
        names: ScaffoldApplicationNames,
        specs: list[ScaffoldAgentSpec],
        profile: str,
        *,
        force: bool,
    ) -> None: ...


def resolve_scaffold_package_writer() -> ScaffoldPackageWriter:
    return cast(ScaffoldPackageWriter, load_first_party_binding(SCAFFOLD_PACKAGE_WRITER_GROUP))


__all__ = ["SCAFFOLD_PACKAGE_WRITER_GROUP", "ScaffoldPackageWriter", "resolve_scaffold_package_writer"]
