# © Artur Czarnecki. All rights reserved.

"""Tier-0 seams for CLI commands contributed by higher tiers (no Tier-2/3 names)."""

from __future__ import annotations

import argparse
from typing import Protocol, cast

from intergrax.core.plugins.first_party import load_first_party_binding

PLATFORM_CLI_COMMANDS_GROUP = "intergrax.cli.platform_commands"


class CliCommandSet(Protocol):
    def register_parsers(self, sub: argparse._SubParsersAction) -> None:
        """Register command parsers; each leaf must set ``cli_run`` on defaults."""


class PlatformCliCommandSet(CliCommandSet, Protocol):
    def register_doctor_parsers(self, sub: argparse._SubParsersAction) -> None:
        """Register ``doctor`` subcommand parsers; each leaf must set ``cli_run`` on defaults."""


def resolve_platform_command_set() -> PlatformCliCommandSet:
    return cast(PlatformCliCommandSet, load_first_party_binding(PLATFORM_CLI_COMMANDS_GROUP))


__all__ = [
    "PLATFORM_CLI_COMMANDS_GROUP",
    "CliCommandSet",
    "PlatformCliCommandSet",
    "resolve_platform_command_set",
]
