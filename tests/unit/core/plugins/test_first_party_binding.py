# © Artur Czarnecki. All rights reserved.

"""Platform-owned port bindings: Tier-3 implementations behind Tier-0 contracts."""

from __future__ import annotations

import pytest
from intergrax.applications.cli.command_set import APPLICATION_CLI_COMMANDS
from intergrax.applications.scaffold_support.package_emit import write_scaffold_package_json
from intergrax.cli.command_set import PLATFORM_CLI_COMMANDS_GROUP, resolve_platform_command_set
from intergrax.core.plugins import first_party
from intergrax.core.plugins.discovery import EntryPointSpec
from intergrax.core.plugins.errors import PluginLoadError
from intergrax.scaffold.package_writer import resolve_scaffold_package_writer

pytestmark = pytest.mark.unit

_VALUE = "intergrax.applications.cli.command_set:APPLICATION_CLI_COMMANDS"


_PLATFORM_VALUES = (_VALUE, "intergrax.applications.scaffold_support.package_emit:write_scaffold_package_json")


def _specs(*distributions: str | None) -> tuple[EntryPointSpec, ...]:
    return tuple(
        EntryPointSpec(
            name=f"n{index}", group=PLATFORM_CLI_COMMANDS_GROUP, value=_PLATFORM_VALUES[index], distribution=dist
        )
        for index, dist in enumerate(distributions)
    )


def test_platform_ports_resolve_to_tier3_implementations() -> None:
    assert resolve_platform_command_set() is APPLICATION_CLI_COMMANDS
    assert resolve_scaffold_package_writer() is write_scaffold_package_json


@pytest.mark.parametrize(
    "distributions",
    [(), ("third-party",), (None,), ("intergrax-ai", "Intergrax_AI")],
    ids=["missing", "foreign", "unattributed", "ambiguous"],
)
def test_binding_fails_closed(monkeypatch: pytest.MonkeyPatch, distributions: tuple[str | None, ...]) -> None:
    # Two declarations in one group, so that two distinct recognised values can exist at all.
    declared = frozenset(
        (PLATFORM_CLI_COMMANDS_GROUP, f"n{index}", value) for index, value in enumerate(_PLATFORM_VALUES)
    )
    monkeypatch.setattr(first_party, "_PLATFORM_ENTRY_POINTS", declared)
    monkeypatch.setattr(first_party, "iter_entry_point_specs", lambda _group: _specs(*distributions))
    with pytest.raises(PluginLoadError, match="exactly one platform binding"):
        first_party.load_first_party_binding(PLATFORM_CLI_COMMANDS_GROUP)


def test_foreign_distribution_cannot_override_platform_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = (
        EntryPointSpec(name="a", group=PLATFORM_CLI_COMMANDS_GROUP, value="os:getcwd", distribution="third-party"),
        EntryPointSpec(
            name="applications", group=PLATFORM_CLI_COMMANDS_GROUP, value=_VALUE, distribution="Intergrax-ai"
        ),
    )
    monkeypatch.setattr(first_party, "iter_entry_point_specs", lambda _group: specs)
    assert first_party.load_first_party_binding(PLATFORM_CLI_COMMANDS_GROUP) is APPLICATION_CLI_COMMANDS
