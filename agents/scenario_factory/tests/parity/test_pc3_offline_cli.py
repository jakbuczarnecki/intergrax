# © Artur Czarnecki. All rights reserved.

"""PC-3, offline door: shared-store operations, L2 and L3 are refused for every operation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.scenario_factory.cli.main import COMMANDS, EXIT_DENIED, main
from agents.scenario_factory.services import SfxError, offline_context
from agents.scenario_factory.services.operations import SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.design import denial, offline_allowed
from agents.scenario_factory.tests.parity.samples import encode, sample

pytestmark = pytest.mark.unit

_LEVELS = (None, "L0", "L1", "L2", "L3", "L9")


def test_every_operation_has_a_sample_command() -> None:
    for operation in SERVICE_CATALOG.operations:
        assert sample(operation.operation_id, "STUDIO")


@pytest.mark.parametrize("requested", _LEVELS)
@pytest.mark.parametrize("operation", SERVICE_CATALOG.operations, ids=lambda item: item.operation_id)
def test_the_offline_door_cell(operation, requested: str | None) -> None:  # type: ignore[no-untyped-def]
    layer = build_service_layer(SfxPorts())
    content = encode(sample(operation.operation_id, "CLI"))
    expected = denial("CLI", "none", operation, requested)

    try:
        layer.invoke(operation.operation_id, content, offline_context(requested_level=requested))
    except SfxError as error:
        assert error.code == expected
    else:
        assert expected is None


_OFFLINE = sorted(name for name, target in COMMANDS.items() if offline_allowed(SERVICE_CATALOG.get(target)))
_SHARED = sorted(set(COMMANDS) - set(_OFFLINE))


@pytest.mark.parametrize("command", _SHARED)
def test_a_shared_command_is_refused_before_the_file_is_read(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no-such-input.json"

    assert main([command, str(missing)]) == EXIT_DENIED
    assert json.loads(capsys.readouterr().err)["sfx.error"]["code"] == "sfx.policy.offline_forbidden"


@pytest.mark.parametrize(
    ("level", "code"), [("L2", "sfx.policy.authority_exceeded"), ("L3", "sfx.policy.l3_forbidden")]
)
@pytest.mark.parametrize("command", _OFFLINE)
def test_a_cli_command_refuses_higher_levels(
    command: str, level: str, code: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "artifact.json"
    path.write_bytes(encode(sample(COMMANDS[command], "CLI")))

    assert main([command, str(path), "--level", level]) == EXIT_DENIED
    assert json.loads(capsys.readouterr().err)["sfx.error"]["code"] == code
