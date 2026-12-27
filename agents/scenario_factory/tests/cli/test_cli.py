# © Artur Czarnecki. All rights reserved.

"""Offline CLI: parity with the service layer (PC-2) and no L2 path (REF-1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.scenario_factory.cli.main import COMMANDS, build_parser, main
from agents.scenario_factory.contracts import BusinessProblemStatement
from agents.scenario_factory.services import SfxError, SfxServiceLayer, offline_context

pytestmark = pytest.mark.unit


def ref1_bytes() -> bytes:
    record = BusinessProblemStatement.sealed(
        tenant_id="tenant-a",
        workspace_id="ws-1",
        work_item_id="wi-1",
        scenario_id="ref-1",
        artifact_id="bps-ref-1",
        version=1,
        created_at="2026-12-27T10:00:00Z",
        created_by={"principal_id": "user-1", "actor_kind": "HUMAN"},
        problem_text_untrusted="Match supplier invoices to purchase orders.",
        language="en",
        domain="accounts payable",
        business_objective="Accept correct matches only.",
        data_classification="INTERNAL",
        source_door="CLI",
    )
    return record.model_dump_json().encode()


def write(tmp_path: Path, content: bytes) -> str:
    path = tmp_path / "artifact.json"
    path.write_bytes(content)
    return str(path)


def test_commands_are_the_offline_operations_of_the_catalog() -> None:
    offline = {item.operation_id for item in SfxServiceLayer().catalog.operations if item.offline}
    assert set(COMMANDS.values()) == offline


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_success_matches_the_service(command: str, tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]) -> None:
    content = ref1_bytes()
    expected = SfxServiceLayer().invoke(COMMANDS[command], content, offline_context())
    assert main([command, write(tmp_path, content)]) == 0
    output = capsysbinary.readouterr().out
    if command == "canonicalize":
        assert output == expected.canonical_bytes
    else:
        assert json.loads(output)["canonical_digest"] == expected.canonical_digest


@pytest.mark.parametrize("content", [b"{", b"[]", b"{}", b'{"a":1,"a":2}'])
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_invalid_input_gives_the_service_error(
    command: str, content: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SfxError) as caught:
        SfxServiceLayer().invoke(COMMANDS[command], content, offline_context())
    assert main([command, write(tmp_path, content)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["sfx.error"] == caught.value.payload()


@pytest.mark.parametrize(
    "options",
    [["--level", "L2"], ["--level", "L3"], ["--mode", "BOUNDED_AUTONOMOUS"], ["--tenant", "tenant-b"]],
)
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_policy_refusals(command: str, options: list[str], tmp_path: Path) -> None:
    assert main([command, write(tmp_path, ref1_bytes()), *options]) == 3


@pytest.mark.parametrize("command", ["run", "execute", "submit", "approve"])
def test_there_is_no_execution_command(command: str, tmp_path: Path) -> None:
    assert main([command, write(tmp_path, ref1_bytes())]) == 2
    with pytest.raises(SfxError):
        build_parser().parse_args([command, "x"])


@pytest.mark.parametrize("name", ["//server/share/a.json", "\\\\server\\share\\a.json", "missing.json"])
def test_only_readable_local_files(name: str) -> None:
    assert main(["validate", name]) == 1
