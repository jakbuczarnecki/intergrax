# © Artur Czarnecki. All rights reserved.

"""Offline CLI: parity with the service layer (PC-2) and no L2 path (REF-1)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from agents.scenario_factory.cli.main import COMMANDS, build_parser, is_offline, main
from agents.scenario_factory.contracts import BusinessProblemStatement
from agents.scenario_factory.services import SfxError, SfxServiceLayer, offline_context
from agents.scenario_factory.services.operations import SERVICE_CATALOG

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


OFFLINE = sorted(name for name, operation_id in COMMANDS.items() if is_offline(SERVICE_CATALOG.get(operation_id)))
REFUSED = sorted(set(COMMANDS) - set(OFFLINE))


def test_commands_are_the_operations_of_the_catalog_one_to_one() -> None:
    assert set(COMMANDS.values()) == {item.operation_id for item in SERVICE_CATALOG.operations}
    assert OFFLINE == ["canonicalize", "show", "validate"]


@pytest.mark.parametrize("command", REFUSED)
def test_a_shared_store_or_l2_operation_is_a_typed_refusal_offline(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The named file does not exist: the refusal comes before any input is read.
    assert main([command, str(tmp_path / "absent.json")]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["sfx.error"]["code"] == "sfx.policy.offline_forbidden"
    assert main([command]) == 3


def test_no_command_opens_a_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("the CLI opened a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    path = write(tmp_path, ref1_bytes())
    assert [main([command, path]) for command in OFFLINE] == [0, 0, 0]
    assert {main([command, path]) for command in REFUSED} == {3}


def test_stderr_of_the_process_is_only_the_error() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "agents.scenario_factory.cli", "run_job"],
        capture_output=True,
        cwd=Path(__file__).resolve().parents[4],
        check=False,
    )
    assert completed.returncode == 3
    assert json.loads(completed.stderr)["sfx.error"]["code"] == "sfx.policy.offline_forbidden"


def test_an_offline_command_needs_a_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate"]) == 2
    assert json.loads(capsys.readouterr().err)["sfx.error"]["code"] == "sfx.transport.usage"


@pytest.mark.parametrize("command", OFFLINE)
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
@pytest.mark.parametrize("command", OFFLINE)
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
@pytest.mark.parametrize("command", OFFLINE)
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
