# © Artur Czarnecki. All rights reserved.

"""Extension content: catalog tools only, read-only personas [SFX-P4-A02], same artifacts as the service."""

from __future__ import annotations

import inspect
import json
import re
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.cli.main import main
from agents.scenario_factory.contracts import BusinessProblemStatement, SfxSessionState
from agents.scenario_factory.deployment import DeploymentRefused
from agents.scenario_factory.measurement.errors import MeasurementRefused
from agents.scenario_factory.persistence import SfxPersistenceError
from agents.scenario_factory.services import (
    SfxError,
    measurement_doors,
    monitoring_doors,
    operations,
    portfolio_doors,
    proposal_doors,
    registration,
    scheduling_doors,
)
from agents.scenario_factory.services.operations import SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.services.support import human_approver
from agents.scenario_factory.tests.parity.samples import encode, sample
from agents.scenario_factory.tests.persistence.support import Platform

from scenario_studio_application.ide import extension_files
from scenario_studio_application.mcp.server import tool_name
from scenario_studio_application.serving.door import invoke, request_context
from scenario_studio_application.tests.support import members, principal

pytestmark = pytest.mark.unit

ARCHITECT = "sfx-scenario-architect"
FILE_READ = {"Read", "Grep", "Glob"}
MCP_PREFIX = "mcp__scenario-studio__"
TOOLS = {tool_name(item.operation_id): item for item in SERVICE_CATALOG.operations}
READ_ONLY = {MCP_PREFIX + name for name, item in TOOLS.items() if item.level == "L0" and not item.writes_shared_state}
PERSONAS = sorted(name for name in extension_files() if name.startswith("personas/"))


def front_matter(name: str) -> dict[str, str]:
    block = extension_files()[name].decode("utf-8").replace("\r\n", "\n").split("---\n")[1]
    return dict(line.split(": ", 1) for line in block.splitlines())


def test_there_are_six_personas() -> None:
    assert len(PERSONAS) == 6


@pytest.mark.parametrize("name", PERSONAS)
def test_personas_are_read_only_except_architect_drafts(name: str) -> None:
    header = front_matter(name)
    tools = set(header["tools"].split(", "))
    if header["name"] == ARCHITECT:
        assert header["access"] == "drafts-only"
        assert tools - FILE_READ - READ_ONLY == {"Write", "Edit"}
        assert "only under `.tmp/sfx/<slug>/`" in extension_files()[name].decode("utf-8")
    else:
        assert header["access"] == "read-only"
        assert tools <= FILE_READ | READ_ONLY


def test_every_named_tool_and_command_exists_in_the_catalog() -> None:
    text = b"\n".join(extension_files().values()).decode("utf-8")
    assert set(re.findall(r"(?<!sfx\.)\bsfx_[a-z_]+\b", text)) <= set(TOOLS)
    assert set(re.findall(r"`sfx ([a-z_]+)", text)) <= {"validate", "show", "canonicalize"}


def _asks_for_a_human(function: Any, seen: set[str] | None = None) -> bool:
    """Whether the handler, or a function of the services it calls, requires a human approver."""
    seen = set() if seen is None else seen
    function = inspect.unwrap(function.func if isinstance(function, partial) else function)
    for name in function.__code__.co_names:
        if name == human_approver.__name__:
            return True
        called = function.__globals__.get(name)
        if (
            inspect.isfunction(called)
            and called.__module__.startswith("agents.scenario_factory.services")
            and called.__qualname__ not in seen
        ):
            seen.add(called.__qualname__)
            if _asks_for_a_human(called, seen):
                return True
    return False


class _Asked(Exception):
    """A handler asked who the human approver is."""


def _package_operations_that_ask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """These handlers get the check as a value, so each one is called and has to ask for it."""

    def asked(*_: object) -> None:
        raise _Asked

    modules = (registration, portfolio_doors, proposal_doors, measurement_doors, monitoring_doors, scheduling_doors)
    for module in modules:
        monkeypatch.setattr(module, "human_approver", asked)
    backend = Platform("memory", tmp_path).open()
    ports = SfxPorts(records=backend.records, approvals=object(), memberships=members())  # type: ignore[arg-type]
    context = request_context(
        principal(), door="MCP", host_tenant_id="tenant-a", mode="MANUAL", level=None, workspace="workspace-a"
    )
    asking: set[str] = set()
    for item in registration.PACKAGE_OPERATIONS:
        operation_id = item.descriptor.operation_id
        try:
            item.handle(ports, item.load(encode(sample(operation_id, "MCP"))), context)
        except _Asked:
            asking.add(tool_name(operation_id))
        except (SfxError, SfxPersistenceError, MeasurementRefused, DeploymentRefused):
            pass  # refused for another reason
    return asking


def test_the_guide_names_every_act_that_is_the_humans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    declared = operations._OPERATIONS  # pyright: ignore[reportPrivateUsage]
    human = {tool_name(item.descriptor.operation_id) for item in declared if _asks_for_a_human(item.handle)}
    injected = _package_operations_that_ask(tmp_path, monkeypatch)
    rule = extension_files()["SESSION_GUIDE.md"].decode("utf-8").split("Never call ")[1].split("yourself")[0]

    assert len(human) > 5
    assert len(injected) > 5
    assert set(re.findall(r"`(sfx_[a-z_]+)`", rule)) == human | injected


def test_the_time_the_guide_shows_is_one_the_published_schema_takes() -> None:
    guide = extension_files()["SESSION_GUIDE.md"].decode("utf-8")
    [example] = re.findall(r"current time in UTC, like `([^`]+)`", guide)
    published = SfxSessionState.model_json_schema()["properties"]["created_at"]

    assert re.search(published["pattern"], example)


def test_the_client_configuration_holds_no_secret() -> None:
    server = json.loads(extension_files()["mcp.json"])["mcpServers"]["scenario-studio"]
    assert server["headers"] == {"Authorization": "Bearer ${SFX_STUDIO_TOKEN}"}
    assert server["url"].startswith("${SFX_STUDIO_MCP_URL:-http://127.0.0.1:")


@pytest.mark.parametrize("operation_id", ["sfx.validate", "sfx.canonicalize"])
def test_cli_and_studio_give_the_same_artifact(
    operation_id: str, tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    content = (
        BusinessProblemStatement.sealed(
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
        .model_dump_json()
        .encode()
    )
    path = tmp_path / "artifact.json"
    path.write_bytes(content)
    context = request_context(principal(), door="MCP", host_tenant_id="tenant-a", mode="MANUAL", level=None)
    studio = invoke(build_service_layer(SfxPorts()), operation_id, content, context)
    assert main([operation_id.removeprefix("sfx."), str(path)]) == 0
    output = capsysbinary.readouterr().out
    if operation_id == "sfx.canonicalize":
        assert output.decode("utf-8") == studio["canonical_json"]
    else:
        assert json.loads(output)["canonical_digest"] == studio["canonical_digest"]
