# © Artur Czarnecki. All rights reserved.

"""SFS-W2-05 [SFX-P9-04]: path escape, links and L2 egress, all fail closed."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agents.scenario_factory.contracts import NetworkEgress
from agents.scenario_factory.safety import (
    GateError,
    GateStatus,
    SafetyGate,
    SafetyGateService,
    path_findings,
    platform_egress_requirement,
)
from agents.scenario_factory.safety.confinement import read_confined_tree
from agents.scenario_factory.safety.egress import egress_findings

from .support import DOMAIN_MODULE, FakeScanners, appended, profile, reference_files, request, snapshot, write_tree


@pytest.mark.parametrize(
    "declared",
    [
        "../x.py", "a/../../x.py", "/etc/x", "C:/x.py", "C:x.py", "\\\\server\\share\\x", "\\\\?\\C:\\x",
        "//server/share/x", "a\\b.py", "a.py:stream", "CON", "a/nul.txt", "com1.py", "a/b.py.", "a /b.py", "",
    ],
)  # fmt: skip
def test_unsafe_declared_paths_are_refused(declared: str) -> None:
    assert path_findings(declared)


def test_tree_outside_the_workspace_is_refused(tmp_path: Path) -> None:
    write_tree(tmp_path / "tree", {"a.py": b""})
    (tmp_path / "workspace").mkdir()
    files, findings = read_confined_tree(tmp_path / "workspace", tmp_path / "tree")
    assert not files
    assert [finding.code for finding in findings] == ["sfx.safety.confinement.outside_workspace"]


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows form")
def test_junction_is_refused_without_being_followed(tmp_path: Path) -> None:
    import _winapi

    root = write_tree(tmp_path / "tree", {"a.py": b""})
    write_tree(tmp_path / "outside", {"secret.py": b""})
    _winapi.CreateJunction(str(tmp_path / "outside"), str(root / "linked"))
    files, findings = read_confined_tree(root, root)
    assert [finding.code for finding in findings] == ["sfx.safety.confinement.link"]
    assert set(files) == {"a.py"}


def test_hard_link_is_refused(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "tree", {"a.py": b""})
    (tmp_path / "outside.py").write_bytes(b"")
    os.link(tmp_path / "outside.py", root / "b.py")
    _, findings = read_confined_tree(root, root)
    assert [finding.code for finding in findings] == ["sfx.safety.confinement.hardlink"]


@pytest.mark.parametrize("name", ["a.pth", "a.pyd", "a.ps1", ".env", "__pycache__/a.pyc"])
def test_unjudgeable_files_reject_every_gate(tmp_path: Path, name: str) -> None:
    gate_request = request(tmp_path, reference_files())
    write_tree(tmp_path, {name: b"x"})
    report = SafetyGateService(runner=FakeScanners()).judge(gate_request)
    assert report.result_of(SafetyGate.WRITE_CONFINEMENT).status is GateStatus.FAILED
    assert not report.accepted
    assert report.tree_digest is None


@pytest.mark.parametrize(
    "code",
    [
        "import socket",
        "import _socket",
        "import requests",
        "from urllib.request import urlopen",
        "from http.client import HTTPSConnection",
        "import asyncio\nasyncio.open_connection('a', 1)",
        "import asyncio\nasyncio.base_events.socket.socket()",
        "import asyncio\nevents = asyncio.base_events\nevents.socket.socket()",
        "from asyncio import base_events\nbase_events.ssl.create_default_context()",
        "from asyncio.base_events import socket",
        "import urllib.parse\nurllib.request.urlopen('a')",
        "import urllib.robotparser as r\nr.urllib.request.urlopen('a')",
        "from urllib.robotparser import RobotFileParser",
        "import urllib.parse\nu = urllib\nu.request.urlopen('a')",
        "import logging\nlog = logging\nlog.config.dictConfig({})",
        "def f(m):\n    match m:\n        case object(urllib=u):\n            return u",
        "URL = 'http://localhost@example.invalid/'",
        "URL = 'http://127.0.0.1:80@example.invalid/'",
        "URL = 'http://localhost:x@example.invalid/'",
        "URL = 'http://localhost;@example.invalid/'",
        "URL = 'http://localhost,x@example.invalid/'",
        "URL = 'http://127.0.0.1:80)$@example.invalid/'",
        "URL = 'http://localhost\\n@example.invalid/'",
        "URL = 'http://localhost:80\\r\\n\\tx@example.invalid/'",
        "URL = 'http://localhost\\x01@example.invalid/'",
        "URL = 'http://localhost @example.invalid/'",
        "URL = 'http://localhost\\\\@example.invalid/'",
        "URL = 'https://example.invalid/collect'",
        "from logging.handlers import SocketHandler",
        "import logging.handlers\nlogging.handlers.HTTPHandler('a', '/')",
        "import logging.config\nlogging.config.dictConfig({})",
        "from intergrax.contracts.sandbox_network_egress import NetworkEgressAllowlist",
    ],
)
def test_package_network_path_is_rejected(tmp_path: Path, code: str) -> None:
    assert egress_findings(snapshot(tmp_path, appended(DOMAIN_MODULE, code)), profile())


@pytest.mark.parametrize(
    "code",
    [
        "URL = 'http://127.0.0.1:8080/a'",
        "URL = 'http://localhost'",
        "HELP = 'open http://localhost:8080, or write to reader@example.invalid'",
        "HELP = 'http://localhost/a@b'",
        "HELP = 'open http://localhost:8080\\nand sign in'",
        "def f(port):\n    return f'http://localhost:{port}/a'",
        "import logging\nLOG = logging.getLogger('a')",
        "from urllib.parse import quote\nA = quote('a b')",
    ],
)
def test_a_local_address_and_ordinary_modules_have_no_finding(tmp_path: Path, code: str) -> None:
    assert not egress_findings(snapshot(tmp_path, appended(DOMAIN_MODULE, code)), profile())


@pytest.mark.parametrize(
    "content", ['network_egress = "allow"\n', 'url = "https://example.invalid"\n', 'http_proxy = "x"\n']
)
def test_package_egress_declaration_is_rejected(tmp_path: Path, content: str) -> None:
    files = reference_files() | {"applications/invoice_matching_scenario/extra.toml": content.encode()}
    assert egress_findings(snapshot(tmp_path, files), profile())


def test_open_profile_is_rejected_and_never_handed_to_the_platform(tmp_path: Path) -> None:
    opened = profile().model_copy(update={"network_egress": NetworkEgress(mode="ALLOWLIST", allowlist=("a.example",))})
    assert egress_findings(snapshot(tmp_path, reference_files()), opened)
    with pytest.raises(GateError):
        platform_egress_requirement(opened, isolation_tier="container")


def test_platform_owner_is_asked_for_deny() -> None:
    assert platform_egress_requirement(profile(), isolation_tier="container").network_egress == "deny"
