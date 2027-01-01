# © Artur Czarnecki. All rights reserved.

"""L2 egress deny: a static check of the declarations, not an enforcement.

This gate proves only that the profile asks for deny and that the package neither
declares nor opens a network path in a way visible to static analysis.

No run is confined by a proven network denial yet. A run is admitted only with a profile that
denies all egress, and the sandbox process of the host refuses network calls of Python code:
a guard against accidents, not a security boundary, so the host runs deterministic scaffold
packages only. :func:`platform_egress_requirement` is the request for a platform sandbox that
proves the denial (``intergrax.runtime.codecraft.substrate``); no run path makes that request.
"""

from __future__ import annotations

import ast
import re

from intergrax.runtime.sandbox.contracts import IsolationTierEvidence, SandboxSecurityRequirements

from ..blueprint.profile import SandboxL2Profile
from .results import Finding, GateError
from .snapshot import TreeSnapshot
from .syntax import attribute_path, dotted, import_bindings, imports, qualified

_PREFIX = "sfx.safety.egress."
ENFORCEMENT_NOTE = (
    "static check only; at run time the sandbox process refuses network calls of Python code, which is a guard "
    "against accidents and not a proven denial by the platform sandbox"
)
_NETWORK_MODULES = frozenset(
    {"socket", "_socket", "_ssl", "ssl", "http", "urllib3", "requests", "httpx", "aiohttp", "websockets", "websocket",
     "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "xmlrpc", "socketserver", "paramiko", "grpc", "boto3",
     "botocore", "webbrowser", "nntplib"}
)  # fmt: skip
#: Ordinary names of a field too: as an attribute these count below an imported name only.
_AMBIGUOUS_MODULES = frozenset({"http", "requests", "ssl", "websocket", "websockets"})
_NETWORK_NAMES = (
    "urllib.request",
    "urllib.robotparser",
    "logging.handlers",
    "logging.config",
    "intergrax.integrations.providers",
    "intergrax.websearch",
)
_NETWORK_SYMBOLS = frozenset(
    {"NetworkEgressAllowlist", "SandboxSecurityRequirements", "SandboxSecurityCapabilities", "open_connection",
     "create_connection", "create_server", "create_datagram_endpoint", "start_server",
     "HTTPHandler", "SocketHandler", "DatagramHandler", "SMTPHandler", "SysLogHandler"}
)  # fmt: skip
#: Packages whose members reach the network: under another name these are no longer seen.
_NETWORK_PACKAGES = frozenset({"urllib", "logging"})
_ALLOWED_PRESETS = frozenset({"lab_stack"})
#: Local only when the whole authority is: "http://localhost@example.test" and "http://localhost;@..." are not.
#: A reader of addresses drops a line break, so "http://localhost" with "@example.test" below it is not local either.
_REMOTE_URL = re.compile(
    r"(?i)\b(?:https?|wss?|ftps?)://"
    r"(?!(?:127\.0\.0\.1|localhost)(?::[0-9]{0,5})?(?![^/?# ]* *@)(?:[/?#\s\"'`,;)\]}>{$]|\Z))"
)
_NETWORK_READS = ((_NETWORK_MODULES - _AMBIGUOUS_MODULES) | _NETWORK_SYMBOLS) | {"urllib"}
_EGRESS_SETTING = re.compile(r"(?i)egress|allow_?list|_proxy\b")
_CONFIG_SUFFIXES = (".toml", ".json", ".yaml", ".yml", ".txt", ".env.example", "Dockerfile")


def platform_egress_requirement(
    profile: SandboxL2Profile, *, isolation_tier: IsolationTierEvidence
) -> SandboxSecurityRequirements:
    """The request for a platform sandbox that proves the denial; no run path makes it yet."""
    if profile.network_egress.mode != "DENY_ALL" or profile.network_egress.allowlist:
        raise GateError("the profile does not deny all egress")
    return SandboxSecurityRequirements(isolation_tier=isolation_tier, network_egress="deny")


def _finding(code: str, path: str, detail: str, line: int = 0) -> Finding:
    return Finding(code=_PREFIX + code, path=path, line=line, detail=detail)


def _profile_findings(profile: SandboxL2Profile) -> list[Finding]:
    # Re-validated: a copied or constructed instance can hold values its type refuses.
    profile = SandboxL2Profile.model_validate_json(profile.model_dump_json())
    findings: list[Finding] = []
    if profile.network_egress.mode != "DENY_ALL" or profile.network_egress.allowlist:
        findings.append(_finding("profile_open", "", "the L2 profile does not deny all egress"))
    if profile.environment_profile != "LAB":
        findings.append(_finding("profile_environment", "", "the L2 profile is not LAB"))
    return findings


def _module_findings(path: str, tree: ast.Module) -> list[Finding]:
    findings: list[Finding] = []
    bindings = import_bindings(tree)
    members = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for line, name in imports(tree):
        parts = name.split(".")
        # Any part: "from asyncio.base_events import socket" names the module as well.
        named = not _NETWORK_MODULES.isdisjoint(parts if parts[0] != "intergrax" else parts[:1])
        if named or name.startswith(_NETWORK_NAMES) or parts[-1] in _NETWORK_SYMBOLS:
            findings.append(_finding("network_import", path, name, line))
        if name.startswith("intergrax.integrations.registry.presets.") and parts[-1] not in _ALLOWED_PRESETS:
            findings.append(_finding("integration_preset", path, name, line))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            below_import = dotted(node).partition(".")[0] in bindings
            # "robotparser.urllib.request" reaches the module through another one.
            reached = (qualified(node, bindings), attribute_path(node))
            if (
                node.attr == "urllib"
                or (node.attr in _NETWORK_MODULES and (below_import or node.attr not in _AMBIGUOUS_MODULES))
                or any(f".{name}".endswith(f".{network}") for name in reached for network in _NETWORK_NAMES)
            ):
                findings.append(_finding("network_import", path, f"reaches the module {node.attr}", node.lineno))
        if isinstance(node, ast.Name) and bindings.get(node.id) in _NETWORK_PACKAGES and id(node) not in members:
            findings.append(_finding("network_import", path, f"passes the module {node.id} on", node.lineno))
        if isinstance(node, ast.MatchClass):
            for name in _NETWORK_READS.intersection(node.kwd_attrs):
                findings.append(_finding("network_import", path, f"reads {name} through a pattern", node.cls.lineno))
        if isinstance(node, (ast.Name, ast.Attribute)) and dotted(node).rsplit(".", 1)[-1] in _NETWORK_SYMBOLS:
            findings.append(_finding("network_symbol", path, dotted(node), node.lineno))
        elif isinstance(node, ast.Call) and dotted(node.func).rsplit(".", 1)[-1] == "IntegrationProfile":
            findings.append(_finding("integration_profile", path, "only a platform lab preset", node.lineno))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
            if _REMOTE_URL.search(text):
                findings.append(_finding("remote_url", path, "a remote address is declared", node.lineno))
    return findings


def egress_findings(snapshot: TreeSnapshot, profile: SandboxL2Profile | None) -> list[Finding]:
    if profile is None:
        raise GateError("no L2 profile to verify")
    findings = list(snapshot.parse_findings) + _profile_findings(profile)
    for path, tree in sorted(snapshot.modules.items()):
        findings.extend(_module_findings(path, tree))
    for path, data in sorted(snapshot.files.items()):
        if not path.endswith(_CONFIG_SUFFIXES):
            continue
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
            if line.lstrip().startswith("#"):
                continue
            if _REMOTE_URL.search(line):
                findings.append(_finding("remote_url", path, "a remote address is declared", number))
            if _EGRESS_SETTING.search(line):
                findings.append(_finding("egress_setting", path, "the package declares an egress setting", number))
    return findings
