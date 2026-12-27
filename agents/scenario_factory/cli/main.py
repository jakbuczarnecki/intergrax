# © Artur Czarnecki. All rights reserved.

"""``sfx OPERATION [FILE]``: one command per catalog operation, over the service layer.

Offline operations read a local file, call the service and render. Every other operation is a
command too, so that the offline refusal comes from the service: its file is never opened.
No host, credential, network or shared store; no L2 path. Every refusal is the service's
``sfx.error`` on stderr. Exit codes: 0 success, 1 invalid input, 2 usage, 3 policy refusal.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, NoReturn

from ..services import (
    MAX_INPUT_BYTES,
    SFX_API_VERSION,
    SfxError,
    SfxOperation,
    SfxPolicyError,
    SfxResult,
    offline_context,
)

# The full catalog imports the platform runtime, which logs a host posture warning at import.
# That is not about this process, and stderr carries only ``sfx.error``.
_PLATFORM_LOG: Final = logging.getLogger("intergrax")
_QUIET: Final = logging.NullHandler()
_PLATFORM_LOG.addHandler(_QUIET)
try:
    from ..services.operations import SERVICE_CATALOG, build_service_layer
    from ..services.ports import SfxPorts
finally:
    _PLATFORM_LOG.removeHandler(_QUIET)

EXIT_OK: Final = 0
EXIT_INVALID: Final = 1
EXIT_USAGE: Final = 2
EXIT_DENIED: Final = 3
#: Command name to operation id, one to one with the catalog (PC-6).
COMMANDS: Final = {item.operation_id.removeprefix("sfx."): item.operation_id for item in SERVICE_CATALOG.operations}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise SfxError("sfx.transport.usage", message)


def is_offline(operation: SfxOperation) -> bool:
    return operation.offline and not operation.writes_shared_state


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="sfx", description="Offline Scenario Factory tools (local files, L0/L1).")
    parser.add_argument("--version", action="version", version=SFX_API_VERSION)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    for name, operation_id in COMMANDS.items():
        offline = is_offline(SERVICE_CATALOG.get(operation_id))
        command = commands.add_parser(name, help="local file" if offline else "not available offline")
        command.add_argument("file", nargs=None if offline else "?", help="local JSON artifact")
        command.add_argument("--mode", default="MANUAL", help="MANUAL or ASSISTED")
        command.add_argument("--level", default=None, help="requested authority level (at most L1)")
        command.add_argument("--tenant", default=None, help="refuse artifacts of any other tenant")
        if name == "canonicalize":
            command.add_argument("--digest", action="store_true", help="print only the canonical digest")
    return parser


def read_local_file(name: str) -> bytes:
    """Bytes of a local file, at most one byte over the service limit."""
    if name.startswith(("\\\\", "//")):
        raise SfxError("sfx.transport.not_local", "only local files are read")
    try:
        with Path(name).open("rb") as stream:
            return stream.read(MAX_INPUT_BYTES + 1)
    except (OSError, ValueError) as error:
        raise SfxError("sfx.transport.unreadable", "the input file cannot be read") from error


def _write(data: bytes) -> None:
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _render(command: str, result: SfxResult, *, digest_only: bool) -> None:
    if command == "canonicalize":
        if digest_only or result.canonical_bytes is None:
            _write((result.canonical_digest + "\n").encode("ascii"))
        else:
            _write(result.canonical_bytes)
        return
    body: dict[str, object] = {"schema_id": result.schema_id, "canonical_digest": result.canonical_digest}
    if command == "validate":
        body["valid"] = True
    else:
        body["record"] = result.record
    _write((json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = build_parser().parse_args(argv)
        context = offline_context(mode=arguments.mode, requested_level=arguments.level, tenant_id=arguments.tenant)
        operation_id = COMMANDS[arguments.command]
        # The service refuses a non-offline operation before it looks at any input.
        content = read_local_file(arguments.file) if is_offline(SERVICE_CATALOG.get(operation_id)) else b""
        result = build_service_layer(SfxPorts()).invoke(operation_id, content, context)
    except SfxError as error:
        sys.stderr.write(json.dumps({"sfx.error": error.payload()}, sort_keys=True) + "\n")
        if isinstance(error, SfxPolicyError):
            return EXIT_DENIED
        return EXIT_USAGE if error.code == "sfx.transport.usage" else EXIT_INVALID
    _render(arguments.command, result, digest_only=vars(arguments).get("digest", False))
    return EXIT_OK
