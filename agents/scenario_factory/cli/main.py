# © Artur Czarnecki. All rights reserved.

"""``sfx validate|show|canonicalize FILE``: read a local file, call the service, render.

No host, credential, network or shared store; no L2 path. Every refusal is the service's
``sfx.error`` on stderr. Exit codes: 0 success, 1 invalid input, 2 usage, 3 policy refusal.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, NoReturn

from ..services import MAX_INPUT_BYTES, SfxError, SfxPolicyError, SfxResult, SfxServiceLayer, offline_context

EXIT_OK: Final = 0
EXIT_INVALID: Final = 1
EXIT_USAGE: Final = 2
EXIT_DENIED: Final = 3
COMMANDS: Final = {"validate": "sfx.validate", "show": "sfx.show", "canonicalize": "sfx.canonicalize"}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise SfxError("sfx.transport.usage", message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="sfx", description="Offline Scenario Factory tools (local files, L0/L1).")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    for name in COMMANDS:
        command = commands.add_parser(name)
        command.add_argument("file", help="local JSON artifact")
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
        result = SfxServiceLayer().invoke(COMMANDS[arguments.command], read_local_file(arguments.file), context)
    except SfxError as error:
        sys.stderr.write(json.dumps({"sfx.error": error.payload()}, sort_keys=True) + "\n")
        if isinstance(error, SfxPolicyError):
            return EXIT_DENIED
        return EXIT_USAGE if error.code == "sfx.transport.usage" else EXIT_INVALID
    _render(arguments.command, result, digest_only=vars(arguments).get("digest", False))
    return EXIT_OK
