#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Provision the PRODUCT critical-action signing key into the LKW ``.env`` (never printed or logged).

A PRODUCT host refuses to start without ``INTERGRAX_CRITICAL_ACTION_SIGNING_KEY``. Launchers that
create ``.env`` from ``.env.example`` call this helper before ``docker compose up``.
"""

from __future__ import annotations

import re
import secrets
import sys
from pathlib import Path

SIGNING_KEY_NAME = "INTERGRAX_CRITICAL_ACTION_SIGNING_KEY"
_SIGNING_KEY_LINE = re.compile(
    rb"^(?:export[ \t]+)?" + SIGNING_KEY_NAME.encode() + rb"[ \t]*=([^\r\n]*)(?=\r?$)", re.MULTILINE
)


def ensure_signing_key_in_env_file(env_file: Path) -> bool:
    """Generate the key into *env_file* when it is absent or empty; return True when generated.

    An existing non-empty value is never replaced. The generated value is written to the file only.
    Raises ``OSError`` when the file cannot be read or written.
    """
    raw = env_file.read_bytes()
    for match in _SIGNING_KEY_LINE.finditer(raw):
        if match.group(1).strip().strip(b"\"'"):
            return False
    eol = b"\r\n" if b"\r\n" in raw else b"\n"
    assignment = f"{SIGNING_KEY_NAME}={secrets.token_urlsafe(48)}".encode()
    empty = _SIGNING_KEY_LINE.search(raw)
    if empty is not None:
        updated = raw[: empty.start()] + assignment + raw[empty.end() :]
    else:
        updated = raw + (b"" if raw.endswith(b"\n") or not raw else eol) + assignment + eol
    env_file.write_bytes(updated)
    return True


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: lkw_env_signing_key.py <env-file>", file=sys.stderr)
        return 2
    try:
        ensure_signing_key_in_env_file(Path(argv[1]))
    except OSError:
        print("signing key provisioning failed: env file is not readable or writable", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
