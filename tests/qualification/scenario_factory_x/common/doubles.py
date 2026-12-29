# © Artur Czarnecki. All rights reserved.

"""The test doubles of the LAB host. A development check names them; no real run may use one."""

from __future__ import annotations

import os

import httpx

#: Set by the development stack on a machine without Microsoft Defender: the host then composes
#: the scanner double.
TEST_SCANNER_ENV = "SFX_LAB_TEST_SCANNER"
DOUBLES_ROUTE = "/lab/doubles"
TEST_SCANNER = {
    "port": "malware_scanner",
    "double": "agents.scenario_factory.tests.intake.support.MarkerScannerDouble",
    "note": "flags only the EICAR test string; it is not malware detection",
}


def composed_doubles(base_url: str | None) -> list[str]:
    """Why a real run cannot be made: a double in this environment or in the host at ``base_url``."""
    found: list[str] = []
    if os.environ.get(TEST_SCANNER_ENV):
        found.append(f"no test double: {TEST_SCANNER_ENV} is set")
    if base_url is None:
        return found
    try:
        reply = httpx.get(f"{base_url.rstrip('/')}{DOUBLES_ROUTE}", timeout=30)
        # The product host has no such route; only the LAB host of a development check does.
        if reply.status_code == 404:
            return found
        reply.raise_for_status()
        found += [f"no test double: the host composes {item['double']}" for item in reply.json()]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        found.append(f"host without test doubles: it could not be asked ({type(error).__name__})")
    return found
