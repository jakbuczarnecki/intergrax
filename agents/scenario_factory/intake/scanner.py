# © Artur Czarnecki. All rights reserved.

"""Malware scanner port of source intake.

The platform has no file malware scanner contract (``SecurityScannerBackend`` scans images and
repositories only), so intake declares the port it needs. No implementation ships here: without
a real scanner every upload stays quarantined.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class MalwareVerdict(StrEnum):
    CLEAN = "CLEAN"
    MALICIOUS = "MALICIOUS"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True, slots=True)
class MalwareScanResult:
    """Verdict bound to the digest of the bytes that were scanned."""

    verdict: MalwareVerdict
    content_digest: str


class MalwareScanner(Protocol):
    """A real malware engine. It inspects bytes and never executes them."""

    def scan(self, *, content: bytes, content_digest: str) -> MalwareScanResult: ...
