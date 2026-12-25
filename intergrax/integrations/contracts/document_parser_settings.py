# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Provider-neutral document parser execution mode and settings."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol


class DocumentParserMode(StrEnum):
    """Where a document parser backend runs; ``NONE`` disables it."""

    NONE = "none"
    LOCAL = "local"
    SERVER = "server"


class DocumentParserSettings(Protocol):
    """Settings a document parser consumer reads without naming a provider."""

    @property
    def mode(self) -> DocumentParserMode: ...

    @property
    def simple_pdf_mode(self) -> bool: ...

    @property
    def server_url(self) -> str: ...

    @property
    def timeout_seconds(self) -> int: ...
