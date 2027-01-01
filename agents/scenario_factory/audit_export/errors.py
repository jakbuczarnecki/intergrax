# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the audit export; no message names anything of another tenant."""

from __future__ import annotations


class AuditExportRefused(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
