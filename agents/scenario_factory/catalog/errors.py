# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the scenario catalog and of reuse; every one fails closed."""

from __future__ import annotations


class CatalogError(ValueError):
    """Catalog or clone request refused; ``code`` is stable and safe to log."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
