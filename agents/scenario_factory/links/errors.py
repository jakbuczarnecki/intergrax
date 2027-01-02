# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed refusals of scenario links; nothing is written when one is raised."""

from __future__ import annotations


class LinkRefused(ValueError):
    """``code`` is stable; ``dependents`` names every scenario a refused change would affect."""

    def __init__(self, code: str, message: str, *, dependents: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.code = code
        self.dependents = dependents
