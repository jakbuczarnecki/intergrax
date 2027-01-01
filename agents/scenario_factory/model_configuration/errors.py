# © Artur Czarnecki. All rights reserved.

"""Refusals of model configuration; each carries a stable ``sfx.model.*`` code and never a value."""

from __future__ import annotations


class ModelConfigurationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
