# © Artur Czarnecki. All rights reserved.

"""Typed refusals of opening and closing a customer; no message names anything of another tenant."""

from __future__ import annotations


class CustomerRefused(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
