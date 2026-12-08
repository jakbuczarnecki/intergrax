# © Artur Czarnecki. All rights reserved.

"""Middleware hook action vocabulary (leaf contract, no runtime dependencies)."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["HookAction"]


class HookAction(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"
    MODIFY = "modify"
    ESCALATE = "escalate"
