# © Artur Czarnecki. All rights reserved.

"""Canonical middleware hook verdicts (Tier-0; runtime re-exports)."""

from __future__ import annotations

from enum import Enum


class HookAction(str, Enum):  # noqa: UP042 - keep str() output unchanged
    ALLOW = "allow"
    BLOCK = "block"
    MODIFY = "modify"
    ESCALATE = "escalate"
