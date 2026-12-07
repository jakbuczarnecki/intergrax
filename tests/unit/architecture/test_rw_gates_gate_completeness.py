# © Artur Czarnecki. All rights reserved.

"""NT-REG-09-1 — completeness of the banned vendor SDK list enforced by NT-REG-09-2."""

from __future__ import annotations

import ast
from collections.abc import Set as AbstractSet
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_SCAN_MODULE = _REPO / "tests" / "unit" / "multimedia" / "test_rw_runtime_no_vendor_sdk_outside_providers.py"
_REQUIRED_BANNED_SDKS: frozenset[str] = frozenset({"ollama", "anthropic", "google.genai", "mistralai", "cohere"})


def _enforced_banned_sdks() -> frozenset[str]:
    """The ``_BANNED_SDKS`` tuple read from the NT-REG-09-2 module source."""
    tree = ast.parse(_SCAN_MODULE.read_text(encoding="utf-8"))
    return frozenset(
        name
        for node in tree.body
        if isinstance(node, ast.Assign)
        and [target.id for target in node.targets if isinstance(target, ast.Name)] == ["_BANNED_SDKS"]
        for name in ast.literal_eval(node.value)
    )


def _missing_banned_sdks(banned: AbstractSet[str]) -> list[str]:
    return sorted(_REQUIRED_BANNED_SDKS - banned)


def test_nt_reg_09_1_removing_a_banned_entry_fails_completeness() -> None:
    assert _REQUIRED_BANNED_SDKS - _enforced_banned_sdks() == frozenset()
    reduced = _enforced_banned_sdks() - {"ollama"}
    assert _missing_banned_sdks(reduced) == ["ollama"]


def test_nt_reg_09_1c_current_banned_list_is_complete() -> None:
    assert _missing_banned_sdks(_enforced_banned_sdks()) == []
