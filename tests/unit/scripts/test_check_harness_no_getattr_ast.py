# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "scripts" / "maintenance"))

from check_harness_no_getattr import _scan_source  # noqa: E402


def test_string_literal_getattr_not_flagged() -> None:
    source = 'def ok() -> None:\n    assert "getattr(" not in text\n'
    assert _scan_source("tests/unit/example.py", source) == []


def test_real_getattr_call_flagged() -> None:
    source = "def bad() -> None:\n    getattr(x, 'y')\n"
    hits = _scan_source("intergrax/example.py", source)
    assert len(hits) == 1
    assert "getattr" in hits[0]


def test_allowlisted_site_passes_and_an_extra_call_fails(monkeypatch) -> None:
    import check_harness_no_getattr as gate

    rel = "scripts/example_tool.py"
    listed = "def run(args):\n    return getattr(args, 'flag', False)\n"
    monkeypatch.setitem(gate.SITE_ALLOWLIST, rel, {("run", "getattr(args, 'flag', False)"): 1})
    assert gate._scan_source(rel, listed) == []
    # a new reflection call in a listed file is reported
    added = listed + "\n\ndef other(args):\n    return getattr(args, 'other', None)\n"
    hits = gate._scan_source(rel, added)
    assert len(hits) == 1 and "other" in hits[0]
    # a second occurrence of a listed call is reported
    doubled = "def run(args):\n    a = getattr(args, 'flag', False)\n    return getattr(args, 'flag', False) or a\n"
    assert len(gate._scan_source(rel, doubled)) == 1
    # the same call in another function is not covered by the entry
    moved = "def elsewhere(args):\n    return getattr(args, 'flag', False)\n"
    assert any("elsewhere" not in h and ":2:" in h for h in gate._scan_source(rel, moved))


def test_stale_allowlist_entry_is_reported(monkeypatch) -> None:
    import check_harness_no_getattr as gate

    rel = "scripts/example_tool.py"
    monkeypatch.setitem(gate.SITE_ALLOWLIST, rel, {("run", "getattr(args, 'flag', False)"): 1})
    hits = gate._scan_source(rel, "def run(args):\n    return args.flag\n")
    assert len(hits) == 1 and "stale allowlist entry" in hits[0]


def test_current_tree_passes_the_full_scan() -> None:
    import check_harness_no_getattr as gate

    assert gate._scan_roots(gate.SCAN_ROOTS) == []
