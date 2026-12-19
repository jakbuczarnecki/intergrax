# © Artur Czarnecki. All rights reserved.

"""Relative links in selected architecture docs must resolve."""

from __future__ import annotations

import pytest
from tests.unit.docs.public_link_integrity import (
    REPO_ROOT,
    extract_local_refs,
    is_local_ref,
    resolve_local_target,
)

pytestmark = pytest.mark.unit

ARCHITECTURE = REPO_ROOT / "docs" / "project" / "architecture"

DOCS = (
    "UNIFIED_EXECUTION_RUNTIME.md",
    "AUTONOMOUS_WORK.md",
)


@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_resolve(doc: str) -> None:
    text = (ARCHITECTURE / doc).read_text(encoding="utf-8")
    targets = {ref: resolve_local_target(ARCHITECTURE, ref) for ref in extract_local_refs(text) if is_local_ref(ref)}
    broken = sorted(ref for ref, target in targets.items() if target is not None and not target.exists())

    assert targets, f"{doc} has no relative links to check"
    assert not broken, f"{doc} has broken relative links: {broken}"
