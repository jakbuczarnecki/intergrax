# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22 production delta disposition (bounded PostgreSQL fetch honours a cancel, #1663)."""

from __future__ import annotations

from typing import Final

# Revision of `development` (after #1664) at which the regression evidence below was run green (offline,
# fake connection; 50 passed, 0 skipped with the integrations-postgresql extra, together with
# tests/unit/collaborative_work/test_persistence_provider_binding.py). The live-PostgreSQL TOOL-LIFE-X L3
# tests were not run (no server) and are not evidence. Path-exact; not an independent replay.
AFS_W3_22_QUALIFICATION_HEAD: Final[str] = "4e184d1331210768c89b97039d999a8c3bc63f52"

AFS_W3_22_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/integrations/providers/relational_store/postgresql/adapter.py",
        "AFS-W3-22 #1663: cancel_backend() also flags an active bounded fetch so it ends with QueryCanceled "
        "between FETCH statements; no cancel requested leaves the fetch result and transaction handling unchanged",
        "tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py",
    ),
)
