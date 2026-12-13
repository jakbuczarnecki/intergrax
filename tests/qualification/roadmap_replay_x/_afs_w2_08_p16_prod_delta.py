# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P16 production delta disposition (tenant normalizer annotation on the typed contract surface)."""

from __future__ import annotations

from typing import Final

# Commit of the AFS-W2-08-P16 branch at which the regression evidence below was run (offline).
# Path-exact; not an independent replay.
AFS_W2_08_P16_QUALIFICATION_HEAD: Final[str] = "fd49cb22cd946a472231bc7b9b5a5210e24bd6a8"

AFS_W2_08_P16_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/contracts/delegated_invocation_correlation.py",
        "AFS-W2-08: require_correlation_tenant_id takes str | None instead of object (typ ratchet ceiling); "
        "the runtime fail-closed refusal of blank or non-string tenants is unchanged",
        "tests/unit/runtime/execution/test_delegated_execution_query.py",
    ),
)
