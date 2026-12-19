# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P17 production delta disposition (surfaces changed by #1689 without rows)."""

from __future__ import annotations

from typing import Final

# Revision of `development` (#1688) at which the regression evidence below was run green (offline).
# Path-exact; not an independent replay.
AFS_W2_08_P17_QUALIFICATION_HEAD: Final[str] = "2993431a4d2129e0c2ed09e14802991e02a32437"

AFS_W2_08_P17_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/agents/readiness/section_40_12_checklist.py",
        "AFS-W2-08 #1689: section 40.12 checklist cites catalog_declarative_invoker at its runtime/nexus/agents "
        "location (the agents/persistence path no longer exists, so item 40.3 could not pass); status enum is a "
        "StrEnum with unchanged values; the rest is formatting",
        "tests/unit/agents/readiness/test_section_40_12_checklist.py",
    ),
    (
        "intergrax/applications/_shared/uc11_compliance_golden.py",
        "AFS-W2-08 #1689: UC-11 golden kernel step takes run_id and principal_id from the bound execution and "
        "governance identities instead of a literal run id and no principal, and passes a minted task_id; it "
        "fails without a bound identity and the zero-denial assertion is unchanged",
        "tests/unit/applications/test_uc11_product_host_compliance.py",
    ),
    (
        "applications/local_workspace_application/tests/lkw_test_composition.py",
        "AFS-W2-08 #1689: test-only composition helper gains the lkw_admitting_trust_admission fixture (stub "
        "trust admission, because the reference launcher refuses NOT_COMPOSED); no production composition change",
        "tests/unit/applications/local_workspace_application/test_lkw_background_worker_constructor_seam.py",
    ),
)
