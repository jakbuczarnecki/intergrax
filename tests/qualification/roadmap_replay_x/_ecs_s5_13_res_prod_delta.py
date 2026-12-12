# © Artur Czarnecki. All rights reserved.

"""ECS-S5-13-RES production delta disposition (surface without an earlier row)."""

from __future__ import annotations

from typing import Final

# Branch revision at which the regression evidence below was run green (offline).
# Path-exact; not an independent replay.
ECS_S5_13_RES_QUALIFICATION_HEAD: Final[str] = "d302dfc1274d7baccd0f8b66caf490b608e8b6ad"

ECS_S5_13_RES_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/agent_distribution/revision_trust_admission.py",
        "ECS-S5-13-RES EX-D1-01: revision trust admission takes a required verify_attestation callback and calls "
        "it per enabled installation after the install admission; it can only refuse. The attestation "
        "verification moved here from the admin service so the strict serving path uses the same checks",
        "tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py",
    ),
)
