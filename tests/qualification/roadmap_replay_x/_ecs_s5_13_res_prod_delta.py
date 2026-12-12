# © Artur Czarnecki. All rights reserved.

"""ECS-S5-13-RES production delta disposition (surfaces without an earlier row)."""

from __future__ import annotations

from typing import Final

# Branch revision at which the regression evidence below was run green (offline).
# Path-exact; not an independent replay.
ECS_S5_13_RES_QUALIFICATION_HEAD: Final[str] = "8f755c60af72fb15265aa48598f5a8f84aa57cc4"

ECS_S5_13_RES_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/agent_distribution/revision_trust_admission.py",
        "ECS-S5-13-RES EX-D1-01: revision trust admission takes a required verify_attestation callback and calls "
        "it per enabled installation after the install admission; it can only refuse. The attestation "
        "verification moved here from the admin service so the strict serving path uses the same checks",
        "tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py",
    ),
    (
        "intergrax/applications/_shared/strict_production_serving_launcher.py",
        "ECS-S5-13-RES EX-D1-01: the serving admission without an application composition passes the attestation "
        "verifier to revision trust admission; it can only refuse",
        "tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py",
    ),
    (
        "intergrax/applications/_shared/strict_serving_package_trust.py",
        "ECS-S5-13-RES EX-D1-01: the operator trust file requires publisher_keys (public keys) and the sources "
        "carry an Ed25519 verifier over them; a missing or invalid entry fails closed",
        "tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py",
    ),
)
