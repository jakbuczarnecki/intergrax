# © Artur Czarnecki. All rights reserved.

"""ECS-S1-16-R1 production delta disposition (the six exact-file impact entries of #1657 are removed again)."""

from __future__ import annotations

from typing import Final

# Revision of this branch that contains the product change (the removal of the six entries); the regression
# evidence below was run green at it. Path-exact; not an independent replay.
ECS_S1_16_R1_QUALIFICATION_HEAD: Final[str] = "3d33bb950d4a1765add3c3e70461afe322ff250a"

_EV_IMPACT_MAP: Final[str] = "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py"

ECS_S1_16_R1_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/platform/enterprise_audit/impact_map.py",
        "ECS-S1-16-R1: the six exact-file entries added by #1657 (provider invocation lifecycle, recovery "
        "validation, SQLite store, reliability boundary, adaptation executor, policy learning approval) are "
        "removed; those paths have no impact entry again and a change to them escalates CHANGED-SINCE to the FULL "
        "check set (default-deny). Supersedes the #1657 row of ECS-S2-01-RP3 for this path; the file equals the "
        "re-pin base again",
        _EV_IMPACT_MAP,
    ),
    (
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        "ECS-S1-16-R1: the same six entries are removed from the generated impact map data; supersedes the #1657 "
        "row of ECS-S2-01-RP3 for this path; the file equals the re-pin base again",
        _EV_IMPACT_MAP,
    ),
)
