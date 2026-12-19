# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22 production delta disposition (doctor checks are bounded, #1752)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1752 on `development`; the evidence below is part of that commit. Path-exact; not an
# independent replay.
AFS_W3_22_DOCTOR_QUALIFICATION_HEAD: Final[str] = "f10d21892e97c0417d12ef96d34e219aa9c658d0"

AFS_W3_22_DOCTOR_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/cli/doctor.py",
        "AFS-W3-22 #1752: the doctor runs its child checks with bounded concurrency (4 workers), a per-child time "
        "limit that ends the whole process tree, and progress output; the set of checks and their pass/fail "
        "meaning are unchanged",
        "tests/unit/cli/test_doctor_bounded_checks.py",
    ),
)
