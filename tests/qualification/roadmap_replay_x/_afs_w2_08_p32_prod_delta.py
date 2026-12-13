# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P32 (#1761) production delta disposition (harness root cancellation, nested deadline root)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1761 on `development`; the evidence below is part of it and was run green at the
# revision this change was written on (which contains it). Path-exact; not an independent replay.
AFS_W2_08_P32_QUALIFICATION_HEAD: Final[str] = "059aed9790cdadfa44cdecc92a66634e8660e9cd"

_EV_P32: Final[str] = "tests/unit/runtime/execution/test_p32_harness_root_cancellation.py"

AFS_W2_08_P32_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/execution/runtime.py",
        "AFS-W2-08-P32 #1761: a root run that finds an already active protected-work admission (a nested "
        "root) composes its own admission under it, the enclosing admission consulted first, so the outer "
        "denial is never weakened; a root without an enclosing admission is unchanged; since its AFS-W2-08-P25 "
        "row this is the only change of the file",
        _EV_P32,
    ),
    (
        "intergrax/runtime/execution/orchestration.py",
        "AFS-W2-08-P32 #1761: execute_root_task passes a root cancellation view over the task metadata "
        "(TaskMetadataCancellationView) to the runtime so a cancelled root starts no protected work; the rest "
        "of the diff is import order and ruff line wrapping only",
        _EV_P32,
    ),
)
