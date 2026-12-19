# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P22 production delta disposition (human approval payload codec)."""

from __future__ import annotations

from typing import Final

# Commit on `development` that merged the change together with its regression test (#1730).
# Path-exact; not an independent replay.
AFS_W2_08_P22_QUALIFICATION_HEAD: Final[str] = "9a33246a30e57f78ebb383b4baf5a08fea2f1cff"

AFS_W2_08_P22_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/events/spine_payload_codec.py",
        "AFS-W2-08-P22: the human approval codec no longer derives the selected option from the first offered "
        "option; a received approval without a recorded choice is rejected, a requested one stays pending",
        "tests/unit/runtime/events/test_spine_human_payload_codec.py",
    ),
)
