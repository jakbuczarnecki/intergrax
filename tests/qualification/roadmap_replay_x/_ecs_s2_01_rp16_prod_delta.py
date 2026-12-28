# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP16 production delta dispositions: the two product files of the RP16 repair batch.

One path-exact row per path, head = 47c7841f5d. Each description was written from the diff. The witness is a test
file that exists and exercises the change; its run is recorded in ``REPIN_16.md``, which is not a ``witness=PASS``
claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# Branch `ecs-s2-01-rp16`: the second product commit on top of the candidate 6a7888927e.
ECS_S2_01_RP16_QUALIFICATION_HEAD: Final[str] = "47c7841f5dc50630ffdec4fc572177406e20cc69"

ECS_S2_01_RP16_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/debug/progress_service.py",
        "c24f140c16: the progress view calls the canonical stored task snapshot check instead of parsing it itself.",
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
    (
        "intergrax/runtime/long_running/checkpoint_resume_validation.py",
        (
            "c24f140c16, 47c7841f5d: public task_snapshot_error holds the check moved from the progress view; one "
            "private function parses the stored snapshot for it and for the resume validation."
        ),
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
)
