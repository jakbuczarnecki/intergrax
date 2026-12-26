# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP10 production delta dispositions: the product paths changed on the EC integration branch.

At the head below the gate's own functions (``_row_head_freshness``) were run per path: every production path that
the integration branch changed against ``development`` and that is not covered by an existing row head gets one
path-exact row here (head = the measured head). ``debug/models.py`` and ``debug/router.py`` had stale row heads;
the other three paths had no row. The causing changes of each row are the integration-branch commits that touched
the path. Each description was written from the diff of those commits. The witness is a test file that exists and
exercises the change (changed by the causing commits); its run is recorded in ``REPIN_10.md``, which is not a
``witness=PASS`` claim. Produced by the implementer of ECS-S2-01-RP10; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# EC integration branch at `76083e964`: the measured head of ECS-S2-01-RP10, containing every causing change.
ECS_S2_01_RP10_QUALIFICATION_HEAD: Final[str] = "76083e9643ed8db645fe05c63eb4493ee080629a"

ECS_S2_01_RP10_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    # --- ea7018d1f7
    (
        "intergrax/debug/models.py",
        (
            "ea7018d1f7: TaskProgressResponse gains task_snapshot_valid (default true) and task_snapshot_error "
            "(default none), two additive fields."
        ),
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
    (
        "intergrax/debug/progress_service.py",
        (
            "ea7018d1f7: The progress response passes task_snapshot_valid and task_snapshot_error from the progress "
            "view. The rest of the diff is typing syntax and layout."
        ),
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
    # --- d534ea0601
    (
        "intergrax/debug/router.py",
        (
            "d534ea0601: The debug human-response route answers a checkpoint that fails restore validation "
            "(CheckpointResumeValidationError) with 409 checkpoint_restore_validation_failed; the validation reason "
            "is not put into the response."
        ),
        "tests/unit/debug/test_g6_api.py",
    ),
    # --- 1c8ad58d03, d534ea0601
    (
        "intergrax/runtime/long_running/checkpoint_resume_validation.py",
        (
            "1c8ad58d03, d534ea0601: A task snapshot field of the wrong type (TypeError) is REJECT_MALFORMED with a "
            "fixed reason instead of an escaping exception; a validation failure of the snapshot reports field "
            "names and error types only, not snapshot values. The rest of the diff is layout."
        ),
        "tests/unit/runtime/architecture/test_npsc5e_r2_checkpoint_durable_resume_hardening.py",
    ),
    # --- ea7018d1f7, 23cd91addc, 1c8ad58d03, 21aba1987b, d534ea0601
    (
        "intergrax/runtime/long_running/partial_results.py",
        (
            "ea7018d1f7, 23cd91addc, 1c8ad58d03, 21aba1987b, d534ea0601: The progress view reports an unreadable "
            "latest task snapshot (task_snapshot_valid, task_snapshot_error) instead of swallowing every exception; "
            "only ValidationError and TypeError are caught, the error text names fields and error types without "
            "snapshot values, and a TypeError is logged with the raising place only. New public function "
            "snapshot_validation_summary. The rest of the diff is typing syntax."
        ),
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
)
