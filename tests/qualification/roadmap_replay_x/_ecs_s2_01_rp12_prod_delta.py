# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP12 production delta dispositions: the product paths changed by ECS-S5-42-LOW and its follow-ups.

One path-exact row per product path of the change commits (4a1bc1da47, 5c928aa23f, 87e81e48a8, dde2caca0c, a19fbfdce3,
eca4b67c5b and 9b0301131e), head = 10a57c75e7, which contains all of them. Each description was written from their
diffs. The witness is a test file that exists and exercises the change; its run is recorded in ``REPIN_12.md``, which is
not a ``witness=PASS`` claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# Branch `ecs-s5-42-low` at `10a57c75e7`: contains the change commits listed above.
ECS_S2_01_RP12_QUALIFICATION_HEAD: Final[str] = "10a57c75e78ed91625faf9d3528ee0809108340c"

ECS_S2_01_RP12_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/applications/_shared/application_security_wiring.py",
        (
            "4a1bc1da47: The block reason of TenantSecurityMiddleware for a tenant scope denial names no tenant id; "
            "the request tenant, the resource tenant and the denial go to a warning log."
        ),
        "tests/unit/applications/test_application_security_wiring.py",
    ),
    (
        "intergrax/debug/progress_service.py",
        (
            "4a1bc1da47: TaskProgressService validates the latest stored task snapshot itself and reports the bounded "
            "validation summary, or a fixed TypeError text with only the raising place logged."
        ),
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
    (
        "intergrax/debug/router.py",
        (
            "4a1bc1da47: A refused resume answers 409 with a fixed detail: CheckpointNotResumableError as "
            "checkpoint_not_resumable and StaleCheckpointWriteError as checkpoint_write_conflict."
        ),
        "tests/unit/debug/test_g6_api.py",
    ),
    (
        "intergrax/runtime/long_running/checkpoint_resume_validation.py",
        (
            "4a1bc1da47: snapshot_validation_summary is defined here; it names at most ten errors, replaces a key "
            "that Task declares nowhere with a placeholder and keeps snapshot values out."
        ),
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
    (
        "intergrax/runtime/long_running/partial_results.py",
        (
            "9b0301131e: The file is restored byte-identical to 277d417a70; its own snapshot_validation_summary and "
            "logger are gone again and the older typing is back."
        ),
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "4a1bc1da47 and 5c928aa23f: no return claims NOT_STARTED after a handler was entered, and a dependency "
            "refusal after a possible effect follows the abandon rule. 87e81e48a8: certainty comes from one fact "
            "recorded before the durable admission write and before each worker submit. dde2caca0c: a claim with "
            "nothing admitted or submitted is released unless the refusal was deliberate. a19fbfdce3: a failed "
            "sanctioned redrive stays UNCERTAIN, and an overload refusal with no effect releases the claim."
        ),
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_tsg_claim_release.py",
    ),
    (
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        (
            "eca4b67c5b: UAEPExecutor with production_mode and no context engine or no LLM adapter raises "
            "UAEPBlockedError in its constructor; the run-time check uses the same helper."
        ),
        "tests/unit/agents/test_uaep_executor_context_assembly_posture.py",
    ),
)
