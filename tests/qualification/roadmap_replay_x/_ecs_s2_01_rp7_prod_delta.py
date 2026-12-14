# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP7 production delta dispositions: the closing re-pin before ECS-S6-01.

At the head below the gate's own functions (``_row_head_freshness``) were run per path: every changed
production path whose latest change is not covered by an existing row head gets one path-exact row here (head =
the merged head). Most paths changed since the RP6 base were rowed by AFS-W2-08-P53; this module rows only the
paths that changed after that and are still red. The causing change of each row is the latest commit that
touched the path. Each description was written from the diff of the causing commit. The witness is a test file
that exists and exercises the change (changed by the causing PR); this record ran the witness files once (exit
code in ``REPIN_7.md``, section 6), which is not a ``witness=PASS`` claim. Produced by the implementer of
ECS-S2-01-RP7; not an
independent verification.
"""

from __future__ import annotations

from typing import Final

# `development` at `66f8bfc48` (AHS-W2-02 #1959): the merged head of ECS-S2-01-RP7, containing every causing change.
ECS_S2_01_RP7_QUALIFICATION_HEAD: Final[str] = "66f8bfc484e4bf03d9fc65fecaad59bd34d1ba7e"

ECS_S2_01_RP7_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    # --- 904cd7451 ECS-S5-42-P33 #1958
    (
        "intergrax/agents/persistence/checkpoint_store.py",
        (
            "ECS-S5-42-P33 #1958: A checkpoint whose payload revision disagrees with the authoritative column "
            "revision is refused (rollback, CheckpointDurableCorruptionError); a stored checkpoint that does "
            "not validate raises the same corruption error instead of a validation error. Earlier change since "
            "the RP6 base: #1948 corrupt stored checkpoint refusal (rowed by P53)."
        ),
        "tests/unit/agents/persistence/test_ecs_s5_42_p31_persistence_fixes.py",
    ),
    (
        "intergrax/applications/_shared/profile_resolution/activation_store.py",
        (
            "ECS-S5-42-P33 #1958: The KV active-revision store makes its compare-and-set against the bytes as "
            "stored (_read_active) and not against a re-encoding of the decoded binding; docstrings state the "
            "persist_hook semantics. The witness has the stored-bytes test "
            "(test_kv_activation_compares_against_the_stored_bytes_not_a_re_encoding)."
        ),
        "tests/unit/applications/test_effective_profile_activation.py",
    ),
    (
        "intergrax/applications/_shared/queue_worker_wiring.py",
        (
            "ECS-S5-42-P33 #1958: wire_optional_queue_execution takes worker_checkpoint_store_opener; the "
            "worker checkpoint store is opened through it (default: open_default_task_checkpoint_persistence) "
            "and is closed by the wiring. Earlier change since the RP6 base: #1948 clients closed on failure "
            "(rowed by P53)."
        ),
        "tests/unit/applications/test_ecs_s5_42_p31_queue_worker_wiring_cleanup.py",
    ),
    (
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        (
            "ECS-S5-42-P33 #1958: A _LeaseHeartbeat daemon thread renews the fenced row lease while a handler "
            "runs (every third of the lease, stopped before settlement on every exit path, a lost claim is "
            "logged and never resurrected); the delivery-mismatch settlement gets the transport ref and "
            "request; refusal after reentry writes nothing. Earlier changes since the RP6 base: #1941 lease "
            "bound, #1921 loop survives a failed iteration (rowed by P53). Limit stated in the code: the "
            "idempotency ledger claim is not renewed."
        ),
        "tests/unit/queueing/test_document_store_worker_loop_resilience.py",
    ),
    (
        "intergrax/queueing/providers/document_store/document_store_task_queue.py",
        (
            "ECS-S5-42-P33 #1958: New renew_row_claim: a compare-and-set that moves only the lease end of a "
            "RUNNING row for the presented claim; a missing, settled, foreign or expired claim raises "
            "StaleClaimError and the row is untouched."
        ),
        "tests/unit/queueing/test_document_store_worker_loop_resilience.py",
    ),
    (
        "intergrax/queueing/providers/document_store/task_row_lease.py",
        (
            "ECS-S5-42-P33 #1958: New renew_claim_in_row (moves the lease end of the claim in the row; owner "
            "and fence stay), exported. The witness renews through the queue "
            "(test_renew_row_claim_moves_only_the_lease_end)."
        ),
        "tests/unit/queueing/test_document_store_worker_loop_resilience.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py",
        (
            "ECS-S5-42-P33 #1958: The self-approval refusal compares the approver with the requester ids "
            "through a local _same_person (trim, NFKC, casefold); it only refuses more than the exact "
            "comparison."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py",
    ),
    (
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        (
            "ECS-S5-42-P33 #1958: The LLM usage tracker is finalized at most once per execute call "
            "(_finalize_llm_tracker_once) on completion, cancel and pause, and also when a run ends without an "
            "answer; a failing finalize on the abort path is logged and never masks the original error. Earlier "
            "change since the RP6 base: #1942 finalize call (rowed by P53)."
        ),
        "tests/unit/runtime/nexus/engine/test_ecs_s5_42_p27_finalize_llm_tracker.py",
    ),
    # --- 66f8bfc48 AHS-W2-02 #1959
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        (
            "AHS-W2-02 #1959: The experience proposal takes an AgentDesignContext and refuses a foreign "
            "objective (_require_scope) before any memory read. Earlier change since the RP6 base: #1945 "
            "declared surface (rowed by P53)."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_02_strategy.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py",
        ("AHS-W2-02 #1959: The lab composition passes the AgentDesignContext through to the experience proposal."),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_02_strategy.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/strategies.py",
        (
            "AHS-W2-02 #1959: W2_MAX_CANDIDATES_CAP = 3, ForeignScopeError and _require_scope; the strategies "
            "take the context scope (tenant and workspace come from the context), a foreign scope is refused, "
            "and the rule-based strategy gets max_proposals within 1..cap instead of a fixed 2 singles. New in "
            "the file set, no earlier row."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_02_strategy.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        (
            "AHS-W2-02 #1959: The search builds an AgentDesignContext from the admission scope and passes it to "
            "the strategy (test_w2_search_passes_a_context_built_from_the_admission_scope); the single-proposal "
            "limit is the declared cap. Earlier change since the RP6 base: #1945 (rowed by P53)."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_02_strategy.py",
    ),
)
