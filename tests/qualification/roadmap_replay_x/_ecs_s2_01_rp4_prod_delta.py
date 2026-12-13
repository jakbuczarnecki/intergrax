# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP4 production delta dispositions: the five paths whose latest change had no row covering it.

Found by ``_row_head_freshness`` at ``d97743572`` (the five ``stale_row_head`` entries). Every other path changed
since the freshness window base has a row whose head contains its latest change.
"""

from __future__ import annotations

from typing import Final

# `development` at ECS-S2-01-RP4 measurement (#1766 squash commit). It contains the latest change of each of the five
# paths below (ac91518e1, 204e16d62, a546763ac, 4d3accabf, d97743572). The witness files were run green at this
# revision (the product tree of the RP4 branch equals it). Path-exact; not an independent replay.
ECS_S2_01_RP4_QUALIFICATION_HEAD: Final[str] = "d977435723d787569f4cf8fb4230946a907b0a7f"

_EV_N2: Final[str] = "tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py"
_EV_R2: Final[str] = "tests/unit/runtime/nexus/test_ecs_x_prodv_r2_posture_corrections.py"

ECS_S2_01_RP4_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/applications/_shared/business_outcome_webhook_verifier.py",
        "AFS-W2-09-R1 ac91518e1 (drop of the business outcome webhook route and quota wiring): the signature check is "
        "hmac.compare_digest(expected, signature) on str instead of on UTF-8 bytes. Same result for an ASCII "
        "signature header (equal compares true, any other value is refused with the unchanged ValueError "
        "'invalid business outcome webhook signature'). Observed behaviour change, not fixed here (product "
        "code is outside this task): a signature header with a non-ASCII character raises TypeError "
        "('comparing strings with non-ASCII characters is not supported') instead of that ValueError; it still "
        "fails closed and is not a compatibility surface. The module has no product caller (only the "
        "runtime_boundary_adapters module name entry). The earlier AFS-W2-09 row (Mapping import) is "
        "superseded for this line; the non-ASCII case has no test (reported in REPIN_4.md)",
        "tests/unit/applications/test_business_outcome_webhook.py",
    ),
    (
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        "ECS-X-PRODV-R1 #1739 DSN/LKW corrections: drain_once delegates to _drain(claim_slot_held=False); the "
        "scheduled drain hands its claim slot over to the claimed rows in one step (rows are counted once while "
        "running, the slot is settled exactly once even if claim_pending raises), instead of counting the claim "
        "slot and the rows together; no change to claiming, handling or settlement of a row",
        "tests/unit/queueing/test_document_store_worker_in_flight_count.py",
    ),
    (
        "intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py",
        "ECS-S5-27-N2 #1734: resolve_nexus_task_classifier passes spec.production_mode to the default, rules "
        "and llm classifier; ECS-X-PRODV-R2 #1751: EngineBackedNexusPlanner.production_mode returns its "
        "fallback planner's posture and GraphSpecSeedingPlanner.production_mode is true only if the inner "
        "planner declares production_mode is True (new read-only properties); no other change since the "
        "ECS-X-POSTURE-HOST row",
        f"{_EV_N2}; {_EV_R2}",
    ),
    (
        "intergrax/runtime/llm/model_call_attribution.py",
        "ECS-X-PRODV-R4 #1766: peek_pending_context_assembly_event_id returns the empty id when the top binding "
        "belongs to another execution than the active one (a parent or sibling binding inherited by a child "
        "task); with no binding, no active execution or the same execution the result is unchanged. Builds on "
        "the AFS-W2-08-P35 row (#1769, restore instead of reset)",
        "tests/unit/runtime/llm/test_ecs_x_prodv_r4_parallel_children_attribution.py",
    ),
    (
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        "ECS-S5-27-N2 #1734: UAEPExecutor takes production_mode (default False), exposes it as a read-only "
        "property and passes it to the kernel step context it builds; with the default the behaviour is "
        "unchanged. The wire.* exclusion ids of this file moved by line only (COMPAT-X, REPIN_4.md)",
        _EV_N2,
    ),
)
