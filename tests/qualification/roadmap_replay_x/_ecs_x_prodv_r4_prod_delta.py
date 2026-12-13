# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R4 (#1766) production delta disposition (a delegated child and the pending context-assembly id);
refreshes the row of model_call_attribution.py written for AFS-W2-08-P35 (#1769)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1766 on `development`; it contains #1769 (8cdddbb7af96c24989f90ea67582b73faf13df48),
# and the evidence below is part of #1769 or #1766. Path-exact; not an independent replay.
ECS_X_PRODV_R4_QUALIFICATION_HEAD: Final[str] = "d977435723d787569f4cf8fb4230946a907b0a7f"

ECS_X_PRODV_R4_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/llm/model_call_attribution.py",
        "AFS-W2-08-P35 #1769: popping a pending context assembly binding restores the id it replaced with set "
        "(new helper _restore_pending_context_assembly_event_id) instead of ContextVar.reset(token), so a child "
        "asyncio task that inherited its parent's binding stack can pop it without a Context error and the "
        "parent's Context stays untouched; ECS-X-PRODV-R4 #1766: peek_pending_context_assembly_event_id returns "
        "an empty id when the head of the binding stack belongs to another active execution (a parent or sibling "
        "binding inherited by a child task) and is unchanged otherwise; these two are the only changes of the "
        "file since the ledger window base",
        "tests/unit/runtime/nexus/test_p35_parallel_context_binding.py; "
        "tests/unit/runtime/llm/test_ecs_x_prodv_r4_parallel_children_attribution.py",
    ),
)
