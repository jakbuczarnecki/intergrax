# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P35 (#1769) production delta disposition (parallel graph nodes and the context binding stack)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1769 on `development`; the evidence below is part of it and was run green at the
# revision this change was written on (which contains it). Path-exact; not an independent replay.
AFS_W2_08_P35_QUALIFICATION_HEAD: Final[str] = "8cdddbb7af96c24989f90ea67582b73faf13df48"

AFS_W2_08_P35_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/llm/model_call_attribution.py",
        "AFS-W2-08-P35 #1769: popping a pending context assembly binding restores the id it replaced with set "
        "(new helper _restore_pending_context_assembly_event_id) instead of ContextVar.reset(token), so a child "
        "asyncio task that inherited its parent's binding stack can pop it without a Context error and the "
        "parent's Context stays untouched; this is the only change of the file since the ledger window base",
        "tests/unit/runtime/nexus/test_p35_parallel_context_binding.py",
    ),
)
