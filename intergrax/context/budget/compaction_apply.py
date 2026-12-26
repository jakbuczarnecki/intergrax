# © Artur Czarnecki. All rights reserved.

"""Canonical fragment compaction phase (planner-owned semantic window)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from intergrax.context.budget.compaction import (
    ContextCompactionInput,
    ContextCompactionProvenance,
    ContextCompactionStrategy,
)
from intergrax.context.budget.compaction_validation import (
    _CompactionRejectedError,
    validate_compaction_result,
)
from intergrax.context.contracts import ContextFragment, content_hash_for_text


def _kept_original_record(
    fragment: ContextFragment,
    *,
    strategy_id: str,
    reason_code: str,
) -> ContextCompactionProvenance:
    """Record a refused compaction: input equals output because the original stays."""
    content_hash = fragment.content_hash or content_hash_for_text(fragment.content)
    return ContextCompactionProvenance(
        strategy_id=strategy_id,
        reason_code=f"budget.compaction.rejected:{reason_code}",
        source_fragment_ids=(fragment.fragment_id,),
        input_token_estimate=fragment.token_estimate,
        output_token_estimate=fragment.token_estimate,
        input_content_hash=content_hash,
        output_content_hash=content_hash,
    )


def apply_fragment_compaction(
    fragments: list[ContextFragment],
    *,
    strategy: ContextCompactionStrategy,
    count_text: Callable[[str], int],
    fragment_budget_tokens: int,
) -> tuple[list[ContextFragment], tuple[ContextCompactionProvenance, ...]]:
    """Compact optional fragments when ranked allocation exceeds fragment budget.

    A result that would lose information is refused: the original fragment stays and a
    ``budget.compaction.rejected:*`` record says why. A strategy that breaks identity,
    scope or authority stops the assembly with a typed error.
    """
    if not fragments:
        return fragments, ()

    total = sum(max(0, count_text(fragment.content or "")) for fragment in fragments)
    if total <= fragment_budget_tokens:
        return fragments, ()

    working = list(fragments)
    provenance_records: list[ContextCompactionProvenance] = []
    optional_indices = [index for index, fragment in enumerate(working) if not fragment.mandatory]
    optional_indices.sort(
        key=lambda index: (
            working[index].relevance_score,
            working[index].fragment_id,
        ),
    )

    for index in optional_indices:
        current_total = sum(max(0, count_text(item.content or "")) for item in working)
        if current_total <= fragment_budget_tokens:
            break
        fragment = working[index]
        per_fragment_budget = max(1, fragment_budget_tokens // max(1, len(working)))
        try:
            outcome = strategy.compact(
                ContextCompactionInput(
                    fragment=fragment,
                    target_token_budget=per_fragment_budget,
                ),
            )
        except Exception as exc:
            raise _CompactionRejectedError(
                f"compaction.strategy_failed:{strategy.strategy_id}",
            ) from exc
        if outcome is None:
            continue
        try:
            validate_compaction_result(fragment, outcome)
            if count_text(outcome.fragment.content or "") >= count_text(fragment.content or ""):
                raise _CompactionRejectedError("compaction.no_token_reduction", keep_original=True)
        except _CompactionRejectedError as rejection:
            if not rejection.keep_original:
                raise
            provenance_records.append(
                _kept_original_record(
                    fragment,
                    strategy_id=strategy.strategy_id,
                    reason_code=rejection.reason_code,
                ),
            )
            continue
        provenance_records.append(outcome.provenance)
        working[index] = outcome.fragment
        if outcome.fragment.token_estimate <= 0:
            token_estimate = max(1, count_text(outcome.fragment.content or ""))
            working[index] = replace(outcome.fragment, token_estimate=token_estimate)

    return working, tuple(provenance_records)
