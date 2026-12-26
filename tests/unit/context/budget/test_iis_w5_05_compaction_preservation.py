# © Artur Czarnecki. All rights reserved.

"""IIS-W5-05: compaction keeps provenance, evidence, uncertainty and required references."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest
from intergrax.context.budget.compaction import (
    ContextCompactionInput,
    ContextCompactionResult,
    DeterministicTailCompactionStrategy,
)
from intergrax.context.budget.compaction_apply import apply_fragment_compaction
from intergrax.context.contracts import (
    ContextAuthorityClass,
    ContextFragment,
    ContextFragmentScopeRef,
    ContextFragmentSource,
    ContextProviderProvenance,
    content_hash_for_text,
)
from intergrax.context.errors import ContextProviderLifecycleError
from intergrax.contracts.data_classification import DataClassification

pytestmark = pytest.mark.unit

_FILLER = "lorem ipsum " * 200
_DIGEST = "sha256:" + "a" * 64
_REF = f"artifact://tenant-a/tool_output/art-1@1#{_DIGEST}"
_FOREIGN_REF = f"artifact://tenant-b/tool_output/art-2@1#{_DIGEST}"


def _count(text: str) -> int:
    return max(1, len(text) // 4)


def _fragment(content: str = _FILLER, **overrides: object) -> ContextFragment:
    base = ContextFragment(
        fragment_id="frag-1",
        source=ContextFragmentSource.RAG,
        source_id="doc-1",
        content=content,
        token_estimate=_count(content),
        relevance_score=0.5,
        freshness_score=0.5,
        confidence_score=0.4,
        mandatory=False,
        metadata={"citations": [{"doc": "doc-1"}], "criterion_id": "crit-1"},
        provider_provenance=ContextProviderProvenance(provider_id="rag", provider_version="1.0.0"),
        authority_class=ContextAuthorityClass.RAG_EVIDENCE,
        scope_ref=ContextFragmentScopeRef(tenant_id="tenant-a", user_id="user-1"),
    )
    return replace(base, **overrides) if overrides else base


def _compact(
    fragments: list[ContextFragment],
    strategy: object = None,
    budget: int = 100,
) -> tuple[list[ContextFragment], tuple]:
    return apply_fragment_compaction(
        fragments,
        strategy=strategy or DeterministicTailCompactionStrategy(),
        count_text=_count,
        fragment_budget_tokens=budget,
    )


class _MutatingStrategy:
    """Tail compaction followed by one deliberate defect."""

    strategy_id = "test_mutating.v1"

    def __init__(self, mutate: Callable[[ContextFragment], ContextFragment]) -> None:
        self._mutate = mutate

    def compact(self, item: ContextCompactionInput) -> ContextCompactionResult | None:
        outcome = DeterministicTailCompactionStrategy().compact(item)
        assert outcome is not None
        mutated = self._mutate(outcome.fragment)
        mutated = replace(mutated, content_hash=content_hash_for_text(mutated.content))
        return replace(
            outcome,
            fragment=mutated,
            provenance=replace(outcome.provenance, output_content_hash=mutated.content_hash),
        )


def _assert_kept(original: ContextFragment, strategy: object, reason: str) -> None:
    compacted, records = _compact([original], strategy)
    assert compacted == [original]
    assert [r.reason_code for r in records] == [f"budget.compaction.rejected:{reason}"]
    assert records[0].input_content_hash == records[0].output_content_hash


def test_provenance_uncertainty_evidence_and_reference_are_preserved() -> None:
    original = _fragment(f"{_FILLER} see {_REF}")
    compacted, records = _compact([original])
    kept = compacted[0]
    assert kept.content != original.content
    assert _REF in kept.content
    assert kept.metadata == original.metadata
    assert kept.confidence_score == original.confidence_score
    assert kept.provider_provenance == original.provider_provenance
    assert kept.scope_ref == original.scope_ref
    assert records[0].source_fragment_ids == ("frag-1",)
    assert records[0].input_content_hash == original.content_hash
    assert records[0].output_content_hash == kept.content_hash
    assert sum(_count(f.content) for f in compacted) <= 100


def test_source_is_recoverable_by_reference_after_compaction() -> None:
    from intergrax.runtime.nexus.artifacts.context_reference import ArtifactReferenceToken

    compacted, _ = _compact([_fragment(f"{_FILLER} {_REF}")])
    token = ArtifactReferenceToken.find_in_text(compacted[0].content)
    assert token.to_marker() == _REF


def test_lost_required_reference_is_rejected() -> None:
    _assert_kept(
        _fragment(f"{_REF} {_FILLER}"),
        DeterministicTailCompactionStrategy(),
        "compaction.required_reference_lost",
    )


def test_truncated_reference_is_rejected() -> None:
    original = _fragment(f"{_FILLER} {_REF}")
    strategy = _MutatingStrategy(lambda f: replace(f, content=f.content[:-10]))
    _assert_kept(original, strategy, "compaction.required_reference_lost")


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda f: replace(f, metadata={"citations": []}), "compaction.metadata_lost"),
        (lambda f: replace(f, confidence_score=0.9), "compaction.uncertainty_changed"),
        (lambda f: replace(f, trust_score=1.0), "compaction.uncertainty_changed"),
        (lambda f: replace(f, conflict_key="other"), "compaction.uncertainty_changed"),
        (lambda f: replace(f, content=_FILLER), "compaction.no_token_reduction"),
    ],
)
def test_lost_property_is_rejected(
    mutate: Callable[[ContextFragment], ContextFragment],
    reason: str,
) -> None:
    _assert_kept(_fragment(), _MutatingStrategy(mutate), reason)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"conflict_key": "price"}, "compaction.contradiction_reduced"),
        (
            {"authority_class": ContextAuthorityClass.CANONICAL_MEMORY},
            "compaction.authoritative_content_replaced",
        ),
    ],
)
def test_contradiction_and_authoritative_facts_are_not_reduced(
    overrides: dict[str, object],
    reason: str,
) -> None:
    _assert_kept(_fragment(**overrides), DeterministicTailCompactionStrategy(), reason)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda f: replace(f, source_id="other"), "compaction.source_id_changed"),
        (lambda f: replace(f, provider_provenance=None), "compaction.provider_provenance_changed"),
        (lambda f: replace(f, mandatory=True), "compaction.mandatory_changed"),
        (lambda f: replace(f, sensitivity=DataClassification.PUBLIC), "compaction.sensitivity_relaxed"),
        (
            lambda f: replace(f, scope_ref=ContextFragmentScopeRef(tenant_id="tenant-a", user_id="user-2")),
            "compaction.scope_ref_changed",
        ),
        (lambda f: replace(f, content=f"{_FOREIGN_REF}"), "compaction.cross_tenant_reference"),
        (lambda f: replace(f, content=f"{_REF}"), "compaction.reference_introduced"),
    ],
)
def test_governance_violation_stops_with_typed_reason(
    mutate: Callable[[ContextFragment], ContextFragment],
    reason: str,
) -> None:
    with pytest.raises(ContextProviderLifecycleError, match=reason):
        _compact([_fragment()], _MutatingStrategy(mutate))


def test_existing_cross_tenant_reference_is_refused() -> None:
    _assert_kept(
        _fragment(f"{_FILLER} {_FOREIGN_REF}"),
        DeterministicTailCompactionStrategy(),
        "compaction.cross_tenant_reference",
    )


def test_strategy_failure_stops_with_typed_reason() -> None:
    class _Broken:
        strategy_id = "test_broken.v1"

        def compact(self, item: ContextCompactionInput) -> ContextCompactionResult | None:
            raise RuntimeError("boom")

    with pytest.raises(ContextProviderLifecycleError, match="compaction.strategy_failed"):
        _compact([_fragment()], _Broken())


def test_repeated_compaction_does_not_erode_evidence() -> None:
    original = _fragment(f"{_FILLER} {_REF}")
    first, _ = _compact([original], budget=200)
    second, records = _compact(first, budget=60)
    assert _REF in second[0].content
    assert second[0].metadata == original.metadata
    assert second[0].confidence_score == original.confidence_score
    assert records[0].input_content_hash == first[0].content_hash
    third, _ = _compact(second, budget=1)
    assert _REF in third[0].content


def test_content_within_budget_is_unchanged() -> None:
    original = _fragment("short note")
    compacted, records = _compact([original])
    assert compacted == [original]
    assert records == ()
