# © Artur Czarnecki. All rights reserved.

"""T-IGX-051-C A1-2 (EX-D2-02): an unclassified fragment does not reach the provider."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.context.contracts import ContextFragment, ContextFragmentSource
from intergrax.context.policy.egress import (
    PROVIDER_EGRESS_BLOCKED_REASON,
    filter_fragments_by_provider_egress,
)
from intergrax.contracts.data_classification import DataClassification

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _fragment(**overrides: Any) -> ContextFragment:
    return ContextFragment(
        fragment_id="f1",
        source=ContextFragmentSource.RAG,
        source_id="s1",
        content="body",
        token_estimate=1,
        relevance_score=0.9,
        freshness_score=0.9,
        confidence_score=0.9,
        mandatory=False,
        **overrides,
    )


def test_unclassified_fragment_is_withheld_from_provider() -> None:
    fragment = _fragment()

    kept, excluded = filter_fragments_by_provider_egress([fragment])

    assert fragment.sensitivity is DataClassification.RESTRICTED
    assert kept == []
    assert excluded == [(fragment, PROVIDER_EGRESS_BLOCKED_REASON)]


def test_explicit_internal_fragment_passes() -> None:
    fragment = _fragment(sensitivity=DataClassification.INTERNAL)

    kept, excluded = filter_fragments_by_provider_egress([fragment])

    assert kept == [fragment]
    assert excluded == []
