# © Artur Czarnecki. All rights reserved.

"""Plugin-replaceability proofs for the marketplace gap acquisition strategy (real class, deterministic port).

The strategy is a plugin of the UCA acquisition strategy registry. It must be replaceable through
``MarketplaceGapAcquisitionPort`` without patching, and it must fail closed.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Final

from intergrax.capability_acquisition.acquisition_registry import CapabilityAcquisitionStrategyRegistry
from intergrax.capability_acquisition.acquisition_service import CapabilityAcquisitionService
from intergrax.capability_acquisition.permit_acquisition_authorization import (
    PermitCapabilityAcquisitionAuthorizationPort,
)
from intergrax.contracts.capability_acquisition.acquisition_outcome import CapabilityAcquisitionOutcome
from intergrax.contracts.capability_acquisition.acquisition_reason_code import CapabilityAcquisitionReasonCode
from intergrax.contracts.capability_acquisition.acquisition_request import (
    CapabilityAcquisitionRequest,
    derive_capability_acquisition_request_id,
)
from intergrax.contracts.capability_catalog.capability_gap import CapabilityGap
from intergrax.contracts.capability_catalog.discovery_completion import build_discovery_completion
from intergrax.contracts.capability_catalog.federation import CapabilityCatalogFederationCompleteness
from intergrax.contracts.capability_catalog.kind import CapabilityKind
from intergrax.contracts.capability_catalog.need import CapabilityNeed
from intergrax.contracts.marketplace.gap_acquisition import (
    MarketplaceGapAcquisitionOutcome,
    MarketplaceGapAcquisitionRequest,
    MarketplaceGapAcquisitionResult,
)
from intergrax.contracts.tools.marketplace_gap_acquisition_strategy import MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID
from intergrax.marketplace.acquisition import MarketplaceGapCapabilityAcquisitionStrategy

_CREATED: Final = datetime(2026, 9, 21, 8, 0, tzinfo=UTC)

# One explicit decision per port outcome. A new MarketplaceGapAcquisitionOutcome member without an entry here
# fails ``prove_every_port_outcome_has_a_mapping_decision``.
_EXPECTED_MAPPING: Final[
    dict[MarketplaceGapAcquisitionOutcome, tuple[CapabilityAcquisitionOutcome, CapabilityAcquisitionReasonCode]]
] = {
    MarketplaceGapAcquisitionOutcome.SUCCEEDED: (
        CapabilityAcquisitionOutcome.SUCCEEDED,
        CapabilityAcquisitionReasonCode.NONE,
    ),
    MarketplaceGapAcquisitionOutcome.NO_ACQUISITION_SOURCE: (
        CapabilityAcquisitionOutcome.NOT_SUPPORTED,
        CapabilityAcquisitionReasonCode.STRATEGY_REJECTED,
    ),
    MarketplaceGapAcquisitionOutcome.UNAVAILABLE: (
        CapabilityAcquisitionOutcome.UNAVAILABLE,
        CapabilityAcquisitionReasonCode.STRATEGY_UNAVAILABLE,
    ),
    MarketplaceGapAcquisitionOutcome.BLOCKED: (
        CapabilityAcquisitionOutcome.BLOCKED,
        CapabilityAcquisitionReasonCode.DOMAIN_HANDOFF_REJECTED,
    ),
    MarketplaceGapAcquisitionOutcome.REQUIRES_HITL: (
        CapabilityAcquisitionOutcome.REQUIRES_HITL,
        CapabilityAcquisitionReasonCode.HUMAN_APPROVAL_REQUIRED,
    ),
    MarketplaceGapAcquisitionOutcome.FAILED: (
        CapabilityAcquisitionOutcome.FAILED,
        CapabilityAcquisitionReasonCode.STRATEGY_FAILED,
    ),
}


class _DeterministicPort:
    """Deterministic MarketplaceGapAcquisitionPort: answers with a fixed outcome and records each call."""

    def __init__(
        self,
        outcome: MarketplaceGapAcquisitionOutcome,
        *,
        operation_id: str | None = None,
        gap_id: str | None = None,
    ) -> None:
        self._outcome = outcome
        self._operation_id = operation_id
        self._gap_id = gap_id
        self.calls: list[MarketplaceGapAcquisitionRequest] = []

    def acquire_from_gap(self, request: MarketplaceGapAcquisitionRequest) -> MarketplaceGapAcquisitionResult:
        self.calls.append(request)
        succeeded = self._outcome is MarketplaceGapAcquisitionOutcome.SUCCEEDED
        return MarketplaceGapAcquisitionResult(
            operation_id=self._operation_id or request.operation_id,
            gap_id=self._gap_id or request.gap_id,
            outcome=self._outcome,
            marketplace_listing_correlation_id="marketplace-gap-listing:proof",
            domain_handoff_reference="handoff://proof" if succeeded else None,
            artifact_reference="artifact://proof" if succeeded else None,
            reason_detail="" if succeeded else f"port said {self._outcome.value}",
        )


def _gap() -> CapabilityGap:
    completion = build_discovery_completion(
        need_id="need-plg-proof",
        discovery_correlation_id="canonical-discovery-corr",
        federation_completeness=CapabilityCatalogFederationCompleteness.COMPLETE,
        created_at=_CREATED,
    )
    return CapabilityGap.from_discovery_completion(completion)


def _request(
    gap: CapabilityGap,
    *,
    kinds: tuple[CapabilityKind, ...] = (CapabilityKind.TOOL,),
    with_need: bool = True,
) -> CapabilityAcquisitionRequest:
    need = CapabilityNeed(need_id=gap.need_id, kinds=kinds, intent_summary="acquire from marketplace")
    return CapabilityAcquisitionRequest(
        request_id=derive_capability_acquisition_request_id(gap_id=gap.gap_id, request_nonce="nonce-plg"),
        request_nonce="nonce-plg",
        capability_gap=gap,
        capability_need=need if with_need else None,
        correlation_id="corr-plg",
        causation_id="cause-plg",
        requested_at=_CREATED,
    )


def prove_strategy_is_a_registry_plugin_replaceable_through_the_port() -> None:
    gap = _gap()
    request = _request(gap)
    port_a = _DeterministicPort(MarketplaceGapAcquisitionOutcome.SUCCEEDED)
    port_b = _DeterministicPort(MarketplaceGapAcquisitionOutcome.UNAVAILABLE)
    strategy_a = MarketplaceGapCapabilityAcquisitionStrategy(port_a)
    strategy_b = MarketplaceGapCapabilityAcquisitionStrategy(port_b)
    assert strategy_a.strategy_id == MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID
    assert strategy_a.supported_kinds == frozenset(CapabilityKind)

    registry = CapabilityAcquisitionStrategyRegistry((strategy_a,))
    assert registry.get(MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID) is strategy_a
    assert registry.eligible_strategies(request) == (strategy_a,)

    # Same strategy class, different port implementation, no patching: the production consumer dispatches to it.
    permit = PermitCapabilityAcquisitionAuthorizationPort()
    result_a = CapabilityAcquisitionService((strategy_a,), authorization=permit).acquire(request)
    result_b = CapabilityAcquisitionService((strategy_b,), authorization=permit).acquire(request)
    assert result_a.strategy_id == MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID
    assert result_a.outcome is CapabilityAcquisitionOutcome.SUCCEEDED
    assert result_b.strategy_id == MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID
    assert result_b.outcome is CapabilityAcquisitionOutcome.UNAVAILABLE
    assert len(port_a.calls) == 1
    assert len(port_b.calls) == 1


def prove_supports_for_the_three_kinds_empty_kinds_and_an_unsupported_kind() -> None:
    gap = _gap()
    port = _DeterministicPort(MarketplaceGapAcquisitionOutcome.FAILED)
    strategy = MarketplaceGapCapabilityAcquisitionStrategy(port)
    for kind in (CapabilityKind.TOOL, CapabilityKind.SKILL, CapabilityKind.AGENT):
        assert strategy.supports(_request(gap, kinds=(kind,))) is True, kind
    assert strategy.supports(_request(gap, kinds=())) is True
    assert strategy.supports(_request(gap, with_need=False)) is True
    # CapabilityNeed rejects unknown kinds at validation, so an unsupported kind is injected without validation.
    foreign_need = CapabilityNeed.model_construct(need_id=gap.need_id, kinds=("foreign-kind",), intent_summary="x")
    foreign = _request(gap).model_copy(update={"capability_need": foreign_need})
    assert strategy.supports(foreign) is False
    assert port.calls == [], "supports() must not call the port"


def prove_missing_need_fails_closed_without_a_port_call() -> None:
    gap = _gap()
    port = _DeterministicPort(MarketplaceGapAcquisitionOutcome.SUCCEEDED)
    result = MarketplaceGapCapabilityAcquisitionStrategy(port).acquire(_request(gap, with_need=False))
    assert result.outcome is CapabilityAcquisitionOutcome.FAILED
    assert result.reason_code is CapabilityAcquisitionReasonCode.INVALID_REQUEST
    assert port.calls == []


def prove_foreign_operation_or_gap_identity_fails_closed() -> None:
    gap = _gap()
    request = _request(gap)
    for port in (
        _DeterministicPort(MarketplaceGapAcquisitionOutcome.SUCCEEDED, operation_id="foreign-operation"),
        _DeterministicPort(MarketplaceGapAcquisitionOutcome.SUCCEEDED, gap_id="foreign-gap"),
    ):
        result = MarketplaceGapCapabilityAcquisitionStrategy(port).acquire(request)
        assert result.outcome is CapabilityAcquisitionOutcome.FAILED
        assert result.reason_code is CapabilityAcquisitionReasonCode.EVIDENCE_INCONSISTENT
        assert result.evidence is None
        assert len(port.calls) == 1


def prove_every_port_outcome_has_a_mapping_decision() -> None:
    assert set(_EXPECTED_MAPPING) == set(MarketplaceGapAcquisitionOutcome), (
        "every MarketplaceGapAcquisitionOutcome member needs an explicit mapping decision"
    )
    gap = _gap()
    request = _request(gap)
    for port_outcome in MarketplaceGapAcquisitionOutcome:
        expected_outcome, expected_reason = _EXPECTED_MAPPING[port_outcome]
        port = _DeterministicPort(port_outcome)
        result = MarketplaceGapCapabilityAcquisitionStrategy(port).acquire(request)
        assert result.outcome is expected_outcome, port_outcome
        assert result.reason_code is expected_reason, port_outcome
        assert result.strategy_id == MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID
        assert result.request_id == request.request_id
        assert result.gap_id == gap.gap_id
        assert result.correlation_id == "corr-plg"
        assert result.causation_id == "cause-plg"
        if port_outcome in {MarketplaceGapAcquisitionOutcome.REQUIRES_HITL, MarketplaceGapAcquisitionOutcome.BLOCKED}:
            assert result.outcome is not CapabilityAcquisitionOutcome.SUCCEEDED, port_outcome
        if port_outcome is MarketplaceGapAcquisitionOutcome.SUCCEEDED:
            assert result.evidence is not None
            assert result.evidence.domain_handoff_reference == "handoff://proof"
            assert result.evidence.artifact_reference == "artifact://proof"
            assert result.evidence.evidence_ref == "marketplace-gap-listing:proof"
        else:
            assert result.evidence is None
        mapped = port.calls[0]
        assert mapped.operation_id == request.request_id
        assert mapped.gap_id == gap.gap_id
        assert mapped.correlation_id == "corr-plg"
        assert mapped.causation_id == "cause-plg"
