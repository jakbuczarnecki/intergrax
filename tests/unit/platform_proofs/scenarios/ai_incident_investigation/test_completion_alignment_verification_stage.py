# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.decision_verification import VerificationStageOutcome
from platform_proofs.scenarios.ai_incident_investigation.application import decision_verification_stage as stage_mod
from platform_proofs.scenarios.ai_incident_investigation.application.completion_alignment import (
    SUPPORTED_DIAGNOSIS_WITHOUT_SUPPORTED_STATE_ERROR,
    UNRESOLVED_WITH_SUPPORTED_DIAGNOSIS_ERROR,
)
from platform_proofs.scenarios.ai_incident_investigation.application.decision_verification_stage import (
    COMPLETION_ALIGNMENT_REQUIREMENT_CODE,
    COMPLETION_ALIGNMENT_UNRESOLVED_REQUIREMENT_CODE,
    CompletionAlignmentVerificationStage,
)
from platform_proofs.scenarios.ai_incident_investigation.application.scenario_contract import (
    COMPLETION_SUPPORTED_DIAGNOSIS,
    COMPLETION_UNRESOLVED,
)

pytestmark = pytest.mark.unit


def _verify(monkeypatch: pytest.MonkeyPatch, payload: dict[str, object], *, supported: bool):
    monkeypatch.setattr(stage_mod, "domain_payload_from_execution", lambda _content: payload)
    monkeypatch.setattr(stage_mod, "candidate_decision_ref", lambda _candidate: "ref")
    monkeypatch.setattr(stage_mod, "verification_stage_record", _record)
    monkeypatch.setattr(stage_mod, "verification_challenge", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(stage_mod, "verification_finding", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(stage_mod, "_has_supported_claim", lambda _payload: supported)
    candidate = SimpleNamespace(artifact=SimpleNamespace(content=None))
    import asyncio

    return asyncio.run(CompletionAlignmentVerificationStage().verify(candidate))


def _record(*, proposal_ref, stage, outcome, challenge=None):  # type: ignore[no-untyped-def]
    return SimpleNamespace(outcome=outcome, challenge=challenge)


def test_unresolved_with_supported_claim_is_challenged(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _verify(monkeypatch, {"claim_set": {}, "completion_mode": COMPLETION_UNRESOLVED}, supported=True)
    assert record.outcome is VerificationStageOutcome.CHALLENGED
    assert record.challenge.requirement_code == COMPLETION_ALIGNMENT_UNRESOLVED_REQUIREMENT_CODE
    assert record.challenge.finding.message == UNRESOLVED_WITH_SUPPORTED_DIAGNOSIS_ERROR


def test_supported_diagnosis_without_supported_claim_keeps_code_and_message(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _verify(monkeypatch, {"claim_set": {}, "completion_mode": COMPLETION_SUPPORTED_DIAGNOSIS}, supported=False)
    assert record.outcome is VerificationStageOutcome.CHALLENGED
    assert record.challenge.requirement_code == COMPLETION_ALIGNMENT_REQUIREMENT_CODE
    assert record.challenge.finding.message == SUPPORTED_DIAGNOSIS_WITHOUT_SUPPORTED_STATE_ERROR


def test_unresolved_without_supported_claim_is_not_challenged(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _verify(monkeypatch, {"claim_set": {}, "completion_mode": COMPLETION_UNRESOLVED}, supported=False)
    assert record.outcome is VerificationStageOutcome.PASSED
    assert record.challenge is None


def test_payload_without_claim_set_is_not_challenged(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _verify(monkeypatch, {"completion_mode": COMPLETION_UNRESOLVED}, supported=True)
    assert record.outcome is VerificationStageOutcome.PASSED
    assert record.challenge is None
