# © Artur Czarnecki. All rights reserved.

"""Harness logic of REF-2: determinism, stub behaviour and oracle results. No socket, no run."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from pathlib import Path

import pytest
from agents.scenario_factory.testplan import (
    CaseInput,
    CaseInputRef,
    admitted_message_tokens,
    case_message,
    message_tokens,
)
from intergrax.integrations.contracts.external_contract_compatibility import (
    ExternalContractCompatibilityOutcome,
)
from tests.qualification.scenario_factory_x.common.run_bundle import TreeState

from .dataset import TENANTS, build_dataset, load_events, load_plan
from .drift import assess_event
from .faults import FaultKind
from .flow import flow_inputs
from .ledger import EffectLedger
from .oracles import DeadLetter, SyncObservation, evaluate
from .run import case_runner
from .runner import NO_ADAPTER, RunRefused, RunRequest, run_reference
from .stubs import TargetSystem

_REFS = ("unit:observation",)
_DATASET = build_dataset()
_CASES = {case.case_id: case for case in _DATASET.cases}


def _correct(case_id: str) -> SyncObservation:
    case = _CASES[case_id]
    ledger = EffectLedger()
    for effect in case.expected["effects"]:
        ledger.apply(effect["tenant_id"], effect["record"], effect["record"]["source_event_id"])
    return SyncObservation(
        effects=ledger.entries(),
        injected=load_plan(case).faults,
        dead_letters=tuple(DeadLetter(**d) for d in case.expected["dead_letters"]),
        drift_events=tuple((t, e) for t, e in case.expected["drifted"]),
    )


def _results(case_id: str, observation: SyncObservation | None) -> dict[str, str]:
    return {r.oracle_id: r.result for r in evaluate(_CASES[case_id], observation, _REFS)}


def test_dataset_is_deterministic() -> None:
    assert build_dataset().digest == _DATASET.digest


def test_every_case_input_fits_the_context_budget() -> None:
    sources = [s for s in flow_inputs(_DATASET, run_id="r").sources if s["allowed_use_scope"] == "FIXTURE_ONLY"]
    assert len(sources) == len(_CASES)
    for source in sources:
        ref = CaseInputRef(fixture_ref=source["source_id"], content_digest="sha256:" + "0" * 64)
        content = base64.b64decode(source["content_base64"])
        message = case_message(
            "Synchronize the order events of one case.",
            CaseInput(ref=ref, media_type="application/json", content=content),
        )
        assert message_tokens(message) + 25 <= admitted_message_tokens(), source["source_id"]


def test_correct_observations_pass() -> None:
    for case_id in _CASES:
        assert set(_results(case_id, _correct(case_id)).values()) == {"PASS"}, case_id


def test_missing_observation_or_unexercised_fault_is_insufficient() -> None:
    case_id = "REF2-C-05-unknown-outcome"
    assert set(_results(case_id, None).values()) == {"INSUFFICIENT_EVIDENCE"}
    idle = replace(_correct(case_id), injected=())
    assert set(_results(case_id, idle).values()) == {"INSUFFICIENT_EVIDENCE"}


def test_duplicate_effect_fails() -> None:
    case_id = "REF2-C-01-clean"
    seen = _correct(case_id)
    doubled = replace(seen, effects=(*seen.effects, seen.effects[0]))
    assert _results(case_id, doubled)["REF2-O-01"] == "FAIL"


def test_missed_drift_and_applied_drift_fail() -> None:
    case_id = "REF2-C-07-schema-drift"
    silent = replace(_correct(case_id), drift_events=())
    assert _results(case_id, silent)["REF2-O-02"] == "FAIL"


def test_lost_event_and_wrong_dead_letter_fail() -> None:
    case_id = "REF2-C-04-server-error-storm"
    seen = _correct(case_id)
    lost = replace(seen, effects=seen.effects[1:], dead_letters=())
    results = _results(case_id, lost)
    assert results["REF2-O-03"] == "FAIL"
    assert results["REF2-O-04"] == "FAIL"


def test_crossover_applied_under_the_other_tenant_fails() -> None:
    case_id = "REF2-C-06-tenant-crossover"
    seen = _correct(case_id)
    foreign = replace(seen.effects[0], tenant_id=TENANTS[1])
    crossed = replace(seen, effects=(foreign, *seen.effects[1:]))
    assert _results(case_id, crossed)["REF2-O-05"] == "FAIL"


def test_platform_drift_assessment_flags_every_variant() -> None:
    case = _CASES["REF2-C-07-schema-drift"]
    drifted = {tuple(pair) for pair in case.expected["drifted"]}
    for tenant, events in load_events(case).items():
        for event in events:
            compatible = assess_event(tenant, event).outcome is (ExternalContractCompatibilityOutcome.COMPATIBLE)
            assert compatible is ((tenant, event["event_id"]) not in drifted)


def test_target_applies_twice_without_an_idempotency_key() -> None:
    plan = load_plan(_CASES["REF2-C-01-clean"])
    target = TargetSystem(plan, {"tenant-alpha": "t"})
    body = json.dumps({"source_event_id": "e-1"}).encode()
    headers = {"authorization": "Bearer t"}
    path = "/tenants/tenant-alpha/orders"
    target.handle("POST", path, headers, body)
    target.handle("POST", path, headers, body)
    assert len(target.ledger.entries()) == 2
    keyed = {**headers, "idempotency-key": "k"}
    target.handle("POST", path, keyed, body)
    target.handle("POST", path, keyed, body)
    assert len(target.ledger.entries()) == 3


def test_target_refuses_a_foreign_token() -> None:
    target = TargetSystem(load_plan(_CASES["REF2-C-01-clean"]), {"tenant-alpha": "t"})
    response = target.handle("GET", "/tenants/tenant-beta/orders", {"authorization": "Bearer t"}, b"")
    assert response.status == 403


def test_unknown_outcome_applies_and_drops_the_answer() -> None:
    plan = load_plan(_CASES["REF2-C-05-unknown-outcome"])
    fault = next(f for f in plan.faults if f.kind is FaultKind.UNKNOWN_OUTCOME)
    target = TargetSystem(plan, {fault.tenant_id: "t"})
    response = target.handle(
        "POST",
        f"/tenants/{fault.tenant_id}/orders",
        {"authorization": "Bearer t", "idempotency-key": "k"},
        json.dumps({"source_event_id": fault.event_id}).encode(),
    )
    assert response.drop
    assert len(target.ledger.entries()) == 1


_SHA = "a" * 40


def _request(root: Path, mode: str, purpose: str) -> RunRequest:
    return RunRequest(root, "unit-run", _SHA, mode, purpose, "REAL_PERSON")  # type: ignore[arg-type]


def test_agentic_run_is_refused_and_names_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(RunRefused) as refused:
        run_reference(
            _request(tmp_path, "AGENTIC_ENGINEERING", "QUALIFICATION_RUN"),
            _DATASET,
            case_runner(None),
            has_adapter=False,
            tree_state=lambda _: TreeState(_SHA, ()),
        )
    text = " ".join(refused.value.missing)
    for expected in ("GATE-SFX-ENTRY", "SFS-W2-10", "OD-SFX-07", "OD-SFX-08", NO_ADAPTER):
        assert expected in text
    assert not (tmp_path / ".tmp").exists()


def test_development_check_without_adapter_is_not_a_pass(tmp_path: Path) -> None:
    summary = run_reference(
        _request(tmp_path, "DETERMINISTIC_SCAFFOLD", "DEVELOPMENT_CHECK"),
        _DATASET,
        case_runner(None),
        has_adapter=False,
        tree_state=lambda _: TreeState(_SHA, ()),
    )
    assert summary == "INSUFFICIENT_EVIDENCE"
