"""ECS-S1-03 (R03): admission outcome and execution outcome are asserted separately under degraded OTLP.

Operator decision: the critical-event fail-closed floor (ADR_HARNESS_W5) stays in force. The
spec acceptance clause "OTLP delivery latency or failure does not block a valid admission" is
read as "admission is not blocked or delayed"; the final execution result is reported apart.

Admission observable on the real strict HTTP admission path: the delegate is reached exactly
once while the physical serving-unit admission holds occupancy 1 (lease acquired, decision ACCEPTED).
(b) execution outcome and (c) in-flight 0 after the terminal outcome are asserted separately.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, patch

import pytest
from intergrax.runtime.task.task import TaskState
from tests.qualification.enterprise_campaign.s1_03 import (
    test_ecs_s1_03_otlp_nonblocking_admission as base,
)
from tests.qualification.prod_q import (
    test_prod_q_r1_r7_q_p2_c_http_execution_admission as p2c,
)

_isolate_integration_catalogs = p2c._isolate_integration_catalogs
_isolate_production_process_lifecycle_slot = p2c._isolate_production_process_lifecycle_slot

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

# Bounded margin for the admission decision: below the 5 s critical completion timeout.
_ADMISSION_DECISION_BUDGET_SECONDS = 4.0


@dataclass
class _AdmissionObservation:
    fixture: object
    started: float = 0.0
    delegate_entries: list[tuple[float, int]] = field(default_factory=list)

    async def delegate(self, *_args, **_kwargs):
        self.delegate_entries.append(
            (time.monotonic() - self.started, p2c._physical_in_flight(self.fixture.adapter, self.fixture.unit_ref))
        )
        return p2c._completed_task_result()


def _run(monkeypatch, tmp_path, mode: str):
    probe = base._ProbeOtlpTransport(mode=mode)
    base._install_probe(monkeypatch, probe)
    fixture = p2c._build_strict_http_fixture(monkeypatch, tmp_path, revision_id=f"rev-ecs-s1-03-split-{mode}")
    obs = _AdmissionObservation(fixture=fixture)
    inner = AsyncMock(side_effect=obs.delegate)
    try:
        with patch(p2c._INNER_DELEGATE, inner):
            obs.started = time.monotonic()
            response, _elapsed = base._post(fixture)
    finally:
        probe.release.set()
    return fixture, probe, obs, response


def _assert_admission_accepted(obs: _AdmissionObservation, probe) -> None:
    # (a) admission ACCEPTED: delegate reached once, occupancy held (1) at that moment,
    # and the decision was not delayed beyond the bounded margin by OTLP.
    assert len(obs.delegate_entries) == 1
    latency, in_flight_at_delegate = obs.delegate_entries[0]
    assert in_flight_at_delegate == 1
    assert latency < _ADMISSION_DECISION_BUDGET_SECONDS, latency
    assert probe.attempts >= 1  # degraded OTLP was on the real delivery path


def test_slow_otlp_admission_accepted_and_execution_completed(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    fixture, probe, obs, response = _run(monkeypatch, tmp_path, "slow")
    _assert_admission_accepted(obs, probe)
    # (b) execution outcome: completed, no fail-closed trigger below the critical timeout.
    assert response.status_code == 200
    assert response.json()["state"] == TaskState.COMPLETED.value
    # (c)
    assert p2c._physical_in_flight(fixture.adapter, fixture.unit_ref) == 0


def test_failing_otlp_admission_accepted_and_execution_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    fixture, probe, obs, response = _run(monkeypatch, tmp_path, "failing")
    _assert_admission_accepted(obs, probe)
    # (b) execution outcome unchanged: critical-event fail-closed (ADR_HARNESS_W5).
    assert response.status_code == 502
    assert response.json()["detail"] == "run_error: CriticalEventDeliveryError"
    # (c)
    assert p2c._physical_in_flight(fixture.adapter, fixture.unit_ref) == 0
