"""ECS-S1-03 (R03): OTLP delivery latency does not block valid admission; collector failure is fail-closed.

Uses the real strict HTTP admission path of the P2C qualification (same fixture builder);
only the OTLP external port (``OtlpTransportPort``) is replaced by a recording transport
that is slow or failing.

Finding (see ECS-S1-03/EVIDENCE.md): a collector failure on a CRITICAL runtime event fails the
run closed by design (ADR_HARNESS_W5 critical fail-closed floor); admission itself is not
blocked and in-flight returns to 0. Pinned here as current contract, not as a fix.
In-flight count is asserted 0 after success, failure and denial.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import AsyncMock, patch

import pytest
from intergrax.contracts.observability_export import (
    ObservabilityExportPayload,
    OtlpTransportPort,
)
from intergrax.runtime.task.task import TaskState
from starlette.testclient import TestClient
from tests.qualification.prod_q import (
    test_prod_q_r1_r7_q_p2_c_http_execution_admission as p2c,
)
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import (
    strict_http_auth_headers,
)

# Autouse isolation fixtures of the P2C module, re-exported so they apply here.
_isolate_integration_catalogs = p2c._isolate_integration_catalogs
_isolate_production_process_lifecycle_slot = p2c._isolate_production_process_lifecycle_slot

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_SLOW_EXPORT_HOLD_SECONDS = 1.0  # below the 5 s critical completion timeout of the delivery policy
_RESPONSE_BUDGET_SECONDS = 20.0


class _ProbeOtlpTransport(OtlpTransportPort):
    """External-port recording transport that can block or fail every export."""

    def __init__(self, *, mode: str) -> None:
        self.mode = mode
        self.attempts = 0
        self.entered = threading.Event()
        self.release = threading.Event()

    def export(self, payload: ObservabilityExportPayload) -> None:
        self.attempts += 1
        self.entered.set()
        if self.mode == "slow":
            self.release.wait(_SLOW_EXPORT_HOLD_SECONDS)
        elif self.mode == "failing":
            raise RuntimeError("ecs-s1-03 simulated collector failure")

    def flush(self) -> None:
        return

    def close(self) -> None:
        self.release.set()


def _install_probe(monkeypatch: pytest.MonkeyPatch, probe: _ProbeOtlpTransport) -> None:
    from intergrax.runtime.observability.exporters.otlp import otlp_transport
    from intergrax.runtime.observability.exporters.otlp.otlp_configuration import (
        validate_otlp_export_configuration,
    )

    def _factory(config):
        validate_otlp_export_configuration(config)
        return probe

    def _installer(mp: pytest.MonkeyPatch) -> None:
        mp.setattr(otlp_transport, "OtlpTransport", _factory)

    # The P2C builder re-installs its recorder through this module-level name.
    monkeypatch.setattr(p2c, "_install_recording_otlp_transport", _installer)
    _installer(monkeypatch)


def _post(fixture):
    with TestClient(fixture.app) as client:
        started = time.monotonic()
        response = client.post(
            fixture.run_url,
            json=p2c._run_request_json(fixture.tenant_id),
            headers=strict_http_auth_headers(),
        )
        return response, time.monotonic() - started


def test_valid_admission_not_blocked_by_slow_otlp_export(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    probe = _ProbeOtlpTransport(mode="slow")
    _install_probe(monkeypatch, probe)
    fixture = p2c._build_strict_http_fixture(monkeypatch, tmp_path, revision_id="rev-ecs-s1-03-otlp-slow")
    try:
        with patch(
            p2c._INNER_DELEGATE,
            new_callable=AsyncMock,
            return_value=p2c._completed_task_result(),
        ):
            response, elapsed = _post(fixture)
        assert response.status_code == 200, (response.text, elapsed, probe.attempts)
        assert response.json()["state"] == TaskState.COMPLETED.value
        assert elapsed < _RESPONSE_BUDGET_SECONDS
        assert probe.attempts >= 1  # the probe sits on the real delivery path
        assert p2c._physical_in_flight(fixture.adapter, fixture.unit_ref) == 0
    finally:
        probe.release.set()


def test_failing_otlp_export_admission_not_blocked_and_in_flight_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    probe = _ProbeOtlpTransport(mode="failing")
    _install_probe(monkeypatch, probe)
    fixture = p2c._build_strict_http_fixture(monkeypatch, tmp_path, revision_id="rev-ecs-s1-03-otlp-failing")
    inner = AsyncMock(return_value=p2c._completed_task_result())
    with patch(p2c._INNER_DELEGATE, inner):
        response, elapsed = _post(fixture)
    # Admission and the delegate ran; the critical-event delivery failure then fails closed.
    inner.assert_called_once()
    assert probe.attempts >= 1
    assert elapsed < _RESPONSE_BUDGET_SECONDS
    assert response.status_code == 502
    assert response.json()["detail"] == "run_error: CriticalEventDeliveryError"
    assert p2c._physical_in_flight(fixture.adapter, fixture.unit_ref) == 0


@pytest.mark.parametrize("mode", ["slow", "failing"])
def test_in_flight_zero_after_failure_and_denial_with_degraded_otlp(
    monkeypatch: pytest.MonkeyPatch, tmp_path, mode: str
) -> None:
    probe = _ProbeOtlpTransport(mode=mode)
    _install_probe(monkeypatch, probe)
    fixture = p2c._build_strict_http_fixture(monkeypatch, tmp_path, revision_id=f"rev-ecs-s1-03-terminal-{mode}")
    try:
        failing_inner = AsyncMock(side_effect=RuntimeError("ecs-s1-03-inner-failure"))
        with patch(p2c._INNER_DELEGATE, failing_inner):
            response, _ = _post(fixture)
        assert response.status_code == 502
        detail = response.json()["detail"]
        assert detail.startswith("run_error:")
        failing_inner.assert_called_once()
        assert p2c._physical_in_flight(fixture.adapter, fixture.unit_ref) == 0

        p2c._close_serving_unit_admission(fixture.adapter, fixture.unit_ref)
        denied_inner = AsyncMock(return_value=p2c._completed_task_result())
        with patch(p2c._INNER_DELEGATE, denied_inner):
            response, _ = _post(fixture)
        assert response.status_code == 502
        assert response.json()["detail"].startswith("run_error:")
        denied_inner.assert_not_called()
        assert p2c._physical_in_flight(fixture.adapter, fixture.unit_ref) == 0
    finally:
        probe.release.set()
