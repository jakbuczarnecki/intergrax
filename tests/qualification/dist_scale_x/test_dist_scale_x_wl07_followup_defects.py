# © Artur Czarnecki. All rights reserved.

"""WL-7 follow-up gates for the DIST-SCALE-X review findings F2, F3 and F12 (fake backends only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests.qualification.dist_scale_x import _p6_support
from tests.qualification.dist_scale_x.evidence_manifest import load_and_validate_manifest_file
from tests.qualification.dist_scale_x.evidence_schema import EvidenceDisposition
from tests.qualification.dist_scale_x.test_dist_scale_x_review_defects import _fake_run
from tests.qualification.dist_scale_x.wl07_monitoring import combined_rss_bytes, rss_bytes

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_DEAD_PID = 2**30


def test_rss_of_another_process_is_measured_and_a_missing_process_is_not() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.5)
        measured = rss_bytes(child.pid)
        assert measured is not None and measured > 1_000_000
        total = combined_rss_bytes([os.getpid(), child.pid])
        assert total is not None and total > measured
    finally:
        child.kill()
        child.wait(timeout=30)
    assert rss_bytes(_DEAD_PID) is None


def test_combined_rss_is_never_a_partial_sum() -> None:
    assert combined_rss_bytes([os.getpid(), _DEAD_PID]) is None


def test_wl07_too_few_latency_samples_can_never_pass() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run(duration_s=1.0)
    assert 0 < result.latency_sample_count < profile.MIN_LATENCY_SAMPLES
    assert any("p95 latency from" in v for v in profile.profile_violations(result))
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL
    assert profile.profile_violations(_fake_run()) == ()


@pytest.mark.parametrize(
    ("retries", "fragment"),
    [(None, "not measured"), (0, "no retry observed")],
)
def test_wl07_wl6_fault_effect_unmeasured_or_absent_can_never_pass(retries: int | None, fragment: str) -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    kwargs: dict[str, object] = {"duration_s": 100.0}
    if retries is not None:
        kwargs["wl6_retries"] = lambda: retries
    result = _fake_run(**kwargs)
    assert result.executed["WL-6"] >= profile.MIN_WL6_SLOTS_FOR_FAULT_CHECK
    assert any(fragment in v for v in profile.profile_violations(result))
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL


def test_wl07_observed_wl6_retries_and_rss_scope_reach_the_metrics() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run(duration_s=100.0, wl6_retries=lambda: 7, rss_scope="harness plus workers")
    assert profile.profile_violations(result) == ()
    extra = profile.metrics_for(result, envelope_complete=True, min_envelope_seconds=100).extra
    assert extra["wl6_dispatcher_retries"] == 7.0
    assert extra["rss_scope"] == "harness plus workers"


def test_wl07_missing_backend_is_blocked_and_runs_no_reduced_workload(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile
    from tests.qualification.dist_scale_x import wl_07_soak_mixed_load as soak

    assert profile.blocked_reasons(postgresql=True, rabbitmq=True, celery=True) == ()
    assert len(profile.blocked_reasons(postgresql=False, rabbitmq=False, celery=False)) == 3
    monkeypatch.setattr(soak, "pg_port_open", lambda: True)
    monkeypatch.setattr(soak, "rabbit_broker_ready", lambda: False)
    with pytest.raises(pytest.fail.Exception, match="QUALIFICATION BLOCKED.*RabbitMQ"):
        soak.test_p6_wl07_mixed_soak_stability(Path("unused"))


def test_chaos_manifest_names_the_delegate_and_that_the_seed_is_a_label(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tests.qualification.dist_scale_x import p4_physical_faults, p6_chaos_matrix

    monkeypatch.setattr(_p6_support, "_REPO_ROOT", tmp_path)
    written: list[Path] = []

    persist = _p6_support.write_p6_manifest  # the writer under test validates before it writes

    def _capture(**kwargs: object) -> Path:
        path = persist(**kwargs)  # type: ignore[arg-type]
        written.append(path)
        return path

    monkeypatch.setattr(p6_chaos_matrix, "require_p5_infra", lambda: None)
    monkeypatch.setattr(p6_chaos_matrix, "write_p6_manifest", _capture)
    monkeypatch.setattr(
        p4_physical_faults, "test_p4_f_event_injected_append_outage_fail_closed", lambda: time.sleep(0.05)
    )
    p6_chaos_matrix.test_p6_n_chaos_matrix_delegate("N-05", "event_store_deny")
    assert load_and_validate_manifest_file(written[0]) == ()
    description = json.loads(written[0].read_text(encoding="utf-8"))["records"][0]["fault_description"]
    assert "p4_physical_faults.test_p4_f_event_injected_append_outage_fail_closed" in description
    assert "does not randomize" in description
    assert {fault for _, fault in p6_chaos_matrix.CHAOS_SCENARIOS} == set(p6_chaos_matrix.CHAOS_DELEGATES)
