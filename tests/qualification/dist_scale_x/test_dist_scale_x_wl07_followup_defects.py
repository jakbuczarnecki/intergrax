# © Artur Czarnecki. All rights reserved.

"""WL-7 follow-up gates for the DIST-SCALE-X review findings F2, F3 and F12 (fake backends only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from tests.qualification.dist_scale_x import _p2_support, _p6_support
from tests.qualification.dist_scale_x.evidence_manifest import load_and_validate_manifest_file
from tests.qualification.dist_scale_x.evidence_schema import EvidenceDisposition
from tests.qualification.dist_scale_x.test_dist_scale_x_review_defects import _fake_run
from tests.qualification.dist_scale_x.wl07_monitoring import (
    collect_snapshot_entries,
    combined_rss_bytes,
    descendant_pids,
    process_tree_rss_bytes,
    read_proc_table,
    rss_bytes,
    select_descendants,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_DEAD_PID = 2**30


_CHILD_ALLOC = (
    "import os,sys,time\n"
    "buf = bytearray(300 * 1024 * 1024)\n"
    "for i in range(0, len(buf), 4096): buf[i] = 1\n"
    "print(os.getpid(), flush=True)\n"
    "time.sleep(60)\n"
)


def test_rss_of_another_process_is_measured_and_a_missing_process_is_not() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.5)
        measured = process_tree_rss_bytes(child.pid)
        assert measured is not None and measured > 1_000_000
        total = combined_rss_bytes([os.getpid(), child.pid])
        assert total is not None
    finally:
        child.kill()
        child.wait(timeout=30)
    assert rss_bytes(_DEAD_PID) is None


def test_process_tree_rss_reflects_the_real_interpreter_behind_a_launcher() -> None:
    """Popen.pid can be a launcher (uv venv python.exe on Windows); the tree sum still sees the allocation."""
    child = subprocess.Popen([sys.executable, "-c", _CHILD_ALLOC], stdout=subprocess.PIPE, text=True)
    try:
        real_pid = int((child.stdout.readline() if child.stdout else "").strip())
        tree = process_tree_rss_bytes(child.pid)
        assert tree is not None and tree >= 250 * 1024 * 1024, tree
        assert real_pid == child.pid or real_pid in (descendant_pids(child.pid) or [])
        own_plus_tree = process_tree_rss_bytes()
        assert own_plus_tree is not None and own_plus_tree >= tree
    finally:
        child.kill()
        child.wait(timeout=30)


def test_exited_worker_is_unmeasured_not_zero() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    time.sleep(0.5)
    own_pid = child.pid
    assert rss_bytes(own_pid) is not None
    child.kill()
    child.wait(timeout=30)  # the Popen handle is still open: the pid is exited, not unknown
    assert rss_bytes(own_pid) is None
    assert combined_rss_bytes([os.getpid(), own_pid]) is None


def test_combined_rss_is_never_a_partial_sum() -> None:
    assert combined_rss_bytes([os.getpid(), _DEAD_PID]) is None


def test_wl07_too_few_latency_samples_can_never_pass() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run(duration_s=1.0)
    assert 0 < result.latency_sample_count < profile.MIN_LATENCY_SAMPLES
    assert any("p95 latency from" in v for v in profile.profile_violations(result))
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL
    assert profile.profile_violations(_fake_run()) == ()


def test_wl07_wl6_fault_effect_unmeasured_or_absent_can_never_pass() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    unmeasured = _fake_run(wl6_faults=lambda: None)
    assert any("not measured" in v for v in profile.profile_violations(unmeasured))
    assert profile.disposition_for(unmeasured, envelope_complete=True) is EvidenceDisposition.FAIL
    # not wired at all is the same as not measured, at any run length
    short = _fake_run(duration_s=1.0, wl6_faults=None)
    assert any("not measured" in v for v in profile.profile_violations(short))
    none_seen = _fake_run(wl6_faults=lambda: 0)
    assert none_seen.executed["WL-6"] >= profile.MIN_WL6_SLOTS_FOR_FAULT_CHECK
    assert any("no injected fault" in v for v in profile.profile_violations(none_seen))
    assert profile.disposition_for(none_seen, envelope_complete=True) is EvidenceDisposition.FAIL


def test_wl07_complete_envelope_needs_100_wl6_slots() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run()
    for slots, expect_fail in ((99, True), (100, False)):
        result.executed["WL-6"] = slots
        violations = profile.profile_violations(result, envelope_complete=True)
        assert any("WL-6 ran" in v for v in violations) is expect_fail, (slots, violations)
        if expect_fail:
            assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL
        assert not any("WL-6 ran" in v for v in profile.profile_violations(result, envelope_complete=False))


def test_wl07_unmeasured_or_too_few_handle_samples_can_never_pass() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run(handles=lambda: None)
    assert result.handle_unmeasured > 0
    assert any("handles not measured" in v for v in profile.profile_violations(result))
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL
    result = _fake_run()
    result.handle_samples = result.handle_samples[:1]
    assert any("handles not measured" in v for v in profile.profile_violations(result))


def test_wl07_sample_floors_follow_duration_and_interval() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    assert profile.expected_samples(14400.0, 300.0) == 49
    assert profile.expected_samples(14400.0, 60.0) == 241
    assert profile.expected_samples(10.0, 300.0) == 2
    result = _fake_run()
    result.duration_seconds = 3600.0
    result.rss_every_s = 300.0
    violations = profile.profile_violations(result)
    assert any("rss not measured" in v and "harness floor 13" in v for v in violations), violations
    assert any("queue depth sampled" in v for v in violations)
    result = _fake_run()
    result.window_sample_counts = (profile.MIN_WINDOW_LATENCY_SAMPLES - 1,)
    assert any("p95 window 0" in v for v in profile.profile_violations(result))


def test_wl07_observed_wl6_faults_and_scopes_reach_the_metrics() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run(wl6_faults=lambda: 7, rss_scope="harness plus workers")
    assert profile.profile_violations(result, envelope_complete=True) == ()
    extra = profile.metrics_for(result, envelope_complete=True, min_envelope_seconds=100).extra
    assert extra["wl6_injected_faults"] == 7.0
    assert extra["rss_scope"] == "harness plus workers"
    assert "harness floors" in extra["evidence_floors"]
    assert extra["handle_scope"]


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
    # a physical-phase manifest write needs the detected servers and a clean tree
    monkeypatch.setattr(_p2_support, "detect_pg_server_version", lambda dsn=None: "16.6")
    monkeypatch.setattr(_p2_support, "detect_rabbitmq_server_version", lambda: "3.13.7")
    monkeypatch.setattr(_p2_support, "detect_tree_changes", lambda repo_root=None: ())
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


def test_wl6_state_missing_key_none_seeded_zero_and_fault_decision(tmp_path: Path) -> None:
    from intergrax.queueing.worker.execution import RetryableHandlerError
    from testing_support import dist_scale_x_wl6_state as state

    db = tmp_path / "state.db"
    assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) is None
    state.seed_metric(db, state.INJECTED_FAULTS_METRIC)
    assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 0
    state.set_fault_injection(db, True)
    selected = next(i for i in (f"id-{n}" for n in range(1000)) if state.fault_selected(i, 100))
    state.FAULT_RATE_PERCENT = 100  # every logical id is selected; only the first attempt may fault
    try:
        assert state.record_attempt(db, selected) == 1
        with pytest.raises(RetryableHandlerError):
            state.inject_fault_if_selected(db, selected, 1)
        assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 1
        assert state.record_attempt(db, selected) == 2
        state.inject_fault_if_selected(db, selected, 2)  # the retry is not faulted again
        assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 1
    finally:
        state.FAULT_RATE_PERCENT = int(os.environ.get("DIST_SCALE_X_P3_WL6_FAULT_PERCENT", "20"))
    state.FAULT_RATE_PERCENT = 0
    try:
        state.inject_fault_if_selected(db, "never-selected", 1)  # a non-faulted id is unchanged
    finally:
        state.FAULT_RATE_PERCENT = int(os.environ.get("DIST_SCALE_X_P3_WL6_FAULT_PERCENT", "20"))
    assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 1


def test_wl6_lock_conflict_retry_hook_counts_retries_not_faults(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from testing_support import dist_scale_x_wl6_state as state

    db = tmp_path / "state.db"
    state.seed_metric(db, state.INJECTED_FAULTS_METRIC)
    hook = state.make_retry_hook(db)
    hook(SimpleNamespace(reason="lock_conflict"))
    hook(SimpleNamespace(reason="handler_transient"))
    assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 0
    assert state.read_metric(db, state.DISPATCHER_RETRIES_METRIC) == 2


def test_soak_entry_wires_tree_rss_wl6_faults_and_seeding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from testing_support import dist_scale_x_wl6_state as state
    from tests.qualification.dist_scale_x import wl_07_soak_mixed_load as soak

    for name in [key for key in os.environ if key.startswith("DIST_SCALE_X_WL7_")]:
        monkeypatch.delenv(name)  # ambient overrides must not change what the wiring is asserted against
    for name, locked in (
        ("WL7_RSS_SAMPLE_SECONDS", 300),
        ("WL7_QUEUE_SAMPLE_SECONDS", 60),
        ("WL7_LAT_SAMPLE_SECONDS", 900),
    ):
        monkeypatch.setattr(soak, name, locked)  # the constants are read from the environment at import time
    db = tmp_path / "state.db"
    captured: dict[str, object] = {}

    def _capture(**kwargs: object) -> str:
        captured.update(kwargs)
        return "result"

    soak.drive_wl07(executors={}, negatives={}, queue_depth=lambda: 1, state_db=db, duration=50, run=_capture)
    assert captured["rss"] is process_tree_rss_bytes
    assert captured["duration_s"] == 50.0
    faults = captured["wl6_faults"]
    assert callable(faults) and faults() is None  # nothing seeded yet: not measured
    soak.prepare_wl6_state(db)
    assert faults() == 0
    assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 0
    assert state.fault_enabled(db) is True
    state.bump_metric(db, state.INJECTED_FAULTS_METRIC)
    assert faults() == 1
    assert (captured["rss_every_s"], captured["queue_every_s"], captured["latency_window_s"]) == (300.0, 60.0, 900.0)


@pytest.mark.parametrize(
    ("field", "fragment"),
    [
        ("rss_every_s", "rss/handle interval"),
        ("queue_every_s", "queue depth interval"),
        ("latency_window_s", "p95 window interval"),
    ],
)
@pytest.mark.parametrize("value", [14400.0, 1.0, 0.0, -5.0])
def test_wl07_interval_that_differs_from_its_lock_can_never_pass(field: str, fragment: str, value: float) -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run()
    assert profile.profile_violations(result) == ()
    result.duration_seconds = 14400.0
    result = replace(result, **{field: value})
    result.rss_samples = result.rss_samples[:2]
    result.handle_samples = result.handle_samples[:2]
    result.queue_depth_samples = result.queue_depth_samples[:2]
    violations = profile.profile_violations(result)
    assert any(fragment in v and "must equal the locked" in v for v in violations), violations
    assert not any("above the locked" in v for v in violations)
    assert any("harness floor 49" in v for v in violations), violations
    assert any("harness floor 241" in v for v in violations), violations


@pytest.mark.parametrize("window", [0.0, -1.0, float("nan"), float("inf")])
def test_wl07_invalid_cadence_is_rejected_before_the_run_starts(window: float) -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    started = {"queue": 0}

    def _queue() -> int:
        started["queue"] += 1
        return 0

    for field in ("latency_window_s", "rss_every_s", "queue_every_s"):
        with pytest.raises(ValueError, match="positive finite"):
            _fake_run(queue_depth=_queue, **{field: window})
    with pytest.raises(ValueError, match="positive finite"):
        _fake_run(queue_depth=_queue, duration_s=window)
    assert started["queue"] == 0, "nothing may run before the arguments are rejected"
    assert profile.invalid_cadence_arguments(duration_s=1, rss_every_s=1, queue_every_s=1, window_s=1) == []


def test_wl07_shortened_window_with_a_late_stall_is_a_violation() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run()
    result.duration_seconds = 3600.0
    result.latency_window_s = 60.0  # only the first duration // 900 = 4 windows of 60 s were once checked
    result.window_sample_counts = (40, 40, 40, 40, 0, 0)
    violations = profile.profile_violations(result)
    assert any("p95 window interval" in v and "must equal the locked 900s" in v for v in violations)
    result.latency_window_s = 900.0
    result.window_sample_counts = (40, 40, 40, 0)  # a stall in the last 900 s window
    assert any("p95 window 3 has 0 samples" in v for v in profile.profile_violations(result))


def _timed(times: dict[str, list[float]], duration: float = 3600.0):  # type: ignore[no-untyped-def]
    result = _fake_run()
    result.duration_seconds = duration
    result.rss_samples = [1.0] * 13
    result.handle_samples = [1.0] * 13
    result.queue_depth_samples = [1] * 61
    result.window_sample_counts = (40, 40, 40, 40)
    result.rss_times = times.get("rss", [300.0 * i for i in range(13)])
    result.handle_times = times.get("handle", [300.0 * i for i in range(13)])
    result.queue_times = times.get("queue", [60.0 * i for i in range(61)])
    return result


def test_wl07_sample_spacing_is_checked_at_start_middle_and_end() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    assert profile.profile_violations(_timed({})) == ()
    cases = (
        ("mid-run gap", {"rss": [0.0, 300.0, 600.0, 3600.0]}, "rss samples have a"),
        ("late start", {"handle": [1500.0 + 300.0 * i for i in range(8)]}, "handle samples have a"),
        ("early end", {"queue": [60.0 * i for i in range(10)]}, "queue depth samples have a"),
    )
    for name, times, label in cases:
        violations = profile.profile_violations(_timed(times))
        assert any(label in v and "tolerance" in v for v in violations), (name, violations)
    assert profile.max_gap([100.0], 400.0) == 300.0


def test_wl07_run_records_a_time_for_every_sample() -> None:
    result = _fake_run()
    assert len(result.rss_times) == len(result.rss_samples) >= 2
    assert len(result.handle_times) == len(result.handle_samples)
    assert len(result.queue_times) == len(result.queue_depth_samples)
    assert result.rss_times == sorted(result.rss_times)


def test_envelope_accepts_exactly_the_original_lock_and_the_recorded_amendment() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    assert profile.envelope_profile_for(14400, 14400) == profile.ENVELOPE_PROFILE_4H
    assert profile.envelope_profile_for(3600, 3600) == profile.ENVELOPE_PROFILE_1H
    for pair in ((3600, 1), (14400, 20000), (7200, 7200), (20000, 14400), (3600, 14400), (14400, 3600), (100, 100)):
        assert profile.envelope_profile_for(*pair) is None, pair
        assert profile.envelope_complete_for(*pair) is False
    assert "(3600, 3600)" in profile.ACCEPTED_ENVELOPE_PAIRS and "(14400, 14400)" in profile.ACCEPTED_ENVELOPE_PAIRS
    assert profile.disposition_for(_fake_run(), envelope_complete=False) is EvidenceDisposition.NOT_RUN


def test_the_result_names_its_envelope_profile_and_the_one_hour_run_is_never_four_hours() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    one_hour = profile.metrics_for(
        _fake_run(), envelope_complete=True, min_envelope_seconds=3600, envelope_profile=profile.ENVELOPE_PROFILE_1H
    ).extra
    assert one_hour["envelope_profile"] == "amended-1h-substitute"
    assert "NOT PROVEN" in str(one_hour["four_hour_soak"]) and "14400" in str(one_hour["four_hour_soak"])
    four_hours = profile.metrics_for(
        _fake_run(), envelope_complete=True, min_envelope_seconds=14400, envelope_profile=profile.ENVELOPE_PROFILE_4H
    ).extra
    assert four_hours["envelope_profile"] == "original-4h-lock"
    assert "NOT PROVEN" not in str(four_hours["four_hour_soak"])
    none = profile.metrics_for(_fake_run(), envelope_complete=False, min_envelope_seconds=3600).extra
    assert "NOT_RUN" in str(none["envelope_profile"]) and "(3600, 3600)" in str(none["envelope_profile"])


def test_soak_entry_selection_from_the_environment_pair_by_behaviour() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    one_hour = profile.select_envelope(3600, 3600)
    assert one_hour.complete and one_hour.profile == "amended-1h-substitute"
    assert "NOT PROVEN" in one_hour.profile_text and "amended-1h-substitute" in one_hour.profile_text
    original = profile.select_envelope(14400, 14400)
    assert (
        original.complete and "original-4h-lock" in original.profile_text and "NOT PROVEN" not in original.profile_text
    )
    for pair in ((3600, 1), (14400, 3600), (50, 50)):
        rejected = profile.select_envelope(*pair)
        assert not rejected.complete and rejected.profile is None
        assert "none (NOT_RUN)" in rejected.profile_text
        assert f"({pair[0]}, {pair[1]})" in rejected.skip_message
        assert "(3600, 3600)" in rejected.skip_message and "(14400, 14400)" in rejected.skip_message


def test_a_claimed_complete_envelope_needs_the_measured_duration_of_its_profile() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run()  # measured about 80 s
    claimed = profile.ENVELOPE_PROFILE_1H
    violations = profile.profile_violations(result, envelope_complete=True, envelope_profile=claimed)
    assert any("claimed complete" in v and "3600s" in v for v in violations), violations
    assert profile.disposition_for(result, envelope_complete=True, envelope_profile=claimed) is EvidenceDisposition.FAIL
    assert not any(
        "claimed complete" in v
        for v in profile.profile_violations(result, envelope_complete=False, envelope_profile=claimed)
    )
    result.duration_seconds = 3600.0
    assert not any(
        "claimed complete" in v
        for v in profile.profile_violations(result, envelope_complete=True, envelope_profile=claimed)
    )


_CELERY_HANDLER_SCRIPT = """
import json, sys, tempfile, types
from pathlib import Path
from types import SimpleNamespace
fake = types.ModuleType("celery")
fake.Celery = lambda *a, **k: object()
sys.modules["celery"] = fake
import testing_support.dist_scale_x_p3_wl6_celery_app as app
from intergrax.queueing.worker.execution import RetryableHandlerError
from testing_support import dist_scale_x_wl6_state as state
captured = {}
def _bootstrap(**kwargs):
    captured.update(kwargs)
    return object()
app.create_celery_worker_app = _bootstrap
root = Path(tempfile.mkdtemp())
db = root / "state.db"
app.build_wl6_celery_app(state_db=db, kv_db=root / "kv.db")
handler = captured["registry"].get_handler(app.P3_CELERY_TASK)
state.set_fault_injection(db, True)
state.FAULT_RATE_PERCENT = 100
payload = json.dumps({"logical_id": "x-1", "tenant_id": "t"}).encode()
kw = dict(tenant_id="t", run_id="r", payload=payload, idempotency_key=None, execution_identity=None)
try:
    handler(**kw)
    raise SystemExit("attempt 1 was not faulted")
except RetryableHandlerError:
    pass
assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 1
handler(**kw)
assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 1
captured["on_retry_scheduled"](SimpleNamespace(reason="lock_conflict"))
assert state.read_metric(db, state.DISPATCHER_RETRIES_METRIC) == 1
assert state.read_metric(db, state.INJECTED_FAULTS_METRIC) == 1
print("HANDLER_OK")
"""


def test_celery_handler_calls_the_fault_decision_and_the_retry_hook() -> None:
    """Runs in a subprocess so the stubbed celery never leaks into this interpreter's module cache."""
    import subprocess

    repo_root = Path(__file__).resolve().parents[3]
    done = subprocess.run(
        [sys.executable, "-c", _CELERY_HANDLER_SCRIPT], cwd=repo_root, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0 and "HANDLER_OK" in done.stdout, done.stdout + done.stderr


def test_a_process_that_exits_during_the_read_is_skipped_but_access_denied_is_unknown(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x.wl07_monitoring import open_failure_means_exited

    root = tmp_path / "proc"
    filler = " ".join(["0"] * 17)
    for name, stat in (("10", f"10 (a) S 1 {filler} 77"), ("11", f"11 (b) S 10 {filler} 78")):
        (root / name).mkdir(parents=True)
        (root / name / "stat").write_text(stat, encoding="ascii")

    def _read(path: str) -> str:
        if path.replace("\\", "/").endswith("/11/stat"):
            raise ProcessLookupError(3, "No such process")
        return Path(path).read_text(encoding="ascii")

    assert read_proc_table(str(root), _read) == {10: (1, 77)}  # the exited one is skipped, the sample stays known

    def _denied(path: str) -> str:
        raise PermissionError(13, "denied")

    assert read_proc_table(str(root), _denied) is None
    assert open_failure_means_exited(87) is True  # OpenProcess on a pid that already exited (Windows)
    assert open_failure_means_exited(5) is False  # access denied stays unknown


def test_wl07_empty_or_thin_window_inside_the_run_is_a_violation() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile
    from tests.qualification.dist_scale_x.wl07_monitoring import LatencyWindows

    windows = LatencyWindows(window_seconds=900.0, started_at=0.0)
    for index in range(40):
        windows.add(now=float(index), latency_ms=5.0)
    for index in range(40):  # window 1 (900-1800 s) has no operation at all, window 2 has samples
        windows.add(now=1850.0 + index, latency_ms=5.0)
    windows.close()
    assert windows.window_sample_counts[:3] == (40, 0, 40)
    result = _fake_run()
    result.duration_seconds = 2700.0
    result.window_sample_counts = windows.window_sample_counts
    result.window_p95_ms = windows.window_p95_ms
    assert any("p95 window 1 has 0 samples" in v for v in profile.profile_violations(result))
    result.window_sample_counts = (40, 5, 40)
    assert any("p95 window 1 has 5 samples" in v for v in profile.profile_violations(result))
    result.window_sample_counts = (40, 40, 40)
    assert not any("p95 window" in v for v in profile.profile_violations(result))


def test_wl07_one_unmeasured_handle_among_sufficient_samples_can_never_pass() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run()
    result.handle_samples = [10.0] * 10
    result.handle_unmeasured = 1
    assert any("handles not measured" in v and "1 unmeasured" in v for v in profile.profile_violations(result))


def test_descendants_ignore_a_child_created_before_its_parent() -> None:
    table = {1: (0, 10), 100: (1, 50), 200: (100, 60), 300: (100, 5)}  # 300 predates 100: a reused parent pid
    assert select_descendants(table, 100) == [200]
    assert select_descendants({100: (1, 50), 200: (100, None)}, 100) is None  # unverifiable, never a guess


def test_partial_process_enumeration_is_none_never_a_smaller_sum(tmp_path: Path) -> None:
    root = tmp_path / "proc"
    for name, stat in (
        ("10", "10 (a) S 1 " + " ".join(["0"] * 17) + " 77"),
        ("11", "11 (b) S 10 " + " ".join(["0"] * 17) + " 78"),
    ):
        (root / name).mkdir(parents=True)
        (root / name / "stat").write_text(stat, encoding="ascii")
    table = read_proc_table(str(root))
    assert table == {10: (1, 77), 11: (10, 78)}
    (root / "12").mkdir()  # listed but its stat is unreadable: not the exited-process race
    (root / "12" / "stat").write_text("garbage", encoding="ascii")
    assert read_proc_table(str(root)) is None
    # an enumeration that did not end with the documented end-of-list error is partial
    items = iter([(1, 0), (2, 1)])
    assert collect_snapshot_entries(lambda: next(items), lambda: next(items, None), lambda: 5) is None
    items = iter([(1, 0), (2, 1)])
    assert collect_snapshot_entries(lambda: next(items), lambda: next(items, None), lambda: 18) == [(1, 0), (2, 1)]
