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
from tests.qualification.dist_scale_x.wl07_monitoring import (
    combined_rss_bytes,
    descendant_pids,
    process_tree_rss_bytes,
    rss_bytes,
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


def test_wl6_counts_injected_faults_not_dispatcher_retries() -> None:
    """The dispatcher retry hook also fires for lock conflicts, so only the handler's own injection is a fault."""
    import ast

    source = Path(__file__).resolve().parents[3] / "testing_support" / "dist_scale_x_p3_wl6_celery_app.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

    def _bumped(function: ast.FunctionDef) -> set[str]:
        keys: set[str] = set()
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_bump_metric" and len(node.args) == 2:
                arg = node.args[1]
                keys.add(arg.id if isinstance(arg, ast.Name) else getattr(arg, "value", "?"))
        return keys

    assert "INJECTED_FAULTS_METRIC" not in _bumped(functions["on_retry_scheduled"])
    handler = next(
        node
        for node in functions.values()
        if "RetryableHandlerError" in ast.dump(node) and node.name != "on_retry_scheduled"
    )
    assert "INJECTED_FAULTS_METRIC" in _bumped(handler)
    metric = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "read_metric")
    assert "None" in ast.unparse(metric), "a missing metric must read as None, not 0"
