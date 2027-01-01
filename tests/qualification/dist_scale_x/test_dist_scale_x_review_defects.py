# © Artur Czarnecki. All rights reserved.

"""Regression gates for the DIST-SCALE-X independent review findings (no physical backends)."""

from __future__ import annotations

import ast
import json
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.qualification.dist_scale_x import _p2_support, _p6_support
from tests.qualification.dist_scale_x.evidence_manifest import (
    DistScaleXManifestInvalidError,
    load_and_validate_manifest_file,
    manifest_path_for_run,
)
from tests.qualification.dist_scale_x.evidence_schema import (
    CorrectnessInvariantViolation,
    DistScaleXMetricsSnapshot,
    EvidenceDisposition,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


@pytest.fixture
def physical_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake the detected servers and tree state that a physical-phase manifest write requires."""
    monkeypatch.setattr(_p2_support, "detect_pg_server_version", lambda dsn=None: "16.6")
    monkeypatch.setattr(_p2_support, "detect_rabbitmq_server_version", lambda: "3.13.7")
    monkeypatch.setattr(_p2_support, "detect_tree_changes", lambda repo_root=None: ())


@pytest.fixture
def p6_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, physical_environment: None) -> Path:
    """Synthetic manifests never reach the repository proof root."""
    monkeypatch.setattr(_p6_support, "_REPO_ROOT", tmp_path)
    return tmp_path


def _p6_manifest(run_id: str, *, record_topology: str, manifest_topology: str) -> Path:
    record = _p6_support.p6_record(
        record_id=f"{run_id}-r",
        workload_id="WL-7",
        dimension_ids=("N",),
        duration_seconds=1.0,
        topology_description=record_topology,
        fault_description="gate probe",
    )
    return _p6_support.write_p6_manifest(
        run_id=run_id,
        topology_description=manifest_topology,
        records=(record,),
    )


def test_p6_record_binds_p6_environment_and_validates(p6_root: Path) -> None:
    path = _p6_manifest(f"gate-p6-{uuid.uuid4().hex[:8]}", record_topology="t", manifest_topology="t")
    assert path.is_relative_to(p6_root)
    assert load_and_validate_manifest_file(path) == ()


def test_writer_refuses_manifest_that_the_validator_rejects(p6_root: Path) -> None:
    run_id = f"gate-bad-{uuid.uuid4().hex[:8]}"
    with pytest.raises(DistScaleXManifestInvalidError, match="topology_description"):
        _p6_manifest(run_id, record_topology="a", manifest_topology="b")
    assert not manifest_path_for_run(p6_root, run_id).exists()


def test_chaos_matrix_manifest_validates_with_measured_duration(
    monkeypatch: pytest.MonkeyPatch,
    p6_root: Path,
) -> None:
    from tests.qualification.dist_scale_x import p4_physical_faults, p6_chaos_matrix

    written: list[Path] = []

    def _capture(**kwargs: object) -> Path:
        path = _p6_support.write_p6_manifest(**kwargs)  # type: ignore[arg-type]
        written.append(path)
        return path

    monkeypatch.setattr(p6_chaos_matrix, "require_p5_infra", lambda: None)
    monkeypatch.setattr(p6_chaos_matrix, "write_p6_manifest", _capture)
    monkeypatch.setattr(
        p4_physical_faults,
        "test_p4_f_event_injected_append_outage_fail_closed",
        lambda: time.sleep(0.2),
    )
    p6_chaos_matrix.test_p6_n_chaos_matrix_delegate("N-05", "event_store_deny")

    assert written[0].is_relative_to(p6_root)
    assert load_and_validate_manifest_file(written[0]) == ()
    record = json.loads(written[0].read_text(encoding="utf-8"))["records"][0]
    assert record["duration_seconds"] >= 0.15
    assert record["duration_seconds"] != 1.0


def test_rss_and_handles_are_measured_without_a_new_dependency() -> None:
    from tests.qualification.dist_scale_x.wl07_monitoring import process_handles, rss_bytes

    assert rss_bytes() > 1_000_000
    assert process_handles() > 0


def test_latency_windows_use_every_operation_not_one_sample() -> None:
    from tests.qualification.dist_scale_x.wl07_monitoring import LatencyWindows

    windows = LatencyWindows(window_seconds=900.0, started_at=0.0)
    for index in range(1000):
        windows.add(now=index * 1.0, latency_ms=float(index % 100))
    windows.close()
    assert windows.sample_count == 1000
    assert windows.window_p95_ms == (94.0, 94.0)
    assert windows.overall_p95_ms() == 94.0


def test_wl07_mix_matches_locked_profile() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    slices = [profile.slice_for(index) for index in range(1000)]
    shares = {name: slices.count(name) / 10 for name in profile.MIX_PERCENT}
    assert shares == {"WL-1": 40, "WL-3": 20, "WL-4": 15, "WL-6": 15, "WL-5": 10}
    pairs = {(profile.slice_for(i), profile.tenant_for(i)) for i in range(1000)}
    assert len(pairs) == 5 * 3
    assert profile.WORKERS == 2
    assert profile.WL6_FAULT_PERCENT == 5


def _fake_run(**overrides: object):  # type: ignore[no-untyped-def]
    from tests.qualification.dist_scale_x import wl07_profile as profile

    clock = [0.0]

    def _sleep(seconds: float) -> None:
        clock[0] += seconds

    def _ok(op_index: int, tenant_id: str) -> profile.SliceOutcome:
        return profile.SliceOutcome(ok=True)

    arguments: dict[str, object] = {
        "executors": {name: _ok for name in profile.MIX_PERCENT},
        "negatives": {name: (lambda: True) for name in profile.GOVERNANCE_NEGATIVES},
        "queue_depth": lambda: 3,
        "rss": lambda: 100.0,
        "handles": lambda: 10,
        "duration_s": 80.0,  # below the 90 s queue spacing limit, so start-to-end can never exceed it
        "workers": 2,
        "wl6_faults": lambda: 3,
        "clock": lambda: clock[0],
        "sleep": _sleep,
    }
    arguments.update(overrides)
    return profile.run_wl07_soak(**arguments)  # type: ignore[arg-type]


def test_wl07_complete_run_is_pass_only_when_envelope_complete() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run()
    assert profile.profile_violations(result) == ()
    assert result.max_queue_depth == 3
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.PASS
    assert profile.disposition_for(result, envelope_complete=False) is EvidenceDisposition.NOT_RUN


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"workers": 1}, "workers"),
        ({"negatives": {}}, "governance negative"),
        ({"rss": lambda: None}, "rss"),
    ],
)
def test_wl07_reduced_profile_can_never_pass(overrides: dict[str, object], fragment: str) -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run(**overrides)
    violations = profile.profile_violations(result)
    assert any(fragment in v for v in violations), violations
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL


def test_wl07_single_workload_loop_can_never_pass() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    only_wl5 = {"WL-5": lambda op_index, tenant_id: profile.SliceOutcome(ok=True)}
    result = _fake_run(executors=only_wl5)
    assert any("WL-1" in v for v in profile.profile_violations(result))
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL


def test_wl07_correctness_violations_reach_the_record() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    def _lost(op_index: int, tenant_id: str) -> profile.SliceOutcome:
        return profile.SliceOutcome(ok=True, violations=(CorrectnessInvariantViolation.LOST_STATE,))

    executors = {name: _lost for name in profile.MIX_PERCENT}
    result = _fake_run(executors=executors, negatives={n: (lambda: False) for n in profile.GOVERNANCE_NEGATIVES})
    assert CorrectnessInvariantViolation.LOST_STATE in result.correctness_violations
    assert CorrectnessInvariantViolation.GOVERNANCE_BYPASS in result.correctness_violations
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL
    metrics = profile.metrics_for(result, envelope_complete=True, min_envelope_seconds=14400)
    assert isinstance(metrics, DistScaleXMetricsSnapshot)
    assert metrics.max_queue_depth == 3


def test_wl07_http_slice_and_governance_negative_run_on_loopback(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x.wl07_backends import HttpSlice

    with HttpSlice(tmp_path) as http:
        assert http.execute(1, "tenant-c").ok
        assert http.mse_denial_holds()


def test_wl07_queue_slices_run_on_the_product_queue() -> None:
    from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
    from testing_support.uca6c_process_restart_durable_document_store import (
        ProcessRestartQualificationDocumentStore,
    )
    from tests.qualification.dist_scale_x.wl07_backends import QueueSlices, build_queue_worker

    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    worker = build_queue_worker(store, task_name="gate.wl7", effects=[])
    stop = threading.Event()

    def _drain() -> None:
        while not stop.is_set():
            worker.drain_once()
            time.sleep(0.01)

    thread = threading.Thread(target=_drain, daemon=True)
    thread.start()
    try:
        slices = QueueSlices(queue, task_name="gate.wl7", timeout_s=20.0)
        first = slices.wl3(1, "tenant-a")
        second = slices.wl3(2, "tenant-a")
        plain = slices.wl1(3, "tenant-a")
        assert first.ok and second.ok and plain.ok
        assert second.violations == ()
        assert slices.cross_tenant_read_denied()
        assert slices.queue_depth(("tenant-a",)) == 0
    finally:
        stop.set()
        thread.join(timeout=10)


class _Result:
    def __init__(self, error: str | None) -> None:
        self.error = error


def test_pg_pause_scenario_counts_every_write_and_checks_recovery() -> None:
    from tests.qualification.dist_scale_x.p5_network_unavailable import run_pg_pause_scenario

    paused = threading.Event()

    def _execute(op_index: int) -> _Result:
        return _Result("down" if paused.is_set() else None)

    outcome = run_pg_pause_scenario(
        pause=paused.set,
        unpause=paused.clear,
        execute=_execute,
        writes=5,
        interval_s=0.01,
        pause_seconds=1.0,
    )
    assert outcome.attempted == 5
    assert outcome.errors == 5 and outcome.successes == 0
    assert outcome.writer_finished and outcome.recovered
    assert outcome.duration_seconds >= 0.05


def test_pg_pause_scenario_reports_not_recovered_when_the_post_unpause_write_fails() -> None:
    from tests.qualification.dist_scale_x.p5_network_unavailable import run_pg_pause_scenario

    outcome = run_pg_pause_scenario(
        pause=lambda: None,
        unpause=lambda: None,
        execute=lambda op_index: _Result("still down"),
        writes=3,
        interval_s=0.01,
        pause_seconds=1.0,
    )
    assert outcome.errors == 3 and outcome.successes == 0
    assert outcome.recovered is False


def test_rabbit_outage_scenario_runs_workload_during_the_outage() -> None:
    from tests.qualification.dist_scale_x.p5_network_unavailable import run_outage_workload

    down = threading.Event()

    def _publish() -> None:
        if down.is_set():
            raise ConnectionError("broker down")

    def _outage() -> None:
        down.set()
        time.sleep(0.2)
        down.clear()

    outcome = run_outage_workload(outage=_outage, publish=_publish, interval_s=0.01)
    assert outcome.attempts > 1
    assert outcome.errors > 0
    assert outcome.recovered
    assert outcome.max_attempt_seconds < 30.0


def test_admission_saturation_admits_exactly_the_limit() -> None:
    from tests.qualification.dist_scale_x.p5_resource_exhaustion import saturate_admission

    outcome = saturate_admission(limit=4, callers=32, rounds=3)
    assert outcome.admitted == 4 * 3
    assert outcome.rejected == 28 * 3
    assert outcome.max_concurrent == 4


def test_reuse_evidence_anchors_resolve_to_tests_at_their_sha() -> None:
    from tests.qualification.dist_scale_x.p5_j_evidence_contract import reuse_evidence_violations

    assert reuse_evidence_violations("e6020efc3f299afc9ff776fd8a1e4a4ac1ac913c", "wl_06_retry_storm::missing") != ()
    assert reuse_evidence_violations("0" * 40, "wl_06_retry_storm::missing") != ()


def test_batch_with_skipped_targets_is_not_a_pass(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x.selection import run_selection_batch

    passing = tmp_path / "test_gate_passing.py"
    passing.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    skipping = tmp_path / "test_gate_skipping.py"
    skipping.write_text("import pytest\n\ndef test_no():\n    pytest.skip('no infra')\n", encoding="utf-8")
    argv = (f"--rootdir={tmp_path}", f"--confcutdir={tmp_path}")

    assert run_selection_batch((str(passing),), argv=argv) is None
    with pytest.raises(pytest.skip.Exception, match="NOT RUN"):
        run_selection_batch((str(passing), str(skipping)), argv=argv)


def test_wl07_run_without_concurrency_can_never_pass() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    result = _fake_run(drivers=1, hot_key_burst=1)
    violations = profile.profile_violations(result)
    assert any("driver concurrency" in v for v in violations), violations
    assert any("hot-key" in v for v in violations), violations
    assert profile.disposition_for(result, envelope_complete=True) is EvidenceDisposition.FAIL


def test_wl07_drives_slices_and_hot_key_submissions_concurrently() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    lock = threading.Lock()
    in_flight: dict[str, int] = {}
    peak = {"all": 0, "hot": 0}

    def _tracked(name: str):  # type: ignore[no-untyped-def]
        def _execute(op_index: int, tenant_id: str) -> profile.SliceOutcome:
            key = f"{name}:{tenant_id}"
            with lock:
                in_flight[key] = in_flight.get(key, 0) + 1
                peak["all"] = max(peak["all"], sum(in_flight.values()))
                if name == "WL-3":
                    peak["hot"] = max(peak["hot"], in_flight[key])
            time.sleep(0.01)
            with lock:
                in_flight[key] -= 1
            return profile.SliceOutcome(ok=True)

        return _execute

    result = _fake_run(executors={name: _tracked(name) for name in profile.MIX_PERCENT})
    assert peak["all"] >= 2 and peak["hot"] >= 2, peak
    assert profile.profile_violations(result) == ()


def test_wl07_queue_depth_is_sampled_while_every_driver_is_blocked() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    sampled = threading.Event()
    calls: list[int] = []
    released: list[bool] = []

    def _depth() -> int:
        calls.append(1)
        if len(calls) >= 2:  # the first call is the start sample
            sampled.set()
        return len(calls)

    def _blocked(op_index: int, tenant_id: str) -> profile.SliceOutcome:
        released.append(sampled.wait(timeout=2.0))
        return profile.SliceOutcome(ok=True)

    _fake_run(
        executors={name: _blocked for name in profile.MIX_PERCENT},
        queue_depth=_depth,
        queue_every_s=0.01,
        duration_s=0.1,
        pause_s=0.01,
        clock=time.monotonic,
        sleep=time.sleep,
    )
    assert released and all(released)


@contextmanager
def _drained_queue(task_name: str):  # type: ignore[no-untyped-def]
    from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
    from testing_support.uca6c_process_restart_durable_document_store import (
        ProcessRestartQualificationDocumentStore,
    )
    from tests.qualification.dist_scale_x.wl07_backends import build_queue_worker

    store = ProcessRestartQualificationDocumentStore()
    worker = build_queue_worker(store, task_name=task_name, effects=[])
    stop = threading.Event()

    def _drain() -> None:
        while not stop.is_set():
            worker.drain_once()
            time.sleep(0.01)

    thread = threading.Thread(target=_drain, daemon=True)
    thread.start()
    try:
        yield DocumentStoreTaskQueue(store)
    finally:
        stop.set()
        thread.join(timeout=10)


def test_wl07_concurrent_hot_key_submissions_yield_one_task() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile
    from tests.qualification.dist_scale_x.wl07_backends import QueueSlices

    with _drained_queue("gate.wl7.hot") as queue:
        slices = QueueSlices(queue, task_name="gate.wl7.hot", timeout_s=20.0)
        executors = {name: lambda i, t: profile.SliceOutcome(ok=True) for name in profile.MIX_PERCENT}
        executors["WL-3"] = slices.wl3
        result = _fake_run(executors=executors, duration_s=1.0)
    assert result.errors == 0, result.first_errors
    assert result.correctness_violations == ()
    assert result.max_hot_key_in_flight >= 2


def test_pending_task_count_is_not_capped_at_500() -> None:
    from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
    from intergrax.queueing.contracts.task_queue import TaskRequest
    from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
    from tests.qualification.dist_scale_x.p2_task_load import pending_task_count

    queue = DocumentStoreTaskQueue(InMemoryDocumentStore())
    for index in range(1200):
        queue.enqueue(
            TaskRequest(
                tenant_id="tenant-a",
                run_id=f"depth-{index}",
                task_name="gate.depth",
                payload=b"x",
                idempotency_key=f"depth-key-{index}",
            ),
        )
    assert pending_task_count(queue, "tenant-a") == 1200
    assert pending_task_count(queue, "tenant-b") == 0


@pytest.mark.usefixtures("physical_environment")
def test_p4_crash_manifest_validates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x import _p4_support

    monkeypatch.setattr(_p4_support, "_REPO_ROOT", tmp_path)
    path = _p4_support.write_p4_crash_manifest(
        dimension_id="G",
        label="gate probe",
        topology="P4 gate probe",
        duration_seconds=1.5,
    )
    assert path.is_relative_to(tmp_path)
    assert load_and_validate_manifest_file(path) == ()


@pytest.mark.usefixtures("physical_environment")
def test_wl05_manifest_binds_one_topology(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x import _p4_support
    from tests.qualification.dist_scale_x.wl_05_persistence_heavy import write_wl5_manifest

    monkeypatch.setattr(_p4_support, "_REPO_ROOT", tmp_path)
    path = write_wl5_manifest(
        run_id=f"gate-wl05-{uuid.uuid4().hex[:8]}",
        schema="gate_schema",
        worker_pids=[1, 2],
        session_name="gate-session",
        metrics=DistScaleXMetricsSnapshot(),
        correctness_violations=(),
    )
    assert path.is_relative_to(tmp_path)
    assert load_and_validate_manifest_file(path) == ()


_MANIFEST_WRITE = re.compile(r"write_\w*manifest")
# Both derive the record disposition from the checked values (FAIL on any violation) before writing.
_DISPOSITION_DERIVED = {
    # (file, test): (function that must contain the derivation, marker)
    ("wl_05_persistence_heavy.py", "test_wl05_persistence_heavy_baseline"): (
        "write_wl5_manifest",
        "EvidenceDisposition.FAIL",
    ),
    ("wl_07_soak_mixed_load.py", "test_p6_wl07_mixed_soak_stability"): (
        "test_p6_wl07_mixed_soak_stability",
        "disposition_for(",
    ),
    # writes a synthetic manifest to tmp_path and validates the written file itself
    ("test_dist_scale_x_l2_evidence_contract_gates.py", "test_l2_manifest_roundtrip_under_tmp_proof_layout"): (
        "test_l2_manifest_roundtrip_under_tmp_proof_layout",
        "load_and_validate_manifest_file(path)",
    ),
}


def _called_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else ""


def _is_check(node: ast.AST) -> bool:
    """An assert, a raise, pytest.fail or a call to an assert_* helper."""
    if isinstance(node, ast.Assert | ast.Raise):
        return True
    if isinstance(node, ast.Call):
        name = _called_name(node)
        return name == "fail" or name.lstrip("_").startswith("assert")
    return False


def _assertions_after_manifest_write(path: Path) -> list[tuple[str, int, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[str, int, int]] = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        nodes = [n for n in ast.walk(function) if hasattr(n, "lineno")]
        writes = [n.lineno for n in nodes if isinstance(n, ast.Call) and _MANIFEST_WRITE.fullmatch(_called_name(n))]
        if not writes:
            continue
        first_write = min(writes)
        for node in nodes:
            if node.lineno <= first_write or not _is_check(node):
                continue
            if isinstance(node, ast.Assert) and re.search(
                r"\.(exists|is_file)\(\)|manifest_path", ast.unparse(node.test)
            ):
                continue  # checks the written file, not the run
            found.append((function.name, first_write, node.lineno))
    return found


def _function_source(path: Path, name: str) -> str:
    source = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name:
            return ast.get_source_segment(source, node) or ""
    return ""


def _ordering_offenders(path: Path) -> list[str]:
    offenders: list[str] = []
    for function, write_line, assert_line in _assertions_after_manifest_write(path):
        derived = _DISPOSITION_DERIVED.get((path.name, function))
        if derived and derived[1] in _function_source(path, derived[0]):
            continue
        offenders.append(f"{path.name}:{function} writes at {write_line}, asserts at {assert_line}")
    return offenders


def test_no_manifest_is_written_before_the_assertions_it_states() -> None:
    root = Path(__file__).resolve().parent
    offenders: list[str] = []
    for path in sorted(root.glob("*.py")):
        if path.name != Path(__file__).name:
            offenders.extend(_ordering_offenders(path))
    assert offenders == []


def test_manifest_gate_detects_a_write_before_an_assert(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(
        "def test_bad():\n    write_p3_manifest()\n    assert ok\n\n"
        "def test_good():\n    assert ok\n    write_p3_manifest()\n",
        encoding="utf-8",
    )
    assert [name for name, _, _ in _assertions_after_manifest_write(sample)] == ["test_bad"]


def test_p5_j_history_check_is_not_run_when_history_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.qualification.dist_scale_x import p5_j_evidence_contract as contract

    monkeypatch.setattr(contract, "history_available", lambda sha: False)
    with pytest.raises(pytest.skip.Exception, match="NOT RUN"):
        contract.test_p5_j_reuse_contract_registered("J-01_competing_writers")


def test_wl07_metrics_pin_the_envelope_keys_the_locked_records_name() -> None:
    from tests.qualification.dist_scale_x import wl07_profile as profile

    complete = profile.metrics_for(_fake_run(), envelope_complete=True, min_envelope_seconds=3600)
    assert complete.extra["soak_complete_envelope"] == 1.0
    assert complete.extra["min_envelope_seconds"] == 3600.0
    short = profile.metrics_for(_fake_run(), envelope_complete=False, min_envelope_seconds=14400)
    assert short.extra["soak_complete_envelope"] == 0.0
    assert short.extra["min_envelope_seconds"] == 14400.0
    # a complete envelope that is not a PASS (here: one worker) never claims completeness
    failed = profile.metrics_for(_fake_run(workers=1), envelope_complete=True, min_envelope_seconds=14400)
    assert failed.extra["soak_complete_envelope"] == 0.0
    # an 80 s run claimed complete under the 1 h profile is a FAIL, so it never reports a complete envelope
    short_under_1h = profile.metrics_for(
        _fake_run(),
        envelope_complete=True,
        min_envelope_seconds=3600,
        envelope_profile=profile.ENVELOPE_PROFILE_1H,
    )
    assert short_under_1h.extra["soak_complete_envelope"] == 0.0


def _binds_constant(node: ast.AST) -> bool:
    """True when a condition can be decided without reading any run value."""
    if isinstance(node, ast.BoolOp):
        return any(isinstance(v, ast.Constant) or _binds_constant(v) for v in node.values)
    reads_run_value = any(isinstance(n, ast.Name | ast.Attribute | ast.Call | ast.Subscript) for n in ast.walk(node))
    return not reads_run_value


def _is_disposition_constant(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "EvidenceDisposition"
        and node.attr in {"PASS", "FAIL"}
    )


def _is_derived_disposition(node: ast.AST, bindings: dict[str, list[ast.AST | None]], seen: frozenset[str]) -> bool:
    """A disposition is derived when it is a ``disposition_for(...)`` call, or a PASS/FAIL choice made by a condition
    that reads a run value, or a name every binding of which is derived. Anything else (a constant, a subscript or
    tuple that discards the computed value, a condition that is constant) is not."""
    if isinstance(node, ast.Call):
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        return name == "disposition_for" and bool(node.args or node.keywords)
    if isinstance(node, ast.IfExp):
        branches = (node.body, node.orelse)
        return (
            all(_is_disposition_constant(b) for b in branches)
            and {b.attr for b in branches if isinstance(b, ast.Attribute)} == {"PASS", "FAIL"}
            and not _binds_constant(node.test)
        )
    if isinstance(node, ast.Name):
        values = bindings.get(node.id)
        if not values or node.id in seen:
            return False
        return all(v is not None and _is_derived_disposition(v, bindings, seen | {node.id}) for v in values)
    return False


def _disposition_flows_from_marker(path: Path, function_name: str, marker: str) -> bool:
    """True when every ``disposition=`` argument written by ``function_name`` is derived from the run and the
    derivation contains ``marker``; at least one such argument must exist."""
    source = path.read_text(encoding="utf-8")
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef) or function.name != function_name:
            continue
        bindings: dict[str, list[ast.AST | None]] = {}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            simple = isinstance(target, ast.Name)
                            bindings.setdefault(name.id, []).append(node.value if simple else None)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                bindings.setdefault(node.target.id, []).append(node.value)
            elif isinstance(node, ast.AugAssign | ast.NamedExpr) and isinstance(node.target, ast.Name):
                bindings.setdefault(node.target.id, []).append(None)
            elif isinstance(node, ast.For | ast.comprehension):
                for name in ast.walk(node.target):
                    if isinstance(name, ast.Name):
                        bindings.setdefault(name.id, []).append(None)
        values = [n.value for n in ast.walk(function) if isinstance(n, ast.keyword) and n.arg == "disposition"]
        if not values:
            return False

        def _resolved(value: ast.AST) -> str:
            if isinstance(value, ast.Name):
                return " ".join(ast.unparse(v) for v in bindings.get(value.id, []) if v is not None)
            return ast.unparse(value)

        return all(_is_derived_disposition(v, bindings, frozenset()) and marker in _resolved(v) for v in values)
    return False


def test_disposition_exempted_files_pass_a_derived_disposition_to_the_manifest() -> None:
    """The exemption is only sound while the written disposition is computed from the checked values."""
    root = Path(__file__).resolve().parent
    for (file_name, _test), (function, marker) in _DISPOSITION_DERIVED.items():
        if marker not in {"EvidenceDisposition.FAIL", "disposition_for("}:
            continue  # the roundtrip entry validates the written file itself
        assert _disposition_flows_from_marker(root / file_name, function, marker), (file_name, function)


def test_disposition_flow_check_rejects_a_constant_disposition(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(
        "def derived(r):\n    d = disposition_for(r)\n    write(disposition=d)\n\n"
        "def constant(r):\n    d = disposition_for(r)\n    write(disposition=EvidenceDisposition.PASS)\n",
        encoding="utf-8",
    )
    assert _disposition_flows_from_marker(sample, "derived", "disposition_for(")
    assert not _disposition_flows_from_marker(sample, "constant", "disposition_for(")


@pytest.mark.parametrize(
    "body",
    [
        "write(disposition=EvidenceDisposition.FAIL if False else EvidenceDisposition.PASS)",  # N4d
        "d = (disposition_for(r), EvidenceDisposition.PASS)[1]\n    write(disposition=d)",  # N4e
        "write(disposition=(disposition_for(r), EvidenceDisposition.PASS)[1])",
        "write(disposition=EvidenceDisposition.FAIL if r or True else EvidenceDisposition.PASS)",
        "write(disposition=EvidenceDisposition.FAIL if not False else EvidenceDisposition.PASS)",
        "d = disposition_for(r)\n    d = EvidenceDisposition.PASS\n    write(disposition=d)",
        "d = disposition_for(r)\n    write(disposition=d)\n    other(disposition=EvidenceDisposition.PASS)",
        "write(disposition=disposition_for())",
    ],
)
def test_disposition_flow_check_rejects_a_disposition_that_is_not_really_derived(tmp_path: Path, body: str) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(f"def writer(r):\n    {body}\n", encoding="utf-8")
    assert not _disposition_flows_from_marker(sample, "writer", "disposition_for(")
    assert not _disposition_flows_from_marker(sample, "writer", "EvidenceDisposition.FAIL")


def test_disposition_flow_check_accepts_the_real_derivations(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(
        "def fail_choice(r):\n"
        "    write(disposition=EvidenceDisposition.FAIL if r.violations else EvidenceDisposition.PASS)\n"
        "def named(r):\n    d = disposition_for(r, envelope_complete=True)\n    write(disposition=d)\n",
        encoding="utf-8",
    )
    assert _disposition_flows_from_marker(sample, "fail_choice", "EvidenceDisposition.FAIL")
    assert _disposition_flows_from_marker(sample, "named", "disposition_for(")


def test_wl6_duplicate_effect_is_observable_and_counted(tmp_path: Path) -> None:
    from testing_support import dist_scale_x_wl6_state as state

    db = tmp_path / "state.db"
    assert state.read_wl6_celery_metrics(db)[state.DUPLICATE_EFFECTS_METRIC] == 0
    assert state.record_effect(db, "id-a") is True
    assert state.record_effect(db, "id-b") is True
    assert state.read_wl6_celery_metrics(db)[state.DUPLICATE_EFFECTS_METRIC] == 0
    assert state.record_effect(db, "id-a") is False
    assert state.record_effect(db, "id-a") is False
    metrics = state.read_wl6_celery_metrics(db)
    assert metrics[state.DUPLICATE_EFFECTS_METRIC] == 2
    assert metrics["semantic_effects"] == 2


def _storm_metrics(**overrides: int) -> dict[str, int]:
    base = {"physical_attempts": 80, "dispatcher_retries": 9, "semantic_effects": 60, "duplicate_effects": 0}
    return {**base, **overrides}


def test_wl6_broker_storm_fails_on_a_duplicate_effect() -> None:
    from tests.qualification.dist_scale_x._p3_storm_check import check_wl6_storm_metrics

    counts = check_wl6_storm_metrics(_storm_metrics(), 60)
    assert counts.duplicate_effects == 0 and counts.effects == 60 and counts.physical == 80
    with pytest.raises(AssertionError, match="2 duplicate semantic effect"):
        check_wl6_storm_metrics(_storm_metrics(duplicate_effects=2), 60)


def test_wl6_storm_check_returns_the_duplicate_count_it_read() -> None:
    from tests.qualification.dist_scale_x._p3_storm_check import check_wl6_storm_metrics

    # a metric read of 0 must not be a hard-coded 0: a different count reaches the caller or the check fails
    counts = check_wl6_storm_metrics(_storm_metrics(), 60)
    assert counts.duplicate_effects == _storm_metrics()["duplicate_effects"]
    with pytest.raises(AssertionError):
        check_wl6_storm_metrics(_storm_metrics(duplicate_effects=1), 60)


@pytest.mark.parametrize(
    "overrides",
    [{"semantic_effects": 59}, {"physical_attempts": 59}, {"dispatcher_retries": 0}, {"physical_attempts": 3000}],
)
def test_wl6_storm_check_fails_on_each_other_invariant(overrides: dict[str, int]) -> None:
    from tests.qualification.dist_scale_x._p3_storm_check import check_wl6_storm_metrics

    with pytest.raises(AssertionError):
        check_wl6_storm_metrics(_storm_metrics(**overrides), 60)


def test_wl6_storm_uses_the_check_and_writes_its_duplicate_count() -> None:
    source = (Path(__file__).resolve().parent / "wl_06_rabbit_broker_storm.py").read_text(encoding="utf-8")
    assert "check_wl6_storm_metrics(metrics, logical_submissions)" in source
    assert '"duplicate_effects": float(duplicate_effects)' in source
    assert "duplicate_effects = counts.duplicate_effects" in source


def test_p3_rabbit_worker_fault_selection_is_stable_across_processes() -> None:
    import os
    import subprocess
    import sys

    code = (
        "from tests.qualification.dist_scale_x import p3_rabbit_multiprocess_worker as w;"
        "print(','.join(str(int(w._transient_fault(f'id-{n}'))) for n in range(200)))"
    )
    repo_root = Path(__file__).resolve().parents[3]

    def _run(seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=repo_root, env=env, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    first = _run("1")
    assert first == _run("2")
    assert 10 <= first.count("1") <= 80


def test_p3_rabbit_worker_counts_a_duplicate_effect_and_returns_false(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x import p3_rabbit_multiprocess_worker as worker

    db = tmp_path / "state.db"
    assert worker._record_effect_once(db, "id-a") is True
    assert worker._record_effect_once(db, "id-b") is True
    assert worker.read_wl6_metrics(db)["duplicate_effects"] == 0
    assert worker._record_effect_once(db, "id-a") is False
    assert worker._record_effect_once(db, "id-a") is False
    metrics = worker.read_wl6_metrics(db)
    assert metrics["duplicate_effects"] == 2
    assert metrics["semantic_effects"] == 2


def test_p3_rabbit_worker_handler_uses_the_effect_result() -> None:
    source = (Path(__file__).resolve().parent / "p3_rabbit_multiprocess_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    discarded = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and _called_name(node.value) == "_record_effect_once"
    ]
    assert discarded == []


def test_wl6_fault_selection_is_stable_across_processes() -> None:
    import os
    import subprocess
    import sys

    from testing_support import dist_scale_x_wl6_state as state

    code = (
        "from testing_support import dist_scale_x_wl6_state as s;"
        "print(','.join(str(int(s.fault_selected(f'id-{n}', 20))) for n in range(200)))"
    )
    repo_root = Path(__file__).resolve().parents[3]

    def _run(seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=repo_root, env=env, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    first, second = _run("1"), _run("2")
    assert first == second
    here = ",".join(str(int(state.fault_selected(f"id-{n}", 20))) for n in range(200))
    assert here == first
    selected = first.count("1")
    assert 10 <= selected <= 80  # roughly the 20% rate over 200 ids


def test_ordering_gate_exemption_is_scoped_to_the_function_body(tmp_path: Path) -> None:
    sample = tmp_path / "wl_05_persistence_heavy.py"
    sample.write_text(
        "def helper():\n    return EvidenceDisposition.FAIL\n\n"
        "def test_wl05_persistence_heavy_baseline():\n    write_p4_manifest()\n    assert ok\n",
        encoding="utf-8",
    )
    assert _ordering_offenders(sample) != []


def test_actual_environment_label_is_part_of_the_environment_definition() -> None:
    """A run outside the locked Docker profile must say so in every record built from the lock label."""
    import subprocess
    import sys

    code = (
        "from tests.qualification.dist_scale_x import _p2_support as p;"
        "from tests.qualification.dist_scale_x._p6_support import P6_ENV_DEFINITION as e;"
        "print(p.LOCK_ENV_DEFINITION);print(e)"
    )
    repo_root = Path(__file__).resolve().parents[3]

    def _run(label: str | None) -> list[str]:
        import os

        env = {k: v for k, v in os.environ.items() if k != "DIST_SCALE_X_ACTUAL_ENV_LABEL"}
        if label is not None:
            env["DIST_SCALE_X_ACTUAL_ENV_LABEL"] = label
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=repo_root, env=env, capture_output=True, text=True, check=True
        )
        return out.stdout.strip().splitlines()

    locked = _run(None)
    assert "out of locked profile" not in locked[0]
    # without a label the manifest never silently claims the locked profile: it says the environment is undeclared
    assert "ACTUAL RUN ENVIRONMENT NOT DECLARED" in locked[0]
    assert locked[1].startswith(locked[0])
    labelled = _run("native PostgreSQL 17.6 on Windows")
    assert labelled[0].endswith("out of locked profile): native PostgreSQL 17.6 on Windows")
    assert labelled[1].startswith(labelled[0])


def _environment_manifest(environment: str) -> Any:
    run_id = "e2-probe"
    record = _p6_support.p6_record(
        record_id=f"{run_id}-r",
        workload_id="WL-7",
        dimension_ids=("N",),
        duration_seconds=1.0,
        topology_description="e2 probe",
        fault_description="gate probe",
    )
    from dataclasses import replace

    manifest = _p6_manifest_object(run_id, record)
    records = (replace(record, environment_definition=environment),)
    # a metadata phase: these gates are about the environment label alone, not a physical run
    return replace(manifest, environment_definition=environment, records=records, qualification_phase="P1")


def _p6_manifest_object(run_id: str, record: Any) -> Any:
    from tests.qualification.dist_scale_x.evidence_manifest import (
        DistScaleXEvidenceManifest,
        catalog_integrity_digest,
    )

    return DistScaleXEvidenceManifest(
        schema_version=1,
        run_id=run_id,
        code_sha=record.code_sha,
        catalog_integrity_sha256=catalog_integrity_digest(),
        environment_definition=_p6_support.P6_ENV_DEFINITION,
        topology_description="e2 probe",
        qualification_phase="P6",
        records=(record,),
    )


def test_manifest_writer_refuses_a_locked_profile_label_on_a_different_server(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x import evidence_manifest as em
    from tests.qualification.dist_scale_x._p2_support import LOCK_ENV_DEFINITION

    undeclared = _environment_manifest(LOCK_ENV_DEFINITION)
    assert em.LOCKED_PROFILE_ENV_MARKER in undeclared.environment_definition
    with pytest.raises(em.DistScaleXManifestInvalidError, match=r"detected server is 17\.6"):
        em.write_manifest(tmp_path, undeclared, detected_server_version="17.6")
    assert not (tmp_path / ".tmp").exists()
    # the locked server, or a server that cannot be read, does not block the write
    assert em.write_manifest(tmp_path, undeclared, detected_server_version="16.6").is_file()
    assert em.write_manifest(tmp_path, undeclared, detected_server_version="16.6 (Debian 16.6-1)").is_file()
    assert em.write_manifest(tmp_path, undeclared, detected_server_version=None).is_file()
    # 16.60 or 16.61 is not 16.6
    with pytest.raises(em.DistScaleXManifestInvalidError):
        em.write_manifest(tmp_path, undeclared, detected_server_version="16.61")


def test_manifest_writer_refuses_a_locked_claim_when_the_version_was_not_detected(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x import evidence_manifest as em
    from tests.qualification.dist_scale_x._p2_support import _LOCK_ENV_BASE

    claim = _environment_manifest(_LOCK_ENV_BASE)  # names the locked profile, says nothing about detection
    assert em.LOCKED_PROFILE_ENV_MARKER in claim.environment_definition
    assert em.UNDETECTED_ENV_LABEL not in claim.environment_definition
    with pytest.raises(em.DistScaleXManifestInvalidError, match="version was not detected"):
        em.write_manifest(tmp_path, claim, detected_server_version=None)
    # the refusal text carries no connection detail
    violations = em.environment_claim_violations(claim.environment_definition, None)
    assert violations and all("postgresql://" not in v and "password" not in v.lower() for v in violations)
    # a detected 16.6 server verifies the claim
    assert em.write_manifest(tmp_path, claim, detected_server_version="16.6").is_file()


def test_manifest_writer_accepts_an_explicit_undetected_label_and_the_manifest_carries_it(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x import evidence_manifest as em
    from tests.qualification.dist_scale_x._p2_support import _LOCK_ENV_BASE, LOCK_ENV_DEFINITION

    labelled = _environment_manifest(f"{_LOCK_ENV_BASE}; PostgreSQL server version {em.UNDETECTED_ENV_LABEL}")
    path = em.write_manifest(tmp_path, labelled, detected_server_version=None)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert em.UNDETECTED_ENV_LABEL in payload["environment_definition"]
    assert em.UNDETECTED_ENV_LABEL in payload["records"][0]["environment_definition"]
    # the label does not hide a server that was detected to be another version
    with pytest.raises(em.DistScaleXManifestInvalidError, match=r"detected server is 17\.6"):
        em.write_manifest(tmp_path, labelled, detected_server_version="17.6")
    # the default definition every writer uses says it openly, so an undetectable scenario stays writable
    assert em.UNDETECTED_ENV_LABEL in LOCK_ENV_DEFINITION
    assert em.environment_claim_violations(LOCK_ENV_DEFINITION, None) == ()


def test_manifest_writer_accepts_an_honest_out_of_profile_label_on_a_different_server(tmp_path: Path) -> None:
    from tests.qualification.dist_scale_x import evidence_manifest as em

    labelled = _environment_manifest(
        f"{_p6_support.LOCK_ENV_DEFINITION.split('; ACTUAL RUN')[0]}; ACTUAL RUN ENVIRONMENT "
        "(out of locked profile): native PostgreSQL 17.6 on Windows"
    )
    assert em.write_manifest(tmp_path, labelled, detected_server_version="17.6").is_file()


def test_manifest_writer_detects_the_server_version_instead_of_trusting_the_declaration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.qualification.dist_scale_x import _p2_support
    from tests.qualification.dist_scale_x import evidence_manifest as em

    monkeypatch.setattr(_p2_support, "detect_pg_server_version", lambda dsn=None: "17.6")
    with pytest.raises(em.DistScaleXManifestInvalidError, match="17.6"):
        em.write_manifest(tmp_path, _environment_manifest(_p2_support.LOCK_ENV_DEFINITION))


def test_server_version_detection_needs_a_dsn_and_never_connects_without_one(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.qualification.dist_scale_x import _p2_support

    monkeypatch.delenv(_p2_support.P2_POSTGRES_DSN_ENV, raising=False)
    assert _p2_support.detect_pg_server_version() is None


def test_p3_hot_pattern_share_in_envelope_for_every_prefix_and_cold_tenants_all_served() -> None:
    from tests.qualification.dist_scale_x.p3_task_load import (
        P3_HOT_DENOMINATOR,
        P3_HOT_NUMERATOR,
        P3_HOT_SHARE_TARGET,
        P3_HOT_SHARE_TOLERANCE,
        p3_cold_tenant,
        p3_use_hot_bucket,
    )

    def old_pattern(tick: int) -> bool:
        return (tick % P3_HOT_DENOMINATOR) < P3_HOT_NUMERATOR

    def outside(pattern, n: int) -> bool:
        share = sum(1 for t in range(1, n + 1) if pattern(t)) / n
        return abs(share - P3_HOT_SHARE_TARGET) > P3_HOT_SHARE_TOLERANCE

    sizes = range(30, 2001)
    assert [n for n in sizes if outside(p3_use_hot_bucket, n)] == []
    # The block pattern left the envelope for these sizes whatever the product does.
    assert [n for n in sizes if outside(old_pattern, n)] == [30, 31, 32, 33, 34, 35, 36, 37, 55, 56]
    for period in range(100):
        hot = sum(1 for t in range(period * 20 + 1, period * 20 + 21) if p3_use_hot_bucket(t))
        assert hot == P3_HOT_NUMERATOR
    cold = ["cold-a", "cold-b"]
    for n in (30, 31, 55, 2000):
        served = {p3_cold_tenant(cold, i) for i in range(sum(1 for t in range(1, n + 1) if not p3_use_hot_bucket(t)))}
        assert served == set(cold)


_J_ANCHOR_MODULE = "wl_99_synthetic"
_J_ANCHOR_PATH = f"tests/qualification/dist_scale_x/{_J_ANCHOR_MODULE}.py"


def _git(repo: Path, *args: str) -> str:
    import subprocess

    done = subprocess.run(
        [
            "git",
            "-c",
            "user.name=p23",
            "-c",
            "user.email=p23@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return done.stdout.strip()


def _commit_anchor_file(repo: Path, source: str, message: str) -> str:
    target = repo / _J_ANCHOR_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8", newline="\n")
    _git(repo, "add", _J_ANCHOR_PATH)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def j_repo(tmp_path: Path) -> Path:
    """A throwaway repository: the production contract is pointed at it, never at the real history."""
    repo = tmp_path / "j_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    return repo


def test_p5_j_reuse_rejects_a_sha_that_is_not_an_ancestor_of_head(j_repo: Path) -> None:
    from tests.qualification.dist_scale_x.p5_j_evidence_contract import reuse_evidence_violations

    anchor = f"{_J_ANCHOR_MODULE}::test_cited"
    base = _commit_anchor_file(j_repo, "def test_cited():\n    pass\n", "base")
    _git(j_repo, "switch", "-q", "-c", "side")
    side = _commit_anchor_file(j_repo, "def test_cited():\n    pass\n\n\ndef test_other():\n    pass\n", "side")
    _git(j_repo, "switch", "-q", "-")
    _commit_anchor_file(j_repo, "def test_cited():\n    pass\n\n\ndef test_head_only():\n    pass\n", "head")

    # the side commit is a real commit that holds the cited function, but HEAD does not descend from it
    assert _git(j_repo, "cat-file", "-t", side) == "commit"
    assert reuse_evidence_violations(side, anchor, j_repo) == (f"{side} is not an ancestor of HEAD",)
    # control: the same anchor at an ancestor of HEAD whose file is unchanged since is accepted
    assert reuse_evidence_violations(base, anchor, j_repo) != ()  # HEAD file differs from base: stale, not accepted
    head = _git(j_repo, "rev-parse", "HEAD")
    assert reuse_evidence_violations(head, anchor, j_repo) == ()


def test_p5_j_reuse_rejects_a_test_file_changed_after_the_cited_sha(j_repo: Path) -> None:
    from tests.qualification.dist_scale_x.p5_j_evidence_contract import STALE_PREFIX, reuse_evidence_violations

    anchor = f"{_J_ANCHOR_MODULE}::test_cited"
    cited = _commit_anchor_file(j_repo, "def test_cited():\n    pass\n", "cited")
    # unchanged since the cited SHA (a later commit that does not touch the file): accepted
    (j_repo / "other.txt").write_text("x", encoding="utf-8")
    _git(j_repo, "add", "other.txt")
    _git(j_repo, "commit", "-m", "unrelated")
    assert reuse_evidence_violations(cited, anchor, j_repo) == ()
    # the cited function still exists, but the file changed afterwards: refused, naming file and SHA
    _commit_anchor_file(j_repo, "def test_cited():\n    assert True\n", "edit")
    violations = reuse_evidence_violations(cited, anchor, j_repo)
    assert len(violations) == 1
    assert violations[0].startswith(STALE_PREFIX)
    assert _J_ANCHOR_PATH in violations[0]
    assert cited in violations[0]


def test_p5_j_reuse_rejects_an_unknown_sha_and_a_missing_file(j_repo: Path) -> None:
    from tests.qualification.dist_scale_x.p5_j_evidence_contract import reuse_evidence_violations

    anchor = f"{_J_ANCHOR_MODULE}::test_cited"
    cited = _commit_anchor_file(j_repo, "def test_cited():\n    pass\n", "cited")
    assert reuse_evidence_violations("1" * 40, anchor, j_repo) != ()
    assert reuse_evidence_violations(cited, "no_such_module::test_cited", j_repo) != ()


@pytest.mark.parametrize(
    "source",
    [
        "# def test_cited(): a comment is not a definition\ndef test_unrelated():\n    pass\n",
        'NOTE = "def test_cited(): a string is not a definition"\n\n\ndef test_unrelated():\n    pass\n',
        "def test_unrelated():\n    test_cited()\n",
        "def test_cited_and_more():\n    pass\n",
    ],
    ids=["comment", "string", "call", "prefix_name"],
)
def test_p5_j_reuse_name_must_be_a_real_function_definition(j_repo: Path, source: str) -> None:
    from tests.qualification.dist_scale_x.p5_j_evidence_contract import reuse_evidence_violations

    sha = _commit_anchor_file(j_repo, source, "only a mention")
    violations = reuse_evidence_violations(sha, f"{_J_ANCHOR_MODULE}::test_cited", j_repo)
    assert violations == (f"test_cited missing in {_J_ANCHOR_PATH} at {sha}",)


@pytest.mark.parametrize(
    "source",
    [
        "def test_cited():\n    pass\n",
        "async def test_cited():\n    pass\n",
        "class TestGroup:\n    def test_cited(self):\n        pass\n",
        "class TestGroup:\n    async def test_cited(self):\n        pass\n",
    ],
    ids=["function", "async_function", "method", "async_method"],
)
def test_p5_j_reuse_accepts_function_async_and_method_definitions(j_repo: Path, source: str) -> None:
    from tests.qualification.dist_scale_x.p5_j_evidence_contract import reuse_evidence_violations

    _commit_anchor_file(j_repo, source, "definition")
    sha = _git(j_repo, "rev-parse", "HEAD")
    assert reuse_evidence_violations(sha, f"{_J_ANCHOR_MODULE}::test_cited", j_repo) == ()


def test_p5_j_reuse_requires_the_cited_test_to_exist_at_head(j_repo: Path) -> None:
    from tests.qualification.dist_scale_x.p5_j_evidence_contract import reuse_evidence_violations

    anchor = f"{_J_ANCHOR_MODULE}::test_cited"
    cited = _commit_anchor_file(j_repo, "def test_cited():\n    pass\n", "cited")
    renamed = _commit_anchor_file(j_repo, "def test_renamed():\n    pass\n", "renamed")
    assert reuse_evidence_violations(cited, anchor, j_repo) == (f"test_cited missing in {_J_ANCHOR_PATH} at HEAD",)
    _git(j_repo, "rm", "-q", _J_ANCHOR_PATH)
    _git(j_repo, "commit", "-q", "-m", "deleted")
    assert reuse_evidence_violations(renamed, f"{_J_ANCHOR_MODULE}::test_renamed", j_repo) == (
        f"{_J_ANCHOR_PATH} missing at HEAD",
    )


def test_p5_j_current_entries_resolve_in_this_clone_or_are_not_run() -> None:
    """Every registered entry resolves at HEAD too; a clone without the history is NOT RUN, not a pass."""
    from tests.qualification.dist_scale_x import p5_j_evidence_contract as contract

    checked = 0
    for sha, anchor in contract.J_REUSE_EVIDENCE.values():
        if not contract.history_available(sha):
            continue
        violations = contract.reuse_evidence_violations(sha, anchor)
        if violations and all(v.startswith(contract.STALE_PREFIX) for v in violations):
            continue  # stale evidence is NOT RUN in test_p5_j_reuse_contract_registered, never a pass
        assert violations == ()
        checked += 1
    if checked == 0:
        pytest.skip("NOT RUN, not a pass: no cited commit is in the local Git history or every entry is stale")
