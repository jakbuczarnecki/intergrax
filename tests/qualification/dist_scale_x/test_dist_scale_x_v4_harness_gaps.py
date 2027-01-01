# © Artur Czarnecki. All rights reserved.

"""ECS-S5-34-V4H: harness gaps found by the independent review. No services, no Docker."""

from __future__ import annotations

import importlib
import inspect
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.queueing.contracts.message_consumer import ReceivedMessage

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_T = Path(__file__).resolve().parent
_PKG = "tests.qualification.dist_scale_x"


def _module(name: str) -> Any:
    return importlib.import_module(f"{_PKG}.{name}")


# --- V4-3 / V4-4: what the manifest records about the environment and the tree ---------------


def _fake_environment(
    monkeypatch: pytest.MonkeyPatch,
    *,
    postgresql: str | None = "16.6 (Debian 16.6-1.pgdg120+1)",
    rabbitmq: str | None = "3.13.7",
    changes: tuple[str, ...] | None = (),
) -> None:
    support = _module("_p2_support")
    monkeypatch.setattr(support, "detect_pg_server_version", lambda dsn=None: postgresql)
    monkeypatch.setattr(support, "detect_rabbitmq_server_version", lambda: rabbitmq)
    monkeypatch.setattr(support, "detect_tree_changes", lambda repo_root=None: changes)


def _manifest(phase: str, environment: str | None = None) -> Any:
    em = _module("evidence_manifest")
    p4 = _module("_p4_support")
    p6 = _module("_p6_support")
    definition = environment or p4.P4_ENV_DEFINITION
    record = replace(
        p6.p6_record(
            record_id="v4h-probe-r",
            workload_id="WL-7",
            dimension_ids=("N",),
            duration_seconds=1.0,
            topology_description="v4h probe",
            fault_description="gate probe",
        ),
        environment_definition=definition,
    )
    return em.DistScaleXEvidenceManifest(
        schema_version=1,
        run_id="v4h-probe",
        code_sha=record.code_sha,
        catalog_integrity_sha256=em.catalog_integrity_digest(),
        environment_definition=definition,
        topology_description="v4h probe",
        qualification_phase=phase,
        records=(record,),
    )


def _written_text(root: Path, manifest: Any) -> str:
    return _module("evidence_manifest").write_manifest(root, manifest).read_text(encoding="utf-8")


@pytest.mark.parametrize("phase", ["P2", "P3", "P4", "P5", "P6"])
def test_v4_3_physical_manifest_records_the_detected_versions_and_clean_tree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase: str
) -> None:
    _fake_environment(monkeypatch)
    text = _written_text(tmp_path, _manifest(phase))
    payload = json.loads(text)
    assert payload["detected_postgresql_version"] == "16.6"
    assert payload["detected_rabbitmq_version"] == "3.13.7"
    assert payload["tree_clean"] is True
    assert "Debian" not in text


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"postgresql": None}, "PostgreSQL server version was not detected"),
        ({"postgresql": "17.6"}, "PostgreSQL 17.6"),
        ({"postgresql": "16.61"}, "PostgreSQL 16.61"),
        ({"rabbitmq": None}, "RabbitMQ server version was not detected"),
        ({"rabbitmq": "4.0.5"}, "RabbitMQ 4.0.5"),
        ({"rabbitmq": "3.130.0"}, "RabbitMQ 3.130.0"),
        ({"changes": (" M intergrax/x.py",)}, "tracked changes"),
        ({"changes": None}, "state of the tree could not be read"),
    ],
)
def test_v4_3_v4_4_physical_manifest_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overrides: dict[str, Any], fragment: str
) -> None:
    em = _module("evidence_manifest")
    _fake_environment(monkeypatch, **overrides)
    for definition in (None, "ACTUAL RUN ENVIRONMENT (out of locked profile): something else"):
        with pytest.raises(em.DistScaleXManifestInvalidError, match=fragment):
            em.write_manifest(tmp_path, _manifest("P4", definition))
    assert not (tmp_path / ".tmp").exists()


def test_v4_3_metadata_phase_needs_no_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_environment(monkeypatch, postgresql=None, rabbitmq=None, changes=(" M x",))
    payload = json.loads(_written_text(tmp_path, _manifest("P1", "metadata only")))
    assert "detected_rabbitmq_version" not in payload


def test_v4_3_rabbitmq_version_comes_from_the_broker_server_properties(monkeypatch: pytest.MonkeyPatch) -> None:
    import pika

    support = _module("_p2_support")

    class _Connection:
        def __init__(self, parameters: object) -> None:
            self._impl = SimpleNamespace(server_properties={"version": "3.13.7", "cluster_name": "rabbit@secret-host"})
            self.closed = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(support, "rabbit_port_open", lambda: True)
    monkeypatch.setattr(pika, "BlockingConnection", _Connection)
    assert support.detect_rabbitmq_server_version() == "3.13.7"


def test_v4_3_rabbitmq_detection_without_a_broker_opens_no_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    import pika

    support = _module("_p2_support")
    monkeypatch.setattr(support, "rabbit_port_open", lambda: False)
    monkeypatch.setattr(pika, "BlockingConnection", lambda *_: pytest.fail("connected"))
    assert support.detect_rabbitmq_server_version() is None


def test_v4_4_tree_changes_lists_tracked_changes_under_code_and_test_roots(tmp_path: Path) -> None:
    support = _module("_p2_support")

    def _git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    _git("init", "-q")
    assert support.detect_tree_changes(tmp_path) == ()
    for relative in ("intergrax/a.py", "tests/b.py", "docs/c.md", "intergrax/untracked.py"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("x = 1\n", encoding="utf-8")
    _git("add", "intergrax/a.py", "tests/b.py", "docs/c.md")
    changes = support.detect_tree_changes(tmp_path)
    assert changes is not None
    assert sorted(line.split()[-1] for line in changes) == ["intergrax/a.py", "tests/b.py"]


def test_v4_4_tree_state_outside_a_repository_is_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert _module("_p2_support").detect_tree_changes(tmp_path) is None


# --- V4-5: an inner skip is not a green batch --------------------------------------------------


@pytest.mark.parametrize("phase", [1, 2, 3, 4])
def test_v4_5_batches_p1_to_p4_report_through_run_selection_batch(monkeypatch: pytest.MonkeyPatch, phase: int) -> None:
    batch = _module(f"test_dist_scale_x_p{phase}_qualification_batch")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(batch, "run_selection_batch", lambda targets, **kwargs: seen.update(targets=targets, **kwargs))
    name = next(n for n in dir(batch) if n.startswith("test_"))
    getattr(batch, name)()
    selection = _module("selection") if phase > 1 else _module("catalog")
    assert seen["targets"] == getattr(selection, f"DIST_SCALE_X_P{phase}_SELECTION_BATCH")
    assert seen["isolated"] is True


def test_v4_5_isolated_batch_with_a_skipped_case_is_not_a_pass(tmp_path: Path) -> None:
    run_selection_batch = _module("selection").run_selection_batch
    passing = tmp_path / "test_gate_passing.py"
    passing.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    skipping = tmp_path / "test_gate_skipping.py"
    skipping.write_text("import pytest\n\ndef test_no():\n    pytest.skip('no infra')\n", encoding="utf-8")
    failing = tmp_path / "test_gate_failing.py"
    failing.write_text("def test_bad():\n    assert False\n", encoding="utf-8")
    argv = (f"--rootdir={tmp_path}", f"--confcutdir={tmp_path}")

    assert run_selection_batch((str(passing),), argv=argv, isolated=True) is None
    with pytest.raises(pytest.skip.Exception, match="NOT RUN.*skipped=1"):
        run_selection_batch((str(passing), str(skipping)), argv=argv, isolated=True)
    with pytest.raises(AssertionError, match="selection target failed"):
        run_selection_batch((str(failing),), argv=argv, isolated=True)


# --- V4-11: metrics come from counts, checks say what they measure -----------------------------


def test_v4_11_rates_and_hot_share_come_from_counts() -> None:
    load = _module("p2_task_load")
    assert load.rate_from_counts(3, 12) == 0.25
    with pytest.raises(ValueError):
        load.rate_from_counts(0, 0)
    accounting = load.TaskLoadAccounting(submitted=10, submitted_by_tenant={"hot": 7, "cold": 3})
    assert accounting.submitted_share("hot") == 0.7


def test_v4_11_load_driver_counts_submissions_per_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    load = _module("p2_task_load")
    clock = [0.0]
    monkeypatch.setattr(
        load,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)),
    )
    queue = SimpleNamespace(
        enqueue=lambda request: request.tenant_id,
        get_status=lambda handle: load.TaskStatus.SUCCEEDED,
    )
    accounting = load.run_document_store_completed_work_load(
        queue, duration_s=0.39, tenants=("a", "b"), task_name="t", hot_tenant="hot", hot_share=0.8
    )
    assert sum(accounting.submitted_by_tenant.values()) == accounting.submitted > 0
    assert accounting.submitted_by_tenant["hot"] > 0


def test_v4_11_no_hand_written_error_rate_or_hot_share() -> None:
    for name in ("test_dist_scale_x_p2_l3_l4_qualification.py", "test_dist_scale_x_p2_sustained_overload.py"):
        source = (_T / name).read_text(encoding="utf-8")
        assert "error_rate=0.0" not in source, name
        assert '"hot_share": 0.8' not in source, name


def test_v4_11_backlog_and_drain_checks_say_what_they_measure() -> None:
    dim_c = _module("p2_dim_c_overload")
    accounting = dim_c.OverloadStepAccounting(
        sustainable_completed_per_sec=1.0,
        target_offered_per_sec=1.5,
        actual_offered_per_sec=1.5,
        submitted=5,
        completed_terminal=5,
    )
    with pytest.raises(AssertionError, match="does not test a sustained overload"):
        dim_c.assert_overload_acceptance(accounting)
    source = (_T / "test_dist_scale_x_p2_l3_l4_qualification.py").read_text(encoding="utf-8")
    assert "queue must drain or recover" not in source
    assert "backlog after drain is not below the backlog when offering ended" in source


# --- WL-7: raw monitoring samples and growth without the warm-up -------------------------------


def _soak_result() -> Any:
    profile = _module("wl07_profile")
    clock = [0.0]
    rss = iter(range(100, 10_000, 100))
    return profile.run_wl07_soak(
        executors={name: (lambda i, t: profile.SliceOutcome(ok=True)) for name in profile.MIX_PERCENT},
        negatives={name: (lambda: True) for name in profile.GOVERNANCE_NEGATIVES},
        queue_depth=lambda: 3,
        rss=lambda: float(next(rss)),
        handles=lambda: 10,
        threads=lambda: 7,
        duration_s=80.0,
        workers=2,
        wl6_faults=lambda: 3,
        rss_every_s=10.0,
        clock=lambda: clock[0],
        sleep=lambda s: clock.__setitem__(0, clock[0] + s),
    )


def test_wl07_growth_summary_leaves_out_the_warm_up() -> None:
    profile = _module("wl07_profile")
    summary = profile.growth_summary((0.0, 10.0, 20.0, 30.0), (1.0, 100.0, 110.0, 120.0), warmup_seconds=10.0)
    assert summary == {"samples": 3.0, "first": 100.0, "last": 120.0, "growth": 20.0, "slope_per_hour": 3600.0}
    assert profile.growth_summary((0.0,), (1.0,), warmup_seconds=10.0) == {"samples": 0.0}


def test_wl07_raw_samples_are_kept_next_to_the_manifest(tmp_path: Path) -> None:
    profile = _module("wl07_profile")
    result = _soak_result()
    path = profile.write_monitoring_samples(tmp_path / "dist_scale_x_evidence_manifest.json", result)
    assert path.parent == tmp_path
    payload = json.loads(path.read_text(encoding="utf-8"))
    series = payload["series"]
    assert series["rss_bytes"]["values"] == result.rss_samples
    assert series["handles"]["values"] == result.handle_samples
    assert series["threads"]["values"] == [7] * len(result.thread_samples) and result.thread_samples
    assert series["queue_depth"]["values"] == result.queue_depth_samples
    assert series["threads"]["times_s"] == result.thread_times
    assert payload["latency_windows"]["p95_ms"] == list(result.window_p95_ms)
    assert payload["latency_windows"]["sample_counts"] == list(result.window_sample_counts)
    assert payload["warmup_seconds"] == pytest.approx(result.duration_seconds * profile.WARMUP_FRACTION)
    growth = payload["growth_after_warmup"]["rss_bytes"]
    assert growth["growth"] > 0 and growth["samples"] < len(result.rss_samples)
    extra = profile.metrics_for(result, envelope_complete=True, min_envelope_seconds=3600).extra
    assert extra["rss_bytes_growth_after_warmup"] == growth["growth"]
    assert extra["thread_sample_count"] == float(len(result.thread_samples))


def test_wl07_soak_entry_writes_the_samples_and_adds_no_limit() -> None:
    soak = (_T / "wl_07_soak_mixed_load.py").read_text(encoding="utf-8")
    assert "write_monitoring_samples(" in soak
    assert "threads=process_tree_thread_count" in soak
    profile = _module("wl07_profile")
    assert "growth" not in inspect.getsource(profile.profile_violations)
    assert "growth" not in inspect.getsource(profile.disposition_for)


def test_wl07_thread_count_of_the_own_process_tree_is_measured() -> None:
    count = _module("wl07_monitoring").process_tree_thread_count()
    assert count is not None and count >= 1


# --- V4-6: confirmed compared with delivered ---------------------------------------------------


def test_v4_6_delivery_accounting_counts_duplicates_and_does_not_fail_them() -> None:
    module = _module("rabbit_delivery_accounting")
    accounting = module.account_delivery(["a", "b", "c"], ["a", "a", "b", "x"])
    assert accounting.confirmed == 3
    assert accounting.delivered_confirmed == 2
    assert accounting.missing == ("c",)
    assert accounting.duplicates == 1
    assert accounting.unconfirmed_delivered == 1
    assert module.account_delivery(["a"], ["a", "a", "a"]).missing == ()


class _FakeConsumer:
    def __init__(self, script: list[object]) -> None:
        self.script = script
        self.acknowledged = 0

    def receive(self, *, timeout_seconds: float) -> ReceivedMessage | None:
        if not self.script:
            return None
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return ReceivedMessage(payload=json.dumps({"task_id": item}).encode(), redelivered=False)

    def acknowledge(self) -> None:
        self.acknowledged += 1


def test_v4_6_drain_survives_a_broker_outage_and_stops_when_all_confirmed_arrived() -> None:
    module = _module("rabbit_delivery_accounting")
    consumer = _FakeConsumer(["a", RuntimeError("broker away"), "b", "z"])
    delivered: list[str] = []
    module.drain_deliveries(
        consumer,
        delivered,
        until=lambda: {"a", "b"} <= set(delivered),
        deadline=10.0,
        clock=lambda: 0.0,
        sleep=lambda _: None,
    )
    assert delivered == ["a", "b"] and consumer.acknowledged == 2


def test_v4_6_physical_outage_case_is_in_the_p5_module() -> None:
    module = _module("p5_network_unavailable")
    source = inspect.getsource(module.test_p5_i_rabbit_outage_confirmed_messages_are_delivered)
    assert "require_p5_infra()" in source and "require_p5_docker()" in source
    assert "account_delivery(" in source and ".consumer" in source


# --- V4-8: load on the product RabbitMQWorker --------------------------------------------------


def _load(**overrides: Any) -> Any:
    module = _module("rabbit_worker_load_accounting")
    arguments: dict[str, Any] = {
        "task_ids": ["a", "b", "c"],
        "statuses": {"a": "succeeded", "b": "failed", "c": None},
        "deliveries": [("a", False, 11), ("b", False, 22), ("a", True, 22)],
    }
    arguments.update(overrides)
    return module.account_worker_load(**arguments)


def test_v4_8_load_accounting_counts_terminal_states_and_redeliveries() -> None:
    accounting = _load()
    assert (accounting.submitted, accounting.succeeded, accounting.failed) == (3, 1, 1)
    assert accounting.without_terminal == ("c",)
    assert accounting.never_delivered == ("c",)
    assert accounting.redeliveries == 1
    assert accounting.extra_deliveries == 1
    assert accounting.worker_ids == (11, 22)


def test_v4_8_load_violations() -> None:
    module = _module("rabbit_worker_load_accounting")
    good = _load(
        statuses={"a": "succeeded", "b": "succeeded", "c": "failed"},
        deliveries=[("a", False, 11), ("b", False, 22), ("c", False, 22), ("a", True, 22)],
    )
    assert module.load_violations(good, min_tasks=3, min_processes=2) == ()
    text = "; ".join(module.load_violations(_load(), min_tasks=300, min_processes=3))
    for fragment in ("without a terminal status", "submitted 3", "processes 2", "never delivered"):
        assert fragment in text
    no_redelivery = _load(deliveries=[("a", False, 11), ("b", False, 22), ("c", False, 22)])
    assert "no redelivery" in "; ".join(module.load_violations(no_redelivery, min_tasks=3, min_processes=2))


def test_v4_8_recording_consumer_passes_the_product_protocol_and_logs(tmp_path: Path) -> None:
    from intergrax.queueing.contracts.message_consumer import SettlingMessageConsumer

    worker = _module("rabbit_load_worker")
    log = worker.DeliveryLog(tmp_path / "deliveries.db")
    consumer = worker.RecordingConsumer(_FakeConsumer(["a"]), log, worker_id=5)
    assert isinstance(consumer, SettlingMessageConsumer)
    assert consumer.receive(timeout_seconds=0.1) is not None
    assert log.unsettled(5) == ("a",)
    consumer.acknowledge()
    assert log.unsettled(5) == ()
    assert log.deliveries() == [("a", False, 5)]


def test_v4_8_physical_load_case_uses_the_product_worker_and_is_in_the_p3_selection() -> None:
    selection = _module("selection")
    assert "tests/qualification/dist_scale_x/wl_06_rabbitmq_worker_load.py" in selection.DIST_SCALE_X_P3_SELECTION_BATCH
    child = (_T / "rabbit_load_worker.py").read_text(encoding="utf-8")
    assert "create_rabbitmq_worker" in child and "worker.start()" in child and "celery" not in child.lower()
    entry = (_T / "wl_06_rabbitmq_worker_load.py").read_text(encoding="utf-8")
    assert "require_p3_infra()" in entry and ".kill()" in entry


def test_v4_8_storm_topology_text_is_current() -> None:
    source = (_T / "wl_06_rabbit_broker_storm.py").read_text(encoding="utf-8")
    assert "auto_ack" not in source


# --- V4-7: the admission case claims only in-process admission ---------------------------------


def test_v4_7_resource_exhaustion_claims_in_process_admission_only() -> None:
    source = (_T / "p5_resource_exhaustion.py").read_text(encoding="utf-8")
    assert source.count("in-process admission only") >= 2
    assert "bounded resource behavior" not in source
