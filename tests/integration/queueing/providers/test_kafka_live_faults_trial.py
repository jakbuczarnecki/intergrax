# © Artur Czarnecki. All rights reserved.

"""Pre-freeze trial only (not M3 evidence): live-broker fault scenarios for the Kafka worker.

Every scenario writes a JSON record (message lost, effect count, time to recovery) to TRIAL_OUT
before it asserts, so a failing scenario still leaves its measurements.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
from confluent_kafka import Consumer, KafkaException, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic
from intergrax.integrations.providers.message_bus.kafka.bundle import create_kafka_integration
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.queueing.providers.kafka.confluent_kafka_message_producer import (
    ConfluentKafkaMessageProducer,
)

pytestmark = pytest.mark.integration

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[3]
sys.path.insert(0, str(_HERE))

import _kafka_trial_worker as trial_worker  # noqa: E402

_TENANT = "tenant-trial"
_TERMINAL = {b"succeeded", b"failed", b"dead_lettered"}
_OUT = Path(os.environ.get("TRIAL_OUT", "evidence")).resolve()


def _wait(predicate, seconds: float, interval: float = 0.5) -> bool:
    deadline = time.monotonic() + seconds
    while True:
        if predicate():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval)


class Trial:
    def __init__(self, name: str, *, partitions: int = 1, events_max_bytes: int | None = None) -> None:
        self.name = name
        token = f"{name}-{uuid.uuid4().hex[:8]}"
        self.partitions = partitions
        self.topic = f"trial-{token}"
        self.group = f"trial-group-{token}"
        self.prefix = f"trial:{token}"
        self.events_topic = f"trial-events-{token}"
        self.status_topic = f"trial-status-{token}"
        self.results_topic = f"trial-results-{token}"
        self.client = trial_worker.redis_client()
        self.kv = trial_worker.kv_store(self.client, self.prefix)
        self.workers: list[subprocess.Popen] = []
        self.logs: list[Path] = []
        self.exits: list[dict] = []
        self.tasks: dict[str, str] = {}
        self.record: dict = {"scenario": name, "label": "pre-freeze trial, not M3 evidence"}
        _OUT.mkdir(parents=True, exist_ok=True)

        admin = AdminClient({"bootstrap.servers": trial_worker.BROKER})
        topics = [NewTopic(self.topic, num_partitions=partitions, replication_factor=1)]
        events_config = {} if events_max_bytes is None else {"max.message.bytes": str(events_max_bytes)}
        topics.append(NewTopic(self.events_topic, num_partitions=1, replication_factor=1, config=events_config))
        topics += [NewTopic(t, num_partitions=1, replication_factor=1) for t in (self.status_topic, self.results_topic)]
        for future in admin.create_topics(topics).values():
            future.result(timeout=60)
        self.bus = create_kafka_integration(
            kv_store=self.kv,
            bootstrap_servers=trial_worker.BROKER,
            topic=self.topic,
            consumer_group=self.group,
            events_topic=self.events_topic,
            status_topic=self.status_topic,
            results_topic=self.results_topic,
            consumer=_NoConsumer(),
        ).message_bus

    def enqueue(self, *, sleep: float = 0) -> str:
        marker = uuid.uuid4().hex
        handle = self.bus.enqueue(
            request=TaskRequest(
                tenant_id=_TENANT,
                run_id=f"run-{marker}",
                task_name=trial_worker.TASK_NAME,
                payload=json.dumps({"marker": marker, "sleep": sleep}).encode("utf-8"),
                idempotency_key=f"key-{marker}",
            )
        )
        self.tasks[handle.task_id] = marker
        return handle.task_id

    def start_worker(self, *, max_poll_ms: int | None = None) -> int:
        slot = len(self.workers)
        self.workers.append(None)
        self.logs.append(None)
        self._max_poll_ms = max_poll_ms
        self._spawn(slot)
        return slot

    def _spawn(self, slot: int) -> None:
        log = _OUT / f"{self.name}-worker{slot}-{len(self.exits)}.log"
        env = dict(
            os.environ,
            PYTHONPATH=str(_REPO_ROOT),
            TRIAL_TOPIC=self.topic,
            TRIAL_GROUP=self.group,
            TRIAL_PREFIX=self.prefix,
            TRIAL_EVENTS_TOPIC=self.events_topic,
            TRIAL_STATUS_TOPIC=self.status_topic,
            TRIAL_RESULTS_TOPIC=self.results_topic,
            TRIAL_MAX_POLL_MS="" if self._max_poll_ms is None else str(self._max_poll_ms),
        )
        with log.open("wb") as stream:
            self.workers[slot] = subprocess.Popen(
                [sys.executable, str(_HERE / "_kafka_trial_worker.py")],
                cwd=str(_REPO_ROOT),
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        self.logs[slot] = log

    def status(self, task_id: str) -> str | None:
        value = self.kv.get(_TENANT, f"task:{task_id}:status")
        return None if value is None else value.decode("utf-8")

    def result(self, task_id: str) -> str | None:
        value = self.kv.get(_TENANT, f"task:{task_id}:result")
        return None if value is None else value.decode("utf-8")[:300]

    def effects(self, task_id: str) -> int:
        return self.client.llen(trial_worker.effects_key(self.prefix, self.tasks[task_id]))

    def terminal(self, task_id: str) -> bool:
        value = self.status(task_id)
        return value is not None and value.lower().encode() in _TERMINAL

    def offsets(self) -> dict[int, tuple[int, int]]:
        """partition -> (committed, high watermark)."""
        consumer = Consumer({"bootstrap.servers": trial_worker.BROKER, "group.id": self.group})
        try:
            wanted = [TopicPartition(self.topic, p) for p in range(self.partitions)]
            committed = {tp.partition: tp.offset for tp in consumer.committed(wanted, timeout=15)}
            return {
                p: (max(committed[p], 0), consumer.get_watermark_offsets(TopicPartition(self.topic, p), timeout=15)[1])
                for p in range(self.partitions)
            }
        finally:
            consumer.close()

    def settled(self) -> bool:
        if not all(self.terminal(t) for t in self.tasks):
            return False
        try:
            offsets = self.offsets()
        except KafkaException:
            return False  # the coordinator is still loading or the broker is away
        return all(committed >= high for committed, high in offsets.values())

    def reap(self, slot: int) -> None:
        process = self.workers[slot]
        lines = self.logs[slot].read_text(encoding="utf-8", errors="replace").strip().splitlines()
        stop = [line for line in lines if "stops without committing" in line]
        self.exits.append(
            {
                "worker": slot,
                "code": process.returncode,
                "at": time.time(),
                "last_line": lines[-1][:300] if lines else "",
                "stop_line": stop[-1][-300:] if stop else "",
            }
        )

    def supervise(self, seconds: float, *, restart_delay: float = 5.0) -> bool:
        """Restart an exited worker (stands in for a restart policy) until every task is settled."""
        deadline = time.monotonic() + seconds
        dead_since: dict[int, float] = {}
        while time.monotonic() < deadline:
            if self.settled():
                return True
            for slot, process in enumerate(self.workers):
                if process.poll() is None:
                    continue
                if slot not in dead_since:
                    self.reap(slot)
                    dead_since[slot] = time.monotonic()
                elif time.monotonic() - dead_since[slot] >= restart_delay:
                    del dead_since[slot]
                    self._spawn(slot)
            time.sleep(1.0)
        return self.settled()

    def close(self) -> None:
        for process in self.workers:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=30)

    def finish(self, *, settled: bool, recovery_seconds: float | None, **notes) -> None:
        offsets = self.offsets()
        unrecorded = [t for t in self.tasks if not self.terminal(t)]
        all_committed = all(committed >= high for committed, high in offsets.values())
        self.record.update(
            settled=settled,
            message_lost=bool(unrecorded) and all_committed,
            unsettled_tasks=len(unrecorded),
            tasks=len(self.tasks),
            effect_counts=[self.effects(t) for t in self.tasks],
            final_status=[self.status(t) for t in self.tasks],
            results=[self.result(t) for t in self.tasks],
            offsets_committed_high={str(p): list(v) for p, v in offsets.items()},
            recovery_seconds=None if recovery_seconds is None else round(recovery_seconds, 1),
            worker_exits=self.exits,
            **notes,
        )
        self.write()
        assert settled, self.record
        assert not self.record["message_lost"], self.record
        assert all(count == 1 for count in self.record["effect_counts"]), self.record

    def write(self) -> None:
        text = json.dumps(self.record, indent=1, default=str)
        (_OUT / f"{self.name}.json").write_text(text, encoding="utf-8")
        print(text)


class _NoConsumer:
    """The enqueue side never consumes; a real consumer here would join the worker group."""


@pytest.fixture
def make_trial():
    trials: list[Trial] = []

    def build(name: str, **kwargs) -> Trial:
        trials.append(Trial(name, **kwargs))
        return trials[-1]

    yield build
    for trial in trials:
        trial.close()


def _docker(action: str) -> None:
    subprocess.run(["docker", action, os.environ["KAFKA_CONTAINER_ID"]], check=True, timeout=120)


def _broker_up() -> bool:
    try:
        AdminClient({"bootstrap.servers": trial_worker.BROKER}).list_topics(timeout=3)
        return True
    except Exception:
        return False


def _outage(seconds: float) -> float:
    """Stop the broker container, start it again, return the monotonic time it answered."""
    _docker("stop")
    try:
        time.sleep(seconds)
    finally:
        _docker("start")
    assert _wait(_broker_up, 180, 2), "harness: the broker did not come back after docker start"
    return time.monotonic()


def _warm_up(trial: Trial) -> None:
    trial.enqueue()
    trial.start_worker()
    assert trial.supervise(120), "harness: the warm-up task did not settle"
    trial.exits.clear()


@pytest.mark.parametrize("down_seconds", [10, 60])
def test_broker_outage_while_idle(make_trial, down_seconds: int) -> None:
    trial = make_trial(f"outage-idle-{down_seconds}s")
    _warm_up(trial)
    back = _outage(down_seconds)
    alive = trial.workers[0].poll() is None
    task_id = trial.enqueue()
    settled = trial.supervise(240)
    trial.finish(
        settled=settled,
        recovery_seconds=time.monotonic() - back if settled else None,
        recovery_measured_from="broker answering again",
        worker_alive_when_broker_returned=alive,
        probe_task=task_id,
    )


@pytest.mark.parametrize("down_seconds", [10, 60])
def test_broker_outage_during_handler(make_trial, down_seconds: int) -> None:
    trial = make_trial(f"outage-handler-{down_seconds}s")
    _warm_up(trial)
    task_id = trial.enqueue(sleep=20)
    assert _wait(lambda: trial.effects(task_id) == 1, 60), "harness: the handler did not start"
    back = _outage(down_seconds)
    alive = trial.workers[0].poll() is None
    settled = trial.supervise(480)
    trial.finish(
        settled=settled,
        recovery_seconds=time.monotonic() - back if settled else None,
        recovery_measured_from="broker answering again",
        worker_alive_when_broker_returned=alive,
    )


def test_commit_after_rebalance(make_trial) -> None:
    trial = make_trial("commit-after-rebalance")
    task_id = trial.enqueue(sleep=25)
    trial.start_worker(max_poll_ms=10000)
    assert _wait(lambda: trial.effects(task_id) == 1, 90), "harness: the handler did not start"
    started = time.monotonic()
    settled = trial.supervise(420)
    trial.finish(
        settled=settled,
        recovery_seconds=time.monotonic() - started if settled else None,
        recovery_measured_from="handler start (handler runs 25 s, max.poll.interval 10 s)",
    )


def test_second_delivery_during_first_run(make_trial) -> None:
    trial = make_trial("second-delivery")
    task_id = trial.enqueue(sleep=40)
    trial.start_worker(max_poll_ms=10000)
    trial.start_worker(max_poll_ms=10000)
    assert _wait(lambda: trial.effects(task_id) == 1, 90), "harness: the handler did not start"
    started = time.monotonic()
    settled = trial.supervise(420)
    trial.finish(
        settled=settled,
        recovery_seconds=time.monotonic() - started if settled else None,
        recovery_measured_from="handler start (handler runs 40 s, max.poll.interval 10 s)",
        second_delivery_seen=any("Lock" in e["stop_line"] or "Invocation" in e["stop_line"] for e in trial.exits),
    )


def test_worker_joins_during_handler(make_trial) -> None:
    trial = make_trial("join-mid-handler", partitions=3)
    task_ids = [trial.enqueue(sleep=10) for _ in range(6)]
    trial.start_worker()
    assert _wait(lambda: any(trial.effects(t) == 1 for t in task_ids), 90), "harness: no handler started"
    started = time.monotonic()
    trial.start_worker()
    settled = trial.supervise(420)
    trial.finish(
        settled=settled,
        recovery_seconds=time.monotonic() - started if settled else None,
        recovery_measured_from="second worker start",
    )


def test_events_topic_rejects_records(make_trial) -> None:
    trial = make_trial("events-rejected", events_max_bytes=64)
    producer = ConfluentKafkaMessageProducer(bootstrap_servers=trial_worker.BROKER)
    probe_error = None
    try:
        producer.publish(topic=trial.events_topic, payload=b"x" * 512)
    except Exception as exc:
        probe_error = f"{type(exc).__name__}: {exc}"
    if probe_error is not None:
        # The rejection reaches the publisher: enqueue would fail the same way, so stop here.
        trial.record.update(publish_error=probe_error, rejected_publish_reported_as_success=False)
        trial.write()
        return
    task_id = trial.enqueue()
    trial.start_worker()
    settled = trial.supervise(120)
    consumer = Consumer({"bootstrap.servers": trial_worker.BROKER, "group.id": f"{trial.group}-probe"})
    try:
        stored = consumer.get_watermark_offsets(TopicPartition(trial.events_topic, 0), timeout=15)[1]
    finally:
        consumer.close()
    silent = stored == 0
    trial.record.update(publish_error=probe_error, events_stored=stored, rejected_publish_reported_as_success=silent)
    trial.finish(settled=settled, recovery_seconds=None, probe_task=task_id)
    assert not silent, trial.record


@pytest.mark.parametrize("restart", ["within-lease", "after-lease"])
def test_worker_killed_mid_handler(make_trial, restart: str) -> None:
    trial = make_trial(f"kill-restart-{restart}")
    task_id = trial.enqueue(sleep=900)
    trial.start_worker()
    assert _wait(lambda: trial.effects(task_id) == 1, 90), "harness: the handler did not start"
    time.sleep(2)
    trial.workers[0].kill()
    trial.workers[0].wait(timeout=30)
    killed = time.monotonic()
    if restart == "after-lease":
        time.sleep(320)
    trial._spawn(0)
    restarted = time.monotonic()
    settled = trial.supervise(480, restart_delay=20.0)
    done = time.monotonic()
    trial.finish(
        settled=settled,
        recovery_seconds=done - killed if settled else None,
        recovery_measured_from="kill",
        seconds_from_restart_to_settled=round(done - restarted, 1) if settled else None,
    )
