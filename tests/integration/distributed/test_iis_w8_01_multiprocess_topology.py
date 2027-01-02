# © Artur Czarnecki. All rights reserved.

"""IIS-W8-01: one host, several processes, one PostgreSQL queue (DEC-07 option B).

Multi-process, single host only. Nothing here is a scaling or capacity claim.
"""

from __future__ import annotations

from collections import Counter

import pytest
from intergrax.queueing.contracts.task_queue import TaskStatus
from tests.integration.distributed._w8_journal import NotDistributedProof, require_distributed_execution
from tests.integration.distributed._w8_runner import Topology
from tests.integration.distributed._w8_worker import PURE_TASK

pytestmark = [pytest.mark.integration, pytest.mark.network]

_FLOOD = "a-flood"
_SMALL = "b-small"


def test_two_processes_run_every_task_once_and_the_flooded_queue_is_ordered_by_tenant(topology: Topology) -> None:
    flood = [topology.enqueue(_FLOOD, PURE_TASK, f"a{number:02}") for number in range(10)]
    small = [topology.enqueue(_SMALL, PURE_TASK, f"b{number}") for number in range(2)]
    for _ in range(2):
        topology.spawn("worker", topology.config(rendezvous_processes=2))

    topology.wait_terminal(flood + small)

    events = topology.journal.events()
    starts = [event for event in events if event.kind == "start"]
    assert [topology.status(handle) for handle in flood + small] == [TaskStatus.SUCCEEDED] * 12
    assert Counter(event.label for event in starts) == Counter(f"a{n:02}" for n in range(10)) + Counter(["b0", "b1"])
    pids = require_distributed_execution(events)
    assert len(pids) == 2

    # Limit, not a guarantee: root admission is per process. Each process admits one root at a time,
    # and the rendezvous held two admitted roots at once on this host.
    assert {event.pid for event in events if event.kind == "admitted"} == set(pids)
    # Limit, not fairness: the shared pending index is ordered by tenant id, so the small tenant
    # is served only behind the flood (the other worker may overtake its last claim).
    first_small = next(index for index, event in enumerate(starts) if event.tenant == _SMALL)
    assert sum(event.tenant == _FLOOD for event in starts[first_small:]) <= 1


def test_a_single_process_run_is_refused_as_distributed_proof(topology: Topology) -> None:
    handles = [topology.enqueue(_FLOOD, PURE_TASK, f"solo{number}") for number in range(3)]
    topology.spawn("worker", topology.config())

    topology.wait_terminal(handles)

    assert [topology.status(handle) for handle in handles] == [TaskStatus.SUCCEEDED] * 3
    with pytest.raises(NotDistributedProof, match="not distributed proof"):
        require_distributed_execution(topology.journal.events())
