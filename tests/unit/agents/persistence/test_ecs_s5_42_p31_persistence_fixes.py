# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P31 points 2 and 6: checkpoint save corruption error, in-memory enqueue parity."""

from __future__ import annotations

import sqlite3

import pytest
from intergrax.agents.persistence.checkpoint_store import SQLiteAgentCheckpointStore, build_checkpoint
from intergrax.agents.persistence.compensation_enqueue import build_compensation_idempotency_key
from intergrax.agents.persistence.compensation_queue_store import (
    CompensationJob,
    CompensationJobStatus,
    InMemoryCompensationQueueStore,
    SQLiteCompensationQueueStore,
)
from intergrax.contracts.checkpoint_revision import CheckpointDurableCorruptionError
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.contracts.side_effect import CompensationRequest

pytestmark = [pytest.mark.unit]


def _checkpoint(step_index: int):
    return build_checkpoint(
        run_id="run-1",
        tenant_id="tenant-a",
        agent_id="legal",
        step_index=step_index,
        state_root={"acp.state.v1": {"_version": step_index}},
        side_effect_ledger=[],
        trace_step_count=step_index + 1,
    )


@pytest.mark.parametrize("payload", ["{not json", '{"unexpected": true}'])
def test_save_over_corrupt_existing_row_raises_durable_corruption(tmp_path, payload: str) -> None:
    db = tmp_path / "ckpt.db"
    store = SQLiteAgentCheckpointStore(db)
    store.save(_checkpoint(0))
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE agent_run_checkpoints SET payload = ?", (payload,))
    with pytest.raises(CheckpointDurableCorruptionError):
        store.save(_checkpoint(1), expected_revision=1)


def _job(tool: str) -> CompensationJob:
    return CompensationJob(
        run_id="run-1",
        task_id=str(mint_task_id()),
        tenant_id="tenant-a",
        agent_id="agent-a",
        step_index=0,
        request=CompensationRequest(
            original_side_effect_id="se-1",
            compensation_tool_id=tool,
            args={},
            idempotency_key=build_compensation_idempotency_key("acp:orig"),
        ),
    )


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_enqueue_keeps_the_existing_entry(kind: str, tmp_path) -> None:
    store = (
        InMemoryCompensationQueueStore() if kind == "memory" else SQLiteCompensationQueueStore(tmp_path / "queue.db")
    )
    first = _job("email.recall")
    store.enqueue(first)
    store.enqueue(_job("email.other"))
    loaded = store.get_by_idempotency_key("tenant-a", first.request.idempotency_key)
    assert loaded is not None
    assert loaded.request.compensation_tool_id == "email.recall"
    assert loaded.status == CompensationJobStatus.PENDING
