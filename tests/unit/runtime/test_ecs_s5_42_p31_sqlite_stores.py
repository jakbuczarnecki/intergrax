# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P31 points 3, 4 and 7: decision snapshot revision, orphan outcome pin, LIKE escaping."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.decision_checkpoint import decision_checkpoint_state
from intergrax.contracts.decision_finalization import (
    decision_finalization_key,
    initial_decision_finalize_guard,
)
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_lifecycle import initial_decision_lifecycle_state
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.provider_invocation import ProviderInvocationOutcome, ProviderInvocationStatus
from intergrax.runtime.enterprise_reliability.sqlite_provider_invocation_store import (
    SQLiteProviderInvocationStore,
)
from intergrax.runtime.execution.decision_finalization_conformance import (
    conformance_artifact_payload_codec_registry,
)
from intergrax.runtime.execution.sqlite_decision_checkpoint_persistence import (
    SQLiteDecisionCheckpointPersistence,
)
from intergrax.runtime.task_memory.models import TaskMemoryRecord
from intergrax.runtime.task_memory.stores.sqlite_task_memory_store import SQLiteTaskMemoryStore

pytestmark = [pytest.mark.unit]


def test_unconditional_checkpoint_update_bumps_snapshot_revision(tmp_path) -> None:
    identity = DecisionIdentity(
        decision_id=mint_decision_id(),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="incident", subject="incident-42"),
        tenant_id="tenant-a",
        execution=DecisionExecutionLineage(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
    )
    key = decision_finalization_key(identity)
    checkpoint = decision_checkpoint_state(
        lifecycle=initial_decision_lifecycle_state(identity),
        finalization=initial_decision_finalize_guard(key),
    )
    store = SQLiteDecisionCheckpointPersistence(
        db_path=tmp_path / "checkpoint.db",
        payload_codecs=conformance_artifact_payload_codec_registry(),
    )
    store.save(checkpoint=checkpoint)
    store.save(checkpoint=checkpoint)
    materialized = store.load_materialized(key=key)
    assert materialized is not None
    assert materialized.snapshot_revision == 2


def test_outcome_without_intent_is_accepted_by_contract(tmp_path) -> None:
    store = SQLiteProviderInvocationStore(tmp_path / "pis.sqlite")
    outcome = ProviderInvocationOutcome(
        invocation_id="inv-orphan",
        tenant_id="tenant-a",
        status=ProviderInvocationStatus.SUCCEEDED,
        completed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    store.put_outcome(outcome)
    assert store.get_outcome("inv-orphan", tenant_id="tenant-a") == outcome


def test_prefix_wildcards_and_escape_character_are_literal(tmp_path) -> None:
    store = SQLiteTaskMemoryStore(db_path=tmp_path / "tm.db")
    keys = ["a%b", "axb", "a_b", "azb", "a\\b", "a\\%", "plain"]
    for key in keys:
        store.put(TaskMemoryRecord(tenant_id="t", task_id="k", namespace="ns", key=key))

    def listed(prefix: str) -> list[str]:
        return [r.key for r in store.list_records(tenant_id="t", task_id="k", namespace="ns", prefix=prefix)]

    assert listed("a%") == ["a%b"]
    assert listed("a_") == ["a_b"]
    assert listed("a\\") == ["a\\%", "a\\b"]
    assert listed("") == sorted(keys)
