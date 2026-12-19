# SPDX-License-Identifier: Apache-2.0

"""Operational policy gate audits are a separate event type from governance policy facts."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_event_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.runtime_event_type import RuntimeEventType
from intergrax.runtime.events.payloads.spine_families import PolicyEnforcementAuditPayloadV1
from intergrax.runtime.events.runtime_event import RuntimeEvent
from intergrax.runtime.events.spine_payload_codec import (
    legacy_spine_payload_to_typed,
    prepare_canonical_production_write_event,
)
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.runtime.observability.reconstruction import ExecutionReconstructor

pytestmark = pytest.mark.unit

_TENANT = "tenant-a"
_AUDIT_RAW = {"phase": "before_step", "action": "deny", "reason": "blocked", "policy_rule_id": "rule-1"}


def test_audit_payload_is_typed() -> None:
    typed, _ = legacy_spine_payload_to_typed(RuntimeEventType.POLICY_ENFORCEMENT_AUDIT, dict(_AUDIT_RAW))

    assert isinstance(typed, PolicyEnforcementAuditPayloadV1)
    assert typed.action == "deny"
    assert typed.policy_rule_id == "rule-1"


def test_audit_event_reconstructs_without_governance_provenance() -> None:
    task_id = mint_task_id()
    run_id = mint_run_id()
    store = InMemoryRuntimeEventStore()
    store.append(
        prepare_canonical_production_write_event(
            RuntimeEvent(
                event_id=mint_event_id(),
                tenant_id=_TENANT,
                task_id=task_id,
                run_id=run_id,
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
                event_type=RuntimeEventType.POLICY_ENFORCEMENT_AUDIT,
                phase=ExecutionPhase.STEP_EXECUTION,
                timestamp=datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC),
                payload=dict(_AUDIT_RAW),
            )
        ),
        tenant_id=_TENANT,
    )

    view = ExecutionReconstructor(store, InMemoryCausalEvidencePersistence()).reconstruct_execution(
        _TENANT, task_id, run_id
    )

    assert view.policy_decision_provenance == ()
