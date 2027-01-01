# © Artur Czarnecki. All rights reserved.

"""T-IGX-194-A: the production worker root calls the retention composition gate (EX-D8-01)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.runtime.agent_governance.audit import GovernanceAuditRecorder
from intergrax.runtime.nexus.artifacts.retention import (
    ARTIFACT_RETENTION_SWEEP_TASK_NAME,
    RetentionCompositionError,
)
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at
from intergrax.runtime.task.worker_bootstrap import build_nexus_task_execution_registry

pytestmark = [pytest.mark.unit]


def test_production_worker_without_retention_inputs_is_refused() -> None:
    with pytest.raises(RetentionCompositionError) as refusal:
        build_nexus_task_execution_registry(MagicMock(), host_execution=MagicMock(), production_mode=True)

    assert refusal.value.missing == ("artifact_store", "audit_recorder", "retention_sweep_registration")


def test_production_worker_without_audit_recorder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RetentionCompositionError) as refusal:
        build_nexus_task_execution_registry(
            MagicMock(),
            host_execution=MagicMock(),
            production_mode=True,
            artifact_store=open_artifact_store_at(tmp_path / "a.db"),
        )

    assert refusal.value.missing == ("audit_recorder",)


def test_production_worker_with_store_and_audit_registers_the_sweep(tmp_path: Path) -> None:
    registry = build_nexus_task_execution_registry(
        MagicMock(),
        host_execution=MagicMock(),
        production_mode=True,
        artifact_store=open_artifact_store_at(tmp_path / "a.db"),
        artifact_audit=MagicMock(spec=GovernanceAuditRecorder),
        artifact_sweep_tenant_ids=("tenant-a",),
    )

    assert callable(registry.get_handler(ARTIFACT_RETENTION_SWEEP_TASK_NAME))
