# © Artur Czarnecki. All rights reserved.

"""The Nexus worker composition refuses a retention sweep of a tenant outside its sweep tenants."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.execution.identity_authority import mint_background_transport_identity
from intergrax.runtime.task.worker_bootstrap import build_nexus_task_execution_registry

pytestmark = pytest.mark.unit


class _Swept(BaseException):
    """The real sweeper was reached."""


def _sweep(monkeypatch: pytest.MonkeyPatch, tenant_id: str, sweep_tenant_ids: tuple[str, ...] | None):
    sweep = MagicMock(side_effect=_Swept)
    monkeypatch.setattr("intergrax.runtime.nexus.artifacts.retention.ArtifactRetentionSweeper.sweep", sweep)
    registry = build_nexus_task_execution_registry(
        MagicMock(),
        host_execution=MagicMock(),
        production_mode=False,
        artifact_store=MagicMock(),
        artifact_audit=MagicMock(),
        artifact_sweep_tenant_ids=sweep_tenant_ids,
    )
    minted = mint_background_transport_identity()
    identity = BackgroundExecutionIdentity(
        tenant_id=tenant_id,
        task_id=minted.task_id,
        run_id=minted.run_id,
        attempt_id=minted.attempt_id,
        execution_id=minted.execution_id,
    )
    try:
        result = registry.get_handler(ARTIFACT_RETENTION_SWEEP_TASK_NAME)(
            tenant_id=tenant_id,
            run_id=str(minted.run_id),
            payload=b"",
            idempotency_key=None,
            execution_identity=identity,
        )
    except _Swept:
        result = None
    return result, sweep


def test_sweep_of_an_unlisted_tenant_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    result, sweep = _sweep(monkeypatch, "other", ("covered",))

    assert result is not None
    assert not result.success
    assert result.error is not None
    assert result.error.error_code == "tenant_not_covered_by_artifact_retention"
    sweep.assert_not_called()


@pytest.mark.parametrize(("tenant_id", "tenant_ids"), [("covered", ("covered",)), ("any", None)])
def test_sweep_of_a_listed_tenant_and_without_a_list_runs(
    monkeypatch: pytest.MonkeyPatch, tenant_id: str, tenant_ids: tuple[str, ...] | None
) -> None:
    _, sweep = _sweep(monkeypatch, tenant_id, tenant_ids)

    sweep.assert_called_once()


@pytest.mark.parametrize("tenant_id", ["covered ", " covered", "", "  "])
def test_a_blank_or_padded_sweep_tenant_is_refused(monkeypatch: pytest.MonkeyPatch, tenant_id: str) -> None:
    with pytest.raises(ValueError, match="artifact_sweep_tenant_ids"):
        _sweep(monkeypatch, "covered", ("covered", tenant_id))
