# © Artur Czarnecki. All rights reserved.

"""Secret leakage through job failures and forged approvals entering through the job service."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering import DeterministicScaffoldAdapter
from agents.scenario_factory.engineering.errors import BlueprintRefused
from agents.scenario_factory.persistence import ScenarioCheckpointStore
from agents.scenario_factory.tests.adversarial.synthetic import credential
from agents.scenario_factory.tests.jobs.test_job_lifecycle import _Harness, _Port
from agents.scenario_factory.tests.persistence.support import Platform, blueprint, open_scenario
from agents.scenario_factory.tests.ref1_fixtures import payloads

pytestmark = pytest.mark.unit


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[_Harness]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    yield _Harness(
        backend=backend,
        queue=DocumentStoreTaskQueue(InMemoryDocumentStore()),
        checkpoints=ScenarioCheckpointStore(SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.sqlite")),
        port=_Port(),
        workspace=workspace,
    )
    platform.close()


@pytest.mark.parametrize("error", [RuntimeError, BlueprintRefused], ids=["failure", "refusal"])
def test_a_credential_in_a_port_failure_is_never_persisted(harness: _Harness, error: type[Exception]) -> None:
    secret = credential()
    harness.port.fail = [error(f"provider rejected Authorization: Bearer {secret}")]
    service = harness.service(max_retries=0)
    job = harness.submit(service, harness.request_ref())

    done = harness.run(service, job)

    assert done.job_state != "SUCCEEDED"
    assert secret not in done.model_dump_json()
    assert all(secret.encode() not in item.body for item in harness.backend.content.objects.values())


class _ApprovalSource:
    def __init__(self, view: c.ScenarioApprovalRef | None) -> None:
        self._view = view

    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> c.ScenarioApprovalRef | None:
        return self._view


def _view_of_other_content() -> c.ScenarioApprovalRef:
    """Right scope and reference; only the approved digest belongs to other content."""
    design = blueprint()
    fields = payloads()[c.ScenarioApprovalRef]
    return c.ScenarioApprovalRef.sealed(
        **{
            **fields,
            "tenant_id": design.tenant_id,
            "workspace_id": design.workspace_id,
            "work_item_id": design.work_item_id,
            "binding_id": payloads()[c.EngineeringHandoffRequest]["approval_ref"],
            "approval_kind": "BLUEPRINT_APPROVAL",
            "approved_artifact_digest": "sha256:" + "9" * 64,
        }
    )


@pytest.mark.parametrize("forged", [False, True], ids=["no_approval", "approval_of_other_content"])
def test_a_job_without_a_genuine_approval_writes_nothing(harness: _Harness, forged: bool) -> None:
    view = _view_of_other_content() if forged else None
    harness.port = DeterministicScaffoldAdapter(_ApprovalSource(view))  # type: ignore[assignment]
    service = harness.service()
    job = harness.submit(service, harness.request_ref())

    done = harness.run(service, job)
    replayed = harness.run(service, job)

    assert done.job_state == "FAILED"
    assert done.failure is not None and done.failure.code == "sfx.engineering.not_approved"
    assert replayed == done
    assert list(harness.workspace.iterdir()) == []
