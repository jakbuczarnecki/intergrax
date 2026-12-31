# © Artur Czarnecki. All rights reserved.

"""``StudioResources`` of a started host: durable under the data directory, gaps named."""

from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from agents.scenario_factory.engineering import WorkspaceRefused
from agents.scenario_factory.persistence import ApprovalSubject, LifecycleStore, SfxScope, approval_proposal
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.blueprint.support import APPROVER, evidence
from agents.scenario_factory.tests.persistence.support import (
    SCOPE,
    WORK_ITEM,
    DictObjectStorage,
    at,
    session_state,
)
from fastapi.testclient import TestClient
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.collaborative_work.content_storage import GetArtifactContentRequest, StoreArtifactContentRequest
from intergrax.collaborative_work.repository import CreateWorkItemCommand
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.binding import IntegrationBinding
from intergrax.integrations.providers.object_storage.filesystem.manifest import (
    MANIFEST as FILESYSTEM_OBJECT_STORAGE,
)
from intergrax.integrations.providers.relational_store.postgresql.config import (
    ENV_POSTGRESQL_DSN,
    ENV_POSTGRESQL_HOST,
    ENV_POSTGRESQL_TENANT_SCHEMA,
)

from scenario_studio_application.host import resources as host_resources
from scenario_studio_application.host.composition import compose_ports
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.membership import add_membership
from scenario_studio_application.host.resources import (
    OBJECT_STORAGE_DIR,
    HostResources,
    build_host_resources,
)
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import FakeIdentityProvider, bearer

pytestmark = pytest.mark.unit


@contextmanager
def _host(data_dir: Path | None, storage: DictObjectStorage | None = None) -> Iterator[HostResources]:
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    settings = ScenarioStudioApplicationSettings(data_dir=None if data_dir is None else str(data_dir))
    built = build_host_resources(settings, environment, object_storage=storage)
    try:
        yield built
    finally:
        built.close()


@pytest.fixture(autouse=True)
def _integration_catalog() -> None:
    """The host fills the catalog before it builds its resources (``build_harness_host_runtime``)."""
    bootstrap_application_integration_catalog()


@pytest.fixture(autouse=True)
def _no_postgresql(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test of this module reaches a server named by the developer's environment."""
    for name in (ENV_POSTGRESQL_DSN, ENV_POSTGRESQL_HOST, ENV_POSTGRESQL_TENANT_SCHEMA):
        monkeypatch.delenv(name, raising=False)


def test_without_a_named_postgresql_server_jobs_stay_unbound(tmp_path: Path) -> None:
    with _host(tmp_path) as built:
        assert built.resources.jobs is None
        assert any(ENV_POSTGRESQL_DSN in line for line in built.unbound)


@pytest.mark.parametrize(("schema", "expected"), [(None, "scenario_studio"), ("tenant_jobs", "tenant_jobs")])
def test_a_configured_postgresql_server_binds_engineering_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema: str | None, expected: str
) -> None:
    store = InMemoryDocumentStore()
    asked: list[str] = []

    def _create(*, tenant_schema: str) -> InMemoryDocumentStore:
        asked.append(tenant_schema)
        return store

    monkeypatch.setattr(host_resources, "create_postgresql_document_store", _create)
    monkeypatch.setenv(ENV_POSTGRESQL_HOST, "127.0.0.1")
    if schema is not None:
        monkeypatch.setenv(ENV_POSTGRESQL_TENANT_SCHEMA, schema)

    with _host(tmp_path) as built:
        jobs = built.resources.jobs
        assert jobs is not None and jobs.documents is store
        assert not any(line.startswith("engineering jobs") for line in built.unbound)

    assert asked == [expected]


def test_an_unusable_postgresql_server_stops_the_start_without_quoting_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dsn = "postgresql://walk:not-to-be-logged@127.0.0.1:1/walk"

    def _create(*, tenant_schema: str) -> InMemoryDocumentStore:
        raise ConnectionError(f"cannot connect to {dsn}")

    monkeypatch.setattr(host_resources, "create_postgresql_document_store", _create)
    monkeypatch.setenv(ENV_POSTGRESQL_DSN, dsn)

    with pytest.raises(RuntimeError, match="cannot be used") as refused, _host(tmp_path):
        pass

    assert "not-to-be-logged" not in str(refused.value)
    assert refused.value.__cause__ is None and refused.value.__suppress_context__


def test_a_missing_data_directory_binds_nothing_and_says_so() -> None:
    with _host(None) as built:
        assert built.resources.collaborative_work is None
        assert built.resources.session_manager is None
        assert any("SCENARIO_STUDIO_DATA_DIR" in line for line in built.unbound)


def test_the_host_binds_filesystem_object_storage_below_the_data_directory(tmp_path: Path) -> None:
    with _host(tmp_path) as built:
        ports = _ports(built)
        assert ports.decision_approvals is not None
        assert not any("ConditionalObjectStorage" in line for line in built.unbound)

    assert (tmp_path / OBJECT_STORAGE_DIR).is_dir()


def test_a_data_directory_deeper_than_the_windows_path_limit_allows_holds_records(tmp_path: Path) -> None:
    data = tmp_path / ("d" * max(1, 120 - len(str(tmp_path))))
    with _host(data) as built:
        work = built.resources.collaborative_work
        assert work is not None
        reference = work.content.put(
            StoreArtifactContentRequest(tenant_id="tenant-a", workspace_id="ws-1", body=b"{}", media_type="text/plain")
        )

        stored = work.content.get(
            GetArtifactContentRequest(tenant_id="tenant-a", workspace_id="ws-1", content_ref=reference)
        )
        foreign = work.content.get(
            GetArtifactContentRequest(tenant_id="tenant-b", workspace_id="ws-1", content_ref=reference)
        )

    assert stored is not None and stored.body == b"{}"
    assert foreign is None


@pytest.mark.skipif(os.name != "nt", reason="the extended path form exists on Windows only")
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("D:\\data\\objects", "\\\\?\\D:\\data\\objects"),
        ("\\\\server\\share\\objects", "\\\\?\\UNC\\server\\share\\objects"),
        ("\\\\?\\D:\\data\\objects", "\\\\?\\D:\\data\\objects"),
    ],
)
def test_the_object_storage_root_is_extended_exactly_once(path: str, expected: str) -> None:
    assert host_resources._without_path_limit(Path(path)) == expected


def test_the_capability_catalog_of_a_started_host_offers_the_shipped_bundles(tmp_path: Path) -> None:
    with _host(tmp_path) as built:
        catalog = built.resources.capability_catalog
        assert catalog is not None
        offered = {entry.identity.logical.logical_id for entry in catalog.snapshot().entries}

    assert "document.parse" in offered


def test_object_storage_named_by_the_profile_is_kept(tmp_path: Path) -> None:
    environment = build_scenario_studio_manifest().environment
    assert environment is not None and environment.integration_profile is not None
    own = tmp_path / "own"
    profile = environment.integration_profile.model_copy(
        update={
            "object_storage": IntegrationBinding.from_manifest(FILESYSTEM_OBJECT_STORAGE),
            "options": {FILESYSTEM_OBJECT_STORAGE.slug: {"root_dir": str(own)}},
        }
    )
    built = build_host_resources(
        ScenarioStudioApplicationSettings(data_dir=str(tmp_path / "data")),
        environment.model_copy(update={"integration_profile": profile}),
    )
    try:
        assert built.resources.collaborative_work is not None
    finally:
        built.close()

    assert own.is_dir()
    assert not (tmp_path / "data" / OBJECT_STORAGE_DIR).exists()


def _ports(built: HostResources) -> SfxPorts:
    ports = compose_ports(built.resources, workspace_root=None, job_worker_principal_id=None)
    assert ports.records is not None and ports.memberships is not None
    return ports


def test_a_workspace_root_inside_a_checkout_stops_the_start(tmp_path: Path) -> None:
    inside = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as outside, _host(tmp_path, DictObjectStorage()) as built:
        ports = compose_ports(built.resources, workspace_root=outside, job_worker_principal_id=None)
        assert ports.workspace_root == Path(outside).resolve()

        with pytest.raises(WorkspaceRefused, match="never written into the repository"):
            compose_ports(built.resources, workspace_root=str(inside), job_worker_principal_id=None)


def test_a_membership_survives_a_restart_and_other_tenants_are_not_members(tmp_path: Path) -> None:
    add_membership(str(tmp_path), tenant_id="tenant-a", workspace_id="ws-1", principal_id="user-1", role="member")
    again = add_membership(
        str(tmp_path), tenant_id="tenant-a", workspace_id="ws-1", principal_id="user-1", role="admin"
    )
    assert again.startswith("unchanged")

    with _host(tmp_path, DictObjectStorage()) as built:
        memberships = _ports(built).memberships
        assert memberships is not None
        assert memberships.get_for_principal(tenant_id="tenant-a", workspace_id="ws-1", principal_id="user-1")
        assert memberships.get_for_principal(tenant_id="tenant-b", workspace_id="ws-1", principal_id="user-1") is None


def _open_scenario(
    built: HostResources, tenant_id: str, user_id: str, problem: str = "Invoices are checked by hand."
) -> int:
    app = create_scenario_studio_application(
        settings=ScenarioStudioApplicationSettings(include_mcp=False, host_tenant_id="tenant-a"),
        resources=built.resources,
        identity_provider=FakeIdentityProvider(),
    )
    with TestClient(app) as client:
        return client.post(
            route_path("sfx.open_scenario"),
            json={
                "workspace_id": "ws-1",
                "scenario_id": "scenario-1",
                "work_item_id": "work-item-1",
                "problem_text_untrusted": problem,
                "language": "en",
                "domain": "finance",
                "business_objective": "Validate invoices",
                "success_criteria": [{"criterion_id": "G1", "statement": "Every invoice is checked"}],
                "data_classification": "INTERNAL",
            },
            params={"workspace": "ws-1"},
            headers=bearer(tenant_id, user_id),
        ).status_code


def test_a_stored_scenario_is_read_again_by_a_rebuilt_host(tmp_path: Path) -> None:
    scope = SfxScope("tenant-a", "ws-1")
    add_membership(str(tmp_path), tenant_id="tenant-a", workspace_id="ws-1", principal_id="user-1", role="member")
    with _host(tmp_path) as built:
        assert _open_scenario(built, "tenant-b", "user-1") != 200
        assert _open_scenario(built, "tenant-a", "user-2") != 200
        assert _open_scenario(built, "tenant-a", "user-1") == 200

    with _host(tmp_path) as built:
        assert _open_scenario(built, "tenant-a", "user-1") == 200, "a repeated request is answered again"
        assert _open_scenario(built, "tenant-a", "user-1", "Another problem.") == 409
        records = _ports(built).records
        assert records is not None
        head = LifecycleStore(records).current(scope, "scenario-1")

    assert head is not None


def test_without_records_a_member_meets_the_unbound_port_and_a_stranger_the_refusal(tmp_path: Path) -> None:
    add_membership(str(tmp_path), tenant_id="tenant-a", workspace_id="ws-1", principal_id="user-1", role="member")

    with _host(tmp_path) as built:
        unbound = replace(built, resources=replace(built.resources, collaborative_work=None))
        member = _open_scenario(unbound, "tenant-a", "user-1")
        stranger = _open_scenario(unbound, "tenant-a", "user-2")

    assert member == 503
    assert stranger == 403


def _on_own_thread[T](call: Callable[[], Awaitable[T]]) -> T:
    """As a door does: every operation on a thread that did not create the storage."""

    async def _run() -> T:
        return await call()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _run()).result()


def test_sessions_open_save_and_resume_across_threads_and_a_restart(tmp_path: Path) -> None:
    state = session_state(1)
    with _host(tmp_path) as built:
        work = built.resources.collaborative_work
        assert work is not None
        work.work_items.create(
            CreateWorkItemCommand(
                tenant_id=SCOPE.tenant_id,
                workspace_id=SCOPE.workspace_id,
                work_item_id=WORK_ITEM,
                created_by_principal_id="user-1",
                created_at=at(1),
                updated_at=at(1),
            )
        )
        sessions = _ports(built).sessions
        assert sessions is not None
        opened = sessions
        _on_own_thread(
            lambda: opened.open(
                SCOPE,
                session_id=state.chat_session_id,
                scenario_id=state.scenario_id,
                work_item_id=WORK_ITEM,
                user_id="user-1",
            )
        )
        _on_own_thread(lambda: opened.save_state(SCOPE, state))
        assert _on_own_thread(lambda: opened.resume(SCOPE, state.scenario_id)).state == state

    with _host(tmp_path) as built:
        sessions = _ports(built).sessions
        assert sessions is not None
        restarted = sessions
        resumed = _on_own_thread(lambda: restarted.resume(SCOPE, state.scenario_id))

    assert resumed.state == state
    assert resumed.session.id == state.chat_session_id


def test_a_recorded_approval_decision_survives_a_restart(tmp_path: Path) -> None:
    subject = ApprovalSubject(
        approval_kind="BLUEPRINT_APPROVAL",
        tenant_id=SCOPE.tenant_id,
        workspace_id=SCOPE.workspace_id,
        work_item_id=WORK_ITEM,
        scenario_id="ref1",
        artifact_id="sfx:ref1:blueprint",
        version=1,
        digest="sha256:" + "a" * 64,
    )
    with _host(tmp_path) as built:
        decisions = built.resources.decisions
        assert decisions is not None
        proposal = decisions.record(subject, evidence(tenant_id=SCOPE.tenant_id))

    with _host(tmp_path) as built:
        decisions = built.resources.decisions
        assert decisions is not None
        assert proposal == approval_proposal(subject)
        assert decisions.is_approved(SCOPE, proposal, subject=subject, approver_principal_id=APPROVER)
        assert decisions.record(subject, evidence(tenant_id=SCOPE.tenant_id)) == proposal
        assert not decisions.is_approved(SCOPE, proposal, subject=subject, approver_principal_id="user-other")
        assert not decisions.is_approved(
            SCOPE, proposal, subject=replace(subject, version=2), approver_principal_id=APPROVER
        )
