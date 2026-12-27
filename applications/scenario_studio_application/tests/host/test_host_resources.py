# © Artur Czarnecki. All rights reserved.

"""``StudioResources`` of a started host: durable under the data directory, gaps named."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from agents.scenario_factory.persistence import LifecycleStore, SfxScope
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.persistence.support import DictObjectStorage
from fastapi.testclient import TestClient
from intergrax.integrations.contracts.binding import IntegrationBinding
from intergrax.integrations.providers.object_storage.filesystem.manifest import (
    MANIFEST as FILESYSTEM_OBJECT_STORAGE,
)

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


def _open_scenario(built: HostResources, tenant_id: str, user_id: str) -> int:
    app = create_scenario_studio_application(
        settings=ScenarioStudioApplicationSettings(include_mcp=False),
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
                "problem_text_untrusted": "Invoices are checked by hand.",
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
        assert _open_scenario(built, "tenant-a", "user-1") == 409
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
