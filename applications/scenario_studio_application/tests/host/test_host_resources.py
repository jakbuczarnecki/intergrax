# © Artur Czarnecki. All rights reserved.

"""``StudioResources`` of a started host: durable under the data directory, gaps named."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from agents.scenario_factory.persistence import LifecycleStore, SfxScope
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.persistence.support import DictObjectStorage
from fastapi.testclient import TestClient

from scenario_studio_application.host.composition import compose_ports
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.membership import add_membership
from scenario_studio_application.host.resources import HostResources, build_host_resources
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


def test_without_conditional_object_storage_records_stay_unbound(tmp_path: Path) -> None:
    with _host(tmp_path) as built:
        assert built.resources.collaborative_work is None
        ports = compose_ports(built.resources, workspace_root=None, job_worker_principal_id=None)
        assert ports.records is None
        assert ports.memberships is not None
        assert ports.run_evidence is not None
        assert ports.capability_catalog is not None
        assert ports.decision_approvals is not None
        assert any("ConditionalObjectStorage" in line for line in built.unbound)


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
    # Object storage is the one seam the platform has no implementation for.
    storage = DictObjectStorage()
    scope = SfxScope("tenant-a", "ws-1")
    add_membership(str(tmp_path), tenant_id="tenant-a", workspace_id="ws-1", principal_id="user-1", role="member")
    with _host(tmp_path, storage) as built:
        assert _open_scenario(built, "tenant-b", "user-1") != 200
        assert _open_scenario(built, "tenant-a", "user-2") != 200
        assert _open_scenario(built, "tenant-a", "user-1") == 200

    with _host(tmp_path, storage) as built:
        records = _ports(built).records
        assert records is not None
        head = LifecycleStore(records).current(scope, "scenario-1")

    assert head is not None


def test_without_records_a_member_meets_the_unbound_port_and_a_stranger_the_refusal(tmp_path: Path) -> None:
    add_membership(str(tmp_path), tenant_id="tenant-a", workspace_id="ws-1", principal_id="user-1", role="member")

    with _host(tmp_path) as built:
        member = _open_scenario(built, "tenant-a", "user-1")
        stranger = _open_scenario(built, "tenant-a", "user-2")

    assert member == 503
    assert stranger == 403
