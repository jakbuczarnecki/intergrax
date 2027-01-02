# © Artur Czarnecki. All rights reserved.

"""SFP-S13-08 on the durable stores of the started host, reopened between the steps.

The stores are the ones ``build_host_resources`` composes under the data directory: SQLite Collaborative
Work, the filesystem object storage and the SQLite human decisions. The document store of the
suspensions is the journalled test store; the host's is a PostgreSQL server no test reaches.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from agents.scenario_factory.customer import ClosingResult
from agents.scenario_factory.intake.erasure import ObjectStorageContentEraser
from agents.scenario_factory.tests.customer.support import (
    ADMIN,
    APPROVER,
    HOME,
    MARKER,
    TENANT,
    VIEWER,
    Clock,
    Customer,
    Fuse,
    Platform,
)
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.collaborative_work.persistence import open_sqlite_collaborative_work_repositories
from intergrax.integrations.providers.relational_store.postgresql.config import (
    ENV_POSTGRESQL_DSN,
    ENV_POSTGRESQL_HOST,
    ENV_POSTGRESQL_TENANT_SCHEMA,
)
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore

from scenario_studio_application.host import resources as host_resources
from scenario_studio_application.host.approval_rights import grant_approval_rights
from scenario_studio_application.host.resources import (
    OBJECT_STORAGE_DIR,
    build_host_resources,
    collaborative_work_db,
)
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _host_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    bootstrap_application_integration_catalog()
    for name in (ENV_POSTGRESQL_DSN, ENV_POSTGRESQL_HOST, ENV_POSTGRESQL_TENANT_SCHEMA):
        monkeypatch.delenv(name, raising=False)


@contextmanager
def _process(root: Path, clock: Clock) -> Iterator[Customer]:
    """One process of the host over ``root``: opened, used and closed again."""
    data = root / "data"
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    built = build_host_resources(ScenarioStudioApplicationSettings(data_dir=str(data)), environment)
    # The host binds neither authority nor policies as ports; its rights command opens the same file.
    rights = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(str(data))))
    try:
        work = built.resources.collaborative_work
        decisions = built.resources.decisions
        assert work is not None and decisions is not None
        content, memberships = work.content, work.memberships
        assert memberships is not None
        # The eraser needs the storage itself; composed as the host composes it, from the same profile.
        objects = host_resources._conditional_object_storage(
            host_resources._with_object_storage(environment.integration_profile, data.resolve())
        )
        assert objects is not None

        def platform(_fuse: Fuse, _clock: Clock) -> Platform:
            return Platform(
                memberships=memberships,
                authority=rights.core.principal_authority,
                profiles=rights.core.operation_profile,
                policies=rights.core.policy,
                work_items=work.work_items,
                artifacts=work.artifacts,
                versions=work.versions,
                publication=work.publication,
                bindings=work.decision_bindings,
                objects=objects,
                content=content,
                gate=work.enforcement_gate,
                decisions=decisions,
                ledger=SQLiteIdempotencyStore(str(data / "idempotency.sqlite")),
            )

        yield Customer(root, platform, clock)
    finally:
        rights.close()
        built.close()


def _stored_files_with_marker(root: Path) -> list[str]:
    # The object keys pass the Windows path limit; the host writes them in the extended form.
    top = host_resources._without_path_limit((root / "data" / OBJECT_STORAGE_DIR).resolve())
    found: list[str] = []
    for folder, _, names in os.walk(top):
        for name in names:
            with open(os.path.join(folder, name), "rb") as handle:
                if MARKER.encode() in handle.read():
                    found.append(name)
    return found


def test_opening_and_closing_hold_across_restarts_of_the_durable_host(tmp_path: Path) -> None:
    clock = Clock()
    with _process(tmp_path, clock) as customer:
        profile = customer.open()
    for principal_id in (ADMIN, APPROVER):
        # The host's own command finds what the opening wrote and refuses nothing.
        answer = grant_approval_rights(
            str(tmp_path / "data"), tenant_id=TENANT, workspace_id=HOME.workspace_id, principal_id=principal_id
        )
        assert answer.startswith("unchanged")
    with _process(tmp_path, clock) as customer:
        assert customer.open() == profile
        customer.work()
        job = customer.job()
        runtime = customer.runtime_directory()
    assert _stored_files_with_marker(tmp_path)
    with _process(tmp_path, clock) as customer:
        approval = customer.approve(customer.request())
    with _process(tmp_path, clock) as customer:
        waiting = customer.closing().close(HOME, approval=approval, destination=customer.destination)
    assert waiting.manifest is not None
    with _process(tmp_path, clock) as customer:
        export_approval = customer.approve_export(waiting.manifest)
    with _process(tmp_path, clock) as customer:
        result: ClosingResult = customer.closing().close(
            HOME, approval=approval, destination=customer.destination, export_approval=export_approval
        )

    proof = result.proof
    assert result.status == "CLOSED" and proof is not None
    with _process(tmp_path, clock) as customer:
        assert customer.closing().close(HOME, approval=approval, destination=customer.destination).proof == proof
        assert customer.readable_erasable() == []
        members = customer.memberships_of((ADMIN, APPROVER, VIEWER))
        assert len(members) == 6 and {status for _, _, status in members} == {"revoked"}
        eraser = ObjectStorageContentEraser(customer.platform.objects)
        assert not any(
            eraser.is_readable(tenant_id=TENANT, workspace_id=item.workspace_id, content_digest=item.digest)
            for item in (*proof.removed_objects, *proof.removed_records)
        )
    assert not _stored_files_with_marker(tmp_path)
    assert not job.exists() and not runtime.exists()
