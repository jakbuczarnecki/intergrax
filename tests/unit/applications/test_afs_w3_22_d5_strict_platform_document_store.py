# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22 (D5): strict serving binds a caller-owned platform DocumentStore.

Wiring proof only. The store here is in-memory; the provider proof against MongoDB is HARDEN-4F.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from applications.governed_contractor_application.tests.host.strict_serving_test_environment import (
    close_strict_serving_session,
    install_strict_serving_test_environment,
    strict_serving_settings,
)
from intergrax.applications._shared import venv_bundle_runtime_agent_factory_resolver as resolver
from intergrax.applications._shared.diagnostic_read_wiring import (
    resolve_host_diagnostic_read_dependencies,
)
from intergrax.applications._shared.production_platform_persistence import (
    build_reference_production_platform_persistence,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from starlette.testclient import TestClient
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
    _storage_and_adapter,
)
from tests.unit.applications.test_prod_q_r1_r7_d2_production_process_lifecycle import (
    _governance,
)

from governed_contractor_application.host import (
    strict_gca_production_process_composition as gca_composition,
)
from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)

pytestmark = [pytest.mark.unit]


@pytest.fixture(autouse=True)
def _isolate_production_process_lifecycle_slot() -> Iterator[None]:
    from intergrax.applications._shared import production_process_lifecycle as ppl

    yield
    active = ppl._active_production_process_lifecycle
    if active is not None and not active._process_closed:
        active.close_process_resources()


def test_strict_host_persists_diagnostic_problems_in_the_supplied_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
        _test_policy_bundle,
    )

    install_strict_serving_test_environment(monkeypatch, tmp_path)
    settings = strict_serving_settings(
        tmp_path,
        execution_tenant_id=_GCA_ENV,
        runtime_policy_bundle=_test_policy_bundle(),
    )
    supplied = InMemoryDocumentStore()
    session = _open_with_activation(
        tmp_path,
        environment=_gca_environment(),
        platform_document_store=supplied,
    )
    try:
        persistence = session.composition.agent_platform_runtime.platform_persistence
        assert persistence.document_store is supplied

        app = create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV),
        )
        with TestClient(app):
            dependencies = resolve_host_diagnostic_read_dependencies(app.state.harness_runtime)
            assert dependencies.problem_persistence._document_store is supplied
    finally:
        close_strict_serving_session(session)


def test_gca_opener_forwards_the_supplied_store_to_the_strict_launcher(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    forwarded: dict[str, object] = {}
    session = object()

    def _launcher(**kwargs: object) -> object:
        forwarded.update(kwargs)
        return session

    monkeypatch.setattr(gca_composition, "open_strict_production_serving_session", _launcher)
    storage, adapter = _storage_and_adapter(tmp_path)
    supplied = InMemoryDocumentStore()
    opened, owned = gca_composition.open_gca_strict_production_serving_session(
        storage=storage,
        environment=_gca_environment(),
        governance=_governance(ApplicationEnvironmentProfile(profile_id=_GCA_ENV)),
        deployment_adapter=adapter,
        platform_document_store=supplied,
    )
    owned.close()
    assert opened is session
    assert forwarded["platform_document_store"] is supplied


def test_platform_persistence_refuses_a_store_without_the_strict_contracts(tmp_path: Path) -> None:
    with pytest.raises(IntegrationConfigurationError):
        build_reference_production_platform_persistence(
            db_path=tmp_path / "platform.db",
            document_store=object(),  # type: ignore[arg-type]
        )


def test_artifact_import_hook_survives_an_import_made_while_it_resolves_ownership(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Some CPython patch releases import ``ntpath`` lazily inside ``pathlib``."""
    original = resolver._resolve_artifact_module

    def _resolve_with_lazy_import(site_packages: Path, module_path: str) -> tuple[Path, bool]:
        resolver._artifact_aware_import("ntpath")
        return original(site_packages, module_path)

    monkeypatch.setattr(resolver, "_resolve_artifact_module", _resolve_with_lazy_import)
    scope = resolver._ArtifactImportScope(
        artifact_digest="sha256:d5",
        scope_root="_intergrax_artifact_d5",
        site_packages=tmp_path,
    )
    token = resolver._ActiveArtifactImportScope.set(scope)
    try:
        module = resolver._artifact_aware_import("json")
        assert resolver._ActiveArtifactImportScope.get() is scope
    finally:
        resolver._ActiveArtifactImportScope.reset(token)
    assert module.__name__ == "json"
