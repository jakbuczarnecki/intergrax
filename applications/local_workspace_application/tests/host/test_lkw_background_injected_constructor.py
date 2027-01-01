# © Artur Czarnecki. All rights reserved.

"""An injected background worker constructor gets the tenant coverage or is refused."""

from __future__ import annotations

from typing import Any

import pytest

from local_workspace_application.host.background_worker_factory import (
    build_local_workspace_background_worker_wiring,
)
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.host.test_lkw_background_foreign_tenant import (
    _wiring,
)
from local_workspace_application.tests.lkw_test_composition import (
    lkw_admitting_trust_admission,  # noqa: F401
    lkw_strict_host,  # noqa: F401
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host", "lkw_admitting_trust_admission")]


class _Worker:
    def start(self) -> None:
        return None


def _build(monkeypatch: pytest.MonkeyPatch, constructor: Any):
    # Sets the environment and the durable stores of the host.
    first, *_ = _wiring(monkeypatch, b"")
    from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies

    monkeypatch.setattr(
        "local_workspace_application.host.background_worker_factory.resolve_host_queue_execution_dependencies",
        lambda _runtime: HostQueueExecutionDependencies(kv_store=first.kv_store, causal_evidence_persistence=None),
    )
    _, projection = activate_local_workspace_reference_production_authority(LocalWorkspaceBackendSettings.from_env())
    return build_local_workspace_background_worker_wiring(
        manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        registry_projection=projection,
        worker_constructor=constructor,
    )


def test_injected_constructor_receives_the_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[Any] = []

    def constructor(*, kv_store, execution_registry, idempotency_store, causal_evidence_persistence, tenant_coverage):
        received.append(tenant_coverage)
        return _Worker()

    wiring = _build(monkeypatch, constructor)

    [coverage] = received
    assert coverage.tenant_ids == frozenset(wiring.retention_schedule._tenant_ids)
    assert coverage.host_tenant_id in coverage.tenant_ids


def test_injected_constructor_without_the_coverage_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[object] = []

    def constructor(*, kv_store, execution_registry, idempotency_store, causal_evidence_persistence):
        built.append(kv_store)
        return _Worker()

    with pytest.raises(TypeError, match="tenant_coverage"):
        _build(monkeypatch, constructor)

    assert built == []


def test_injected_constructor_that_can_drop_the_coverage_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[object] = []

    def constructor(**kwargs: object):
        built.append(kwargs)
        return _Worker()

    with pytest.raises(TypeError, match="tenant_coverage"):
        _build(monkeypatch, constructor)

    assert built == []
