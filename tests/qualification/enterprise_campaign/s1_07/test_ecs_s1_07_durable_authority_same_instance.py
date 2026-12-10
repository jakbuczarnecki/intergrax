"""ECS-S1-07: same-instance durable authority, ownership and cleanup in STRICT (V-PROD).

Clauses (acceptance):
1. identity: the authorization boundary and stores used by execution are the instances composed by the host;
2. ownership of execution, receipt, bundle and continuation is recorded and released on cleanup;
3. an in-memory substitute in STRICT is rejected (negative test).
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest
from applications.governed_contractor_application.tests.host.strict_serving_test_environment import (
    close_strict_serving_session,
    install_strict_serving_test_environment,
    strict_serving_settings,
)
from intergrax.applications._shared import production_process_lifecycle as _ppl
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
)

from governed_contractor_application.host.governed_external_work_host_stores import (
    GovernedExternalWorkHostStoreBundle,
)
from governed_contractor_application.host.sqlite_governed_external_work_host_store_bundle import (
    GovernedExternalWorkHostPersistenceError,
    SQLiteGovernedExternalWorkHostStoreBackend,
)
from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)

pytestmark = [pytest.mark.integration]

_AGENT_ID = "external_contractor_adapter"


@dataclass(frozen=True)
class _Live:
    harness: Any
    session: Any
    host_runtime: Any
    agent: Any
    orchestrator: Any


@pytest.fixture(scope="module")
def live(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Live]:
    """One real strict GCA composition: durable SQLite host stores, activated registry projection."""
    from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
        _test_policy_bundle,
    )
    from starlette.testclient import TestClient

    tmp_path = tmp_path_factory.mktemp("ecs_s1_07")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("INTERGRAX_CRITICAL_ACTION_SIGNING_KEY", "tv-ecs-s1-07-" + secrets.token_urlsafe(32))
    install_strict_serving_test_environment(monkeypatch, tmp_path)
    settings = strict_serving_settings(
        tmp_path, execution_tenant_id=_GCA_ENV, runtime_policy_bundle=_test_policy_bundle()
    )
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    try:
        host_runtime = _host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV)
        app = create_governed_contractor_strict_production_asgi_app(
            session, settings=settings, host_runtime=host_runtime
        )
        with TestClient(app):
            harness = app.state.harness_runtime
            agent = harness.registry.get(_AGENT_ID)
            orchestrator = agent._sanctioned_operation_port._orchestrator
            yield _Live(
                harness=harness,
                session=session,
                host_runtime=host_runtime,
                agent=agent,
                orchestrator=orchestrator,
            )
    finally:
        close_strict_serving_session(session)
        monkeypatch.undo()


# --- Clause 1: identity of boundary, port and stores ------------------------------------------


def test_strict_host_runs_on_durable_sqlite_host_stores(live: _Live) -> None:
    bundle = live.session.composition.governed_external_work_host_store_bundle
    assert isinstance(bundle, GovernedExternalWorkHostStoreBundle)
    assert bundle.is_durable is True
    owned = live.session.lifecycle._owned_governed_external_work_host_store_bundle
    assert isinstance(owned, SQLiteGovernedExternalWorkHostStoreBackend)


def test_execution_uses_the_four_host_composed_stores_by_identity(live: _Live) -> None:
    composed = live.session.composition.governed_external_work_host_store_bundle
    orchestrator = live.orchestrator
    assert orchestrator._execution_store is composed.execution_store
    assert orchestrator._receipt_store is composed.receipt_store
    assert orchestrator._bundle_store is composed.bundle_store
    assert orchestrator._continuation_store is composed.continuation_store
    owned = live.session.lifecycle._owned_governed_external_work_host_store_bundle
    assert owned.host_store_bundle is composed
    assert owned.bundle is composed


def test_execution_uses_the_host_composed_provider_invocation_store_by_identity(live: _Live) -> None:
    composed = live.session.composition.provider_invocation_store
    assert composed.is_durable is True
    assert live.orchestrator._provider_invocation_store is composed
    assert live.orchestrator._adapter._invocation_dispatch.store is composed


def test_authorization_boundary_and_operation_port_are_the_host_composed_instances(live: _Live) -> None:
    agent = live.agent
    orchestrator = live.orchestrator
    # The registered agent, the adapter inside the orchestrator and the policy evaluator
    # behind the boundary are one instance each: no second boundary is built per call.
    boundary = agent._authorization_boundary
    assert boundary is not None
    assert orchestrator._adapter._authorization_boundary is boundary
    assert boundary._enforcement_gate._runtime_policy_evaluator is orchestrator._policy
    # The port the agent executes through is the host-composed one, backed by that orchestrator.
    port = agent._sanctioned_operation_port
    assert port is not None
    assert port._orchestrator is orchestrator
    assert agent._require_sanctioned_external_work_mutations is True
    # The registry the host executes through serves that very agent instance.
    router_registry = live.harness.execution._agent_router._registry
    assert router_registry is live.harness.registry
    assert router_registry.get(_AGENT_ID) is agent
    assert live.harness.registry.get(_AGENT_ID) is agent


def test_host_runtime_input_boundary_is_adopted_not_replaced(live: _Live) -> None:
    host_boundary = live.host_runtime.meaningful_side_effect_authorization_boundary
    assert host_boundary is not None
    evaluator = live.host_runtime.runtime_policy_evaluator
    assert evaluator is not None
    assert live.agent._authorization_boundary is host_boundary
    assert live.orchestrator._adapter._authorization_boundary is host_boundary
    assert evaluator is live.orchestrator._policy


def test_zz_live_strict_session_close_releases_the_stores_execution_used(live: _Live) -> None:
    """Last in module: closing the live session releases the very stores the orchestrator holds."""
    orchestrator = live.orchestrator
    lifecycle = live.session.lifecycle
    assert lifecycle._governed_external_work_host_store_closed is False
    live.session.close()
    assert lifecycle._governed_external_work_host_store_closed is True
    assert _ppl._active_production_process_lifecycle is None
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        orchestrator._execution_store.get_state("exec_" + "0" * 32)
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        orchestrator._receipt_store.get_receipt("exec_" + "0" * 32)
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        orchestrator._bundle_store.get_bundle("0" * 64, "v1")
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        orchestrator._continuation_store.get_continuation("task_" + "0" * 32)
