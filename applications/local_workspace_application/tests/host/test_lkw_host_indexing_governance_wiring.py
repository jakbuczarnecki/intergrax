# © Artur Czarnecki. All rights reserved.

"""ECS-S5-39-OPP: the product wiring of the indexing profile, through the real strict host factory.

No governance seed: the only provisioning is what the shipped host does when a workspace is created.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_bytes

import pytest
from fastapi.testclient import TestClient
from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.persistence import collaborative_work_core_repositories
from intergrax.collaborative_work.policy_source import CollaborativePolicyEvaluator
from intergrax.contracts.collaborative_work import CollaborativeWorkEnforcementRequest
from intergrax.contracts.meaningful_side_effect import (
    MeaningfulSideEffectKind,
    MeaningfulSideEffectRequest,
)
from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID,
)
from intergrax.contracts.runtime_policy import PolicyAction
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from tests.unit.runtime.governance.gr3_test_support import default_gr3_identity_bundle

from local_workspace_application.host import host_runtime_composition
from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.host.indexing_governance import (
    LKW_INDEXING_OPERATION_ID,
    LKW_INDEXING_PRINCIPAL_ID,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    allow_client_named_tenants,
    lkw_strict_host,  # noqa: F401
    use_lkw_strict_composition,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]

_PREFIX = "/v1/local_workspace"
_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
_WRITE_OPERATION = f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:workspace.write_file"
_DELETE_OPERATION = f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:workspace.delete_file"


class _HostProbe:
    """What the host handed to its collaborators, captured at the real seams (no seeding)."""

    def __init__(self) -> None:
        self.bundles: list[object] = []
        self.evaluators: list[object] = []
        self.profile_present_when_opened: list[bool] = []
        self.close_calls = 0
        self.known_workspace: tuple[str, str] | None = None


def _install_probe(monkeypatch: pytest.MonkeyPatch, probe: _HostProbe) -> None:
    from intergrax.applications._shared import harness_meaningful_side_effect_authorization_wiring as mse_wiring

    original_resolve = mse_wiring.resolve_collaborative_work_repositories

    def _capture(*args: object, **kwargs: object):  # noqa: ANN202
        bundle = original_resolve(*args, **kwargs)
        probe.bundles.append(bundle)
        if probe.known_workspace is not None:
            tenant_id, workspace_id = probe.known_workspace
            probe.profile_present_when_opened.append(
                collaborative_work_core_repositories(bundle).operation_profile.get_for_operation(
                    tenant_id=tenant_id, workspace_id=workspace_id, operation_id=LKW_INDEXING_OPERATION_ID
                )
                is not None
            )
        bundle_type = type(bundle)
        original_close = bundle_type.close

        def _counting_close(self: object) -> None:
            probe.close_calls += 1
            original_close(self)  # type: ignore[arg-type]

        monkeypatch.setattr(bundle_type, "close", _counting_close)
        return bundle

    monkeypatch.setattr(mse_wiring, "resolve_collaborative_work_repositories", _capture)
    original_build = host_runtime_composition.build_harness_host_runtime

    def _spy_build(*args: object, **kwargs: object):  # noqa: ANN202
        probe.evaluators.append(kwargs.get("runtime_policy_evaluator"))
        return original_build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(host_runtime_composition, "build_harness_host_runtime", _spy_build)


def _configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, otlp: str) -> None:
    data_home = tmp_path / "lkw-data"
    sqlite_dir = tmp_path / "sqlite"
    shadow_dir = tmp_path / "shadow"
    for path in (data_home, sqlite_dir, shadow_dir):
        path.mkdir(parents=True, exist_ok=True)
    use_lkw_strict_composition(monkeypatch)
    # The test composition gives every host its own throw-away runtime document store; a restart test
    # needs the workspaces of the first host, so both hosts share one file-backed store.
    shared_store = SqliteFileDocumentStore(tmp_path / "runtime-shared.sqlite", cursor_secret=token_bytes(32))
    monkeypatch.setattr(host_runtime_composition, "resolve_lkw_runtime_document_store", lambda *a, **k: shared_store)
    monkeypatch.setenv("LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT", otlp)
    monkeypatch.setenv("LOCAL_WORKSPACE_LOCAL_PRINCIPAL_ID", "lkw-test-operator")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG_INGEST", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_INCLUDE_MCP", "false")
    monkeypatch.setenv("DATA_HOME", str(data_home))
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))
    monkeypatch.setenv("INTERGRAX_SQLITE_DATA_DIR", str(sqlite_dir))
    monkeypatch.setenv("INTERGRAX_SHADOW_ROOT", str(shadow_dir))
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)


def _app():  # noqa: ANN202
    settings = LocalWorkspaceBackendSettings.from_env()
    app = create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )
    allow_client_named_tenants(app)
    return app


def _create_workspace(client: TestClient, tenant: str) -> str:
    response = client.post(f"{_PREFIX}/workspaces", headers={"X-Tenant-Id": tenant}, json={"name": "wiring"})
    assert response.status_code == 201, response.text
    return str(response.json()["workspace_id"])


def _decide(probe: _HostProbe, *, tenant: str, workspace: str, operation_id: str) -> PolicyAction:
    """Evaluate the captured bundle with the evaluator the host really passed to the runtime."""
    bundle = probe.bundles[-1]
    core = collaborative_work_core_repositories(bundle)  # type: ignore[arg-type]
    evaluator = probe.evaluators[-1]
    assert evaluator is not None, "the strict host passed no runtime policy evaluator"
    gate = CollaborativeWorkEnforcementGate(
        profile_repository=core.operation_profile,
        authority_resolver=CollaborativeWorkAuthorityResolver(
            membership_repository=core.membership,
            delegation_repository=core.delegation,
            principal_authority_repository=core.principal_authority,
            clock=lambda: _NOW,
        ),
        policy_evaluator=CollaborativePolicyEvaluator(core.policy),
        runtime_policy_evaluator=evaluator,  # type: ignore[arg-type]
    )
    task_id, run_id, attempt_id, execution_id = default_gr3_identity_bundle()
    tool_id = operation_id.rsplit(":", 1)[-1]
    request = CollaborativeWorkEnforcementRequest.model_validate(
        {
            "tenant_id": tenant,
            "workspace_id": workspace,
            "operation_id": operation_id,
            "acting_principal_id": LKW_INDEXING_PRINCIPAL_ID,
            "resource_scope": tool_id,
            "membership_resolution_mode": "canonical_principal",
            "meaningful_side_effect_request": MeaningfulSideEffectRequest.model_validate(
                {
                    "action": operation_id,
                    "kinds": (MeaningfulSideEffectKind.MUTATION,),
                    "side_effect_scope_id": f"{tool_id}:step",
                    "task_id": task_id,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "execution_id": execution_id,
                    "principal_id": LKW_INDEXING_PRINCIPAL_ID,
                    "tenant_id": tenant,
                    "resource": tool_id,
                }
            ),
        }
    )
    return gate.evaluate(request).composition.decision.action


def test_created_workspace_allows_ingest_only_and_survives_a_host_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, otlp_loopback_endpoint: str
) -> None:
    _configure(tmp_path, monkeypatch, otlp_loopback_endpoint)
    tenant = f"tenant-{uuid.uuid4().hex[:8]}"
    probe = _HostProbe()
    _install_probe(monkeypatch, probe)

    with TestClient(_app()) as client:
        workspace = _create_workspace(client, tenant)
        assert _decide(probe, tenant=tenant, workspace=workspace, operation_id=LKW_INDEXING_OPERATION_ID) is (
            PolicyAction.ALLOW
        )
        for refused in (_WRITE_OPERATION, _DELETE_OPERATION):
            assert _decide(probe, tenant=tenant, workspace=workspace, operation_id=refused) is PolicyAction.DENY
    assert probe.close_calls >= 1, "a normal shutdown must close the Collaborative Work bundle"

    # Second host on the same store: the profile is already there when the bundle is opened.
    probe.known_workspace = (tenant, workspace)
    with TestClient(_app()):
        assert probe.profile_present_when_opened == [True], "the configured store is not durable"
        assert _decide(probe, tenant=tenant, workspace=workspace, operation_id=LKW_INDEXING_OPERATION_ID) is (
            PolicyAction.ALLOW
        )
        for refused in (_WRITE_OPERATION, _DELETE_OPERATION):
            assert _decide(probe, tenant=tenant, workspace=workspace, operation_id=refused) is PolicyAction.DENY


def test_host_start_provisions_a_workspace_created_before_the_profile_existed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, otlp_loopback_endpoint: str
) -> None:
    _configure(tmp_path, monkeypatch, otlp_loopback_endpoint)
    # The host backfills the tenant it is bound to (a strict host serves exactly one).
    tenant = LKW_TEST_HOST_TENANT_ID
    probe = _HostProbe()
    _install_probe(monkeypatch, probe)

    with monkeypatch.context() as legacy:
        # The host of an earlier release created the workspace and provisioned nothing.
        legacy.setattr(host_runtime_composition, "provision_lkw_indexing_governance", lambda *a, **k: None)
        with TestClient(_app()) as client:
            workspace = _create_workspace(client, tenant)
            assert (
                _decide(probe, tenant=tenant, workspace=workspace, operation_id=LKW_INDEXING_OPERATION_ID)
                is PolicyAction.DENY
            )

    probe.known_workspace = (tenant, workspace)
    with TestClient(_app()):
        assert probe.profile_present_when_opened == [False]
        assert _decide(probe, tenant=tenant, workspace=workspace, operation_id=LKW_INDEXING_OPERATION_ID) is (
            PolicyAction.ALLOW
        )


def test_failed_host_construction_closes_the_bundle_the_host_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, otlp_loopback_endpoint: str
) -> None:
    _configure(tmp_path, monkeypatch, otlp_loopback_endpoint)
    probe = _HostProbe()
    _install_probe(monkeypatch, probe)

    def _fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError("host construction failed after the bundle was opened")

    monkeypatch.setattr(host_runtime_composition, "build_harness_host_runtime", _fail)
    with pytest.raises(RuntimeError, match="host construction failed"):
        _app()
    assert len(probe.bundles) == 1
    assert probe.close_calls == 1, "the bundle opened by the host leaked on a failed startup"


def _grant_scope(tenant: str, workspace: str) -> object:
    from intergrax.collaborative_work.repository import PrincipalAuthorityGrantScopeKey

    return PrincipalAuthorityGrantScopeKey(
        tenant_id=tenant, workspace_id=workspace, authority_grant_id=f"grant-{LKW_INDEXING_PRINCIPAL_ID}"
    )


def test_one_workspace_with_an_operator_changed_row_does_not_stop_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, otlp_loopback_endpoint: str, caplog: pytest.LogCaptureFixture
) -> None:
    from intergrax.collaborative_work.repository import (
        CreatePrincipalAuthorityGrantCommand,
        UpdatePrincipalAuthorityGrantCommand,
    )
    from intergrax.contracts.collaborative_work import AuthorityGrantStatus

    from local_workspace_application.host.indexing_governance import LKW_INDEXING_AUTHORITY_SCOPE

    _configure(tmp_path, monkeypatch, otlp_loopback_endpoint)
    tenant = LKW_TEST_HOST_TENANT_ID
    probe = _HostProbe()
    _install_probe(monkeypatch, probe)

    with TestClient(_app()) as client:
        suspended = _create_workspace(client, tenant)  # fully provisioned, then an operator suspends the grant
        with monkeypatch.context() as legacy:
            legacy.setattr(host_runtime_composition, "provision_lkw_indexing_governance", lambda *a, **k: None)
            partial = _create_workspace(client, tenant)  # nothing provisioned, an operator-made grant exists
            plain = _create_workspace(client, tenant)  # nothing provisioned
        grants = collaborative_work_core_repositories(probe.bundles[-1]).principal_authority  # type: ignore[arg-type]
        current = grants.get(
            tenant_id=tenant, workspace_id=suspended, authority_grant_id=f"grant-{LKW_INDEXING_PRINCIPAL_ID}"
        )
        assert current is not None
        grants.update(
            UpdatePrincipalAuthorityGrantCommand(
                scope=_grant_scope(tenant, suspended),  # type: ignore[arg-type]
                expected_revision=current.revision,
                authority_scopes=(LKW_INDEXING_AUTHORITY_SCOPE,),
                status=AuthorityGrantStatus.SUSPENDED,
            )
        )
        grants.create(
            CreatePrincipalAuthorityGrantCommand(
                tenant_id=tenant,
                workspace_id=partial,
                authority_grant_id=f"grant-{LKW_INDEXING_PRINCIPAL_ID}",
                principal_id=LKW_INDEXING_PRINCIPAL_ID,
                authority_scopes=(LKW_INDEXING_AUTHORITY_SCOPE,),
                status=AuthorityGrantStatus.REVOKED,
            )
        )
        before = {
            workspace: grants.get(
                tenant_id=tenant, workspace_id=workspace, authority_grant_id=f"grant-{LKW_INDEXING_PRINCIPAL_ID}"
            )
            for workspace in (suspended, partial)
        }

    caplog.clear()
    with caplog.at_level(logging.WARNING), TestClient(_app()):
        for workspace in (suspended, partial):
            assert (
                _decide(probe, tenant=tenant, workspace=workspace, operation_id=LKW_INDEXING_OPERATION_ID)
                is PolicyAction.DENY
            )
        assert _decide(probe, tenant=tenant, workspace=plain, operation_id=LKW_INDEXING_OPERATION_ID) is (
            PolicyAction.ALLOW
        )
        grants = collaborative_work_core_repositories(probe.bundles[-1]).principal_authority  # type: ignore[arg-type]
        for workspace, expected in before.items():
            assert (
                grants.get(
                    tenant_id=tenant, workspace_id=workspace, authority_grant_id=f"grant-{LKW_INDEXING_PRINCIPAL_ID}"
                )
                == expected
            )
    warnings = [record.getMessage() for record in caplog.records if "indexing governance" in record.getMessage()]
    assert len(warnings) == 2
    for workspace in (suspended, partial):
        (message,) = [item for item in warnings if f"workspace={workspace} " in item]
        assert f"tenant={tenant}" in message
        assert "'status'" in message
