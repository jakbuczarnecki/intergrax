"""W-09 (051-N, EX-D1-02): the reference launcher refuses NOT_COMPOSED trust admission."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared import reference_production_lifecycle as module
from intergrax.applications._shared.deploy_activate_pipeline import (
    DeployActivatePipelineContext,
    RevisionTrustAdmissionNotComposedError,
    RevisionTrustAdmissionState,
    _resolve_revision_trust_admission,
    assert_composed_revision_trust_admission,
)
from intergrax.applications._shared.reference_production_lifecycle import (
    ReferenceProductionLifecycleLauncher,
)

pytestmark = pytest.mark.unit


def _launcher(capability_runtime: object | None) -> ReferenceProductionLifecycleLauncher:
    composition = MagicMock()
    composition.agent_capability_runtime = capability_runtime
    return ReferenceProductionLifecycleLauncher(
        composition,
        services=MagicMock(),
        mutation_authorization_boundary=MagicMock(),
        environment_tenant_resolver=MagicMock(),
    )


def _capture_context(monkeypatch: pytest.MonkeyPatch) -> list[DeployActivatePipelineContext]:
    captured: list[DeployActivatePipelineContext] = []

    def _spy(ctx: DeployActivatePipelineContext, *_args: object, **_kwargs: object) -> object:
        captured.append(ctx)
        _hook, state = _resolve_revision_trust_admission(ctx)
        assert_composed_revision_trust_admission(ctx, state)
        return state

    monkeypatch.setattr(module, "run_deploy_and_activate", _spy)
    return captured


def _activate(launcher: ReferenceProductionLifecycleLauncher) -> object:
    return launcher.deploy_and_activate(
        MagicMock(),
        MagicMock(),
        principal=MagicMock(),
        admission_mutation_id="m-1",
    )


def test_reference_launcher_refuses_not_composed_trust_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_context(monkeypatch)
    with pytest.raises(RevisionTrustAdmissionNotComposedError):
        _activate(_launcher(capability_runtime=None))
    assert captured[0].require_composed_trust_admission is True


def test_reference_launcher_admits_composed_trust_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_context(monkeypatch)
    runtime = SimpleNamespace(
        admin_service=SimpleNamespace(assert_revision_trust_admissible=lambda _revision: None),
    )
    state = _activate(_launcher(capability_runtime=runtime))
    assert state is RevisionTrustAdmissionState.COMPOSED_RUNTIME
    assert captured[0].require_composed_trust_admission is True
